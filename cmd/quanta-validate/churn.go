package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/shim"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

type churnOpts struct {
	slots    int
	duration time.Duration
	warmFor  time.Duration
	seed     uint64
	promptLo int
	promptHi int
	outLo    int
	outHi    int
	outCSV   string
	maxErr   float64
}

// opSample is one engine op as it really ran, next to what the twin charged.
type opSample struct {
	kind       string // prefill | step
	size       int    // prompt tokens, or batch size
	cells      int    // the twin's cell count once the op was placed
	real, pred time.Duration
}

// shadow is an engine.Backend that sends every op to the real engine and
// replays it on a synthetic twin running on its own virtual clock. The twin
// sees exactly the call sequence the real cache sees, so its bookkeeping
// evolves in lockstep — PosRange cross-checks that on every verify tick —
// and the virtual time an op advances IS the price the simulator would have
// charged for it. Unlike the single-sequence validation, the twin must run
// here: in a unified pool, an op's price depends on the state of every
// sequence, which is exactly what this check exists to test.
type shadow struct {
	real engine.Backend
	twin *synthetic.Backend
	vclk *clock.Virtual
	rec  bool
	ops  []opSample
}

func (s *shadow) timed(kind string, size int, real, twin func() error) error {
	t0 := time.Now()
	if err := real(); err != nil {
		return err // the twin must not move when the engine did not
	}
	d := time.Since(t0)
	v0 := s.vclk.Now()
	if err := twin(); err != nil {
		return fmt.Errorf("twin refused what the engine accepted (%s): %w", kind, err)
	}
	if s.rec {
		s.ops = append(s.ops, opSample{kind, size, s.twin.Cells(), d, s.vclk.Now().Sub(v0)})
	}
	return nil
}

func (s *shadow) Tokenize(text string, special bool) ([]int32, error) {
	return s.real.Tokenize(text, special)
}

func (s *shadow) Prefill(seq engine.SeqID, tokens []int32, startPos int32) error {
	return s.timed("prefill", len(tokens),
		func() error { return s.real.Prefill(seq, tokens, startPos) },
		func() error { return s.twin.Prefill(seq, tokens, startPos) })
}

func (s *shadow) Step(active []engine.SeqID) (engine.StepResult, error) {
	var res engine.StepResult
	err := s.timed("step", len(active),
		func() (err error) { res, err = s.real.Step(active); return err },
		func() error { _, err := s.twin.Step(active); return err })
	return res, err
}

func (s *shadow) Evict(seq engine.SeqID, p0, p1 int32) (bool, error) {
	ok, err := s.real.Evict(seq, p0, p1)
	if err == nil {
		_, err = s.twin.Evict(seq, p0, p1)
	}
	return ok, err
}

func (s *shadow) PosRange(seq engine.SeqID) (int32, int32, error) {
	lo, hi, err := s.real.PosRange(seq)
	if err != nil {
		return lo, hi, err
	}
	if tlo, thi, _ := s.twin.PosRange(seq); tlo != lo || thi != hi {
		return lo, hi, fmt.Errorf("twin diverged: seq %d engine [%d,%d], twin [%d,%d]", seq, lo, hi, tlo, thi)
	}
	return lo, hi, nil
}

func (s *shadow) Fork(src, dst engine.SeqID, n int32) error {
	if err := s.real.Fork(src, dst, n); err != nil {
		return err
	}
	return s.twin.Fork(src, dst, n)
}

func (s *shadow) Close() error { return s.real.Close() }

// runChurn drives the REAL scheduler against a unified shim under churn —
// random prompt and output lengths, requests finishing in any order — and
// compares each op's real duration with the twin's price. Churn exercises
// what calibration grids do not: many sequences at unrelated contexts, and
// holes left by finished sequences (llama.cpp's n_kv follows the highest
// occupied cell, not the count the model is priced on).
//
// A CONTROL brackets the churn: shapes the calibration itself measured, run
// on the idle engine just before and just after. If the control is off too,
// the machine is not in the state it was calibrated in (heat, power budget),
// and that much of the churn error is the instrument, not the model. The
// verdict is on churn net of control; the control has its own warning.
func runChurn(socket string, p costmodel.Params, o churnOpts) {
	c, err := shim.Dial(socket)
	if err != nil {
		log.Fatalf("validate: %v (start via bench/configs/validate.sh)", err)
	}
	defer c.Close()
	info, err := c.Info()
	if err != nil {
		log.Fatalf("info: %v", err)
	}
	if !info.Unified || info.NSeqMax < o.slots || o.slots < 4 {
		log.Fatalf("churn needs a unified shim with -q >= %d >= 4 (got unified=%v q=%d)", o.slots, info.Unified, info.NSeqMax)
	}

	vclk := clock.NewVirtual(time.Unix(0, 0))
	twin, err := synthetic.NewUnified(vclk, p)
	if err != nil {
		log.Fatal(err)
	}
	be := &shadow{real: c, twin: twin, vclk: vclk}
	const block = 16
	s, err := sched.New(be, clock.Real{}, sched.Config{
		Slots: o.slots, Policy: sched.Continuous, Verify: true,
		BlockSize: block, Blocks: info.NCtx / block, SeqCap: info.NCtx,
	})
	if err != nil {
		log.Fatal(err)
	}

	base, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		log.Fatal(err)
	}
	tile := func(n int) []int32 {
		t := make([]int32, n)
		for i := range t {
			t[i] = base[i%len(base)]
		}
		return t
	}
	rng := rand.New(rand.NewPCG(o.seed, 0))
	between := func(lo, hi int) int { return lo + rng.IntN(hi-lo+1) }
	done := 0
	submit := func() {
		r := &sched.Request{Tokens: tile(between(o.promptLo, o.promptHi)), MaxTokens: between(o.outLo, o.outHi),
			OnDone: func(string) { done++ }}
		if err := s.Submit(r); err != nil {
			log.Fatal(err)
		}
	}

	// Closed loop: a request always waits, so the pool stays as full as
	// admission allows and finishes keep punching holes in it.
	run := func(d time.Duration) {
		for end := time.Now().Add(d); time.Now().Before(end); {
			for s.QueueDepth() < 1 {
				submit()
			}
			if _, err := s.Tick(); err != nil {
				log.Fatalf("tick: %v", err)
			}
		}
	}
	drain := func() {
		for s.ActiveCount() > 0 || s.QueueDepth() > 0 {
			if _, err := s.Tick(); err != nil {
				log.Fatalf("tick: %v", err)
			}
		}
	}

	fmt.Fprintf(os.Stderr, "thermal warmup: %s of churn...\n", o.warmFor)
	run(o.warmFor)
	drain()
	before := control(c, *p.Unified, tile)
	be.rec, done = true, 0
	fmt.Fprintf(os.Stderr, "recording: %s of churn...\n", o.duration)
	stopMHz := sampleMHz()
	run(o.duration)
	mhz := stopMHz()
	be.rec = false
	drain()
	after := control(c, *p.Unified, tile)

	// Report: totals per op kind (what a simulation integrates), then steps by
	// batch size and by occupancy, where a missing term would show.
	csv, err := os.Create(o.outCSV)
	if err != nil {
		log.Fatal(err)
	}
	defer csv.Close()
	fmt.Fprintln(csv, "kind,size,cells,n_kv,real_us,pred_us")
	byKind := map[string]*agg{}
	byB, byNKV := map[int]*agg{}, map[int]*agg{}
	into := func(m map[int]*agg, k int, op opSample) {
		if m[k] == nil {
			m[k] = &agg{}
		}
		m[k].add(op)
	}
	for _, op := range be.ops {
		nkv := costmodel.NKV(op.cells)
		fmt.Fprintf(csv, "%s,%d,%d,%d,%d,%d\n", op.kind, op.size, op.cells, nkv, op.real.Microseconds(), op.pred.Microseconds())
		if byKind[op.kind] == nil {
			byKind[op.kind] = &agg{}
		}
		byKind[op.kind].add(op)
		if op.kind == "step" {
			into(byB, op.size, op)
			into(byNKV, nkv, op)
		}
	}

	line := func(name string, a *agg) float64 {
		sort.Float64s(a.errs)
		fmt.Printf("%-12s %6d ops  real %8.1fs  predicted %8.1fs  total %+6.1f%%  per-op median %+6.1f%%  p10..p90 %+6.1f%%..%+6.1f%%\n",
			name, a.n, a.real.Seconds(), a.pred.Seconds(), a.total(),
			a.errs[len(a.errs)/2], a.errs[len(a.errs)/10], a.errs[len(a.errs)*9/10])
		return a.total()
	}
	table := func(title, label string, m map[int]*agg) {
		fmt.Printf("\n%s:\n", title)
		var ks []int
		for k := range m {
			ks = append(ks, k)
		}
		sort.Ints(ks)
		for _, k := range ks {
			line(fmt.Sprintf("  %s %4d", label, k), m[k])
		}
	}

	fmt.Printf("churn: %d requests finished in %s, slots %d, pool %d cells, mhz mean %.0f (calibration: %.0f)\n",
		done, o.duration, o.slots, info.NCtx, mhz, p.Unified.MHzMean)
	fmt.Println("(error = predicted vs real; negative = the model is cheaper than the engine)")
	churn := map[string]float64{}
	for _, k := range []string{"prefill", "step"} {
		if a := byKind[k]; a != nil {
			churn[k] = line(k, a)
		}
	}
	table("steps by batch size", "B", byB)
	table("steps by counted n_kv", "n_kv", byNKV)

	fmt.Println("\ncontrol (calibration shapes on the idle engine, before / after churn):")
	var worst float64
	machineOff := false
	for _, k := range []string{"prefill", "step"} {
		ctl := before[k].merge(after[k])
		net := ((1+churn[k]/100)/(1+ctl.total()/100) - 1) * 100
		fmt.Printf("  %-8s before %+6.1f%%  after %+6.1f%%  -> churn net of control %+6.1f%%\n",
			k, before[k].total(), after[k].total(), net)
		if math.Abs(net) > math.Abs(worst) {
			worst = net
		}
		if math.Abs(ctl.total()) > 5 {
			machineOff = true
		}
	}
	fmt.Printf("wrote %s\n", o.outCSV)

	if machineOff {
		fmt.Fprintln(os.Stderr, "WARNING: the control is off by more than 5% — the machine is not in its calibrated state "+
			"(heat, power budget, background load); absolute numbers above carry that offset")
	}
	if math.Abs(worst) > o.maxErr {
		fmt.Fprintf(os.Stderr, "VALIDATION FAILED: churn net of control %+.1f%% exceeds %.0f%%\n", worst, o.maxErr)
		os.Exit(1)
	}
	fmt.Println("VALIDATION PASSED")
}

// control runs shapes the calibration measured — a B=4 ramp from short and
// from long contexts, fresh prefills — on the idle engine, and prices each
// op straight from the model. Seqs 0..3 must be free.
func control(c *shim.Client, u costmodel.Unified, tile func(int) []int32) map[string]*agg {
	out := map[string]*agg{"prefill": {}, "step": {}}
	evict := func(n int) {
		for i := 0; i < n; i++ {
			if _, err := c.Evict(engine.SeqID(i), 0, -1); err != nil {
				log.Fatal(err)
			}
		}
	}
	for _, prompt := range []int{32, 128} {
		active := []engine.SeqID{0, 1, 2, 3}
		for _, seq := range active {
			if err := c.Prefill(seq, tile(prompt), 0); err != nil {
				log.Fatalf("control prefill: %v", err)
			}
		}
		for ctx := prompt; ctx < prompt+48; ctx++ {
			t0 := time.Now()
			if _, err := c.Step(active); err != nil {
				log.Fatalf("control step: %v", err)
			}
			out["step"].add(opSample{real: time.Since(t0), pred: u.StepAt(4, 4*ctx, 4*(ctx+1))})
		}
		evict(4)
	}
	for _, n := range []int{64, 128, 256, 64, 128, 256} {
		t0 := time.Now()
		if err := c.Prefill(0, tile(n), 0); err != nil {
			log.Fatalf("control prefill: %v", err)
		}
		out["prefill"].add(opSample{real: time.Since(t0), pred: u.PrefillAt(n, 0, n)})
		evict(1)
	}
	return out
}

// sampleMHz samples /proc/cpuinfo every 200ms until the returned stop is
// called, which reports the mean.
func sampleMHz() func() float64 {
	stop, done := make(chan struct{}), make(chan struct{})
	var sum float64
	var n int
	go func() {
		defer close(done)
		tick := time.NewTicker(200 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-stop:
				return
			case <-tick.C:
				if v := readMHz(); v > 0 {
					sum, n = sum+v, n+1
				}
			}
		}
	}()
	return func() float64 {
		close(stop)
		<-done
		if n == 0 {
			return 0
		}
		return sum / float64(n)
	}
}

// readMHz averages "cpu MHz" across /proc/cpuinfo (as quanta-calibrate does).
func readMHz() float64 {
	data, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return 0
	}
	var sum float64
	var n int
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "cpu MHz") {
			var v float64
			if _, err := fmt.Sscanf(line[strings.Index(line, ":")+1:], "%f", &v); err == nil {
				sum += v
				n++
			}
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

type agg struct {
	n          int
	real, pred time.Duration
	errs       []float64 // per-op error, percent
}

func (a *agg) add(op opSample) {
	a.n++
	a.real += op.real
	a.pred += op.pred
	a.errs = append(a.errs, (float64(op.pred)-float64(op.real))/float64(op.real)*100)
}

// total is the error on the summed time, percent: what a simulation integrates.
func (a *agg) total() float64 {
	if a.real == 0 {
		return 0
	}
	return (float64(a.pred) - float64(a.real)) / float64(a.real) * 100
}

func (a *agg) merge(b *agg) *agg {
	return &agg{n: a.n + b.n, real: a.real + b.real, pred: a.pred + b.pred, errs: append(append([]float64(nil), a.errs...), b.errs...)}
}
