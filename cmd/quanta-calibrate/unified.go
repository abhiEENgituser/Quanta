package main

import (
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"sort"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/shim"
)

type unifiedOpts struct {
	batchMax     int   // B = 1..batchMax
	stepFills    []int // filler cells held during the filler-grid ramps
	rampPrompt   int   // prompt tokens per sequence in the filler grid
	rampSteps    int   // decode steps per ramp
	ctxBatches   []int // context grid: batch sizes...
	ctxPrompts   []int // ...times own-context lengths, filler empty
	prefillNs    []int // probe prompt lengths
	prefillFills []int // filler cells held during the prefill probes
	sweeps       int
	warmFor      time.Duration
}

// runUnifiedMode fits the unified-cache model (costmodel.Unified) against a
// shim started with -U. Its three terms need three kinds of evidence, so the
// sweep has three grids:
//
//   - FILLER grid: a filler sequence is prefilled to a chosen size and never
//     stepped. It occupies cells, raising n_kv, without joining a batch and
//     without being attended to (flash attention skips its masked cells), so
//     batch size and the mask-scan width vary independently. Short own
//     contexts keep the attention term small: this grid pins the per-B base
//     table and the mask scan.
//   - CONTEXT grid: no filler, long own contexts. Attention now varies a lot
//     at a given B — this grid pins the attended term.
//   - PREFILL probes: fresh prompts beside the filler (mask scan, quadratic
//     self-attention), and continuations of the filler itself (n tokens at
//     start = fill: the prefix-cache and chunked-prefill shape).
//
// Each ramp records every step against the (B, n_kv, context) it ran at.
// Same discipline as the other modes: thermal warmup, seeded shuffles per
// sweep, per-bucket medians, MHz sampled, residuals printed for a human.
func runUnifiedMode(socket, out string, o unifiedOpts) {
	p, err := costmodel.LoadLines(out)
	if err != nil {
		log.Fatalf("unified mode adds to calibrated params: %v", err)
	}
	be, err := shim.Dial(socket)
	if err != nil {
		log.Fatalf("calibrate: %v (start the shim via bench/configs/calibrate.sh)", err)
	}
	defer be.Close()

	// 1. The engine must be the shape this mode measures.
	info, err := be.Info()
	if err != nil {
		log.Fatalf("info: %v (shim older than Phase 4?)", err)
	}
	filler := engine.SeqID(o.batchMax) // ids 0..batchMax-1 are the batch
	if !info.Unified || info.NSeqMax < o.batchMax+1 {
		log.Fatalf("need a unified shim with -q >= %d (got unified=%v q=%d)", o.batchMax+1, info.Unified, info.NSeqMax)
	}
	pool := info.NCtx
	for _, f := range o.stepFills {
		if need := f + o.batchMax*(o.rampPrompt+o.rampSteps); need > pool {
			log.Fatalf("fill %d + %d x (%d + %d) = %d cells > pool %d", f, o.batchMax, o.rampPrompt, o.rampSteps, need, pool)
		}
	}
	for _, b := range o.ctxBatches {
		for _, c := range o.ctxPrompts {
			if b > o.batchMax || b*(c+o.rampSteps) > pool {
				log.Fatalf("context grid B=%d ctx=%d does not fit (batch max %d, pool %d)", b, c, o.batchMax, pool)
			}
		}
	}
	for _, f := range o.prefillFills {
		for _, n := range o.prefillNs {
			if f+n > pool {
				log.Fatalf("prefill fill %d + n %d > pool %d", f, n, pool)
			}
		}
	}

	base, err := be.Tokenize("The capital of France is", true)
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

	// 2. The filler: grown by continuing its prefill, shrunk by dropping a
	//    suffix — both leave it a compact run of cells.
	held := 0
	fillTo := func(f int) {
		switch {
		case f < held:
			if _, err := be.Evict(filler, int32(f), -1); err != nil {
				log.Fatal(err)
			}
		case f > held:
			if err := be.Prefill(filler, tile(f-held), int32(held)); err != nil {
				log.Fatalf("filler to %d: %v", f, err)
			}
		}
		held = f
	}
	clearBatch := func(b int) {
		for i := 0; i < b; i++ {
			if _, err := be.Evict(engine.SeqID(i), 0, -1); err != nil {
				log.Fatal(err)
			}
		}
	}

	// Step buckets: per-sequence context in 32-token bins, so a long ramp
	// lands in several buckets. Each bucket keeps its samples' mean attended
	// (the x) and their median time (the y).
	type stepKey struct{ b, nkv, ctxBin int }
	type bucket struct {
		us       []float64
		attended float64 // sum, divided by len(us) when read
	}
	steps := map[stepKey]*bucket{}
	type prefKey struct{ n, start, nkv int }
	prefs := map[prefKey][]float64{}

	ramp := func(b, prompt int, record bool) {
		active := make([]engine.SeqID, b)
		for i := range active {
			active[i] = engine.SeqID(i)
			if err := be.Prefill(active[i], tile(prompt), 0); err != nil {
				log.Fatalf("prefill seq %d: %v", i, err)
			}
		}
		ctx := prompt // per sequence, cached before the step
		for s := 0; s < o.rampSteps; s++ {
			cells := held + b*(ctx+1) // this step's tokens are placed before it computes
			t0 := time.Now()
			if _, err := be.Step(active); err != nil {
				log.Fatalf("step B=%d: %v", b, err)
			}
			if record {
				k := stepKey{b, costmodel.NKV(cells), ctx / 32}
				if steps[k] == nil {
					steps[k] = &bucket{}
				}
				steps[k].us = append(steps[k].us, float64(time.Since(t0).Microseconds()))
				steps[k].attended += float64(costmodel.StepAttended(b*ctx, b))
			}
			ctx++
		}
		clearBatch(b)
	}
	probe := func(n, start int) {
		seq, at := engine.SeqID(0), int32(0)
		if start > 0 {
			seq, at = filler, int32(start) // a continuation of the filler's own context
		}
		t0 := time.Now()
		if err := be.Prefill(seq, tile(n), at); err != nil {
			log.Fatalf("probe prefill n=%d start=%d: %v", n, start, err)
		}
		k := prefKey{n, start, costmodel.NKV(held + n)}
		prefs[k] = append(prefs[k], float64(time.Since(t0).Microseconds()))
		if start > 0 {
			if _, err := be.Evict(filler, int32(start), -1); err != nil {
				log.Fatal(err)
			}
		} else {
			clearBatch(1)
		}
	}

	// 3. Thermal warmup at the heaviest step shape; nothing recorded.
	fmt.Fprintf(os.Stderr, "thermal warmup: %s at B=%d...\n", o.warmFor, o.batchMax)
	for end := time.Now().Add(o.warmFor); time.Now().Before(end); {
		ramp(o.batchMax, o.rampPrompt, false)
	}

	// 4. Recorded sweeps, MHz sampled throughout. Fill order is shuffled per
	//    sweep, and B or n within each fill: the filler changes only once per
	//    fill level, because growing it costs a long prefill.
	stopMHz := sampleMHz()
	rng := rand.New(rand.NewPCG(44, 0))
	for sweep := 1; sweep <= o.sweeps; sweep++ {
		for _, fi := range rng.Perm(len(o.stepFills)) {
			fillTo(o.stepFills[fi])
			for _, bi := range rng.Perm(o.batchMax) {
				ramp(bi+1, o.rampPrompt, true)
			}
			fmt.Fprintf(os.Stderr, "sweep %d filler grid  fill %4d done\n", sweep, held)
		}
		fillTo(0)
		type shape struct{ b, c int }
		var grid []shape
		for _, b := range o.ctxBatches {
			for _, c := range o.ctxPrompts {
				grid = append(grid, shape{b, c})
			}
		}
		for _, i := range rng.Perm(len(grid)) {
			ramp(grid[i].b, grid[i].c, true)
		}
		fmt.Fprintf(os.Stderr, "sweep %d context grid done\n", sweep)
		for _, fi := range rng.Perm(len(o.prefillFills)) {
			fillTo(o.prefillFills[fi])
			for _, ni := range rng.Perm(len(o.prefillNs)) {
				probe(o.prefillNs[ni], 0)
				if held > 0 {
					probe(o.prefillNs[ni], held)
				}
			}
			fmt.Fprintf(os.Stderr, "sweep %d prefill fill %4d done\n", sweep, held)
		}
	}
	fillTo(0)
	mhzMean, mhzMin, mhzNote := stopMHz()

	// 5. Per-bucket medians, then the fits.
	var sk []stepKey
	for k := range steps {
		sk = append(sk, k)
	}
	sort.Slice(sk, func(i, j int) bool {
		a, b := sk[i], sk[j]
		if a.b != b.b {
			return a.b < b.b
		}
		if a.ctxBin != b.ctxBin {
			return a.ctxBin < b.ctxBin
		}
		return a.nkv < b.nkv
	})
	var sx [][]float64
	var sy []float64
	for _, k := range sk {
		bk := steps[k]
		att := bk.attended / float64(len(bk.us))
		sx = append(sx, []float64{float64(k.b), att, float64(k.nkv)}) // kept raw for the report
		sy = append(sy, medianOf(bk.us))
	}
	stepX := func(r []float64) []float64 {
		return costmodel.StepX(int(r[0]), int(r[1]+0.5), int(r[2]), o.batchMax)
	}
	var fitX [][]float64
	for _, r := range sx {
		fitX = append(fitX, stepX(r))
	}
	step, err := costmodel.FitLinear(costmodel.StepTerms(o.batchMax), fitX, sy)
	if err != nil {
		log.Fatalf("step fit: %v", err)
	}

	var pk []prefKey
	for k := range prefs {
		pk = append(pk, k)
	}
	sort.Slice(pk, func(i, j int) bool {
		a, b := pk[i], pk[j]
		if a.n != b.n {
			return a.n < b.n
		}
		if a.start != b.start {
			return a.start < b.start
		}
		return a.nkv < b.nkv
	})
	var px [][]float64
	var py []float64
	for _, k := range pk {
		px = append(px, costmodel.PrefillX(k.n, costmodel.PrefillAttended(k.n, k.start), k.nkv))
		py = append(py, medianOf(prefs[k]))
	}
	prefill, err := costmodel.FitLinear(costmodel.PrefillTerms, px, py)
	if err != nil {
		log.Fatalf("prefill fit: %v", err)
	}

	u := &costmodel.Unified{Step: step, Prefill: prefill, BatchMax: o.batchMax, PoolCells: pool,
		MHzMean: mhzMean, MHzMin: mhzMin}
	p.Unified = u
	p.Meta.Notes += fmt.Sprintf(" | unified: B=1..%d, filler grid fills=%v ramp %d+%d, context grid B=%v ctx=%v, "+
		"prefill n=%v fills=%v, %d sweeps, %s",
		o.batchMax, o.stepFills, o.rampPrompt, o.rampSteps, o.ctxBatches, o.ctxPrompts,
		o.prefillNs, o.prefillFills, o.sweeps, time.Now().Format(time.RFC3339))
	if mhzNote != "" {
		p.Meta.Notes += " | unified " + mhzNote
		fmt.Fprintln(os.Stderr, mhzNote)
	}
	if err := p.Save(out); err != nil {
		log.Fatal(err)
	}

	// 6. The report. A pattern in the residuals — one row or column all the
	//    same sign — means the model is missing a term, whatever R² says.
	fmt.Printf("step base by B (ms, at zero attention):")
	for b := 1; b <= o.batchMax; b++ {
		fmt.Printf(" %d:%.1f", b, u.Base(b)/1000)
	}
	k := o.batchMax
	fmt.Printf("\nstep: %+.3fus per attended cell, %+.4fus per B·n_kv   R²=%.4f  max|res|=%.0fus  (%d buckets)\n",
		step.CoefUS[k-1], step.CoefUS[k], step.R2, step.MaxAbsResUS, step.N)
	fmt.Printf("prefill: %.0fus %+.1fus·n %+.4fus·attended %+.4fus·n·n_kv   R²=%.4f  max|res|=%.0fus  (%d buckets)\n",
		prefill.InterceptUS, prefill.CoefUS[0], prefill.CoefUS[1], prefill.CoefUS[2],
		prefill.R2, prefill.MaxAbsResUS, prefill.N)
	fmt.Printf("mhz during recording: mean=%.0f min=%.0f\n", mhzMean, mhzMin)

	type cell struct{ row, col int }
	table := func(title, rowName string, rows map[cell][]float64) {
		fmt.Printf("\nresidual %% (measured vs fit), %s:\n", title)
		rset, cset := map[int]bool{}, map[int]bool{}
		for c := range rows {
			rset[c.row], cset[c.col] = true, true
		}
		keys := func(m map[int]bool) []int {
			var out []int
			for k := range m {
				out = append(out, k)
			}
			sort.Ints(out)
			return out
		}
		cols := keys(cset)
		fmt.Printf("%6s", rowName)
		for _, c := range cols {
			fmt.Printf(" %7d", c)
		}
		fmt.Println()
		for _, r := range keys(rset) {
			fmt.Printf("%6d", r)
			for _, c := range cols {
				if v, ok := rows[cell{r, c}]; ok {
					fmt.Printf(" %+6.1f%%", meanOf(v))
				} else {
					fmt.Printf(" %7s", "·")
				}
			}
			fmt.Println()
		}
	}
	byNKV, byCtx := map[cell][]float64{}, map[cell][]float64{}
	for i, key := range sk {
		pred := float64(step.At(fitX[i]...).Microseconds())
		r := (sy[i] - pred) / pred * 100
		byNKV[cell{key.b, key.nkv}] = append(byNKV[cell{key.b, key.nkv}], r)
		byCtx[cell{key.b, key.ctxBin * 32}] = append(byCtx[cell{key.b, key.ctxBin * 32}], r)
	}
	table("steps, B down, n_kv across", "B", byNKV)
	table("steps, B down, per-sequence context across", "B", byCtx)
	fresh, cont := map[cell][]float64{}, map[cell][]float64{}
	for i, key := range pk {
		pred := float64(prefill.At(px[i]...).Microseconds())
		r := (py[i] - pred) / pred * 100
		if key.start == 0 {
			fresh[cell{key.n, key.nkv}] = append(fresh[cell{key.n, key.nkv}], r)
		} else {
			cont[cell{key.n, key.start}] = append(cont[cell{key.n, key.start}], r)
		}
	}
	table("fresh prefill, n down, n_kv across", "n", fresh)
	table("continuation prefill, n down, start across", "n", cont)
	fmt.Printf("\nwrote %s\n", out)

	if step.R2 < 0.9 || prefill.R2 < 0.98 {
		fmt.Fprintf(os.Stderr, "WARNING: R² step=%.4f prefill=%.4f — inspect residuals before trusting\n", step.R2, prefill.R2)
	}
	for _, c := range []struct {
		name string
		v    float64
	}{{"step attended", step.CoefUS[k-1]}, {"step B*n_kv", step.CoefUS[k]},
		{"prefill attended", prefill.CoefUS[1]}, {"prefill n*n_kv", prefill.CoefUS[2]}} {
		if c.v < 0 {
			fmt.Fprintf(os.Stderr, "WARNING: %s fitted negative (%.4f) — more work cannot be cheaper; noise, or a missing term\n", c.name, c.v)
		}
	}
}

// sampleMHz samples /proc/cpuinfo every 200ms until the returned stop is
// called, which reports mean and min MHz and a warning if the clock declined
// from the first half of recording to the second (not yet at equilibrium).
func sampleMHz() func() (mean, min float64, note string) {
	stop, done := make(chan struct{}), make(chan struct{})
	var samples []float64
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
					samples = append(samples, v)
				}
			}
		}
	}()
	return func() (float64, float64, string) {
		close(stop)
		<-done
		if len(samples) == 0 {
			return 0, 0, ""
		}
		min := samples[0]
		for _, v := range samples {
			if v < min {
				min = v
			}
		}
		half := len(samples) / 2
		a, b := meanOf(samples[:half]), meanOf(samples[half:])
		note := ""
		if b < a*0.95 {
			note = fmt.Sprintf("WARNING: MHz declined during recording (%.0f -> %.0f) — thermal not settled", a, b)
		}
		return meanOf(samples), min, note
	}
}
