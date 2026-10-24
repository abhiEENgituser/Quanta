// Command quanta-sim runs an open-loop workload through the REAL scheduler,
// against the calibrated cost model, on a VIRTUAL clock: simulated time jumps
// from event to event, so hours of serving finish in wall-clock seconds —
// exactly, not approximately, because in a discrete-event system nothing
// happens between events and the skipped waiting carries no information.
//
// The scheduler code driven here is byte-for-byte the code quantad will run;
// only the Backend (synthetic) and the Clock (virtual) differ. That is what
// lets a simulated policy comparison say something about real serving.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
	"github.com/abhiEENgituser/Quanta/internal/sched"
	"github.com/abhiEENgituser/Quanta/internal/workload"
)

// The split batch curve in params.json was measured at B = 1..6 (see its
// meta.notes). Beyond that the sim would be extrapolating the line it is
// judged on. The unified block carries its own range.
const maxCalibratedBatch = 6

type simConfig struct {
	Params       costmodel.Params
	Policy       sched.Policy
	Slots        int
	Ctx          int  // engine n_ctx: the KV pool
	BlockSize    int  // KV accounting block, tokens
	Split        bool // model a split cache: each sequence capped at Ctx / Slots, priced per partition
	Verify       bool // bookkeeping-drift check every tick (free on the synthetic backend)
	Rate         float64
	Requests     int
	PromptTokens int
	OutMin       int // output length is uniform in [OutMin, OutMax] — the variation
	OutMax       int // static batching's idle slots come from; equal lengths would hide them
	Warmup       time.Duration
	Seed         uint64
}

type simResult struct {
	Policy     string
	Rate       float64
	Slots      int
	Recorded   int
	Tokens     int
	SimTime    time.Duration
	Throughput float64 // generated tokens/s over the recorded window
	TTFT       metrics.Quantiles
	QueueWait  metrics.Quantiles
	Prefill    metrics.Quantiles
	ITL        metrics.Quantiles
	E2E        metrics.Quantiles

	// Time-weighted after the warmup. Reserved vs written is the price of the
	// reservation scheme: a split cache's fixed partitions, or the block
	// manager's per-request worst case — pool held for output not yet generated.
	MeanActive  float64
	ReservedPct float64 // % of pool tokens reserved
	WrittenPct  float64 // % of pool tokens actually holding KV
}

type arrival struct {
	at        time.Time
	maxTokens int
	recorded  bool
}

func main() {
	var (
		paramsPath = flag.String("params", "internal/engine/costmodel/params.json", "fitted cost model")
		policy     = flag.String("policy", "continuous", "static | continuous")
		slots      = flag.Int("slots", 4, "concurrent sequences (the shim's -q)")
		ctx        = flag.Int("ctx", 2048, "engine n_ctx: the KV pool, in tokens")
		kvBlock    = flag.Int("kv-block", 16, "tokens per KV block")
		split      = flag.Bool("split", false, "model a split cache (each sequence capped at ctx/slots) instead of unified")
		verify     = flag.Bool("verify", true, "check KV bookkeeping against the backend every tick")
		rate       = flag.Float64("rate", 0.5, "mean arrival rate, requests/second (Poisson)")
		requests   = flag.Int("requests", 2000, "requests to simulate")
		promptTok  = flag.Int("prompt-tokens", 128, "prompt length per request")
		outMin     = flag.Int("out-min", 16, "min generated tokens per request")
		outMax     = flag.Int("out-max", 256, "max generated tokens per request")
		warmup     = flag.Duration("warmup", 60*time.Second, "simulated time whose arrivals are sent but not recorded")
		seed       = flag.Uint64("seed", 1, "workload seed: same seed, same run, exactly")
		csv        = flag.Bool("csv", false, "print one CSV summary row instead of the report")
		csvHeader  = flag.Bool("csv-header", false, "print the CSV header and exit")
	)
	flag.Parse()

	if *csvHeader {
		fmt.Println(csvHeaderLine)
		return
	}

	p, err := costmodel.Load(*paramsPath)
	if err != nil {
		log.Fatal(err)
	}
	var pol sched.Policy
	switch *policy {
	case "static":
		pol = sched.Static
	case "continuous":
		pol = sched.Continuous
	default:
		log.Fatalf("unknown -policy %q", *policy)
	}
	cfg := simConfig{
		Params: p, Policy: pol, Slots: *slots, Ctx: *ctx, BlockSize: *kvBlock, Split: *split, Verify: *verify, Rate: *rate,
		Requests: *requests, PromptTokens: *promptTok, OutMin: *outMin, OutMax: *outMax,
		Warmup: *warmup, Seed: *seed,
	}
	for _, w := range extrapolations(cfg) {
		fmt.Fprintln(os.Stderr, "WARNING: "+w)
	}

	wallStart := time.Now()
	res, err := simulate(cfg)
	if err != nil {
		log.Fatal(err)
	}
	wall := time.Since(wallStart)

	if *csv {
		fmt.Println(csvRow(res))
		return
	}
	report(res, wall)
}

// extrapolations lists where cfg asks the cost model for prices outside the
// range it was measured on. The sim still runs; the reader is told.
func extrapolations(cfg simConfig) []string {
	var out []string
	if cfg.Split {
		if cfg.Slots > maxCalibratedBatch {
			out = append(out, fmt.Sprintf("-slots %d > %d: split batched steps beyond B=%d are EXTRAPOLATED from the batch line",
				cfg.Slots, maxCalibratedBatch, maxCalibratedBatch))
		}
		return out
	}
	if u := cfg.Params.Unified; u != nil {
		if cfg.Slots > u.BatchMax {
			out = append(out, fmt.Sprintf("-slots %d > %d: unified steps beyond B=%d are EXTRAPOLATED", cfg.Slots, u.BatchMax, u.BatchMax))
		}
		if cfg.Ctx > u.PoolCells {
			out = append(out, fmt.Sprintf("-ctx %d > %d: n_kv beyond the calibrated pool is EXTRAPOLATED", cfg.Ctx, u.PoolCells))
		}
	}
	return out
}

// simulate is the whole experiment: generate a seeded Poisson workload, then
// drive the scheduler on a virtual clock until every request is done.
// Single goroutine, no wall clock — two calls with the same config return
// identical results.
func simulate(cfg simConfig) (simResult, error) {
	if cfg.Slots < 1 || cfg.BlockSize < 1 || cfg.Ctx < cfg.BlockSize {
		return simResult{}, fmt.Errorf("need slots >= 1, kv-block >= 1, ctx >= kv-block")
	}
	scfg := sched.Config{
		Slots: cfg.Slots, Policy: cfg.Policy, Verify: cfg.Verify,
		BlockSize: cfg.BlockSize, Blocks: cfg.Ctx / cfg.BlockSize, SeqCap: cfg.Ctx,
	}
	if cfg.Split {
		scfg.SeqCap = cfg.Ctx / cfg.Slots // what llama.cpp gives each sequence of a split cache
	}
	if cfg.PromptTokens+cfg.OutMax > scfg.Capacity() {
		return simResult{}, fmt.Errorf("prompt %d + out-max %d exceeds KV capacity %d per request",
			cfg.PromptTokens, cfg.OutMax, scfg.Capacity())
	}
	if cfg.OutMin < 1 || cfg.OutMin > cfg.OutMax {
		return simResult{}, fmt.Errorf("need 1 <= out-min <= out-max, got %d..%d", cfg.OutMin, cfg.OutMax)
	}

	vclk := clock.NewVirtual(time.Unix(0, 0))
	start := vclk.Now()
	// The cache shape decides the price list, not just the admission cap: in
	// a unified pool every op pays for all the cells in use.
	be := synthetic.New(vclk, cfg.Params)
	if !cfg.Split {
		var err error
		if be, err = synthetic.NewUnified(vclk, cfg.Params); err != nil {
			return simResult{}, fmt.Errorf("%w — or pass -split to model a split cache", err)
		}
	}
	s, err := sched.New(be, vclk, scfg)
	if err != nil {
		return simResult{}, err
	}
	poolTokens := float64(scfg.Blocks * scfg.BlockSize)

	// 1. The whole workload, fixed up front: open loop. Nothing the server does
	//    can move an arrival — that is what makes queueing visible at all.
	//    The generator is shared with quanta-bench: same seed, same requests.
	gen := workload.New(cfg.Seed, cfg.Rate, cfg.OutMin, cfg.OutMax)
	arrivals := make([]arrival, cfg.Requests)
	for i := range arrivals {
		off, maxTokens := gen.Next()
		arrivals[i] = arrival{at: start.Add(off), maxTokens: maxTokens, recorded: off >= cfg.Warmup}
	}

	reg := metrics.NewRegistry()
	prompt := make([]int32, cfg.PromptTokens)
	var recorded, tokens int
	var firstRecorded, lastDone time.Time

	submit := func(a arrival) error {
		r := &sched.Request{Tokens: prompt, MaxTokens: a.maxTokens}
		if a.recorded {
			// Stamped with the SCHEDULED arrival, not "now": if a 2s prefill tick
			// was running when this request arrived, that 2s is queue wait it
			// really suffered. Stamping at submit would erase it — coordinated
			// omission, inside the simulator.
			r.M = metrics.NewRequest(reg, a.at)
			recorded++
			if firstRecorded.IsZero() {
				firstRecorded = a.at
			}
			r.OnToken = func(engine.Token) { tokens++ }
			r.OnDone = func(string) { lastDone = vclk.Now() }
		}
		return s.Submit(r)
	}

	// Memory occupancy after the warmup, like the histograms: the scheduler
	// integrates it exactly; the sim only snapshots where the window starts
	// (the first tick boundary at or past the warmup) and ends.
	measureFrom := start.Add(cfg.Warmup)
	var base sched.Occupancy
	based := false

	// 2. The event loop. Arrivals are only handed over BETWEEN ticks — exactly
	//    as quantad's driver will do it — so a long tick delays admission here
	//    just as it will in real serving.
	next := 0
	for {
		now := vclk.Now()
		if !based && !now.Before(measureFrom) {
			base, based = s.Occupancy(), true
		}
		for next < len(arrivals) && !arrivals[next].at.After(now) {
			if err := submit(arrivals[next]); err != nil {
				return simResult{}, err
			}
			next++
		}

		if s.ActiveCount() == 0 && s.QueueDepth() == 0 {
			if next == len(arrivals) {
				break // everything arrived and everything finished
			}
			vclk.Sleep(arrivals[next].at.Sub(now)) // idle: jump straight to the next arrival
			continue
		}
		if _, err := s.Tick(); err != nil {
			return simResult{}, err
		}
	}

	snap := reg.Snapshot()
	res := simResult{
		Policy:    cfg.Policy.String(),
		Rate:      cfg.Rate,
		Slots:     cfg.Slots,
		Recorded:  recorded,
		Tokens:    tokens,
		SimTime:   vclk.Now().Sub(start),
		TTFT:      snap[metrics.HistTTFT],
		QueueWait: snap[metrics.HistQueueWait],
		Prefill:   snap[metrics.HistPrefill],
		ITL:       snap[metrics.HistITL],
		E2E:       snap[metrics.HistE2E],
	}
	if window := lastDone.Sub(firstRecorded); window > 0 {
		res.Throughput = float64(tokens) / window.Seconds()
	}
	if occ := s.Occupancy().Sub(base); based && occ.Seconds > 0 {
		res.MeanActive = occ.Active / occ.Seconds
		reserved := occ.Reserved
		if cfg.Split {
			// A split cache reserves a whole partition per sequence, used or
			// not — not the request's own worst case the block manager holds.
			reserved = occ.Active * float64(scfg.SeqCap)
		}
		res.ReservedPct = 100 * reserved / occ.Seconds / poolTokens
		res.WrittenPct = 100 * occ.Written / occ.Seconds / poolTokens
	}
	return res, nil
}

func report(r simResult, wall time.Duration) {
	fmt.Printf("policy=%s slots=%d rate=%.2f req/s  recorded=%d requests, %d tokens\n",
		r.Policy, r.Slots, r.Rate, r.Recorded, r.Tokens)
	fmt.Printf("simulated time: %v   wall: %v   (speedup ~%.0fx)\n",
		r.SimTime.Round(time.Second), wall.Round(time.Millisecond), float64(r.SimTime)/float64(wall))
	fmt.Printf("throughput: %.1f tokens/s\n", r.Throughput)
	pr := func(name string, q metrics.Quantiles) {
		fmt.Printf("%-11s p50=%-10v p99=%-10v max=%v\n", name, q.P50.Round(time.Millisecond),
			q.P99.Round(time.Millisecond), q.Max.Round(time.Millisecond))
	}
	pr("ttft", r.TTFT)
	pr(" queue_wait", r.QueueWait)
	pr(" prefill", r.Prefill)
	pr("itl", r.ITL)
	pr("e2e", r.E2E)
	fmt.Printf("memory: %.2f requests in flight on average; pool %.1f%% reserved, %.1f%% written\n",
		r.MeanActive, r.ReservedPct, r.WrittenPct)
	if r.E2E.Saturated > 0 {
		fmt.Printf("SATURATED: %d requests exceeded the 60s histogram ceiling — offered load is past capacity,\n"+
			"the queue grows without bound, and the tail numbers above are clamped, not measured.\n", r.E2E.Saturated)
	}
}

// saturated (last column) counts e2e samples clamped at the 60s ceiling. Any
// nonzero value marks the row as overloaded: its tail columns read "60s"
// because that is where the histogram stops, not where latency stopped.
const csvHeaderLine = "policy,slots,rate,recorded,throughput_tps," +
	"ttft_p50_ms,ttft_p99_ms,qwait_p50_ms,qwait_p99_ms,prefill_p99_ms,itl_p50_ms,itl_p99_ms,e2e_p99_ms,saturated," +
	"mean_active,kv_reserved_pct,kv_written_pct"

func csvRow(r simResult) string {
	ms := func(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
	return fmt.Sprintf("%s,%d,%.3f,%d,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%.2f,%.1f,%.1f",
		r.Policy, r.Slots, r.Rate, r.Recorded, r.Throughput,
		ms(r.TTFT.P50), ms(r.TTFT.P99), ms(r.QueueWait.P50), ms(r.QueueWait.P99),
		ms(r.Prefill.P99), ms(r.ITL.P50), ms(r.ITL.P99), ms(r.E2E.P99), r.E2E.Saturated,
		r.MeanActive, r.ReservedPct, r.WrittenPct)
}
