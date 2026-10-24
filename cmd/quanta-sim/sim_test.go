package main

import (
	"math"
	"os"
	"reflect"
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

// The real fitted params: these tests check properties that must hold for any
// sane calibration, not exact numbers that change with every recalibration.
// QUANTA_PARAMS points them at another file (a fresh calibration, before it
// replaces the committed one).
func baseConfig(t *testing.T) simConfig {
	t.Helper()
	path := os.Getenv("QUANTA_PARAMS")
	if path == "" {
		path = "../../internal/engine/costmodel/params.json"
	}
	p, err := costmodel.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	// Split by default: Phase 3's claims were measured on a split cache (the
	// shim without -U), so that is what these tests hold the sim to.
	return simConfig{
		Params: p, Policy: sched.Continuous, Slots: 4, Ctx: 2048, BlockSize: 16, Split: true, Verify: true, Rate: 0.2,
		Requests: 1000, PromptTokens: 128, OutMin: 16, OutMax: 256,
		Warmup: 60 * time.Second, Seed: 1,
	}
}

// Same seed, same everything: the property that makes a simulated comparison
// reproducible by anyone, and a regression visible as a diff.
func TestSimulateIsDeterministic(t *testing.T) {
	cfg := baseConfig(t)
	a, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := simulate(cfg)
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("two runs with the same seed differ:\n%+v\n%+v", a, b)
	}
}

// Near-idle load: almost every request finds the engine empty, so the median
// queue wait is zero (the 100µs histogram floor) and the median TTFT is exactly
// one prefill plus one step — the cost model, read straight back out.
func TestLowLoadIsJustTheCostModel(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Rate, cfg.Requests = 0.01, 300
	r, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if r.QueueWait.P50 > time.Millisecond {
		t.Errorf("queue wait p50 = %v at near-idle load, want ~0", r.QueueWait.P50)
	}
	want := cfg.Params.Prefill.At(128) + cfg.Params.Step.At(128)
	if diff := math.Abs(float64(r.TTFT.P50-want)) / float64(want); diff > 0.02 {
		t.Errorf("ttft p50 = %v, want prefill+step = %v (off by %.1f%%)", r.TTFT.P50, want, diff*100)
	}

	// The same readback through the unified planes: alone in the pool, a
	// request's prefill places 128 cells and its first step 129.
	cfg.Split = false
	if cfg.Params.Unified == nil {
		t.Fatal("params carry no unified block (run make calibrate)")
	}
	if r, err = simulate(cfg); err != nil {
		t.Fatal(err)
	}
	want = cfg.Params.Unified.PrefillAt(128, 0, 128) + cfg.Params.Unified.StepAt(1, 128, 129)
	if diff := math.Abs(float64(r.TTFT.P50-want)) / float64(want); diff > 0.02 {
		t.Errorf("unified ttft p50 = %v, want prefill+step = %v (off by %.1f%%)", r.TTFT.P50, want, diff*100)
	}
}

// The policy tradeoff, in direction only (step 3 measures it): under real load
// continuous batching cuts TTFT sharply, and pays for it in ITL tail — the
// prefill stall every admission injects into the running batch.
func TestContinuousTradesITLForTTFT(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Policy = sched.Static
	st, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Policy = sched.Continuous
	co, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if st.E2E.Saturated > 0 || co.E2E.Saturated > 0 {
		t.Fatalf("test load is past capacity (saturated %d / %d) — pick a lower rate", st.E2E.Saturated, co.E2E.Saturated)
	}
	if co.TTFT.P50*2 > st.TTFT.P50 {
		t.Errorf("ttft p50: continuous %v, static %v — want continuous < half of static", co.TTFT.P50, st.TTFT.P50)
	}
	if co.ITL.P99 < 5*st.ITL.P99 {
		t.Errorf("itl p99: continuous %v, static %v — want the prefill-stall spike to show", co.ITL.P99, st.ITL.P99)
	}
}

func TestRejectsWorkloadThatCannotFitASlot(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Slots, cfg.Split = 8, true // split: 2048/8 = 256 per sequence < 128 + 256
	if _, err := simulate(cfg); err == nil {
		t.Fatal("want an error for prompt + out-max > split slot capacity")
	}
}

// The step 3 claim. The same 2048-token pool and the same workload: a split
// cache must carve it into 512-token slots (4 at most), while a unified pool
// with per-request reservation fits as many as their actual worst cases allow.
// Under heavy load that must show up as more requests in flight — and the
// reservation is never fully written, which is the waste the next steps chase.
func TestUnifiedPoolFitsMoreThanSplitSlots(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Rate, cfg.Requests = 0.6, 600 // well past 4-slot capacity: the queue is never empty
	sp, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Slots, cfg.Split = 8, false // unified: the pool, not the slot count, is the limit
	un, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	// Overloaded: the queue is never empty, so a split cache's 4 slots are
	// always full — a measured 4.0 is the check on the measurement itself.
	if sp.MeanActive < 3.95 || sp.MeanActive > 4 || sp.ReservedPct < 98.5 {
		t.Errorf("split at overload: %.2f in flight, %.1f%% reserved — want 4 slots, 100%% partitioned",
			sp.MeanActive, sp.ReservedPct)
	}
	if un.MeanActive < 5 {
		t.Errorf("mean in flight: split %.2f (cap 4), unified %.2f — want unified well above 4", sp.MeanActive, un.MeanActive)
	}
	if un.WrittenPct >= un.ReservedPct {
		t.Errorf("written %.1f%% >= reserved %.1f%%: worst-case reservation should hold room never written",
			un.WrittenPct, un.ReservedPct)
	}
	t.Logf("split: %.2f in flight, %.0f tok/s, pool %.0f%% reserved / %.0f%% written | "+
		"unified: %.2f in flight, %.0f tok/s, pool %.0f%% reserved / %.0f%% written",
		sp.MeanActive, sp.Throughput, sp.ReservedPct, sp.WrittenPct,
		un.MeanActive, un.Throughput, un.ReservedPct, un.WrittenPct)
}
