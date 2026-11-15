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
	// Past the knee, not on it. The ITL p99 cliff is where prefill stalls cross
	// 1% of gaps: a threshold, so a recalibration that moves clocks a few
	// percent moves it (just under 0.20 req/s on one fit, just over on the
	// next), and a test AT the knee passes or fails on that alone. 0.22 holds
	// on both fits and stays below static's saturation.
	cfg.Rate = 0.22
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

// On-demand memory never reads max_tokens — only what has been written — so
// a cap the request will never reach changes nothing. Byte-identical results,
// not just similar ones: the check that the cap leaks into no decision.
func TestOnDemandIgnoresTheCap(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Split, cfg.Slots, cfg.Memory, cfg.Rate, cfg.Requests = false, 8, sched.OnDemand, 0.35, 400
	exact, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.MaxTokensCap = 512
	capped, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	capped.Cap = 0
	if !reflect.DeepEqual(exact, capped) {
		t.Fatalf("a cap above every request's length changed an on-demand run:\n%+v\n%+v", exact, capped)
	}
}

// The step 5 claim. Real clients send a cap, not their answer's length, so
// worst-case reservation holds prompt + cap for every request. In a 1024-token
// pool with a 512-token cap that is ONE request at a time, and a load the
// engine can carry saturates. On-demand holds what is written and serves it.
func TestOnDemandServesWhatReservationCannot(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Split, cfg.Slots, cfg.Ctx, cfg.Rate, cfg.MaxTokensCap = false, 8, 1024, 0.25, 512
	res, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Memory, cfg.Watermark = sched.OnDemand, 16
	od, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.MeanActive > 1.01 || res.E2E.Saturated == 0 {
		t.Errorf("reserve: %.2f in flight, %d saturated — want 1 at a time, and the queue running away",
			res.MeanActive, res.E2E.Saturated)
	}
	if od.E2E.Saturated > 0 || od.MeanActive < 2 {
		t.Errorf("on-demand: %.2f in flight, %d saturated — want the load served", od.MeanActive, od.E2E.Saturated)
	}
	t.Logf("reserve: %.2f in flight, %.1f tok/s, %d saturated | on-demand w16: %.2f in flight, %.1f tok/s, ttft p99 %v, %.0f preemptions/1k",
		res.MeanActive, res.Throughput, res.E2E.Saturated, od.MeanActive, od.Throughput, od.TTFT.P99, od.PreemptPer1k)
}

// The cost side. With no headroom, every admission fills the pool, and the
// batch's next block boundaries preempt it again: recompute eats a quarter of
// the engine and throughput falls below reservation's. A watermark — blocks
// admission leaves free for the batch to grow into — is what makes on-demand
// pay off at all under pressure.
func TestWatermarkCutsRecomputeThrash(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Split, cfg.Slots, cfg.Ctx, cfg.Rate, cfg.Requests = false, 8, 1024, 0.35, 600
	res, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Memory = sched.OnDemand
	bare, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Watermark = 16
	wm, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if bare.Throughput >= res.Throughput || bare.RecomputePct < 10 {
		t.Errorf("no watermark: %.1f tok/s vs reserve %.1f, recompute %.1f%% — want thrash to cost throughput",
			bare.Throughput, res.Throughput, bare.RecomputePct)
	}
	if wm.PreemptPer1k*4 > bare.PreemptPer1k || wm.Throughput <= bare.Throughput {
		t.Errorf("watermark 16: %.0f preemptions/1k, %.1f tok/s vs %.0f, %.1f without — want far fewer, and faster",
			wm.PreemptPer1k, wm.Throughput, bare.PreemptPer1k, bare.Throughput)
	}
	t.Logf("reserve %.1f tok/s | on-demand: w0 %.1f tok/s, %.0f/1k, recompute %.1f%% | w16 %.1f tok/s, %.0f/1k, recompute %.1f%%",
		res.Throughput, bare.Throughput, bare.PreemptPer1k, bare.RecomputePct, wm.Throughput, wm.PreemptPer1k, wm.RecomputePct)
}

// A shared prefix changes nothing until the cache is on: token values never
// enter a price, so the run is identical to one with no prefix at all.
func TestSharedPrefixAloneChangesNothing(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Split, cfg.Slots, cfg.Requests = false, 8, 400
	plain, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.SharedPrefix = 96
	prefixed, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	prefixed.SharedPrefix = 0
	if !reflect.DeepEqual(plain, prefixed) {
		t.Fatalf("a shared prefix without the cache changed the run:\n%+v\n%+v", plain, prefixed)
	}
}

// The step 6 claim. This workload is prefill-bound, so serving 96 of every
// 128 prompt tokens from cache raises capacity, and holders — keeping the
// prefix through idle gaps — lift the hit rate to what the prefix allows.
func TestPrefixCacheRaisesCapacity(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Split, cfg.Slots, cfg.Rate, cfg.Requests, cfg.SharedPrefix = false, 8, 0.6, 600, 96
	off, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.PrefixCache, cfg.Holders = true, 2
	on, err := simulate(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if on.Throughput < 1.3*off.Throughput || on.HitPct < 74 {
		t.Errorf("capacity %.1f -> %.1f tok/s, hit %.1f%% — want +30%% and ~75%% (96 of 128) served from cache",
			off.Throughput, on.Throughput, on.HitPct)
	}
	t.Logf("capacity: %.1f tok/s without the cache, %.1f with it (%.1f%% of prompt tokens from cache)",
		off.Throughput, on.Throughput, on.HitPct)
}
