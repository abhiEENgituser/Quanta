package main

import (
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

// The real fitted params: these tests check properties that must hold for any
// sane calibration, not exact numbers that change with every recalibration.
func baseConfig(t *testing.T) simConfig {
	t.Helper()
	p, err := costmodel.Load("../../internal/engine/costmodel/params.json")
	if err != nil {
		t.Fatal(err)
	}
	return simConfig{
		Params: p, Policy: sched.Continuous, Slots: 4, Ctx: 2048, Rate: 0.2,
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
	cfg.Slots = 8 // 2048/8 = 256 < 128 + 256
	if _, err := simulate(cfg); err == nil {
		t.Fatal("want an error for prompt + out-max > slot capacity")
	}
}
