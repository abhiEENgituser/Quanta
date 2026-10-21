package synthetic

import (
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
)

// Round numbers so expected durations are exact arithmetic, not fit output.
func testParams() costmodel.Params {
	var p costmodel.Params
	p.Prefill = costmodel.Line{InterceptUS: 10_000, SlopeUS: 8_000, N: 6, R2: 1}
	p.Step = costmodel.Line{InterceptUS: 24_000, SlopeUS: 10, N: 100, R2: 1}
	return p
}

// The Phase 2 headline, as a test: a workload that would take ~28 wall-clock
// minutes runs in microseconds of real time, and virtual time advances by
// EXACTLY the model's prediction — the jump is exact, not approximate.
func TestSimulatedGenerationIsExactAndInstant(t *testing.T) {
	v := clock.NewVirtual(time.Unix(0, 0))
	be := New(v, testParams())

	realStart := time.Now()

	if err := be.Prefill(0, make([]int32, 512), 0); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 100; i++ {
		if _, err := be.Step([]engine.SeqID{0}); err != nil {
			t.Fatal(err)
		}
	}

	// prefill: 10ms + 8ms*512 = 4.106s
	// steps:   sum over ctx=512..611 of (24ms + 10us*ctx) = 100*24ms + 10us*sum(512..611)
	wantPrefill := 4106 * time.Millisecond
	wantSteps := 100*24*time.Millisecond + time.Duration(10*(512+611)*100/2)*time.Microsecond
	want := wantPrefill + wantSteps

	if got := v.Now().Sub(time.Unix(0, 0)); got != want {
		t.Fatalf("virtual elapsed %v, want exactly %v", got, want)
	}
	if real := time.Since(realStart); real > 100*time.Millisecond {
		t.Fatalf("simulation took %v of real time — the clock jump is the whole point", real)
	}
}

// Same type, Real clock = the mock: Sleep must actually block.
func TestMockModeActuallySleeps(t *testing.T) {
	var p costmodel.Params
	p.Prefill = costmodel.Line{InterceptUS: 20_000, N: 1, R2: 1} // flat 20ms
	p.Step = costmodel.Line{InterceptUS: 5_000, N: 1, R2: 1}

	be := New(clock.Real{}, p)
	start := time.Now()
	if err := be.Prefill(0, []int32{1, 2, 3}, 0); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed < 15*time.Millisecond {
		t.Fatalf("mock prefill returned in %v — it must really sleep ~20ms", elapsed)
	}
}

func TestRefusesBatchWithoutBatchCurve(t *testing.T) {
	p := testParams()
	p.StepBatch = costmodel.Line{} // params predate the Phase 3 batch sweep
	be := New(clock.NewVirtual(time.Unix(0, 0)), p)
	_ = be.Prefill(0, []int32{1}, 0)
	_ = be.Prefill(1, []int32{1}, 0)

	if _, err := be.Step([]engine.SeqID{0, 1}); err == nil {
		t.Fatal("multi-sequence step must be refused when params carry no batch curve")
	}
}

// Batched pricing is exact arithmetic on the two calibrated lines: the batch
// line at B, plus the step slope applied to aggregate context deviation from
// the calibration reference.
func TestBatchedStepCost(t *testing.T) {
	p := testParams()
	p.StepBatch = costmodel.Line{InterceptUS: 15_000, SlopeUS: 11_000, N: 18, R2: 1}
	p.BatchRefCtx = 128

	v := clock.NewVirtual(time.Unix(0, 0))
	be := New(v, p)

	// Three sequences prefilled to exactly the reference context: the ctx
	// correction is zero, so one batched step costs exactly StepBatch.At(3).
	for seq := engine.SeqID(0); seq < 3; seq++ {
		if err := be.Prefill(seq, make([]int32, 128), 0); err != nil {
			t.Fatal(err)
		}
	}
	before := v.Now()
	if _, err := be.Step([]engine.SeqID{0, 1, 2}); err != nil {
		t.Fatal(err)
	}
	want := 48 * time.Millisecond // 15ms + 11ms*3
	if got := v.Now().Sub(before); got != want {
		t.Fatalf("batch-3 step at ref ctx cost %v, want exactly %v", got, want)
	}

	// The next step runs at ctx 129 each: aggregate deviation = 3 tokens over
	// reference, so cost = StepBatch.At(3) + 3 * stepSlope (10us).
	before = v.Now()
	if _, err := be.Step([]engine.SeqID{0, 1, 2}); err != nil {
		t.Fatal(err)
	}
	want = 48*time.Millisecond + 30*time.Microsecond
	if got := v.Now().Sub(before); got != want {
		t.Fatalf("ctx-adjusted batch step cost %v, want exactly %v", got, want)
	}

	// Every sequence advanced: three tokens per step, one each.
	if min, max, _ := be.PosRange(1); min != 0 || max != 129 {
		t.Fatalf("seq 1 PosRange = [%d,%d], want [0,129]", min, max)
	}
}

// The fake must catch the same caller bug the real engine catches, or code
// passes against the mock and dies against the shim.
func TestPrefillOverOccupiedPositionsFails(t *testing.T) {
	be := New(clock.NewVirtual(time.Unix(0, 0)), testParams())
	if err := be.Prefill(0, make([]int32, 8), 0); err != nil {
		t.Fatal(err)
	}
	if err := be.Prefill(0, make([]int32, 8), 0); err == nil {
		t.Fatal("second prefill without evict must fail, mirroring decode_rc -1")
	}

	if removed, err := be.Evict(0, 0, -1); err != nil || !removed {
		t.Fatalf("evict: removed=%v err=%v", removed, err)
	}
	if err := be.Prefill(0, make([]int32, 8), 0); err != nil {
		t.Fatalf("prefill after evict: %v", err)
	}
}

func TestPosRangeMatchesBookkeeping(t *testing.T) {
	be := New(clock.NewVirtual(time.Unix(0, 0)), testParams())
	_ = be.Prefill(0, make([]int32, 5), 0)
	for i := 0; i < 3; i++ {
		_, _ = be.Step([]engine.SeqID{0})
	}

	min, max, err := be.PosRange(0)
	if err != nil || min != 0 || max != 7 {
		t.Fatalf("PosRange = [%d,%d] err=%v, want [0,7] (5 prompt + 3 generated)", min, max, err)
	}
}

// Fork follows the shim's rules: prefix only, empty dst, and no token ready
// until the forked sequence prefills at least one more of its own.
func TestForkMirrorsShimRules(t *testing.T) {
	v := clock.NewVirtual(time.Unix(0, 0))
	be := New(v, testParams())
	_ = be.Prefill(0, make([]int32, 8), 0)

	if err := be.Fork(0, 1, 9); err == nil {
		t.Fatal("fork past src's cached positions must fail")
	}
	before := v.Now()
	if err := be.Fork(0, 1, 6); err != nil {
		t.Fatal(err)
	}
	if v.Now() != before {
		t.Fatal("fork must cost no time: seq_cp is a metadata update")
	}
	if min, max, _ := be.PosRange(1); min != 0 || max != 5 {
		t.Fatalf("forked PosRange = [%d,%d], want [0,5]", min, max)
	}
	if err := be.Fork(0, 1, 6); err == nil {
		t.Fatal("fork onto a non-empty dst must fail")
	}
	if _, err := be.Step([]engine.SeqID{1}); err == nil {
		t.Fatal("stepping a forked seq before it prefills must fail, as in the shim")
	}
	if err := be.Prefill(1, make([]int32, 2), 6); err != nil {
		t.Fatalf("prefill continuing the shared prefix: %v", err)
	}
	if _, err := be.Step([]engine.SeqID{1}); err != nil {
		t.Fatalf("step after prefill: %v", err)
	}
}

func TestTokenizeWordCount(t *testing.T) {
	be := New(clock.NewVirtual(time.Unix(0, 0)), testParams())
	toks, _ := be.Tokenize("The capital of France is", true)
	if len(toks) != 5 {
		t.Fatalf("canonical prompt tokenized to %d, want 5 (matches the real tokenizer)", len(toks))
	}
}
