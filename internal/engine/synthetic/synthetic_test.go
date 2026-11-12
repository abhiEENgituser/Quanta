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

// Unified pricing in exact arithmetic. What it pins down: a sequence pays
// for its own context in full, and for its neighbours' memory only through
// the mask scan. Seq 1's step costs 256us more while seq 0's 300 tokens sit
// in the pool (n_kv 512, not 256) — and nothing else.
func TestUnifiedPricesTheWholePool(t *testing.T) {
	p := testParams()
	if _, err := NewUnified(clock.NewVirtual(time.Unix(0, 0)), p); err == nil {
		t.Fatal("NewUnified without a unified block must refuse, not fall back to split prices")
	}
	p.Unified = &costmodel.Unified{
		// base: B=1 20ms, B=2 25ms; 2us per attended cell; 1us per B·n_kv
		Step: costmodel.Linear{Terms: costmodel.StepTerms(2), InterceptUS: 20_000, CoefUS: []float64{5_000, 2, 1}},
		// 10ms + 8ms·n; 1us per attended cell; 0.25us per n·n_kv
		Prefill:  costmodel.Linear{Terms: costmodel.PrefillTerms, InterceptUS: 10_000, CoefUS: []float64{8_000, 1, 0.25}},
		BatchMax: 2,
	}
	v := clock.NewVirtual(time.Unix(0, 0))
	be, err := NewUnified(v, p)
	if err != nil {
		t.Fatal(err)
	}
	cost := func(what string, op func() error, wantUS int) {
		t.Helper()
		before := v.Now()
		if err := op(); err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		if got, want := v.Now().Sub(before), time.Duration(wantUS)*time.Microsecond; got != want {
			t.Errorf("%s cost %v, want exactly %v", what, got, want)
		}
	}
	prefill := func(seq engine.SeqID, n, start int) func() error {
		return func() error { return be.Prefill(seq, make([]int32, n), int32(start)) }
	}
	step := func(seqs ...engine.SeqID) func() error {
		return func() error { _, err := be.Step(seqs); return err }
	}

	// attended 300·301/2 = 45150; 300 cells -> n_kv 512
	cost("prefill 300", prefill(0, 300, 0), 10_000+2_400_000+45_150+38_400)
	// attended 55; 310 cells -> n_kv 512
	cost("prefill 10", prefill(1, 10, 0), 10_000+80_000+55+1_280)
	// B=1, ctx 10 -> attended 11; 311 cells -> n_kv 512
	cost("step seq 1 beside seq 0", step(1), 20_000+22+512)
	if _, err := be.Evict(0, 0, -1); err != nil {
		t.Fatal(err)
	}
	// ctx 11 -> attended 12; 12 cells -> n_kv 256: only the mask scan changed
	cost("step seq 1 alone", step(1), 20_000+24+256)
	// A continuation: 4 tokens at positions 12..15 attend 4·12 + 10 = 58
	cost("continue seq 1", prefill(1, 4, 12), 10_000+32_000+58+256)
	// B=2: ctx 16 and 1 -> attended 19; 19 cells -> n_kv 256
	_ = be.Prefill(2, []int32{7}, 0)
	cost("step B=2", step(1, 2), 25_000+38+512)
	// B=3 is past the table (BatchMax 2): base extends the slope, 25ms + 5ms.
	// ctx 17, 2, 1 -> attended 23; 23 cells -> n_kv 256
	_ = be.Prefill(3, []int32{7}, 0)
	cost("step B=3, extrapolated", step(1, 2, 3), 30_000+46+768)
}

// A forked prefix is one set of cells, however many sequences share it — in
// n_kv, which prices every op, and after its first owner is gone.
func TestForkedPrefixIsCountedOnce(t *testing.T) {
	p := testParams()
	p.Unified = &costmodel.Unified{
		Step:     costmodel.Linear{Terms: costmodel.StepTerms(2), InterceptUS: 20_000, CoefUS: []float64{5_000, 2, 1}},
		Prefill:  costmodel.Linear{Terms: costmodel.PrefillTerms, InterceptUS: 10_000, CoefUS: []float64{8_000, 1, 0.25}},
		BatchMax: 2,
	}
	v := clock.NewVirtual(time.Unix(0, 0))
	be, err := NewUnified(v, p)
	if err != nil {
		t.Fatal(err)
	}
	_ = be.Prefill(0, make([]int32, 300), 0)
	if err := be.Fork(0, 1, 256); err != nil {
		t.Fatal(err)
	}
	if got := be.Cells(); got != 300 {
		t.Fatalf("after fork: %d cells, want 300 — the 256 shared are seq 0's", got)
	}
	// 10 tokens at 256: attended 10·256 + 55 = 2615; 310 cells -> n_kv 512.
	// Counting the prefix twice would make it 566 cells, n_kv 768.
	before := v.Now()
	if err := be.Prefill(1, make([]int32, 10), 256); err != nil {
		t.Fatal(err)
	}
	if got, want := v.Now().Sub(before), time.Duration(10_000+80_000+2_615+1_280)*time.Microsecond; got != want {
		t.Fatalf("continuation after fork cost %v, want exactly %v", got, want)
	}
	// The shared cells outlive their first owner; a suffix evict trims them.
	_, _ = be.Evict(0, 0, -1)
	if got := be.Cells(); got != 266 {
		t.Fatalf("after evicting seq 0: %d cells, want 266 (256 shared + 10 own)", got)
	}
	_, _ = be.Evict(1, 100, -1)
	if got := be.Cells(); got != 100 {
		t.Fatalf("after trimming seq 1 to 100: %d cells, want 100", got)
	}
}
