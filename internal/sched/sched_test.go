package sched

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
)

// Round-number params so every expected instant is exact mental arithmetic:
// prefill = 100ms flat, solo step = 10ms flat, batched step = 10ms + 5ms·B.
func testParams() costmodel.Params {
	var p costmodel.Params
	p.Prefill = costmodel.Line{InterceptUS: 100_000, SlopeUS: 0, N: 6, R2: 1}
	p.Step = costmodel.Line{InterceptUS: 10_000, SlopeUS: 0, N: 100, R2: 1}
	p.StepBatch = costmodel.Line{InterceptUS: 10_000, SlopeUS: 5_000, N: 18, R2: 1}
	p.BatchRefCtx = 4
	return p
}

type env struct {
	clk *clock.Virtual
	be  *synthetic.Backend
	s   *Scheduler
	log []string
}

// newEnv: roomy memory by default (capacity tests set their own), and Verify
// always on — every test here doubles as a bookkeeping-drift check.
func newEnv(t *testing.T, cfg Config) *env {
	t.Helper()
	if cfg.SeqCap == 0 {
		cfg.SeqCap = 1024
	}
	if cfg.BlockSize == 0 {
		cfg.BlockSize, cfg.Blocks = 4, 256
	}
	cfg.Verify = true
	clk := clock.NewVirtual(time.Unix(0, 0))
	be := synthetic.New(clk, testParams())
	s, err := New(be, clk, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return &env{clk: clk, be: be, s: s}
}

// submit adds a request whose lifecycle events land in the env log with their
// virtual timestamps — the deterministic event trace the assertions read.
func (e *env) submit(id string, promptTokens, maxTokens int) {
	e.submitWith(id, promptTokens, maxTokens, nil)
}

// submitWith lets a test add hooks (metrics, OnToken, Cancelled) before Submit.
func (e *env) submitWith(id string, promptTokens, maxTokens int, with func(*Request)) {
	r := &Request{
		ID:        id,
		Tokens:    make([]int32, promptTokens),
		MaxTokens: maxTokens,
		OnDone: func(reason string) {
			e.log = append(e.log, fmt.Sprintf("%dms %s done(%s)",
				e.clk.Now().Sub(time.Unix(0, 0)).Milliseconds(), id, reason))
		},
	}
	if with != nil {
		with(r)
	}
	if err := e.s.Submit(r); err != nil {
		panic(err)
	}
}

func (e *env) run(t *testing.T, maxTicks int) {
	t.Helper()
	for i := 0; i < maxTicks; i++ {
		worked, err := e.s.Tick()
		if err != nil {
			t.Fatalf("tick %d: %v", i, err)
		}
		if !worked {
			return
		}
	}
	t.Fatalf("still working after %d ticks", maxTicks)
}

func (e *env) assertLog(t *testing.T, want ...string) {
	t.Helper()
	if len(e.log) != len(want) {
		t.Fatalf("log has %d events, want %d:\n got: %v\nwant: %v", len(e.log), len(want), e.log, want)
	}
	for i := range want {
		if e.log[i] != want[i] {
			t.Fatalf("event %d:\n got: %s\nwant: %s\nfull: %v", i, e.log[i], want[i], e.log)
		}
	}
}

// Continuous batching, one request: prefill 100ms + 3 solo steps at 10ms.
// Done at exactly 130ms — the virtual clock makes "exactly" literal.
func TestSingleRequestExactTiming(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous})
	e.submit("a", 4, 3)
	e.run(t, 10)
	e.assertLog(t, "130ms a done(length)")
}

// Two requests, two slots, continuous: both admitted in the first tick
// (prefill 100+100 = 200ms, sequential — the engine is serial), then batched
// steps at 10+5·2 = 20ms each. a needs 2 steps (done at 240ms), b needs 4:
// two batched (240ms) then two solo at 10ms (260ms).
func TestContinuousBatchesAndDrains(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous})
	e.submit("a", 4, 2)
	e.submit("b", 4, 4)
	e.run(t, 10)
	e.assertLog(t,
		"240ms a done(length)",
		"260ms b done(length)",
	)
}

// THE policy difference, as exact timestamps. Three requests, two slots.
//
// Static: [a,b] run to completion (240ms, per above), only THEN is c admitted:
// prefill ends 340ms, 2 solo steps -> done 360ms.
//
// Continuous: c takes a's slot the moment it frees at 240ms — same engine
// arithmetic here, but the admission DECISION happens a full batch earlier in
// queue-wait terms under load. With these numbers the completion times tie;
// the trace shows c's admission (its prefill) starting at 240ms either way —
// the difference explodes when more work is queued behind (see next test).
func TestStaticWaitsForWholeBatch(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Static})
	e.submit("a", 4, 2)
	e.submit("b", 4, 4)
	e.submit("c", 4, 2)
	e.run(t, 20)
	e.assertLog(t,
		"240ms a done(length)",
		"260ms b done(length)",
		"380ms c done(length)", // admitted only after b drained: 260+100 prefill+2·10
	)
}

func TestContinuousRefillsFreedSlot(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous})
	e.submit("a", 4, 2)
	e.submit("b", 4, 4)
	e.submit("c", 4, 2)
	e.run(t, 20)
	// a frees its slot at 240ms; c is admitted immediately (prefill to 340ms)
	// while b keeps decoding IN THE SAME BATCH: b's remaining 2 steps run
	// batched with c at 20ms each -> b done 380... walk it precisely:
	// t=240: a done. tick: admit c (prefill 240->340), step [b,c] 20ms -> 360.
	// b produced 3/4. tick: step [b,c] -> 380: b done(4/4), c produced 2/2 done.
	e.assertLog(t,
		"240ms a done(length)",
		"380ms b done(length)",
		"380ms c done(length)",
	)
}

// The slot ledger must balance through cancellation: a cancelled active
// request frees its slot for the queue.
func TestCancellationFreesSlot(t *testing.T) {
	e := newEnv(t, Config{Slots: 1, Policy: Continuous})

	cancelled := false
	r := &Request{
		ID: "a", Tokens: make([]int32, 4), MaxTokens: 100,
		Cancelled: func() bool { return cancelled },
		OnDone: func(reason string) {
			e.log = append(e.log, fmt.Sprintf("%dms a done(%s)",
				e.clk.Now().Sub(time.Unix(0, 0)).Milliseconds(), reason))
		},
	}
	if err := e.s.Submit(r); err != nil {
		t.Fatal(err)
	}
	e.submit("b", 4, 1)

	// Two ticks: a admitted+prefilled+stepped, b still queued (1 slot).
	for i := 0; i < 2; i++ {
		if _, err := e.s.Tick(); err != nil {
			t.Fatal(err)
		}
	}
	if e.s.ActiveCount() != 1 || e.s.QueueDepth() != 1 {
		t.Fatalf("precondition: active=%d queue=%d, want 1/1", e.s.ActiveCount(), e.s.QueueDepth())
	}

	cancelled = true
	e.run(t, 10)

	if len(e.log) != 2 || !strings.Contains(e.log[0], "a done(cancelled)") {
		t.Fatalf("first event should be a's cancellation, got %v", e.log)
	}
	if !strings.Contains(e.log[1], "b done(length)") {
		t.Fatalf("b never completed after slot freed: %v", e.log)
	}
}

// An oversized request is rejected at the door and never touches a slot, so
// the requests around it run exactly as if it had never been sent (same
// timestamps as TestContinuousBatchesAndDrains). Exactly-full is allowed.
func TestTooLongRejectedAtSubmit(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous, SeqCap: 8})

	e.submit("a", 4, 2)
	big := &Request{ID: "big", Tokens: make([]int32, 6), MaxTokens: 3} // 9 > 8
	if err := e.s.Submit(big); !errors.Is(err, ErrTooLong) {
		t.Fatalf("Submit(big) = %v, want ErrTooLong", err)
	}
	e.submit("b", 4, 4) // 8 == 8: exactly full fits
	e.run(t, 10)

	e.assertLog(t,
		"240ms a done(length)",
		"260ms b done(length)",
	)
}

func TestCapacityRequired(t *testing.T) {
	be := synthetic.New(clock.NewVirtual(time.Unix(0, 0)), testParams())
	for name, cfg := range map[string]Config{
		"no SeqCap": {Slots: 2, BlockSize: 4, Blocks: 8},
		"no pool":   {Slots: 2, SeqCap: 64},
	} {
		if _, err := New(be, clock.NewVirtual(time.Unix(0, 0)), cfg); err == nil {
			t.Errorf("%s: New succeeded; want error", name)
		}
	}
}

// The pool binds per request too: SeqCap is roomy, the pool holds 8 tokens.
func TestTooLongForPool(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous, BlockSize: 4, Blocks: 2})
	big := &Request{ID: "big", Tokens: make([]int32, 6), MaxTokens: 3} // 9 > 8
	if err := e.s.Submit(big); !errors.Is(err, ErrTooLong) {
		t.Fatalf("Submit(big) = %v, want ErrTooLong", err)
	}
	e.submit("a", 4, 4) // 8 == 8: exactly the whole pool fits
	e.run(t, 10)
	e.assertLog(t, "140ms a done(length)")
}

// Slots are free but memory is not: c waits for a and b to release their
// blocks. Pool = 4 blocks of 4 tokens; each request reserves 4+4 = 2 blocks.
//
// t=0: admit a (prefill ->100), b (->200); c does not fit. Four batched steps
// at 20ms -> a and b done at 280. c admitted: prefill ->380, 4 solo steps ->420.
func TestAdmissionWaitsForMemory(t *testing.T) {
	e := newEnv(t, Config{Slots: 4, Policy: Continuous, BlockSize: 4, Blocks: 4})
	e.submit("a", 4, 4)
	e.submit("b", 4, 4)
	e.submit("c", 4, 4)

	if _, err := e.s.Tick(); err != nil {
		t.Fatal(err)
	}
	if e.s.ActiveCount() != 2 || e.s.QueueDepth() != 1 || e.s.KVStats().Free != 0 {
		t.Fatalf("after tick 1: active=%d queue=%d free blocks=%d, want 2/1/0 (memory-bound, not slot-bound)",
			e.s.ActiveCount(), e.s.QueueDepth(), e.s.KVStats().Free)
	}
	e.run(t, 20)
	e.assertLog(t,
		"280ms a done(length)",
		"280ms b done(length)",
		"420ms c done(length)",
	)
}

// FCFS: b does not fit, so c — which would fit in what is left — waits behind
// it. Pool = 4 blocks of 4: a takes 3, b needs 2, c needs 1.
func TestHeadOfLineIsFirstComeFirstServed(t *testing.T) {
	e := newEnv(t, Config{Slots: 4, Policy: Continuous, BlockSize: 4, Blocks: 4})
	e.submit("a", 4, 8) // 12 tokens: 3 blocks
	e.submit("b", 4, 4) // 8 tokens: 2 blocks
	e.submit("c", 2, 2) // 4 tokens: 1 block — fits the free one, must not jump b

	if _, err := e.s.Tick(); err != nil {
		t.Fatal(err)
	}
	if e.s.ActiveCount() != 1 || e.s.QueueDepth() != 2 {
		t.Fatalf("after tick 1: active=%d queue=%d, want 1/2 (c must not overtake b)",
			e.s.ActiveCount(), e.s.QueueDepth())
	}
	e.run(t, 50)
	if len(e.log) != 3 || !strings.Contains(e.log[0], "a done") {
		t.Fatalf("want a, then b and c: %v", e.log)
	}
}

// Occupancy is an exact integral. One request, 4 prompt + 2 max → 6 tokens
// reserved for its whole life:
//
//	  0–100ms prefill  reserved 6, written 0   (nothing written until it ends)
//	100–110ms step 1   reserved 6, written 4
//	110–120ms step 2   reserved 6, written 5   → finished, released at 120
//	120–200ms idle     nothing held
func TestOccupancyIsExact(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous})
	e.submit("a", 4, 2)
	e.run(t, 10)
	e.clk.Sleep(80 * time.Millisecond)

	got := e.s.Occupancy()
	want := Occupancy{Seconds: 0.2, Active: 0.12, Reserved: 6 * 0.12, Written: 4*0.01 + 5*0.01}
	near := func(a, b float64) bool { return a-b < 1e-9 && b-a < 1e-9 }
	if !near(got.Seconds, want.Seconds) || !near(got.Active, want.Active) ||
		!near(got.Reserved, want.Reserved) || !near(got.Written, want.Written) {
		t.Fatalf("occupancy = %+v, want %+v", got, want)
	}

	// A window is the difference of two snapshots.
	before := e.s.Occupancy()
	e.clk.Sleep(50 * time.Millisecond)
	if w := e.s.Occupancy().Sub(before); !near(w.Seconds, 0.05) || w.Active != 0 {
		t.Fatalf("idle window = %+v, want 50ms holding nothing", w)
	}
}

// Every block comes back: after a mixed workload the pool is whole again.
func TestPoolBalancesAfterRun(t *testing.T) {
	e := newEnv(t, Config{Slots: 3, Policy: Continuous, BlockSize: 4, Blocks: 12})
	for i := 0; i < 10; i++ {
		e.submit(fmt.Sprintf("r%d", i), 3+i%5, 1+i%7)
	}
	e.run(t, 200)
	if st := e.s.KVStats(); st.Used != 0 || st.Free != 12 || st.Seqs != 0 {
		t.Fatalf("pool after run: %+v, want all 12 blocks free", st)
	}
	if len(e.log) != 10 {
		t.Fatalf("%d of 10 requests finished", len(e.log))
	}
}

// Verify must catch the engine and the scheduler disagreeing — both ways it
// can happen: an active sequence holding the wrong range, and a free sequence
// holding anything at all.
func TestVerifyCatchesDrift(t *testing.T) {
	sabotage := map[string]func(e *env){
		// one position the scheduler never asked for
		"active seq grew": func(e *env) { _ = e.be.Prefill(0, []int32{1}, 5) },
		// memory nobody owns: a free sequence id with cells in the engine
		"free seq leaked": func(e *env) { _ = e.be.Prefill(3, []int32{1, 2}, 0) },
	}
	for name, f := range sabotage {
		e := newEnv(t, Config{Slots: 4, Policy: Continuous})
		e.submit("a", 4, 10)
		if _, err := e.s.Tick(); err != nil { // prefill 4 + one step: engine holds [0,4]
			t.Fatalf("%s: healthy tick failed: %v", name, err)
		}
		f(e)
		if _, err := e.s.Tick(); err == nil || !strings.Contains(err.Error(), "verify") {
			t.Errorf("%s: want a verify error, got %v", name, err)
		}
	}
}

// The same four requests under both memory policies, in exact timestamps.
// Pool = 4 blocks of 4 tokens; each request is 3 prompt + 5 output = 8 tokens
// = 2 blocks at the end, but only 4 tokens (1 block) after its first step.
//
// Reserve: a and b take 2 blocks each; c and d wait for them.
//
//	prefill a, b ->200; 5 steps B=2 at 20ms ->300: a, b done
//	prefill c, d ->500; 5 steps ->600: c, d done
//
// OnDemand: all four fit on their first block, and then the pool is full.
//
//	prefill a..d ->400; step B=4 (30ms) ->430: everyone at 4 tokens, 1 block
//	tick 2: a needs a 2nd block -> preempt d (newest); b -> preempt c.
//	        c, d rejoin the queue head, in FCFS order, and do not fit.
//	4 steps B=2 ->510: a, b done
//	recompute c, d: prefill 3 prompt + 1 produced each ->710
//	4 steps B=2 ->790: c, d done
//
// On-demand LOSES here, and the trace says exactly why: c and d's first
// prefills (200ms) were spent, thrown away, and paid again. Memory admitted
// work the batch could not keep — the cost side of the policy, isolated.
//
// Watermark 2: admission must leave two blocks free — exactly the room a and
// b will grow into. a and b get in (3, then 2 left), c would leave 1, so it
// waits — and the run is reserve's, to the millisecond, nothing preempted.
// (Watermark 1 is not enough: c gets in on the last spare block, and b's
// growth preempts it 25ms later. Headroom only helps if it covers the growth.)
func TestPreemptionByRecomputeExactTrace(t *testing.T) {
	for _, tc := range []struct {
		name string
		mem  Memory
		wm   int
		want []string
		pre  Preemption
	}{
		{"reserve", Reserve, 0, []string{"300ms a done(length)", "300ms b done(length)", "600ms c done(length)", "600ms d done(length)"},
			Preemption{}},
		{"on-demand", OnDemand, 0, []string{"510ms a done(length)", "510ms b done(length)", "790ms c done(length)", "790ms d done(length)"},
			Preemption{Preempted: 2, Recomputes: 2, RecomputedTokens: 8, RecomputeTime: 200 * time.Millisecond}},
		{"on-demand watermark 2", OnDemand, 2, []string{"300ms a done(length)", "300ms b done(length)", "600ms c done(length)", "600ms d done(length)"},
			Preemption{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := newEnv(t, Config{Slots: 4, Policy: Continuous, Memory: tc.mem, Watermark: tc.wm, BlockSize: 4, Blocks: 4})
			reg := metrics.NewRegistry()
			ids := map[string][]int32{}
			for _, id := range []string{"a", "b", "c", "d"} {
				e.submitWith(id, 3, 5, func(r *Request) {
					r.M = metrics.NewRequest(reg, e.clk.Now())
					r.OnToken = func(tok engine.Token) { ids[id] = append(ids[id], tok.ID) }
				})
			}
			e.run(t, 50)
			e.assertLog(t, tc.want...)
			if got := e.s.Preemption(); got != tc.pre {
				t.Errorf("preemption = %+v, want %+v", got, tc.pre)
			}
			// The synthetic engine's token id is the position it was written at,
			// so a recompute that resumed anywhere but where it stopped — a token
			// repeated, or one skipped — shows up as a broken sequence here.
			for id, got := range ids {
				if fmt.Sprint(got) != "[3 4 5 6 7]" {
					t.Errorf("%s emitted positions %v, want [3 4 5 6 7]", id, got)
				}
			}
			// Queue wait is the wait for the FIRST admission. A readmission is
			// not a second arrival: its delay lands in the ITL gap it causes.
			if n := reg.Snapshot()[metrics.HistQueueWait].Count; n != 4 {
				t.Errorf("queue wait recorded %d times for 4 requests", n)
			}
		})
	}
}

// Under load, on-demand must still finish everything, preempt repeatedly, and
// give every block back. Verify runs every tick: the reservation equals what
// was written at every step, through every preemption and recompute.
func TestOnDemandUnderPressureFinishesEverything(t *testing.T) {
	e := newEnv(t, Config{Slots: 6, Policy: Continuous, Memory: OnDemand, BlockSize: 4, Blocks: 12})
	for i := 0; i < 30; i++ {
		e.submit(fmt.Sprintf("r%d", i), 3+i%7, 5+(i*7)%30)
	}
	e.run(t, 2000)
	if len(e.log) != 30 {
		t.Fatalf("%d of 30 requests finished", len(e.log))
	}
	for _, ev := range e.log {
		if !strings.Contains(ev, "done(length)") {
			t.Fatalf("a request ended other than by length: %s", ev)
		}
	}
	if p := e.s.Preemption(); p.Preempted == 0 || p.Recomputes != p.Preempted {
		t.Fatalf("preemption = %+v, want some, every one recomputed", p)
	}
	if st := e.s.KVStats(); st.Used != 0 || st.Free != 12 {
		t.Fatalf("pool after run: %+v, want all 12 blocks free", st)
	}
}

// A preempted request waiting in the queue can still be cancelled; it must
// leave without being recomputed.
func TestPreemptedRequestCanBeCancelled(t *testing.T) {
	e := newEnv(t, Config{Slots: 2, Policy: Continuous, Memory: OnDemand, BlockSize: 4, Blocks: 2})
	cancelled := false
	e.submit("a", 3, 5)
	e.submitWith("b", 3, 5, func(r *Request) { r.Cancelled = func() bool { return cancelled } })
	for i := 0; i < 2; i++ { // tick 2: a grows into b's block, b is preempted
		if _, err := e.s.Tick(); err != nil {
			t.Fatal(err)
		}
	}
	if e.s.Preemption().Preempted != 1 || e.s.QueueDepth() != 1 {
		t.Fatalf("precondition: %+v, queue %d — want b preempted and queued", e.s.Preemption(), e.s.QueueDepth())
	}
	cancelled = true
	e.run(t, 20)
	if len(e.log) != 2 || !strings.Contains(e.log[0], "b done(cancelled)") || e.s.Preemption().Recomputes != 0 {
		t.Fatalf("want b cancelled from the queue, never recomputed: %v %+v", e.log, e.s.Preemption())
	}
}

// Determinism is the property everything else here rests on: two identical
// runs must produce byte-identical event traces, timestamps included.
func TestSchedulerIsDeterministic(t *testing.T) {
	run := func() []string {
		e := newEnv(t, Config{Slots: 3, Policy: Continuous})
		for i := 0; i < 7; i++ {
			e.submit(fmt.Sprintf("r%d", i), 4+i, 2+i%3)
		}
		e.run(t, 50)
		return e.log
	}
	a, b := run(), run()
	if len(a) != len(b) {
		t.Fatalf("different event counts: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("traces diverge at %d: %q vs %q", i, a[i], b[i])
		}
	}
}

// Prefix-cache tests price prefill by length — 10ms + 1ms per token — or a hit
// would save nothing visible. Steps stay flat: 10ms solo, 10 + 5·B batched.
func newPrefixEnv(t *testing.T, cfg Config) *env {
	t.Helper()
	cfg.PrefixCache, cfg.Verify = true, true
	if cfg.SeqCap == 0 {
		cfg.SeqCap = 1024
	}
	if cfg.BlockSize == 0 {
		cfg.BlockSize, cfg.Blocks = 4, 64
	}
	p := testParams()
	p.Prefill = costmodel.Line{InterceptUS: 10_000, SlopeUS: 1_000, N: 6, R2: 1}
	clk := clock.NewVirtual(time.Unix(0, 0))
	be := synthetic.New(clk, p)
	s, err := New(be, clk, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return &env{clk: clk, be: be, s: s}
}

// A 10-token prompt whose first 8 tokens (2 blocks of 4) name its prefix group.
func groupPrompt(group, own int32) []int32 {
	p := make([]int32, 10)
	for i := range 8 {
		p[i] = group*100 + int32(i)
	}
	p[8], p[9] = own, own+1
	return p
}

func (e *env) submitPrompt(t *testing.T, id string, prompt []int32, maxTokens int, with func(*Request)) {
	t.Helper()
	e.submitWith(id, len(prompt), maxTokens, func(r *Request) {
		r.Tokens = prompt
		if with != nil {
			with(r)
		}
	})
}

// Two requests sharing an 8-token prefix, admitted in the same tick: b forks
// a's two blocks the moment a has prefilled them, and prefills only its own
// 2 tokens.
//
//	cache: prefill a (10 tok) 20ms ->20; b (2 tok at 8) 12ms ->32; 2 steps B=2 ->72
//	none:  prefill a ->20; b (10 tok) 20ms ->40;                   2 steps     ->80
func TestPrefixHitPrefillsOnlyTheSuffix(t *testing.T) {
	for _, tc := range []struct {
		cache bool
		done  string
		pfx   Prefix
	}{
		{true, "72ms", Prefix{Lookups: 2, Hits: 1, PromptTokens: 20, HitTokens: 8}},
		{false, "80ms", Prefix{}},
	} {
		e := newPrefixEnv(t, Config{Slots: 2, Policy: Continuous})
		e.s.cfg.PrefixCache = tc.cache
		ids := map[string][]int32{}
		for i, id := range []string{"a", "b"} {
			e.submitPrompt(t, id, groupPrompt(1, int32(50+10*i)), 2,
				func(r *Request) { r.OnToken = func(tok engine.Token) { ids[id] = append(ids[id], tok.ID) } })
		}
		if _, err := e.s.Tick(); err != nil {
			t.Fatal(err)
		}
		if st := e.s.KVStats(); tc.cache && (st.Used != 4 || st.Shared != 2) {
			// each reserves 12 tokens = 3 blocks; 2 of b's are a's
			t.Errorf("cache: %+v — want 4 blocks used, 2 of them shared", st)
		}
		e.run(t, 10)
		e.assertLog(t, tc.done+" a done(length)", tc.done+" b done(length)")
		if got := e.s.Prefix(); got != tc.pfx {
			t.Errorf("cache=%v: prefix %+v, want %+v", tc.cache, got, tc.pfx)
		}
		// A hit continues at the same positions a miss would: same token ids.
		if fmt.Sprint(ids["b"]) != "[10 11]" {
			t.Errorf("cache=%v: b emitted positions %v, want [10 11]", tc.cache, ids["b"])
		}
	}
}

// A holder keeps a finished request's prefix in the engine, so a request
// arriving after the engine went idle still hits.
//
//	a: prefill 20ms, 1 step ->30, done: its 2 prompt blocks pass to holder seq 1
//	b arrives at 100ms: fork from the holder, prefill 2 tokens ->112, step ->122
//	without holders: nothing outlives a, so b prefills all 10 ->120, step ->130
func TestHolderKeepsPrefixAcrossIdle(t *testing.T) {
	for _, tc := range []struct {
		holders int
		want    string
		hits    int
	}{{1, "122ms b done(length)", 1}, {0, "130ms b done(length)", 0}} {
		e := newPrefixEnv(t, Config{Slots: 1, Policy: Continuous, Holders: tc.holders})
		e.submitPrompt(t, "a", groupPrompt(1, 50), 1, nil)
		e.run(t, 10)
		if st := e.s.KVStats(); st.Used != 2*tc.holders {
			t.Fatalf("holders=%d, idle: %d blocks held, want %d", tc.holders, st.Used, 2*tc.holders)
		}
		e.clk.Sleep(70 * time.Millisecond)
		e.submitPrompt(t, "b", groupPrompt(1, 60), 1, nil)
		e.run(t, 10)
		e.assertLog(t, "30ms a done(length)", tc.want)
		if p := e.s.Prefix(); p.Hits != tc.hits || p.Retained != tc.holders {
			t.Errorf("holders=%d: prefix %+v, want %d hits, %d retained", tc.holders, p, tc.hits, tc.holders)
		}
	}
	// Holding a prefix is not running a request: occupancy counts no one.
	e := newPrefixEnv(t, Config{Slots: 1, Policy: Continuous, Holders: 1})
	e.submitPrompt(t, "a", groupPrompt(1, 50), 1, nil)
	e.run(t, 10)
	before := e.s.Occupancy()
	e.clk.Sleep(time.Second)
	if w := e.s.Occupancy().Sub(before); w.Active != 0 || w.Written != 8 {
		t.Fatalf("idle second with a held prefix: %+v — want 0 active, 8 token-seconds written", w)
	}
}

// One holder, two prefixes: the newer one wins the holder, and the older one
// is no longer cached.
func TestHoldersAreLeastRecentlyUsed(t *testing.T) {
	e := newPrefixEnv(t, Config{Slots: 1, Policy: Continuous, Holders: 1})
	e.submitPrompt(t, "x1", groupPrompt(1, 50), 1, nil)
	e.run(t, 10)
	e.submitPrompt(t, "y1", groupPrompt(2, 50), 1, nil) // retaining y evicts x
	e.run(t, 10)
	e.submitPrompt(t, "x2", groupPrompt(1, 60), 1, nil) // miss
	e.run(t, 10)
	e.submitPrompt(t, "x3", groupPrompt(1, 70), 1, nil) // hit: x2 left x in the holder
	e.run(t, 10)
	if p := e.s.Prefix(); p.Hits != 1 || p.Retained != 3 || p.Evicted != 2 {
		t.Fatalf("prefix %+v — want 1 hit (x3), 3 retained (x1, y1, x2), 2 evicted (x1, y1)", p)
	}
}

// A cached prefix is a guess about the future; a running request is work in
// hand. Both places memory runs short evict holders first.
//
// Pool: 4 blocks of 4. x finishes; the holder keeps its 2 prompt blocks.
//
//	admission: z (10 tokens, on-demand needs 11 = 3 blocks) finds 2 free —
//	           the holder goes, z gets in. Without that, z waits forever.
//	growth:    w (3 tokens) fits beside the holder; at 9 tokens it needs a
//	           third block — the holder goes, nobody is preempted.
func TestHoldersGoBeforeRunningRequests(t *testing.T) {
	for name, second := range map[string]struct {
		prompt []int32
		max    int
	}{
		"admission": {groupPrompt(2, 50), 1},
		"growth":    {[]int32{7, 8, 9}, 10},
	} {
		e := newPrefixEnv(t, Config{Slots: 1, Policy: Continuous, Memory: OnDemand, Holders: 1, BlockSize: 4, Blocks: 4})
		e.submitPrompt(t, "x", groupPrompt(1, 50), 1, nil)
		e.run(t, 10)
		e.submitPrompt(t, "z", second.prompt, second.max, nil)
		e.run(t, 50)
		if len(e.log) != 2 {
			t.Fatalf("%s: %v — want both finished", name, e.log)
		}
		if p, pre := e.s.Prefix(), e.s.Preemption(); p.Evicted != 1 || pre.Preempted != 0 {
			t.Errorf("%s: prefix %+v, preemption %+v — want the holder evicted, nobody preempted", name, p, pre)
		}
	}
}

// Under pressure, everything at once: three prefix groups, on-demand growth,
// preemption, recompute, two holders, verify every tick. Everything finishes,
// the cache is used, and the run is byte-for-byte repeatable.
func TestPrefixCacheUnderPressure(t *testing.T) {
	run := func() ([]string, Prefix, Preemption) {
		e := newPrefixEnv(t, Config{Slots: 4, Policy: Continuous, Memory: OnDemand, Holders: 2, BlockSize: 4, Blocks: 12})
		for i := range 40 {
			e.submitPrompt(t, fmt.Sprintf("r%d", i), groupPrompt(int32(i%3), int32(1000+i)), 4+(i*7)%20, nil)
		}
		e.run(t, 5000)
		for _, ev := range e.log {
			if !strings.Contains(ev, "done(length)") {
				t.Fatalf("a request ended other than by length: %s", ev)
			}
		}
		// Only holders may still hold memory, and only their prefixes.
		if st := e.s.KVStats(); st.Used > 2*2 || st.Seqs > 2 {
			t.Fatalf("after the run: %+v — want at most two held prefixes", st)
		}
		return e.log, e.s.Prefix(), e.s.Preemption()
	}
	log1, p, pre := run()
	log2, _, _ := run()
	if len(log1) != 40 || fmt.Sprint(log1) != fmt.Sprint(log2) {
		t.Fatalf("not all finished, or two runs differ:\n%v\n%v", log1, log2)
	}
	if p.Hits < 20 || pre.Preempted == 0 {
		t.Fatalf("prefix %+v, preemption %+v — want most admissions hitting, and some preemption", p, pre)
	}
	t.Logf("prefix %+v | preemption %+v", p, pre)
}

// A holder starts with a whole prompt — nobody knows yet how much of it
// others share — and the first hit trims it to what was shared. The request
// that hit then keeps nothing new: the holder already has its prefix.
//
// 14-token prompts: 8 group tokens + 6 own, so 3 hashed blocks, the third own.
func TestHitTrimsHolderToTheSharedPrefix(t *testing.T) {
	long := func(own int32) []int32 {
		p := groupPrompt(1, own)[:8]
		return append(p, own, own+1, own+2, own+3, own+4, own+5)
	}
	e := newPrefixEnv(t, Config{Slots: 1, Policy: Continuous, Holders: 1})
	e.submitPrompt(t, "a", long(50), 1, nil)
	e.run(t, 10)
	if st := e.s.KVStats(); st.Used != 3 {
		t.Fatalf("after a: holder holds %d blocks, want its whole prompt's 3", st.Used)
	}
	e.submitPrompt(t, "b", long(60), 1, nil)
	e.run(t, 10)
	p := e.s.Prefix()
	if p.Hits != 1 || p.HitTokens != 8 || p.Trimmed != 1 || p.Retained != 1 {
		t.Fatalf("prefix %+v — want b to hit 8 tokens, the holder trimmed by 1 block, b retaining nothing", p)
	}
	if st := e.s.KVStats(); st.Used != 2 {
		t.Fatalf("after b: %d blocks held, want only the 2 shared ones", st.Used)
	}
}
