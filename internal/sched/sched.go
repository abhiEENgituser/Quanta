// Package sched is the scheduler: the first component in this system that has
// opinions. Everything below it (shim, synthetic, metrics, clock) was built
// deliberately opinion-free so that the decisions made here — who is admitted,
// who advances, who is evicted — can be measured, simulated, and blamed with
// precision.
//
// The scheduler is a TICKABLE LIBRARY, not a running loop. Tick() executes one
// iteration-level scheduling cycle (Orca's idea): reap finished sequences,
// admit per policy, advance the active set by exactly one decode pass. Whoever
// owns the process drives Tick — a goroutine in real serving, a plain loop in
// the simulator, a test by hand. Single-threaded by construction: no mutexes,
// no goroutines, no time.Now — every instant comes from the injected Clock,
// every engine call goes through the injected Backend. That is what makes
// scheduling decisions deterministic, and determinism is what makes them
// testable to exact virtual timestamps.
package sched

import (
	"errors"
	"fmt"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/kv"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
)

// Policy decides when queued requests join the active set.
type Policy int

const (
	// Static batching: admit a full batch only when the engine is EMPTY, then
	// run that batch to completion before admitting anyone else. Great ITL
	// (the batch never changes mid-flight), terrible slot utilization
	// (finished-early slots idle while stragglers run). The honest baseline.
	Static Policy = iota
	// Continuous batching: a slot refills the moment it frees. Better
	// utilization and queue wait; the price is a prefill injected into the
	// running batch on every admission, stalling current decoders for its
	// duration — the ITL spike chunked prefill will later address.
	Continuous
)

func (p Policy) String() string {
	if p == Static {
		return "static"
	}
	return "continuous"
}

// Request is one unit of work handed to the scheduler. Tokens are already
// tokenized: admission decisions need the token count before any KV memory is
// committed, so tokenization happens at the edge (the API layer), not here.
type Request struct {
	ID        string
	Tokens    []int32
	MaxTokens int

	// OnToken and OnDone are called synchronously inside Tick, from the
	// driver's goroutine. They must be fast and non-blocking (hand off to a
	// channel or buffer); a slow callback stalls the entire batch — every
	// sequence, not just this one.
	OnToken func(tok engine.Token)
	OnDone  func(reason string) // "stop" | "length" | "cancelled" | "error"

	// Cancelled is polled each tick before work is spent on this request.
	// Nil means never cancelled.
	Cancelled func() bool

	// M, when non-nil, receives lifecycle marks (admitted, tokens, finish)
	// with instants from the scheduler's clock.
	M *metrics.Request
}

type Config struct {
	// Slots is the maximum concurrent sequences — the engine's -q value. With
	// a unified KV cache it is only a concurrency cap; memory is the pool's.
	Slots  int
	Policy Policy

	// The KV pool, as the kv package accounts for it: Blocks blocks of
	// BlockSize tokens, at most the engine's n_ctx.
	BlockSize int
	Blocks    int

	// SeqCap is the most tokens ONE sequence can hold — llama.cpp's n_ctx_seq:
	// n_ctx / Slots for a split cache, all of n_ctx for a unified one. In a
	// split cache this, not the pool, is the binding limit per request.
	SeqCap int

	// Verify checks the scheduler's bookkeeping against the engine at the end
	// of every tick (see verify). One PosRange call per slot per tick: free on
	// the synthetic backend, so the simulator always runs it; opt-in on a
	// real engine.
	Verify bool
}

// Capacity is the most tokens one request may hold: prompt + MaxTokens must
// fit both one sequence and the whole pool.
func (c Config) Capacity() int { return min(c.SeqCap, c.Blocks*c.BlockSize) }

// ErrTooLong rejects a request whose prompt + MaxTokens exceeds Capacity. Found
// mid-generation instead, it would fail the batched step and take every active
// request down with it.
var ErrTooLong = errors.New("sched: prompt + max_tokens exceeds KV capacity")

type active struct {
	req      *Request
	seq      engine.SeqID
	produced int
}

// written is how many KV positions the engine holds for this sequence: the
// prompt, plus one per step (each step decodes the token it emits).
func (a *active) written() int { return len(a.req.Tokens) + a.produced }

// Scheduler owns the engine. Nothing else may touch the Backend while a
// Scheduler is driving it — the serial engine is exactly one party's to
// command, and that party is Tick.
type Scheduler struct {
	be  engine.Backend
	clk clock.Clock
	cfg Config
	kv  *kv.Manager

	queue    []*Request
	activeBy map[engine.SeqID]*active
	order    []engine.SeqID // active set in admission order, for stable stepping
	freeSeqs []engine.SeqID // LIFO pool of slot ids, 0..Slots-1

	occ   Occupancy // integrated up to occAt
	occAt time.Time
}

// Occupancy is concurrency and memory integrated over time: each quantity
// multiplied by the seconds it held. Divide by Seconds for a time-weighted
// mean; subtract two snapshots for a window.
//
// Only the scheduler can measure this exactly. Admissions and finishes happen
// INSIDE a tick, and a tick can be a second of prefill: anyone sampling
// between ticks credits that second to the wrong state.
type Occupancy struct {
	Seconds  float64
	Active   float64 // sequence-seconds: admitted, holding blocks (prefilling counts)
	Reserved float64 // token-seconds of pool reserved
	Written  float64 // token-seconds of KV the engine actually holds
}

func (o Occupancy) Sub(b Occupancy) Occupancy {
	return Occupancy{o.Seconds - b.Seconds, o.Active - b.Active, o.Reserved - b.Reserved, o.Written - b.Written}
}

// advance integrates the current state up to now. It must run immediately
// before every change to that state; time only passes inside engine calls, so
// the state between two calls of advance is constant by construction.
func (s *Scheduler) advance() {
	now := s.clk.Now()
	dt := now.Sub(s.occAt).Seconds()
	if dt <= 0 {
		return
	}
	st := s.kv.Stats()
	written := 0
	for _, a := range s.activeBy {
		written += a.written()
	}
	s.occ.Seconds += dt
	s.occ.Active += dt * float64(st.Seqs)
	s.occ.Reserved += dt * float64(st.Tokens)
	s.occ.Written += dt * float64(written)
	s.occAt = now
}

// Occupancy returns the integral up to now.
func (s *Scheduler) Occupancy() Occupancy {
	s.advance()
	return s.occ
}

func New(be engine.Backend, clk clock.Clock, cfg Config) (*Scheduler, error) {
	if cfg.Slots < 1 {
		return nil, errors.New("sched: Slots must be >= 1")
	}
	if cfg.SeqCap < 1 { // no "0 = unchecked": a missing capacity is a wiring bug
		return nil, errors.New("sched: SeqCap must be >= 1")
	}
	pool, err := kv.New(cfg.BlockSize, cfg.Blocks)
	if err != nil {
		return nil, fmt.Errorf("sched: %w", err)
	}
	s := &Scheduler{
		be:       be,
		clk:      clk,
		cfg:      cfg,
		kv:       pool,
		activeBy: make(map[engine.SeqID]*active),
		occAt:    clk.Now(),
	}
	for i := cfg.Slots - 1; i >= 0; i-- { // pop order 0,1,2... for legibility
		s.freeSeqs = append(s.freeSeqs, engine.SeqID(i))
	}
	return s, nil
}

// Submit enqueues a request. It never blocks and never touches the engine —
// admission is Tick's decision, made under the policy, not the caller's.
func (s *Scheduler) Submit(r *Request) error {
	if len(r.Tokens) == 0 {
		return errors.New("sched: empty prompt")
	}
	if r.MaxTokens < 1 {
		return errors.New("sched: MaxTokens must be >= 1")
	}
	// Prompt fills positions 0..p-1; each generated token takes one more, so the
	// last lands at p+MaxTokens-1. Fits iff p+MaxTokens <= Capacity.
	if need := len(r.Tokens) + r.MaxTokens; need > s.cfg.Capacity() {
		return fmt.Errorf("%w: %d prompt + %d max_tokens = %d > %d",
			ErrTooLong, len(r.Tokens), r.MaxTokens, need, s.cfg.Capacity())
	}
	s.queue = append(s.queue, r)
	return nil
}

// QueueDepth and ActiveCount exist for observability and admission control
// above the scheduler (Phase 5 sheds load based on these).
func (s *Scheduler) QueueDepth() int  { return len(s.queue) }
func (s *Scheduler) ActiveCount() int { return len(s.activeBy) }

// KVStats is the pool as reserved, right now. See Occupancy for over time.
func (s *Scheduler) KVStats() kv.Stats { return s.kv.Stats() }

// Tick runs one scheduling cycle. Returns true if any work was done — a false
// return means idle (empty queue and empty engine), letting the driver decide
// whether to block, sleep, or exit.
//
// Order within a tick: cancellations first (never spend a step on a corpse),
// then admission (policy), then one decode pass, then completions. One Step
// call per tick, exactly — the tick IS the iteration in iteration-level
// scheduling.
func (s *Scheduler) Tick() (bool, error) {
	s.reapCancelled()
	s.admit()

	if len(s.order) == 0 {
		return len(s.queue) > 0, nil // queued work exists but cannot admit (shouldn't happen) or truly idle
	}

	res, err := s.be.Step(s.order)
	if err != nil {
		// A failed step leaves engine state unknowable for everyone in the
		// batch. Phase 4 refines this (decode_rc 1 = memory pressure becomes
		// a preemption signal); for now every active request fails loudly,
		// and the error propagates to the driver.
		s.failAll(err)
		return true, fmt.Errorf("sched: step: %w", err)
	}
	s.advance() // the step's duration, at the state it ran with

	now := s.clk.Now()
	for _, tok := range res.Tokens {
		a, ok := s.activeBy[tok.Seq]
		if !ok {
			continue // engine returned a token for a sequence we dropped this tick
		}
		a.produced++
		if a.req.M != nil {
			a.req.M.MarkToken(now)
		}
		if a.req.OnToken != nil {
			a.req.OnToken(tok)
		}

		switch {
		case tok.Finished:
			s.finish(a, "stop")
		case a.produced >= a.req.MaxTokens:
			s.finish(a, "length")
		}
	}

	if s.cfg.Verify {
		if err := s.verify(); err != nil {
			// Drift means nobody knows what the engine holds; same treatment
			// as a failed step.
			s.failAll(err)
			return true, err
		}
	}
	return true, nil
}

// admit moves queued requests into engine slots per the policy. Both policies
// need a free sequence id AND the head request's KV reservation free in the
// pool.
//
// Strictly first-come first-served: when the head does not fit, nothing
// behind it is admitted, even a smaller request that would. Skipping ahead
// would use memory better and starve large requests indefinitely under
// load. It cannot deadlock: Submit guarantees every request fits an empty
// pool, and the pool empties as active requests finish.
func (s *Scheduler) admit() {
	if s.cfg.Policy == Static && len(s.activeBy) > 0 {
		return // static: the next batch loads only when the engine is empty
	}
	// Continuous: any free slot is filled immediately. The prefill this
	// triggers stalls the running batch for its duration — that is the
	// measured cost of this policy, not an accident.
	for len(s.queue) > 0 && len(s.freeSeqs) > 0 && s.fits(s.queue[0]) {
		s.admitOne()
	}
}

// fits: the request's whole worst case — prompt + MaxTokens — is free in the
// pool right now. Reserving the worst case up front means a running request
// can never run out of memory mid-decode, so nothing ever has to be
// preempted; the price is pool held for output that may never be generated.
func (s *Scheduler) fits(r *Request) bool {
	seq := s.freeSeqs[len(s.freeSeqs)-1] // the id admitOne will take
	return s.kv.Needed(seq, len(r.Tokens)+r.MaxTokens) <= s.kv.Free()
}

func (s *Scheduler) admitOne() {
	r := s.queue[0]
	s.queue = s.queue[1:]

	if r.Cancelled != nil && r.Cancelled() {
		done(r, "cancelled")
		return
	}

	seq := s.freeSeqs[len(s.freeSeqs)-1]
	s.freeSeqs = s.freeSeqs[:len(s.freeSeqs)-1]

	// fits() checked exactly this, so a failure here is a bookkeeping bug.
	s.advance()
	if err := s.kv.Reserve(seq, len(r.Tokens)+r.MaxTokens); err != nil {
		s.freeSeqs = append(s.freeSeqs, seq)
		done(r, "error")
		return
	}

	if r.M != nil {
		r.M.MarkAdmitted(s.clk.Now())
	}

	// Defensive evict: sequence slots are reused, and engine state outlives
	// everything (a lesson with a decode_rc -1 scar). An empty evict is cheap.
	if _, err := s.be.Evict(seq, 0, -1); err != nil {
		s.advance()
		s.kv.Release(seq)
		s.freeSeqs = append(s.freeSeqs, seq)
		done(r, "error")
		return
	}
	err := s.be.Prefill(seq, r.Tokens, 0)
	s.advance() // the prefill's duration: reserved, nothing written yet
	if err != nil {
		s.kv.Release(seq)
		s.freeSeqs = append(s.freeSeqs, seq)
		done(r, "error")
		return
	}

	a := &active{req: r, seq: seq}
	s.activeBy[seq] = a
	s.order = append(s.order, seq)
}

func (s *Scheduler) reapCancelled() {
	// Queued cancellations: drop before they cost a slot.
	kept := s.queue[:0]
	for _, r := range s.queue {
		if r.Cancelled != nil && r.Cancelled() {
			done(r, "cancelled")
			continue
		}
		kept = append(kept, r)
	}
	s.queue = kept

	// Active cancellations: free the slot and its KV before stepping.
	for _, seq := range append([]engine.SeqID(nil), s.order...) {
		a := s.activeBy[seq]
		if a.req.Cancelled != nil && a.req.Cancelled() {
			s.finish(a, "cancelled")
		}
	}
}

// finish releases a sequence: evict its KV, return its blocks and slot, notify.
func (s *Scheduler) finish(a *active, reason string) {
	_, _ = s.be.Evict(a.seq, 0, -1) // a leaked slot is leaked KV
	s.advance()
	s.kv.Release(a.seq)
	delete(s.activeBy, a.seq)
	for i, seq := range s.order {
		if seq == a.seq {
			s.order = append(s.order[:i], s.order[i+1:]...)
			break
		}
	}
	s.freeSeqs = append(s.freeSeqs, a.seq)
	if a.req.M != nil {
		a.req.M.Finish(s.clk.Now())
	}
	done(a.req, reason)
}

func (s *Scheduler) failAll(err error) {
	for _, seq := range append([]engine.SeqID(nil), s.order...) {
		s.finish(s.activeBy[seq], "error")
	}
	_ = err
}

// verify asserts that the scheduler's view of memory is the engine's:
//
//  1. the block manager's own invariants hold (kv.Check)
//  2. every active sequence holds exactly [0, written) in the engine, and
//     written never exceeds its reservation
//  3. every free sequence id is empty in the engine and owns no blocks — a
//     leaked sequence is leaked memory nobody will ever free
//
// Drift between Go's accounting and the engine is the bug class that shows up
// as garbled text, not as an error, so it is checked rather than assumed.
func (s *Scheduler) verify() error {
	if err := s.kv.Check(); err != nil {
		return fmt.Errorf("sched: verify: %w", err)
	}
	for _, seq := range s.order {
		a := s.activeBy[seq]
		w := a.written()
		if r := s.kv.Tokens(seq); w > r {
			return fmt.Errorf("sched: verify: seq %d wrote %d tokens past its reservation of %d", seq, w, r)
		}
		lo, hi, err := s.be.PosRange(seq)
		if err != nil {
			return fmt.Errorf("sched: verify: %w", err)
		}
		if lo != 0 || int(hi) != w-1 {
			return fmt.Errorf("sched: verify: seq %d: engine holds [%d,%d], scheduler expects [0,%d]", seq, lo, hi, w-1)
		}
	}
	for _, seq := range s.freeSeqs {
		lo, hi, err := s.be.PosRange(seq)
		if err != nil {
			return fmt.Errorf("sched: verify: %w", err)
		}
		if lo != -1 || hi != -1 || s.kv.Tokens(seq) != 0 {
			return fmt.Errorf("sched: verify: free seq %d still holds [%d,%d] in the engine, %d tokens in the pool",
				seq, lo, hi, s.kv.Tokens(seq))
		}
	}
	return nil
}

func done(r *Request, reason string) {
	if r.OnDone != nil {
		r.OnDone(reason)
	}
}
