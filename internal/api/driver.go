package api

import (
	"context"

	"github.com/abhiEENgituser/Quanta/internal/sched"
)

// Driver is the ONE goroutine that owns the scheduler, and through it the
// engine. The scheduler is single-threaded by construction (no mutexes), so
// the rule is simple: only Run touches it. HTTP handlers never call
// sched.Submit — they hand requests over a channel, and Run feeds them in
// BETWEEN ticks, exactly as quanta-sim's event loop does. Same scheduler,
// same calling pattern: what the simulator measured is what runs here.
type Driver struct {
	s       *sched.Scheduler
	submit  chan *sched.Request
	onError func(error) // step failures; the affected requests already got OnDone("error")
}

// The buffer absorbs a burst of arrivals while a tick runs (a tick can hold
// several 1s prefills). It is not admission control — a full buffer just makes
// handlers wait, and that wait is still counted as queue wait, because arrival
// was stamped before the handoff. Phase 5 adds real load shedding.
const submitBuffer = 1024

func NewDriver(s *sched.Scheduler, onError func(error)) *Driver {
	return &Driver{s: s, submit: make(chan *sched.Request, submitBuffer), onError: onError}
}

// Submit hands r to the driver goroutine. It blocks only if the buffer is full,
// and gives up if the client goes away first.
func (d *Driver) Submit(ctx context.Context, r *sched.Request) error {
	select {
	case d.submit <- r:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Run drives the scheduler until ctx is cancelled.
func (d *Driver) Run(ctx context.Context) {
	for {
		// 1. Idle: nothing queued, nothing running. Block until work arrives —
		//    no polling, no sleep, zero CPU while the server is quiet.
		if d.s.ActiveCount() == 0 && d.s.QueueDepth() == 0 {
			select {
			case r := <-d.submit:
				d.accept(r)
			case <-ctx.Done():
				return
			}
		}

		// 2. Take every request that arrived during the last tick. Non-blocking:
		//    the running batch must not wait for new arrivals.
	drain:
		for {
			select {
			case r := <-d.submit:
				d.accept(r)
			default:
				break drain
			}
		}

		// 3. One scheduling cycle. A step error has already failed every active
		//    request (sched.failAll); report it and keep serving the queue —
		//    if the engine is truly gone, the next admissions fail fast too.
		if _, err := d.s.Tick(); err != nil && d.onError != nil {
			d.onError(err)
		}
		if ctx.Err() != nil {
			return
		}
	}
}

// accept is the driver-side Submit. The handler already checked capacity, so
// a rejection here is a wiring bug (handler and scheduler disagree on capacity);
// fail the request visibly rather than leaving its handler waiting forever.
func (d *Driver) accept(r *sched.Request) {
	if err := d.s.Submit(r); err != nil {
		if d.onError != nil {
			d.onError(err)
		}
		if r.OnDone != nil {
			r.OnDone("error")
		}
	}
}
