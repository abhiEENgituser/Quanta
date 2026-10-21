// Command quantad is the Quanta serving daemon: HTTP handlers in front, one
// driver goroutine running the scheduler, the engine behind it.
//
// Wiring happens here and only here: the API layer sees engine.Backend, never
// the shim client — swapping in the cost-model backend is a change to this
// file alone. Likewise time.Now is injected from here because nothing below
// cmd/ may read the clock (see lint-clock).
//
// -slots 1 (the default) is the Phase 1 single-stream baseline: one sequence,
// and with one slot static and continuous admit identically.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/api"
	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/shim"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

func main() {
	var (
		engineKind = flag.String("engine", "shim", "engine backend: shim | mock")
		socket     = flag.String("socket", "/tmp/quanta.sock", "shim unix socket path (engine=shim)")
		paramsPath = flag.String("params", "internal/engine/costmodel/params.json", "cost model (engine=mock)")
		listen     = flag.String("listen", "127.0.0.1:8080", "HTTP listen address")
		maxTokens  = flag.Int("max-tokens", 256, "per-request generation cap (and the default)")
		maxContext = flag.Int("max-context", 2048, "engine n_ctx (the shim's -c), split evenly across slots")
		slots      = flag.Int("slots", 1, "concurrent sequences — must equal the shim's -q")
		policyName = flag.String("policy", "continuous", "admission policy: static | continuous")
	)
	flag.Parse()

	var policy sched.Policy
	switch *policyName {
	case "static":
		policy = sched.Static
	case "continuous":
		policy = sched.Continuous
	default:
		log.Fatalf("quantad: unknown -policy %q", *policyName)
	}
	if *slots < 1 || *maxContext / *slots < 1 {
		log.Fatalf("quantad: need -slots >= 1 and -max-context >= -slots")
	}
	slotCtx := *maxContext / *slots // what llama.cpp gives each sequence

	// The wiring point — and the ONLY difference between serving with a real
	// model and serving with a calibrated sleep(). Everything downstream of
	// engine.Backend cannot tell which one it got; that indistinguishability
	// is the proof this is a scheduler, not an AI program.
	var be engine.Backend
	switch *engineKind {
	case "shim":
		c, err := shim.Dial(*socket)
		if err != nil {
			log.Fatalf("quantad: %v (is the shim running?)", err)
		}
		if err := checkSlots(c, *slots); err != nil {
			log.Fatalf("quantad: %v", err)
		}
		be = c
	case "mock":
		p, err := costmodel.Load(*paramsPath)
		if err != nil {
			log.Fatalf("quantad: %v (run make calibrate)", err)
		}
		be = synthetic.New(clock.Real{}, p)
		log.Printf("quantad: MOCK engine — calibrated sleep(), no model loaded (fitted %s)", p.Meta.FittedAt)
	default:
		log.Fatalf("quantad: unknown -engine %q", *engineKind)
	}
	defer be.Close()

	s, err := sched.New(be, clock.Real{}, sched.Config{Slots: *slots, Policy: policy, SlotCtx: slotCtx})
	if err != nil {
		log.Fatalf("quantad: %v", err)
	}
	drv := api.NewDriver(s, func(err error) { log.Printf("quantad: driver: %v", err) })
	go drv.Run(context.Background())

	reg := metrics.NewRegistry()
	srv := api.New(be, drv, reg, time.Now, api.Config{MaxTokens: *maxTokens, SlotCtx: slotCtx})

	log.Printf("quantad: engine=%s policy=%s slots=%d slot_ctx=%d, serving http://%s",
		*engineKind, policy, *slots, slotCtx, *listen)
	log.Fatal(http.ListenAndServe(*listen, srv.Routes()))
}

// checkSlots makes -slots and the shim's -q agree EXACTLY, at startup. Too many
// slots: seq ids the shim refuses, every admission into them fails. Too few:
// quantad computes SlotCtx from the wrong divisor, admits requests the shim's
// smaller per-seq share cannot hold, and they fail mid-generation — taking the
// whole batch with them. The shim refuses out-of-range seqs, so probing the
// last valid id and the first invalid one pins the count down.
func checkSlots(c *shim.Client, slots int) error {
	if _, err := c.Evict(engine.SeqID(slots-1), 0, -1); err != nil {
		return fmt.Errorf("shim rejects seq %d: start it with -q %d to match -slots (%w)", slots-1, slots, err)
	}
	_, err := c.Evict(engine.SeqID(slots), 0, -1)
	var op *shim.OpError
	if err == nil {
		return fmt.Errorf("shim accepts seq %d: it has more than -slots %d sequences; match its -q", slots, slots)
	}
	if !errors.As(err, &op) {
		return err // transport failure, not an answer
	}
	return nil
}
