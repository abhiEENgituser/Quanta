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
//
// KV accounting: -max-context tokens of pool, in -kv-block blocks. Against a
// shim, its info op is the authority on the cache's real shape: split (each
// sequence capped at n_ctx/-q) or unified (-U: one pool, any sequence may use
// any of it). The scheduler handles both; only the per-request cap differs.
package main

import (
	"context"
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
		maxContext = flag.Int("max-context", 2048, "KV pool in tokens — the shim's -c")
		kvBlock    = flag.Int("kv-block", 16, "tokens per KV block (accounting granularity)")
		slots      = flag.Int("slots", 1, "concurrent sequences — must equal the shim's -q")
		policyName = flag.String("policy", "continuous", "admission policy: static | continuous")
		memoryName = flag.String("memory", "reserve", "KV memory: reserve (worst case up front) | on-demand (grow, preempt by recompute)")
		watermark  = flag.Int("watermark", 0, "on-demand: blocks admission leaves free for the running batch to grow into")
		pfxCache   = flag.Bool("prefix-cache", false, "share KV for identical prompt prefixes (needs a unified shim, -U)")
		holders    = flag.Int("holders", 0, "spare sequences keeping finished prompts' prefixes cached; the shim needs -q slots+holders")
		verify     = flag.Bool("verify", false, "check KV bookkeeping against the engine every tick (one extra call per slot)")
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
	var memory sched.Memory
	switch *memoryName {
	case "reserve":
		memory = sched.Reserve
	case "on-demand":
		memory = sched.OnDemand
	default:
		log.Fatalf("quantad: unknown -memory %q", *memoryName)
	}
	if *slots < 1 || *kvBlock < 1 || *maxContext < *kvBlock {
		log.Fatalf("quantad: need -slots >= 1, -kv-block >= 1, -max-context >= -kv-block")
	}
	cfg := sched.Config{
		Slots: *slots, Policy: policy, Memory: memory, Watermark: *watermark, Verify: *verify,
		PrefixCache: *pfxCache, Holders: *holders,
		BlockSize: *kvBlock, Blocks: *maxContext / *kvBlock, // a partial last block is not promised
		SeqCap: *maxContext, // unified semantics; a split shim lowers it below
	}
	mode := "unified"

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
		info, err := checkEngine(c, *slots+*holders, *maxContext)
		if err != nil {
			log.Fatalf("quantad: %v", err)
		}
		cfg.SeqCap = info.NCtxSeq
		if !info.Unified {
			mode = "split"
			if *pfxCache {
				log.Fatalf("quantad: -prefix-cache needs a unified shim (-U): a cache hit is seq_cp")
			}
		}
		be = c
	case "mock":
		p, err := costmodel.Load(*paramsPath)
		if err != nil {
			log.Fatalf("quantad: %v (run make calibrate)", err)
		}
		// The mock serves with unified semantics (SeqCap = the whole pool), so
		// it must charge unified prices.
		if be, err = synthetic.NewUnified(clock.Real{}, p); err != nil {
			log.Fatalf("quantad: %v", err)
		}
		log.Printf("quantad: MOCK engine — calibrated sleep(), no model loaded (fitted %s)", p.Meta.FittedAt)
	default:
		log.Fatalf("quantad: unknown -engine %q", *engineKind)
	}
	defer be.Close()

	s, err := sched.New(be, clock.Real{}, cfg)
	if err != nil {
		log.Fatalf("quantad: %v", err)
	}
	drv := api.NewDriver(s, func(err error) { log.Printf("quantad: driver: %v", err) })
	go drv.Run(context.Background())

	reg := metrics.NewRegistry()
	srv := api.New(be, drv, reg, time.Now, api.Config{MaxTokens: *maxTokens, SeqCap: cfg.Capacity()})

	log.Printf("quantad: engine=%s policy=%s slots=%d kv=%s %dx%d seq_cap=%d memory=%s watermark=%d prefix_cache=%v holders=%d verify=%v, serving http://%s",
		*engineKind, policy, *slots, mode, cfg.Blocks, cfg.BlockSize, cfg.Capacity(), memory, *watermark, *pfxCache, *holders, *verify, *listen)
	log.Fatal(http.ListenAndServe(*listen, srv.Routes()))
}

// checkEngine makes quantad's view of the engine match the engine, at startup.
// -slots (+ -holders, the prefix cache's spare sequences) must equal the
// shim's -q EXACTLY: too many, and admissions into seq
// ids the shim refuses all fail; too few, and in a split cache the per-seq cap
// comes from the wrong divisor, so requests the shim cannot hold fail
// mid-generation, taking the whole batch with them. And the pool quantad
// accounts for must exist: promising memory llama.cpp does not have turns
// every admission decision into a guess.
func checkEngine(c *shim.Client, seqs, pool int) (shim.Info, error) {
	info, err := c.Info()
	if err != nil {
		return info, fmt.Errorf("shim info: %w (shim older than Phase 4? rebuild it)", err)
	}
	if info.NSeqMax != seqs {
		return info, fmt.Errorf("shim has %d sequences, -slots + -holders is %d: start it with -q %d", info.NSeqMax, seqs, seqs)
	}
	if info.NCtx < pool {
		return info, fmt.Errorf("shim n_ctx %d < -max-context %d: start it with -c %d", info.NCtx, pool, pool)
	}
	return info, nil
}
