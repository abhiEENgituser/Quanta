// Command quanta-demo serves the demo page (web/), runs the live race on the
// real model, and runs the simulator for the page's sliders.
//
// Start the shim first, with the sequences and pool the race needs. No -E: that
// flag ignores end-of-text, and answers would never stop.
//
//	./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -s /tmp/quanta-demo.sock -t 3 -q 12 -c 2048 -U
//
// Build the page once (cd web && npm install && npm run build), then run
// ./bench/bin/quanta-demo and open http://127.0.0.1:8090. The race makes its
// timings real only on a quiet machine: see bench/configs for the discipline
// (performance governor, AC power, nothing else running).
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/demo"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/shim"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

type server struct {
	be     engine.Backend
	clk    clock.Clock
	verify bool

	// The simulator is quanta-sim run as a program: the page's sliders ask for
	// a few of its runs, each about a tenth of a second.
	simBin string // empty when the binary is missing: the simulator panel is off
	params string // the cost model quanta-sim reads

	// One thing at a time: a race needs the whole machine for its timings to
	// mean anything, so a simulator run, which also burns CPU, waits its turn
	// instead of overlapping one. A one-slot semaphore, not a mutex, so a
	// waiter can give up when its client goes away.
	engine chan struct{}
}

// busyWait is how long a request waits for the engine before giving up. Long
// enough for a simulator run (a fraction of a second) to finish, far shorter
// than a race: a slider dragged during a race is told so quickly.
const busyWait = 3 * time.Second

// acquire takes the engine, waiting up to busyWait. It returns false if the
// wait ran out or the caller went away; check ctx.Err() to tell which.
func (s *server) acquire(ctx context.Context) bool {
	t := time.NewTimer(busyWait)
	defer t.Stop()
	select {
	case s.engine <- struct{}{}:
		return true
	case <-t.C:
		return false
	case <-ctx.Done():
		return false
	}
}

func (s *server) release() { <-s.engine }

// raceRequest is what the page sends: the prompt the user edited (or picked
// from a template), how many users, and whether they share the system turn.
type raceRequest struct {
	System      string   `json:"system"`
	Questions   []string `json:"questions"`
	Users       int      `json:"users"`
	ShareSystem bool     `json:"share_system"`
}

// raceResponse is the race, plus two numbers the page shows next to it.
type raceResponse struct {
	demo.Result
	SharedTokens int `json:"shared_tokens"`
	MaxTokens    int `json:"max_tokens"`
}

func main() {
	socket := flag.String("socket", "/tmp/quanta-demo.sock", "shim unix socket")
	listen := flag.String("listen", "127.0.0.1:8090", "HTTP listen address")
	webDir := flag.String("web", "web/dist", "the built page (cd web && npm run build)")
	simBin := flag.String("sim", "bench/bin/quanta-sim", "quanta-sim binary, for the simulator panel")
	params := flag.String("params", "internal/engine/costmodel/params.json", "cost model quanta-sim reads")
	verify := flag.Bool("verify", false, "check KV bookkeeping against the engine on every tick, both sides. Off by default: it adds socket calls per tick, and the Quanta side (with its cache holders) pays more of them, so the timings would include bookkeeping a production server would not run")
	flag.Parse()

	c, err := shim.Dial(*socket)
	if err != nil {
		log.Fatalf("quanta-demo: %v (is the shim running?)", err)
	}
	defer c.Close()
	info, err := c.Info()
	if err != nil {
		log.Fatalf("quanta-demo: shim info: %v", err)
	}
	if !info.Unified {
		log.Fatalf("quanta-demo: the shim must run unified (-U): the prefix cache needs seq_cp")
	}
	if info.NSeqMax < demo.Seqs {
		log.Fatalf("quanta-demo: shim has %d sequences, the demo needs %d: start it with -q %d", info.NSeqMax, demo.Seqs, demo.Seqs)
	}
	if info.NCtx < demo.Ctx {
		log.Fatalf("quanta-demo: shim n_ctx %d < %d: start it with -c %d", info.NCtx, demo.Ctx, demo.Ctx)
	}

	srv := &server{be: c, clk: clock.Real{}, verify: *verify, params: *params, engine: make(chan struct{}, 1)}
	if _, err := os.Stat(*simBin); err == nil {
		srv.simBin = *simBin
	} else {
		log.Printf("quanta-demo: %s not found: the simulator panel is off (go build -o %s ./cmd/quanta-sim)", *simBin, *simBin)
	}
	if _, err := os.Stat(*webDir); err != nil {
		log.Printf("quanta-demo: %s not found: build the page first (cd web && npm install && npm run build)", *webDir)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", srv.handleHealth)
	mux.HandleFunc("POST /api/race", srv.handleRace)
	mux.HandleFunc("POST /api/sim", srv.handleSim)
	mux.Handle("GET /", http.FileServer(http.Dir(*webDir)))

	log.Printf("quanta-demo: shim ok (%d sequences, n_ctx %d, unified); serving http://%s", info.NSeqMax, info.NCtx, *listen)
	log.Fatal(http.ListenAndServe(*listen, mux))
}

// handleHealth tells the page what this server can do. A page served without
// a backend (a static copy) gets no answer at all, and says so.
func (s *server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]bool{"race": true, "sim": s.simBin != ""})
}

// handleSim runs the four waterfall stages for the page's sliders.
func (s *server) handleSim(w http.ResponseWriter, r *http.Request) {
	if s.simBin == "" {
		http.Error(w, "the simulator is not available on this server", http.StatusServiceUnavailable)
		return
	}
	var p demo.SimParams
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<12)).Decode(&p); err != nil {
		http.Error(w, "bad request body: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := p.Validate(); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	// The page aborts a slider's request when the next one follows it, so the
	// new request often arrives while the old run is still unwinding. Waiting
	// (not failing) is what makes dragging a slider quiet.
	if !s.acquire(r.Context()) {
		if r.Context().Err() == nil {
			http.Error(w, "busy: a race is running", http.StatusConflict)
		}
		return
	}
	defer s.release()

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	stages, err := demo.RunSim(ctx, s.simBin, s.params, p)
	if err != nil {
		if r.Context().Err() != nil {
			return // the page moved on; nobody is waiting for this answer
		}
		log.Printf("quanta-demo: sim failed: %v", err)
		http.Error(w, "simulation failed: "+err.Error(), http.StatusBadGateway)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"seed": demo.SimSeed, "requests": demo.SimRequests, "stages": stages})
}

func (s *server) handleRace(w http.ResponseWriter, r *http.Request) {
	var req raceRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&req); err != nil {
		http.Error(w, "bad request body: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.Users < 1 || req.Users > demo.Slots {
		http.Error(w, fmt.Sprintf("users must be in [1, %d], got %d", demo.Slots, req.Users), http.StatusBadRequest)
		return
	}
	if len(req.Questions) == 0 {
		http.Error(w, "need at least one question", http.StatusBadRequest)
		return
	}
	// Waits briefly: a simulator run in flight (the page fires one on load)
	// should not make the first race click fail.
	if !s.acquire(r.Context()) {
		if r.Context().Err() == nil {
			http.Error(w, "busy: the engine is running something else", http.StatusConflict)
		}
		return
	}
	defer s.release()

	prompts, shared, err := demo.Prompts(s.be, req.System, req.Questions, req.Users, req.ShareSystem)
	if err != nil {
		http.Error(w, "tokenize: "+err.Error(), http.StatusBadGateway)
		return
	}
	// The request's context ends the race when the client goes away: a closed
	// or reloaded tab must not hold the engine for the rest of a minute-long run.
	res, err := demo.Race(r.Context(), s.be, s.clk, prompts, s.verify)
	if err != nil {
		if r.Context().Err() != nil {
			log.Printf("quanta-demo: race stopped: the client went away")
			return
		}
		log.Printf("quanta-demo: race failed: %v", err)
		code := http.StatusBadGateway
		if errors.Is(err, sched.ErrTooLong) {
			code = http.StatusBadRequest // the prompt is too long for the demo's pool
		}
		http.Error(w, "race failed: "+err.Error(), code)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(raceResponse{Result: res, SharedTokens: shared, MaxTokens: demo.MaxTokens})
}
