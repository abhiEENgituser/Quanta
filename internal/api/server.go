// Package api is quantad's HTTP front door: POST a prompt, receive tokens as
// Server-Sent Events. Handlers run one goroutine per request, concurrently;
// the engine is owned by a single Driver goroutine running the scheduler. A
// handler's whole job is: validate, tokenize, hand the request to the driver,
// then turn the tokens it gets back into an SSE stream.
package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

type Config struct {
	// MaxTokens is the server's per-request generation cap, and the default
	// when the client does not say.
	MaxTokens int
	// SeqCap is the most KV one request may hold — the scheduler's
	// Config.Capacity(), the same number it rejects at. prompt + max_tokens
	// must fit inside it.
	SeqCap int
}

type Server struct {
	// be is used for Tokenize ONLY. Tokenize touches no KV and no logits, so it
	// is safe beside the driver (both backends serialise calls internally).
	// Every other engine call belongs to the driver.
	be  engine.Backend
	drv *Driver
	reg *metrics.Registry
	// now is injected by cmd/quantad. This package never reads the clock
	// directly (lint-clock).
	now func() time.Time
	cfg Config

	nextID atomic.Uint64
}

func New(be engine.Backend, drv *Driver, reg *metrics.Registry, now func() time.Time, cfg Config) *Server {
	return &Server{be: be, drv: drv, reg: reg, now: now, cfg: cfg}
}

func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/generate", s.handleGenerate)
	mux.HandleFunc("GET /v1/metrics", s.handleMetrics)
	mux.HandleFunc("GET /v1/sched", s.handleSched)
	return mux
}

type generateRequest struct {
	Prompt string `json:"prompt"`
	// Pointer, so "omitted" and "0" are different: omitted means "server
	// default"; an explicit value is honoured exactly or rejected — never
	// silently changed.
	MaxTokens *int `json:"max_tokens"`
}

// event is what the driver goroutine sends back to the handler goroutine.
type event struct {
	piece []byte
	done  string // non-empty: finish reason, and the last event
}

// sse writes one Server-Sent Event and flushes it to the wire immediately.
// Without the flush, Go buffers ~4KB of response — hundreds of tokens — and
// the client sees bursts at buffer boundaries instead of a stream. That would
// not just look wrong: it would make the ITL histogram measure buffer
// mechanics rather than generation.
func sse(w http.ResponseWriter, f http.Flusher, event string, payload any) {
	data, _ := json.Marshal(payload)
	if event != "" {
		fmt.Fprintf(w, "event: %s\n", event)
	}
	fmt.Fprintf(w, "data: %s\n\n", data)
	f.Flush()
}

func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	arrival := s.now() // before any queueing — that is the definition of arrival

	var req generateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request body: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.Prompt == "" {
		http.Error(w, "prompt must not be empty", http.StatusBadRequest)
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	toks, err := s.be.Tokenize(req.Prompt, true)
	if err != nil {
		http.Error(w, "tokenize: "+err.Error(), http.StatusBadGateway)
		return
	}

	// max_tokens: the KV a request reserves is prompt + max_tokens, so this
	// number is an admission decision, not a formatting detail.
	room := s.cfg.SeqCap - len(toks)
	if room < 1 {
		http.Error(w, fmt.Sprintf("prompt (%d tokens) leaves no room in KV capacity (%d)", len(toks), s.cfg.SeqCap),
			http.StatusBadRequest)
		return
	}
	var maxTokens int
	if req.MaxTokens == nil {
		maxTokens = min(s.cfg.MaxTokens, room) // default: as much as fits, up to the cap
	} else {
		maxTokens = *req.MaxTokens
		if maxTokens < 1 || maxTokens > s.cfg.MaxTokens {
			http.Error(w, fmt.Sprintf("max_tokens must be in [1, %d], got %d", s.cfg.MaxTokens, maxTokens),
				http.StatusBadRequest)
			return
		}
	}
	if maxTokens > room {
		http.Error(w, fmt.Sprintf("prompt (%d tokens) + max_tokens (%d) exceeds KV capacity (%d)",
			len(toks), maxTokens, s.cfg.SeqCap), http.StatusBadRequest)
		return
	}

	// The handoff. Buffered to exactly every event this request can produce
	// (MaxTokens tokens + one done), so the driver's callbacks can never block:
	// a slow client slows only its own goroutine, never the batch.
	events := make(chan event, maxTokens+1)
	ctx := r.Context()
	sr := &sched.Request{
		ID:        fmt.Sprintf("r%d", s.nextID.Add(1)),
		Tokens:    toks,
		MaxTokens: maxTokens,
		M:         metrics.NewRequest(s.reg, arrival),
		OnToken:   func(t engine.Token) { events <- event{piece: t.Piece} },
		OnDone:    func(reason string) { events <- event{done: reason} },
		// ctx.Err is safe from any goroutine: the driver polls it each tick,
		// so a disconnected client frees its slot within one step.
		Cancelled: func() bool { return ctx.Err() != nil },
	}
	if err := s.drv.Submit(ctx, sr); err != nil {
		return // client gone before the handoff
	}

	// Headers wait for the first event: an engine failure before any token can
	// still be an honest HTTP error. Once committed, failures travel as an
	// "error" event instead.
	started := false
	start := func() {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		started = true
	}

	var asm utf8Assembler
	produced := 0
	for {
		select {
		case <-ctx.Done():
			return // the driver notices via Cancelled and frees the slot
		case ev := <-events:
			if ev.done == "" {
				if !started {
					start()
				}
				produced++
				if text := asm.Push(ev.piece); text != "" {
					sse(w, flusher, "", map[string]string{"text": text})
				}
				continue
			}
			if !started {
				if ev.done == "error" {
					http.Error(w, "engine error before first token", http.StatusBadGateway)
					return
				}
				start()
			}
			if tail := asm.Flush(); tail != "" {
				sse(w, flusher, "", map[string]string{"text": tail})
			}
			if ev.done == "error" {
				sse(w, flusher, "error", map[string]string{"error": "engine error during generation"})
			}
			sse(w, flusher, "done", map[string]any{
				"tokens":        produced,
				"prompt_tokens": len(toks),
				"finish_reason": ev.done,
			})
			return
		}
	}
}

func (s *Server) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	// Quantiles marshal with time.Duration fields as integer nanoseconds —
	// exact, and trivial for the bench harness to parse.
	_ = json.NewEncoder(w).Encode(s.reg.Snapshot())
}

// handleSched is the scheduler's side of a run: memory held, preemptions, the
// recompute they cost. As of the last tick — the driver publishes it.
func (s *Server) handleSched(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(s.drv.Stats())
}
