package api

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
	"github.com/abhiEENgituser/Quanta/internal/metrics"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

// fakeBackend scripts exact token bytes — the Backend seam means the whole API
// layer is testable with no shim, no socket and no model. Single slot only:
// every token it returns belongs to seq 0.
type fakeBackend struct {
	pieces  [][]byte // Step returns these in order; last one has Finished=true
	step    int
	evicts  int
	prefill int
}

func (f *fakeBackend) Tokenize(text string, _ bool) ([]int32, error) {
	return make([]int32, 5), nil
}
func (f *fakeBackend) Prefill(engine.SeqID, []int32, int32) error {
	f.prefill++
	return nil
}
func (f *fakeBackend) Step([]engine.SeqID) (engine.StepResult, error) {
	p := f.pieces[f.step]
	fin := f.step == len(f.pieces)-1
	f.step++
	return engine.StepResult{Tokens: []engine.Token{
		{Seq: 0, ID: int32(f.step), Piece: p, Finished: fin},
	}}, nil
}
func (f *fakeBackend) Evict(engine.SeqID, int32, int32) (bool, error) {
	f.evicts++
	return true, nil
}
func (f *fakeBackend) PosRange(engine.SeqID) (int32, int32, error)  { return 0, 4, nil }
func (f *fakeBackend) Fork(engine.SeqID, engine.SeqID, int32) error { return nil }
func (f *fakeBackend) Close() error                                 { return nil }

// newServer wires what quantad wires — scheduler, driver goroutine, server —
// so these tests exercise the real concurrency, under -race.
func newServer(t *testing.T, be engine.Backend, slots int, cfg Config) (*Server, *metrics.Registry) {
	t.Helper()
	// A pool of slots × SeqCap: these tests are about the per-request cap, so
	// the pool must never be the tighter limit.
	s, err := sched.New(be, clock.Real{}, sched.Config{Slots: slots, Policy: sched.Continuous,
		BlockSize: 1, Blocks: slots * cfg.SeqCap, SeqCap: cfg.SeqCap})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	drv := NewDriver(s, nil)
	go drv.Run(ctx)
	reg := metrics.NewRegistry()
	return New(be, drv, reg, clock.Real{}.Now, cfg), reg
}

type result struct {
	code   int
	text   string
	finish string
	tokens int
}

// Errorf, not Fatalf: this also runs on non-test goroutines (concurrent test).
func generate(t *testing.T, srv *Server, body string) result {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/generate", strings.NewReader(body)))
	res := result{code: rec.Code}
	if rec.Code != 200 {
		return res
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("content-type = %q, want text/event-stream", ct)
		return res
	}
	var text strings.Builder
	sc := bufio.NewScanner(rec.Body)
	for sc.Scan() {
		l, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if strings.Contains(l, `�`) {
			t.Errorf("replacement char leaked — a fragment was emitted: %s", l)
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(l), &m); err != nil {
			t.Errorf("not json: %s", l)
			continue
		}
		if s, ok := m["text"].(string); ok {
			text.WriteString(s)
		}
		if fr, ok := m["finish_reason"].(string); ok {
			res.finish, res.tokens = fr, int(m["tokens"].(float64))
		}
	}
	res.text = text.String()
	return res
}

// The golden UTF-8 case: "東" is 3 bytes (0xE6 0x9D 0xB1) split across two
// tokens. The stream must never emit the fragment — text arrives only once the
// rune is complete.
func TestSplitRuneAssembledAcrossTokens(t *testing.T) {
	be := &fakeBackend{pieces: [][]byte{
		[]byte("Tokyo: "),
		{0xE6, 0x9D},          // first 2 bytes of 東 — must NOT be emitted alone
		{0xB1, ' ', 'o', 'k'}, // completes 東, then " ok"
	}}
	srv, _ := newServer(t, be, 1, Config{MaxTokens: 64, SeqCap: 2048})

	res := generate(t, srv, `{"prompt":"hi"}`)
	if res.text != "Tokyo: 東 ok" {
		t.Fatalf("assembled text = %q, want %q", res.text, "Tokyo: 東 ok")
	}
	if res.finish != "stop" || res.tokens != 3 {
		t.Fatalf("finish=%q tokens=%d, want stop/3", res.finish, res.tokens)
	}
}

func TestMetricsRecordedPerRequest(t *testing.T) {
	be := &fakeBackend{pieces: [][]byte{[]byte("a"), []byte("b"), []byte("c")}}
	srv, reg := newServer(t, be, 1, Config{MaxTokens: 64, SeqCap: 2048})

	generate(t, srv, `{"prompt":"hi"}`)
	snap := reg.Snapshot()

	if n := snap[metrics.HistTTFT].Count; n != 1 {
		t.Errorf("ttft count = %d, want 1", n)
	}
	if n := snap[metrics.HistITL].Count; n != 2 {
		t.Errorf("itl count = %d, want 2 (3 tokens -> 2 gaps)", n)
	}
	if n := snap[metrics.HistQueueWait].Count; n != 1 {
		t.Errorf("queue_wait count = %d, want 1", n)
	}
	// Sequence hygiene, now the scheduler's job: evict before prefill (stale
	// state) and after (free memory) — a leak here is leaked KV.
	if be.evicts != 2 || be.prefill != 1 {
		t.Errorf("evicts=%d prefill=%d, want 2/1", be.evicts, be.prefill)
	}
}

// /v1/sched is the driver's published copy of the scheduler's state. The
// response can beat the publish (OnDone fires inside the tick, the copy is
// taken after it), so the test waits for the tick to land.
func TestSchedStatsPublishedByDriver(t *testing.T) {
	be := &fakeBackend{pieces: [][]byte{[]byte("a"), []byte("b"), []byte("c")}}
	srv, _ := newServer(t, be, 1, Config{MaxTokens: 64, SeqCap: 2048})
	generate(t, srv, `{"prompt":"hi"}`)

	var st SchedStats
	for i := 0; i < 100; i++ {
		rec := httptest.NewRecorder()
		srv.Routes().ServeHTTP(rec, httptest.NewRequest("GET", "/v1/sched", nil))
		if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
			t.Fatalf("/v1/sched is not json: %v: %s", err, rec.Body)
		}
		if st.Active == 0 && st.Occupancy.Seconds > 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if st.Active != 0 || st.Queued != 0 || st.KV.Used != 0 || st.Occupancy.Seconds <= 0 || st.Occupancy.Active <= 0 {
		t.Fatalf("after one finished request: %+v — want nothing held, and its time integrated", st)
	}
}

// Omitted max_tokens means "as much as fits": 10-slot, 5-token prompt -> 5,
// not the 64 cap. The scripted backend has 8 tokens; only 5 may be produced.
func TestOmittedMaxTokensFitsTheSlot(t *testing.T) {
	be := &fakeBackend{pieces: [][]byte{
		[]byte("1"), []byte("2"), []byte("3"), []byte("4"),
		[]byte("5"), []byte("6"), []byte("7"), []byte("8"),
	}}
	srv, _ := newServer(t, be, 1, Config{MaxTokens: 64, SeqCap: 10})

	res := generate(t, srv, `{"prompt":"hi"}`)
	if res.code != 200 || res.finish != "length" || res.tokens != 5 {
		t.Fatalf("got %+v, want 200 length/5", res)
	}
}

// An explicit max_tokens is honoured exactly or rejected — never silently
// changed — and a rejection costs no engine work.
func TestExplicitMaxTokensRejected(t *testing.T) {
	cases := map[string]string{
		"above server cap":    `{"prompt":"hi","max_tokens":65}`,
		"zero":                `{"prompt":"hi","max_tokens":0}`,
		"exceeds the slot":    `{"prompt":"hi","max_tokens":56}`, // 5 + 56 > 60
		"exactly fits: valid": `{"prompt":"hi","max_tokens":55}`,
	}
	for name, body := range cases {
		be := &fakeBackend{pieces: [][]byte{[]byte("x")}}
		srv, _ := newServer(t, be, 1, Config{MaxTokens: 64, SeqCap: 60})
		res := generate(t, srv, body)

		want := 400
		if strings.HasSuffix(name, "valid") {
			want = 200
		}
		if res.code != want {
			t.Errorf("%s: status %d, want %d", name, res.code, want)
		}
		if want == 400 && be.prefill != 0 {
			t.Errorf("%s: prefill ran despite rejection — admission must precede memory commitment", name)
		}
	}
}

// Small round numbers for the synthetic backend on the REAL clock: tests stay
// fast while still running on real time.
func fastParams() costmodel.Params {
	var p costmodel.Params
	p.Prefill = costmodel.Line{InterceptUS: 5_000, N: 6, R2: 1}
	p.Step = costmodel.Line{InterceptUS: 2_000, N: 100, R2: 1}
	p.StepBatch = costmodel.Line{InterceptUS: 2_000, SlopeUS: 1_000, N: 18, R2: 1}
	p.BatchRefCtx = 4
	return p
}

// batchSpy records the widest Step it sees: the evidence that concurrent HTTP
// requests really shared ONE batched decode, not just took turns.
type batchSpy struct {
	engine.Backend
	widest atomic.Int32
}

func (b *batchSpy) Step(active []engine.SeqID) (engine.StepResult, error) {
	if n := int32(len(active)); n > b.widest.Load() {
		b.widest.Store(n)
	}
	return b.Backend.Step(active)
}

// The point of this whole step: two clients at once, two slots, one batch.
// Under Phase 1's mutex the second request would have waited for the first.
func TestConcurrentRequestsShareABatch(t *testing.T) {
	be := &batchSpy{Backend: synthetic.New(clock.Real{}, fastParams())}
	srv, _ := newServer(t, be, 2, Config{MaxTokens: 64, SeqCap: 128})

	var wg sync.WaitGroup
	results := make([]result, 2)
	for i := range results {
		wg.Go(func() { results[i] = generate(t, srv, `{"prompt":"a b c d","max_tokens":30}`) })
	}
	wg.Wait()

	for i, res := range results {
		if res.code != 200 || res.finish != "length" || res.tokens != 30 {
			t.Errorf("request %d: %+v, want 200 length/30", i, res)
		}
	}
	if w := be.widest.Load(); w != 2 {
		t.Errorf("widest step = %d sequences, want 2 (requests never batched)", w)
	}
}

// firstWrite signals when the handler first writes to the stream.
type firstWrite struct {
	*httptest.ResponseRecorder
	once sync.Once
	ch   chan struct{}
}

func (f *firstWrite) Write(b []byte) (int, error) {
	n, err := f.ResponseRecorder.Write(b)
	f.once.Do(func() { close(f.ch) })
	return n, err
}

// A client that disconnects must free its slot, not keep generating into the
// void. One slot: a would hold it for ~10s (5000 steps); b gets it only if
// a's cancellation is noticed by the driver.
func TestDisconnectFreesSlot(t *testing.T) {
	be := synthetic.New(clock.Real{}, fastParams())
	srv, _ := newServer(t, be, 1, Config{MaxTokens: 5000, SeqCap: 8192})

	ctx, cancel := context.WithCancel(context.Background())
	w := &firstWrite{ResponseRecorder: httptest.NewRecorder(), ch: make(chan struct{})}
	req := httptest.NewRequest("POST", "/v1/generate", strings.NewReader(`{"prompt":"a","max_tokens":5000}`)).WithContext(ctx)
	aDone := make(chan struct{})
	go func() {
		srv.Routes().ServeHTTP(w, req)
		close(aDone)
	}()

	<-w.ch // a is streaming: it holds the only slot
	cancel()
	<-aDone

	start := time.Now()
	res := generate(t, srv, `{"prompt":"b","max_tokens":3}`)
	if res.code != 200 || res.finish != "length" || res.tokens != 3 {
		t.Fatalf("b: %+v, want 200 length/3", res)
	}
	if el := time.Since(start); el > 2*time.Second {
		t.Fatalf("b took %v — a's slot was not freed on disconnect", el)
	}
}
