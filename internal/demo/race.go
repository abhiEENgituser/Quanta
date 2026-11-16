// Package demo runs the live race behind the demo page: one workload, served
// twice on the same engine. The naive setup goes first, then Quanta. Every
// token's arrival is recorded, so the browser can replay both on one clock.
//
// The two sides never overlap. Each has the machine to itself, so every time
// in the race is a real time, not one shared between the two.
package demo

import (
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/sched"
)

// The demo engine's shape. The shim must match it: -q Seqs, -c Ctx, -U.
const (
	Ctx       = 2048 // KV pool in tokens (the shim's -c)
	Slots     = 8    // most users in one Quanta batch
	Holders   = 4    // spare sequences that keep finished prompts cached
	Seqs      = Slots + Holders
	MaxTokens = 96 // answer cap, the same for every user on both sides

	blockSize = 16
)

// Naive is what a simple server does: one request at a time, the whole prompt
// prefilled every time, and nothing reused between requests.
func Naive(verify bool) sched.Config {
	return sched.Config{
		Slots: 1, Policy: sched.Static, Memory: sched.Reserve,
		BlockSize: blockSize, Blocks: Ctx / blockSize, SeqCap: Ctx,
		Verify: verify,
	}
}

// Quanta is this project: continuous batching over one shared KV pool, memory
// granted on demand, and the prefix cache with its holders.
func Quanta(verify bool) sched.Config {
	return sched.Config{
		Slots: Slots, Policy: sched.Continuous, Memory: sched.OnDemand, Watermark: 2,
		PrefixCache: true, Holders: Holders,
		BlockSize: blockSize, Blocks: Ctx / blockSize, SeqCap: Ctx,
		Verify: verify,
	}
}

// Tok is one generated token and when the user saw it. Text is whatever whole
// characters the token completed. It can be empty: a token can hold only part
// of a multi-byte character.
type Tok struct {
	Ms   float64 `json:"ms"`
	Text string  `json:"text"`
}

// User is one request's trace on one side.
type User struct {
	Prompt  int     `json:"prompt_tokens"`
	FirstMs float64 `json:"first_ms"` // time to first token
	DoneMs  float64 `json:"done_ms"`
	Finish  string  `json:"finish"` // "stop" (end of text) | "length" (hit the cap)
	Tokens  int     `json:"tokens"`
	Stream  []Tok   `json:"stream"` // one entry per token, in order

	ids []int32 // token ids, for the answer check; not sent to the page
}

// Side is one serving setup's run over the whole workload.
type Side struct {
	Name    string           `json:"name"`
	WallMs  float64          `json:"wall_ms"` // first arrival to last answer
	Users   []User           `json:"users"`
	Prefix  sched.Prefix     `json:"prefix"`
	Preempt sched.Preemption `json:"preemption"`
}

// RunSide runs every prompt, all arriving at once, on one scheduler config.
// It empties the engine first, so this side starts cold: nothing cached by the
// side before it, and nothing for the cache to hit on that this side did not
// write itself.
//
// ctx ends the run between ticks: a closed tab must not keep the engine busy
// for a minute. Stopping leaves sequences in the engine; the next RunSide
// empties it, so nothing needs cleaning up here.
func RunSide(ctx context.Context, name string, be engine.Backend, clk clock.Clock, cfg sched.Config, prompts [][]int32) (Side, error) {
	if err := emptyEngine(be); err != nil {
		return Side{}, fmt.Errorf("%s: clear engine: %w", name, err)
	}
	s, err := sched.New(be, clk, cfg)
	if err != nil {
		return Side{}, fmt.Errorf("%s: %w", name, err)
	}

	side := Side{Name: name, Users: make([]User, len(prompts))}
	partial := make([][]byte, len(prompts)) // bytes of a character not yet complete
	t0 := clk.Now()
	ms := func() float64 { return float64(clk.Now().Sub(t0)) / float64(time.Millisecond) }

	for i, p := range prompts {
		u := &side.Users[i]
		u.Prompt = len(p)
		// The callbacks run inside Tick, on this goroutine, so no locking is
		// needed. They must not block: they only append to the trace.
		err := s.Submit(&sched.Request{
			ID:        fmt.Sprintf("u%d", i),
			Tokens:    p,
			MaxTokens: MaxTokens,
			OnToken: func(tok engine.Token) {
				now := ms()
				if len(u.ids) == 0 {
					u.FirstMs = now
				}
				u.ids = append(u.ids, tok.ID)
				if tok.Finished {
					// End of text: counted, but not part of the answer. The engine still
					// sends its piece ("<|im_end|>"), so leave the piece out.
					u.Stream = append(u.Stream, Tok{Ms: now})
					return
				}
				partial[i] = append(partial[i], tok.Piece...)
				n := wholeChars(partial[i])
				u.Stream = append(u.Stream, Tok{Ms: now, Text: string(partial[i][:n])})
				partial[i] = partial[i][n:]
			},
			OnDone: func(reason string) {
				if len(partial[i]) > 0 { // stopped mid-character: show what there is
					u.Stream = append(u.Stream, Tok{Ms: ms(), Text: strings.ToValidUTF8(string(partial[i]), "�")})
					partial[i] = nil
				}
				u.DoneMs = ms()
				u.Tokens = len(u.ids)
				u.Finish = reason
			},
		})
		if err != nil {
			return Side{}, fmt.Errorf("%s: user %d: %w", name, i, err)
		}
	}

	stalled := 0
	for s.QueueDepth() > 0 || s.ActiveCount() > 0 {
		if err := ctx.Err(); err != nil {
			return Side{}, fmt.Errorf("%s: %w", name, err)
		}
		if _, err := s.Tick(); err != nil {
			return Side{}, fmt.Errorf("%s: %w", name, err)
		}
		// Submit already checked that every request fits an empty pool. A queue
		// that stays put while nothing runs means admission is stuck, not busy.
		if s.ActiveCount() == 0 && s.QueueDepth() > 0 {
			if stalled++; stalled > 100 {
				return Side{}, fmt.Errorf("%s: %d requests queued, none admitted", name, s.QueueDepth())
			}
		} else {
			stalled = 0
		}
	}
	side.WallMs = ms()
	side.Prefix = s.Prefix()
	side.Preempt = s.Preemption()
	return side, nil
}

// Result is one race: both setups over the same prompts.
type Result struct {
	Naive  Side  `json:"naive"`
	Quanta Side  `json:"quanta"`
	Check  Check `json:"check"`
}

// Race runs the naive setup, then Quanta, on one engine.
func Race(ctx context.Context, be engine.Backend, clk clock.Clock, prompts [][]int32, verify bool) (Result, error) {
	naive, err := RunSide(ctx, "naive", be, clk, Naive(verify), prompts)
	if err != nil {
		return Result{}, err
	}
	quanta, err := RunSide(ctx, "quanta", be, clk, Quanta(verify), prompts)
	if err != nil {
		return Result{}, err
	}
	return Result{Naive: naive, Quanta: quanta, Check: Compare(naive, quanta)}, nil
}

// Divergence marks a user whose two answers differ, and where.
type Divergence struct {
	User  int `json:"user"`
	Token int `json:"token"` // first token index that differs, or where one answer ends
}

// Check is the answer-identity test: did both setups produce the same tokens?
type Check struct {
	Users   int          `json:"users"`
	Same    int          `json:"same"`
	Diverge []Divergence `json:"diverge,omitempty"`
}

// Compare counts users whose token ids match exactly on both sides. The two
// sides must have run the same prompts, in the same order.
func Compare(a, b Side) Check {
	c := Check{Users: len(a.Users)}
	for i := range a.Users {
		x, y := a.Users[i].ids, b.Users[i].ids
		k := 0
		for k < len(x) && k < len(y) && x[k] == y[k] {
			k++
		}
		if k == len(x) && k == len(y) {
			c.Same++
		} else {
			c.Diverge = append(c.Diverge, Divergence{User: i, Token: k})
		}
	}
	return c
}

// Prompts builds one prompt per user: the template's system turn, then one
// question. Questions cycle if there are fewer than users.
//
// share=false starts every system turn differently, so no two prompts agree
// from the first token and nothing is shared: the same template with the
// cache's advantage taken away. The result also counts the tokens in the
// shared system turn, which is what a share could save.
func Prompts(be engine.Backend, system string, questions []string, users int, share bool) ([][]int32, int, error) {
	if users < 1 || len(questions) == 0 {
		return nil, 0, fmt.Errorf("need at least one user and one question")
	}
	shared := 0
	if share && system != "" {
		toks, err := be.Tokenize(systemTurn(system), true)
		if err != nil {
			return nil, 0, err
		}
		shared = len(toks)
	}
	prompts := make([][]int32, users)
	for i := range prompts {
		sys := system
		if !share && system != "" {
			sys = fmt.Sprintf("Session %d. %s", i+1, system)
		}
		toks, err := be.Tokenize(ChatPrompt(sys, questions[i%len(questions)]), true)
		if err != nil {
			return nil, 0, err
		}
		prompts[i] = toks
	}
	return prompts, shared, nil
}

// systemTurn is the system part of Qwen2.5's chat format.
func systemTurn(system string) string {
	return "<|im_start|>system\n" + system + "<|im_end|>\n"
}

// ChatPrompt wraps one user turn in the chat format Qwen2.5-Instruct was tuned
// on. Without it an Instruct model continues the text instead of answering.
// An empty system turn is left out entirely, so nothing is shared. That is
// the honest trivia case. (Qwen's template would insert a default system turn
// here; leaving it out changes the model's instructions a little, and that is
// the price of having nothing shared.)
func ChatPrompt(system, user string) string {
	s := ""
	if system != "" {
		s = systemTurn(system)
	}
	return s + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
}

// emptyEngine drops every sequence the engine holds.
func emptyEngine(be engine.Backend) error {
	for seq := 0; seq < Seqs; seq++ {
		if _, err := be.Evict(engine.SeqID(seq), -1, -1); err != nil {
			return err
		}
	}
	return nil
}

// wholeChars returns how many leading bytes of b form complete UTF-8
// characters. The tail, if it is an unfinished character, waits for its next
// token, so the page never shows a broken character.
func wholeChars(b []byte) int {
	for i := len(b) - 1; i >= 0 && i >= len(b)-utf8.UTFMax; i-- {
		if b[i]&0xC0 != 0x80 { // a lead byte or ASCII: the last character starts here
			if utf8.FullRune(b[i:]) {
				return len(b)
			}
			return i
		}
	}
	return len(b)
}
