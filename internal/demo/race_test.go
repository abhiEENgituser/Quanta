package demo

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/clock"
	"github.com/abhiEENgituser/Quanta/internal/engine"
	"github.com/abhiEENgituser/Quanta/internal/engine/costmodel"
	"github.com/abhiEENgituser/Quanta/internal/engine/synthetic"
)

// synth is the synthetic engine on a virtual clock: deterministic, and every
// step costs what the calibrated model says, so the ordering below is exact.
func synth(t *testing.T) (*synthetic.Backend, *clock.Virtual) {
	t.Helper()
	p, err := costmodel.Load("../engine/costmodel/params.json")
	if err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual(time.Unix(0, 0))
	be, err := synthetic.NewUnified(clk, p)
	if err != nil {
		t.Fatal(err)
	}
	return be, clk
}

// sharedPrompts builds users prompts: the same shared ids, then unique ones.
// Explicit ids, not Tokenize: the synthetic tokenizer numbers words, so two
// different questions would look identical to the prefix cache.
func sharedPrompts(users, shared, unique int) [][]int32 {
	out := make([][]int32, users)
	for u := range out {
		p := make([]int32, 0, shared+unique)
		for k := 0; k < shared; k++ {
			p = append(p, int32(k))
		}
		for k := 0; k < unique; k++ {
			p = append(p, int32(100000+u*1000+k))
		}
		out[u] = p
	}
	return out
}

func TestRaceOrderAndSharing(t *testing.T) {
	be, clk := synth(t)
	prompts := sharedPrompts(6, 40, 10)

	r, err := Race(context.Background(), be, clk, prompts, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, side := range []Side{r.Naive, r.Quanta} {
		for i, u := range side.Users {
			if u.Finish != "length" || u.Tokens != MaxTokens {
				t.Fatalf("%s user %d: finish %q after %d tokens, want length after %d",
					side.Name, i, u.Finish, u.Tokens, MaxTokens)
			}
		}
	}

	// The synthetic model's token id is the position it lands at, which depends
	// only on prompt length. So a faithful serving setup gives the same tokens.
	if r.Check.Same != len(prompts) {
		t.Fatalf("answers differ on the synthetic engine: %+v", r.Check)
	}

	// One at a time: each naive user's first word comes after the previous user's last.
	for i := 1; i < len(r.Naive.Users); i++ {
		if r.Naive.Users[i].FirstMs < r.Naive.Users[i-1].DoneMs {
			t.Fatalf("naive user %d started at %.1f ms, before user %d finished at %.1f ms",
				i, r.Naive.Users[i].FirstMs, i-1, r.Naive.Users[i-1].DoneMs)
		}
	}

	// Shared prompt, so the cache must have been used; batching must finish sooner.
	if r.Quanta.Prefix.Hits == 0 || r.Quanta.Prefix.HitTokens == 0 {
		t.Fatalf("shared prompt but no cache hit: %+v", r.Quanta.Prefix)
	}
	if r.Quanta.WallMs >= r.Naive.WallMs {
		t.Fatalf("quanta %.1f ms, naive %.1f ms: quanta should finish first", r.Quanta.WallMs, r.Naive.WallMs)
	}
}

func TestRaceNoSharedPromptNoHits(t *testing.T) {
	be, clk := synth(t)
	// Unique from the first token: the honest trivia case. Nothing to reuse.
	prompts := sharedPrompts(4, 0, 50)
	r, err := Race(context.Background(), be, clk, prompts, true)
	if err != nil {
		t.Fatal(err)
	}
	if r.Quanta.Prefix.HitTokens != 0 {
		t.Fatalf("nothing shared, yet %d tokens came from cache", r.Quanta.Prefix.HitTokens)
	}
}

// eotBackend makes the engine end each answer the way the real model does:
// after n answer tokens, one end-of-text token, flagged Finished, whose piece is
// the marker text. The synthetic engine never ends a sequence by itself.
type eotBackend struct {
	engine.Backend
	n    int
	seen map[engine.SeqID]int
}

func (b eotBackend) Step(active []engine.SeqID) (engine.StepResult, error) {
	res, err := b.Backend.Step(active)
	if err != nil {
		return res, err
	}
	for i := range res.Tokens {
		tok := &res.Tokens[i]
		b.seen[tok.Seq]++
		if b.seen[tok.Seq] == b.n {
			tok.Finished = true
			tok.Piece = []byte("<|im_end|>")
			b.seen[tok.Seq] = 0 // the next request on this sequence starts over
		}
	}
	return res, nil
}

func TestEndOfTextIsNotShown(t *testing.T) {
	be, clk := synth(t)
	const answer = 5
	wrapped := eotBackend{Backend: be, n: answer, seen: map[engine.SeqID]int{}}

	side, err := RunSide(context.Background(), "naive", wrapped, clk, Naive(true), sharedPrompts(3, 0, 40))
	if err != nil {
		t.Fatal(err)
	}
	for i, u := range side.Users {
		if u.Finish != "stop" || u.Tokens != answer {
			t.Fatalf("user %d: finish %q after %d tokens, want stop after %d", i, u.Finish, u.Tokens, answer)
		}
		var text strings.Builder
		for _, k := range u.Stream {
			text.WriteString(k.Text)
		}
		if strings.Contains(text.String(), "<|im_end|>") {
			t.Fatalf("user %d shows the end-of-text marker: %q", i, text.String())
		}
	}
}

// A closed tab must stop the race: the engine is held for the whole run, and
// every other request is told "busy" until it ends.
func TestRaceStopsWhenCancelled(t *testing.T) {
	be, clk := synth(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := Race(ctx, be, clk, sharedPrompts(4, 40, 10), true)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("want context.Canceled, got %v", err)
	}
	// The engine is still usable afterwards. (A cancel before the first tick
	// leaves nothing in the engine, so this does not exercise the reset of a
	// run stopped midway; RunSide empties every sequence at its start.)
	if _, err := Race(context.Background(), be, clk, sharedPrompts(4, 40, 10), true); err != nil {
		t.Fatalf("race after a cancelled one: %v", err)
	}
}

func TestCompareFindsFirstDifference(t *testing.T) {
	a := Side{Users: []User{{ids: []int32{1, 2, 3}}, {ids: []int32{4, 5}}}}
	b := Side{Users: []User{{ids: []int32{1, 2, 9}}, {ids: []int32{4, 5}}}}
	if c := Compare(a, b); c.Same != 1 || len(c.Diverge) != 1 || c.Diverge[0] != (Divergence{User: 0, Token: 2}) {
		t.Fatalf("differs at token 2: got %+v", c)
	}

	// One answer ends early: that is a divergence too, at the point it ends.
	b = Side{Users: []User{{ids: []int32{1, 2, 3}}, {ids: []int32{4, 5, 6}}}}
	if c := Compare(a, b); c.Same != 1 || len(c.Diverge) != 1 || c.Diverge[0] != (Divergence{User: 1, Token: 2}) {
		t.Fatalf("one answer ends early: got %+v", c)
	}
}

func TestChatPrompt(t *testing.T) {
	got := ChatPrompt("Be brief.", "Hi?")
	want := "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("ChatPrompt:\n got %q\nwant %q", got, want)
	}
	if got := ChatPrompt("", "Hi?"); strings.Contains(got, "system") {
		t.Fatalf("empty system must leave the system turn out: %q", got)
	}
}

func TestPromptsSharedCount(t *testing.T) {
	be, _ := synth(t)
	qs := []string{"one question", "another question"}

	on, shared, err := Prompts(be, "You are a support bot for a camping store.", qs, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(on) != 3 || shared == 0 {
		t.Fatalf("share on: %d prompts, shared %d; want 3 prompts and a shared count", len(on), shared)
	}

	off, shared, err := Prompts(be, "You are a support bot for a camping store.", qs, 3, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(off) != 3 || shared != 0 {
		t.Fatalf("share off: %d prompts, shared %d; want 3 prompts and shared 0", len(off), shared)
	}
}

func TestWholeChars(t *testing.T) {
	euro := "€" // three bytes: E2 82 AC
	cases := []struct {
		in   string
		want int
	}{
		{"ab", 2},
		{euro, 3},
		// Half a character waits for its next token.
		{euro[:2], 0},
		{"a" + euro[:1], 1},
		{"a" + euro[:2], 1},
	}
	for _, c := range cases {
		if got := wholeChars([]byte(c.in)); got != c.want {
			t.Errorf("wholeChars(%q) = %d, want %d", c.in, got, c.want)
		}
	}
}
