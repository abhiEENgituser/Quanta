package shim

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/abhiEENgituser/Quanta/internal/engine"
)

// QUANTA_SOCK points the suite at a differently configured shim (the
// full-cache test needs a tiny unified one).
var sock = func() string {
	if s := os.Getenv("QUANTA_SOCK"); s != "" {
		return s
	}
	return "/tmp/quanta.sock"
}()

// The recorded greedy output for "The capital of France is" — same golden text
// probe.cpp produces and the Python suite verifies. Greedy sampling is
// deterministic: anything other than an exact match means the client corrupted
// something in transit.
const golden = " Paris. It is the largest city in Europe and the second largest in the world. It is also"

func dialOrSkip(t *testing.T) *Client {
	t.Helper()
	// Dial, don't Stat: a socket FILE outlives its process (a killed shim
	// never unlinks), so existence proves nothing about liveness. Any dial
	// failure means "no usable shim" and these integration tests skip.
	c, err := Dial(sock)
	if err != nil {
		t.Skipf("shim not reachable (%v) — start it: ./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -q 4", err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func reset(t *testing.T, c *Client, seq engine.SeqID) {
	t.Helper()
	if _, err := c.Evict(seq, 0, -1); err != nil {
		t.Fatalf("evict: %v", err)
	}
}

func TestGenerateMatchesProbe(t *testing.T) {
	c := dialOrSkip(t)
	reset(t, c, 0)

	toks, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	if len(toks) != 5 {
		t.Fatalf("expected 5 prompt tokens, got %d: %v", len(toks), toks)
	}

	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}

	// Accumulate raw bytes; decode once at the end. Per-token decoding would
	// corrupt any multi-byte character split across tokens.
	var out []byte
	for i := 0; i < 20; i++ {
		res, err := c.Step([]engine.SeqID{0})
		if err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		if len(res.Tokens) != 1 {
			t.Fatalf("step %d: expected 1 token, got %d", i, len(res.Tokens))
		}
		out = append(out, res.Tokens[0].Piece...)
		if res.Tokens[0].Finished {
			break
		}
	}

	if string(out) != golden {
		t.Fatalf("output diverged from probe:\n got: %q\nwant: %q", out, golden)
	}
}

func TestPosRangeReflectsPrefill(t *testing.T) {
	c := dialOrSkip(t)
	reset(t, c, 0)

	toks, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}

	min, max, err := c.PosRange(0)
	if err != nil {
		t.Fatalf("pos_range: %v", err)
	}
	if min != 0 || max != int32(len(toks))-1 {
		t.Fatalf("pos_range = [%d,%d], want [0,%d]", min, max, len(toks)-1)
	}
}

func TestStepWithoutPrefillIsOpError(t *testing.T) {
	c := dialOrSkip(t)
	// Seq 3 is in range for -q 4 but never prefilled by any test. (Seq 9 would
	// be rejected as out of range — see the next test.)
	reset(t, c, 3)

	_, err := c.Step([]engine.SeqID{3})
	var opErr *OpError
	if !errors.As(err, &opErr) {
		t.Fatalf("expected *OpError, got %T: %v", err, err)
	}
	// The connection must survive an op-level error.
	if _, err := c.Tokenize("still alive?", true); err != nil {
		t.Fatalf("connection did not survive op error: %v", err)
	}
}

// A seq id past n_seq_max used to reach llama.cpp, whose response is
// GGML_ASSERT -> abort(): one bad integer over the socket killed the server.
// The shim must reject it as an op error and stay alive.
func TestOutOfRangeSeqIsRejectedNotFatal(t *testing.T) {
	c := dialOrSkip(t)

	var opErr *OpError
	if _, err := c.Evict(99, 0, -1); !errors.As(err, &opErr) {
		t.Fatalf("evict(99): want *OpError, got %T: %v", err, err)
	}
	if _, err := c.Step([]engine.SeqID{99}); !errors.As(err, &opErr) {
		t.Fatalf("step(99): want *OpError, got %T: %v", err, err)
	}
	if err := c.Prefill(99, []int32{1, 2, 3}, 0); !errors.As(err, &opErr) {
		t.Fatalf("prefill(99): want *OpError, got %T: %v", err, err)
	}
	// The server survived all three.
	if _, err := c.Tokenize("still alive?", true); err != nil {
		t.Fatalf("shim died on out-of-range seq: %v", err)
	}
}

// TestInterleavedSequencesMatchSolo is the batching correctness check, and
// greedy determinism makes it exact: two sequences advanced in ONE llama_decode
// call per step must produce byte-identical output to each sequence run alone.
// Any cross-sequence contamination — wrong logits index, attention leaking
// across seq_ids, position bookkeeping drift — breaks the equality.
//
// Requires the shim started with -q 2 or more; skips otherwise.
func TestInterleavedSequencesMatchSolo(t *testing.T) {
	c := dialOrSkip(t)

	promptA := "The capital of France is"
	promptB := "The sky is"
	const steps = 12

	gen := func(seq engine.SeqID, prompt string) []byte {
		reset(t, c, seq)
		toks, err := c.Tokenize(prompt, true)
		if err != nil {
			t.Fatalf("tokenize: %v", err)
		}
		if err := c.Prefill(seq, toks, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		var out []byte
		for i := 0; i < steps; i++ {
			res, err := c.Step([]engine.SeqID{seq})
			if err != nil {
				t.Fatalf("solo step: %v", err)
			}
			out = append(out, res.Tokens[0].Piece...)
		}
		return out
	}

	soloA := gen(0, promptA)
	soloB := gen(1, promptB)

	// Now both at once: one Step call advances both sequences per iteration.
	reset(t, c, 0)
	reset(t, c, 1)
	toksA, _ := c.Tokenize(promptA, true)
	toksB, _ := c.Tokenize(promptB, true)
	if err := c.Prefill(0, toksA, 0); err != nil {
		t.Fatalf("prefill A: %v", err)
	}
	if err := c.Prefill(1, toksB, 0); err != nil {
		var opErr *OpError
		if errors.As(err, &opErr) {
			t.Skipf("shim not started with -q 2+: %v", err)
		}
		t.Fatalf("prefill B: %v", err)
	}

	var batchA, batchB []byte
	for i := 0; i < steps; i++ {
		res, err := c.Step([]engine.SeqID{0, 1})
		if err != nil {
			t.Fatalf("batched step %d: %v", i, err)
		}
		if len(res.Tokens) != 2 {
			t.Fatalf("step %d returned %d tokens, want 2", i, len(res.Tokens))
		}
		for _, tok := range res.Tokens {
			if tok.Seq == 0 {
				batchA = append(batchA, tok.Piece...)
			} else {
				batchB = append(batchB, tok.Piece...)
			}
		}
	}

	if string(batchA) != string(soloA) {
		t.Errorf("seq A diverged under batching:\n solo:  %q\n batch: %q", soloA, batchA)
	}
	if string(batchB) != string(soloB) {
		t.Errorf("seq B diverged under batching:\n solo:  %q\n batch: %q", soloB, batchB)
	}
}

// The scheduler sees only engine errors; decode_rc 1 must read as ErrNoKVSlot
// through any wrapping, and nothing else may.
func TestNoKVSlotIsRecognisable(t *testing.T) {
	full := fmt.Errorf("sched: step: %w", &OpError{Op: "step", Msg: "x", DecodeRC: 1})
	if !errors.Is(full, engine.ErrNoKVSlot) {
		t.Fatal("decode_rc 1 must match engine.ErrNoKVSlot")
	}
	if errors.Is(&OpError{Op: "step", Msg: "x", DecodeRC: -1}, engine.ErrNoKVSlot) {
		t.Fatal("decode_rc -1 (invalid batch) must not look recoverable")
	}
}

// TestForkSharesPrefix: seq 1 is forked from 4 of seq 0's 5 prompt tokens and
// prefills only the last one itself. Same prompt, same greedy decoding — so
// it must produce the golden text exactly, as seq 0 does, in the same batch.
// Wrong shared cells, wrong positions, or attention leaking between the two
// would all break the equality. Requires the shim started with -U and -q 2+.
func TestForkSharesPrefix(t *testing.T) {
	c := dialOrSkip(t)
	reset(t, c, 0)
	reset(t, c, 1)

	toks, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}

	n := int32(len(toks) - 1)
	if err := c.Fork(0, 1, n); err != nil {
		var opErr *OpError
		if errors.As(err, &opErr) {
			t.Skipf("shim not started with -U and -q 2+: %v", err)
		}
		t.Fatalf("fork: %v", err)
	}
	// seq_cp reports nothing, so this is the only evidence the fork happened.
	if min, max, _ := c.PosRange(1); min != 0 || max != n-1 {
		t.Fatalf("after fork, pos_range(1) = [%d,%d], want [0,%d]", min, max, n-1)
	}
	if _, err := c.Step([]engine.SeqID{1}); err == nil {
		t.Fatal("stepping a forked seq before it prefills must fail: it has no logits")
	}
	if err := c.Prefill(1, toks[n:], n); err != nil {
		t.Fatalf("prefill continuing the shared prefix: %v", err)
	}

	out := map[engine.SeqID][]byte{}
	for i := 0; i < 20; i++ {
		res, err := c.Step([]engine.SeqID{0, 1})
		if err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		for _, tok := range res.Tokens {
			out[tok.Seq] = append(out[tok.Seq], tok.Piece...)
		}
	}
	if string(out[0]) != golden {
		t.Errorf("seq 0 diverged from golden:\n got: %q\nwant: %q", out[0], golden)
	}
	if string(out[1]) != string(out[0]) {
		t.Errorf("forked seq diverged from its source:\n src:  %q\n fork: %q", out[0], out[1])
	}
}

// TestRecomputeIsSameModelNotSameBits is preemption by recompute on the real
// model, at several preemption points: generate k tokens, throw the whole cache
// away, prefill prompt + those k tokens in one pass, generate the rest, and
// compare token by token with the uninterrupted run.
//
// What it asserts is what bookkeeping decides: the FIRST token after the
// recompute must be the one the preemption interrupted. A wrong position, or
// an output token dropped or repeated, breaks exactly that token.
//
// What it only measures is bit-exactness, because there is none to assert.
// The first run builds positions one decode at a time; the recompute builds
// them in one batched prefill, a different kernel with a different summation
// order. The K/V values differ in the last bits, and where two tokens nearly
// tie, greedy can flip — first measured at k=8: " also" became " located" at
// token 20. Fork does not have this problem (it copies the cells:
// TestForkSharesPrefix is exact); recompute is the same model, not the same
// bits. The divergence points are logged for docs/memory.md.
func TestRecomputeIsSameModelNotSameBits(t *testing.T) {
	c := dialOrSkip(t)
	const total = 20

	toks, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	// gen runs seq 0 for total tokens, preempting by recompute after k (k=0:
	// never), and returns the token ids it emitted.
	gen := func(k int) []int32 {
		reset(t, c, 0)
		if err := c.Prefill(0, toks, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		var ids []int32
		for i := 0; i < total; i++ {
			if k > 0 && i == k {
				reset(t, c, 0) // the preemption: every cell of seq 0 gone
				if min, max, _ := c.PosRange(0); min != -1 || max != -1 {
					t.Fatalf("k=%d: after evict, pos_range = [%d,%d], want empty", k, min, max)
				}
				if err := c.Prefill(0, append(toks[:len(toks):len(toks)], ids...), 0); err != nil {
					t.Fatalf("k=%d: recompute prefill: %v", k, err)
				}
			}
			res, err := c.Step([]engine.SeqID{0})
			if err != nil {
				t.Fatalf("k=%d: step %d: %v", k, i, err)
			}
			ids = append(ids, res.Tokens[0].ID)
		}
		return ids
	}

	ref := gen(0)
	for _, k := range []int{1, 2, 4, 8, 12, 16} {
		got := gen(k)
		if got[k] != ref[k] {
			t.Errorf("k=%d: first token after recompute is %d, want %d — the recompute resumed at the wrong place",
				k, got[k], ref[k])
			continue
		}
		div := -1
		for i := range ref {
			if got[i] != ref[i] {
				div = i
				break
			}
		}
		if div < 0 {
			t.Logf("k=%2d: all %d tokens identical to the uninterrupted run", k, total)
		} else {
			t.Logf("k=%2d: first %d tokens after the recompute identical; diverges at token %d (%d -> %d)",
				k, div-k, div+1, ref[div], got[div])
		}
	}
}

// TestPrefixHitTextMatchesUncached is a prefix-cache hit on the real model,
// with the prompt bench_prefix.sh sends (the canonical prompt x21). Seq 0
// prefills it whole; seq 1 forks its full blocks (what the scheduler shares)
// and prefills only the rest. The fork is exact — seq_cp copies cells — but
// the rest is a shorter prefill than the uncached one, a different kernel
// shape, so the text can flip at a near-tie as recompute's does. Asserted:
// the first token (a wrong position or a missing token breaks it). Measured:
// where, if anywhere, the 20-token texts part. Needs -U and -q 2+.
func TestPrefixHitTextMatchesUncached(t *testing.T) {
	c := dialOrSkip(t)
	const total, block = 20, 16
	toks, err := c.Tokenize(strings.TrimSpace(strings.Repeat("The capital of France is ", 21)), true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	run := func(seq engine.SeqID) []int32 {
		var ids []int32
		for range total {
			res, err := c.Step([]engine.SeqID{seq})
			if err != nil {
				t.Fatalf("step: %v", err)
			}
			ids = append(ids, res.Tokens[0].ID)
		}
		return ids
	}
	reset(t, c, 0)
	reset(t, c, 1)
	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}
	ref := run(0)

	// The scheduler hashes all but the last prompt token, in whole blocks.
	n := int32((len(toks) - 1) / block * block)
	reset(t, c, 0)
	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}
	if err := c.Fork(0, 1, n); err != nil {
		var opErr *OpError
		if errors.As(err, &opErr) {
			t.Skipf("shim not started with -U and -q 2+: %v", err)
		}
		t.Fatalf("fork: %v", err)
	}
	if err := c.Prefill(1, toks[n:], n); err != nil {
		t.Fatalf("prefill after the hit: %v", err)
	}
	got := run(1)

	if got[0] != ref[0] {
		t.Fatalf("first token after a %d-token hit is %d, want %d — the hit resumed at the wrong place", n, got[0], ref[0])
	}
	for i := range ref {
		if got[i] != ref[i] {
			t.Logf("%d of %d prompt tokens from cache: texts identical for %d tokens, part at token %d (%d -> %d)",
				n, len(toks), i, i+1, ref[i], got[i])
			return
		}
	}
	t.Logf("%d of %d prompt tokens from cache: all %d tokens identical to the uncached run", n, len(toks), total)
}

// TestSwapIsExact is swap, on the real model, where recompute was not: generate
// k tokens, swap the sequence out (cells freed, KV parked in the shim), swap it
// back — into a DIFFERENT seq id, to prove the saved bytes carry everything —
// and generate the rest. The restored bytes are the bytes, so the text must
// match the uninterrupted run exactly at every k; recompute's flip at k=8 and
// k=16 (TestRecomputeIsSameModelNotSameBits) must not appear here.
func TestSwapIsExact(t *testing.T) {
	c := dialOrSkip(t)
	const total = 20

	toks, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		t.Fatalf("tokenize: %v", err)
	}
	gen := func(k int) []int32 {
		reset(t, c, 0)
		reset(t, c, 1)
		if err := c.Prefill(0, toks, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
		seq := engine.SeqID(0)
		var ids []int32
		for i := 0; i < total; i++ {
			if k > 0 && i == k {
				sw, err := c.SwapOut(seq)
				if err != nil {
					var opErr *OpError
					if errors.As(err, &opErr) && strings.Contains(opErr.Msg, "unknown op") {
						t.Skipf("shim predates swap: rebuild it (%v)", err)
					}
					t.Fatalf("k=%d: swap_out: %v", k, err)
				}
				if want := int32(len(toks) + k); sw.Tokens != want || sw.Bytes == 0 {
					t.Fatalf("k=%d: swapped %d tokens / %d bytes, want %d tokens", k, sw.Tokens, sw.Bytes, want)
				}
				if min, max, _ := c.PosRange(seq); min != -1 || max != -1 {
					t.Fatalf("k=%d: after swap_out pos_range = [%d,%d], want empty", k, min, max)
				}
				seq = 1 // come back under another id
				if _, err := c.SwapIn(seq, sw.Handle); err != nil {
					t.Fatalf("k=%d: swap_in: %v", k, err)
				}
				if min, max, _ := c.PosRange(seq); min != 0 || max != sw.Tokens-1 {
					t.Fatalf("k=%d: after swap_in pos_range = [%d,%d], want [0,%d]", k, min, max, sw.Tokens-1)
				}
				if _, err := c.SwapIn(seq, sw.Handle); err == nil {
					t.Fatalf("k=%d: a handle must be consumed by swap_in", k)
				}
			}
			res, err := c.Step([]engine.SeqID{seq})
			if err != nil {
				t.Fatalf("k=%d: step %d: %v", k, i, err)
			}
			ids = append(ids, res.Tokens[0].ID)
		}
		return ids
	}

	ref := gen(0)
	for _, k := range []int{1, 2, 4, 8, 12, 16} {
		if got := gen(k); fmt.Sprint(got) != fmt.Sprint(ref) {
			t.Errorf("k=%d: swapped run diverged from the uninterrupted one:\n got: %v\nwant: %v", k, got, ref)
		}
	}
	reset(t, c, 0)
	reset(t, c, 1)
}

// A dropped handle is gone; dropping twice reports nothing to drop but is not an error.
func TestSwapDropForgets(t *testing.T) {
	c := dialOrSkip(t)
	reset(t, c, 0)
	toks, _ := c.Tokenize("The capital of France is", true)
	if err := c.Prefill(0, toks, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}
	sw, err := c.SwapOut(0)
	if err != nil {
		var opErr *OpError
		if errors.As(err, &opErr) && strings.Contains(opErr.Msg, "unknown op") {
			t.Skipf("shim predates swap: rebuild it (%v)", err)
		}
		t.Fatalf("swap_out: %v", err)
	}
	if err := c.SwapDrop(sw.Handle); err != nil {
		t.Fatalf("swap_drop: %v", err)
	}
	if _, err := c.SwapIn(0, sw.Handle); err == nil {
		t.Fatal("swap_in of a dropped handle must fail")
	}
}

// TestFullCacheIsRecoverable: running out of KV cells must be decode_rc 1
// with NOTHING changed — neither llama.cpp's cache nor the shim's own state —
// so the scheduler can free memory and retry. Needs a tiny unified shim:
//
//	./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -s /tmp/quanta-small.sock -U -q 2 -c 256
//	QUANTA_SOCK=/tmp/quanta-small.sock go test ./internal/engine/shim -run FullCache -v
func TestFullCacheIsRecoverable(t *testing.T) {
	c := dialOrSkip(t)
	info, err := c.Info()
	if err != nil {
		t.Fatalf("info: %v", err)
	}
	if !info.Unified || info.NCtx > 512 || info.NSeqMax < 2 {
		t.Skipf("needs a small unified shim (-U -q 2 -c 256), got %+v", info)
	}
	reset(t, c, 0)
	reset(t, c, 1)

	fill := func(n int) []int32 { // any in-vocab ids will do; content is irrelevant here
		toks := make([]int32, n)
		for i := range toks {
			toks[i] = int32(100 + i%50)
		}
		return toks
	}

	// 1. A prefill that cannot fit: seq 0 holds 3/4 of the pool, seq 1 asks for half.
	a := info.NCtx * 3 / 4
	if err := c.Prefill(0, fill(a), 0); err != nil {
		t.Fatalf("prefill 0: %v", err)
	}
	if err := c.Prefill(1, fill(info.NCtx/2), 0); !errors.Is(err, engine.ErrNoKVSlot) {
		t.Fatalf("prefill past the pool: want ErrNoKVSlot, got %v", err)
	}
	if min, max, _ := c.PosRange(1); min != -1 || max != -1 {
		t.Fatalf("failed prefill left cells behind: pos_range(1) = [%d,%d]", min, max)
	}

	// 2. A step that cannot fit: fill the pool exactly, then ask for 2 more cells.
	if err := c.Prefill(1, fill(info.NCtx-a), 0); err != nil {
		t.Fatalf("prefill 1 to exactly full: %v", err)
	}
	if _, err := c.Step([]engine.SeqID{0, 1}); !errors.Is(err, engine.ErrNoKVSlot) {
		t.Fatalf("step on a full pool: want ErrNoKVSlot, got %v", err)
	}
	if _, max, _ := c.PosRange(0); max != int32(a)-1 {
		t.Fatalf("failed step moved seq 0: pos_range max = %d, want %d", max, a-1)
	}

	// 3. Free memory, retry: seq 0 still has its pending token, so it steps.
	// Without the shim's rollback the failed step would have consumed it.
	reset(t, c, 1)
	res, err := c.Step([]engine.SeqID{0})
	if err != nil {
		t.Fatalf("retry after freeing memory: %v", err)
	}
	if len(res.Tokens) != 1 {
		t.Fatalf("retry returned %d tokens, want 1", len(res.Tokens))
	}
	if _, max, _ := c.PosRange(0); max != int32(a) {
		t.Fatalf("after retry pos_range max = %d, want %d", max, a)
	}
}

// TestConcurrentCallers exists for -race: the protocol allows one in-flight
// request, so the client serialises with a mutex. 8 goroutines × 5 calls will
// trip the race detector if that serialisation is wrong.
func TestConcurrentCallers(t *testing.T) {
	c := dialOrSkip(t)

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 5; i++ {
				if _, err := c.Tokenize("hello world", true); err != nil {
					t.Errorf("tokenize: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
}
