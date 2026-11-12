package kv

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/abhiEENgituser/Quanta/internal/engine"
)

func newManager(t *testing.T, size, blocks int) *Manager {
	t.Helper()
	m, err := New(size, blocks)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestNewRejectsEmptyPool(t *testing.T) {
	for _, c := range [][2]int{{0, 8}, {16, 0}, {-1, 8}} {
		if _, err := New(c[0], c[1]); err == nil {
			t.Errorf("New(%d, %d) must fail", c[0], c[1])
		}
	}
}

// A table grows one block at a time, exactly when tokens cross a boundary.
func TestReserveGrowsAtBlockBoundaries(t *testing.T) {
	m := newManager(t, 16, 8)
	for _, c := range []struct{ tokens, blocks int }{
		{1, 1}, {16, 1}, {17, 2}, {32, 2}, {33, 3},
	} {
		if err := m.Reserve(0, c.tokens); err != nil {
			t.Fatalf("reserve %d: %v", c.tokens, err)
		}
		if got := len(m.Table(0)); got != c.blocks {
			t.Fatalf("%d tokens hold %d blocks, want %d", c.tokens, got, c.blocks)
		}
	}
	if !slices.Equal(m.Table(0), []BlockID{0, 1, 2}) {
		t.Fatalf("table = %v, want [0 1 2] (free list pops in order)", m.Table(0))
	}
}

// A failed Reserve changes nothing — not the free list, not the caller's
// table, and it must not leave an empty table behind for a new sequence.
func TestReserveIsAllOrNothing(t *testing.T) {
	m := newManager(t, 16, 4)
	if err := m.Reserve(0, 48); err != nil { // 3 of 4 blocks
		t.Fatal(err)
	}

	err := m.Reserve(1, 33) // needs 3, 1 free
	if !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("want ErrOutOfBlocks, got %v", err)
	}
	if m.Free() != 1 || m.Table(1) != nil || m.Stats().Seqs != 1 {
		t.Fatalf("failed reserve changed state: free=%d table(1)=%v seqs=%d", m.Free(), m.Table(1), m.Stats().Seqs)
	}

	err = m.Reserve(0, 81) // existing seq: needs 3 more, 1 free
	if !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("want ErrOutOfBlocks, got %v", err)
	}
	if m.Tokens(0) != 48 || len(m.Table(0)) != 3 {
		t.Fatalf("failed growth changed seq 0: tokens=%d blocks=%d", m.Tokens(0), len(m.Table(0)))
	}

	if err := m.Reserve(1, 16); err != nil { // exactly the last block
		t.Fatalf("reserve into the last free block: %v", err)
	}
	if m.Free() != 0 {
		t.Fatalf("free = %d, want 0", m.Free())
	}
}

func TestReserveRejectsShrinkAndEmpty(t *testing.T) {
	m := newManager(t, 16, 4)
	_ = m.Reserve(0, 20)
	if err := m.Reserve(0, 10); err == nil {
		t.Fatal("reserve below current tokens must fail: shrinking is not Reserve's job")
	}
	if err := m.Reserve(1, 0); err == nil {
		t.Fatal("reserve of 0 tokens must fail")
	}
	if err := m.Reserve(0, 20); err != nil {
		t.Fatalf("repeating the same reserve must be harmless: %v", err)
	}
}

func TestReleaseReturnsEverything(t *testing.T) {
	m := newManager(t, 16, 8)
	_ = m.Reserve(0, 40) // 3 blocks
	_ = m.Reserve(1, 5)  // 1 block

	if n := m.Release(0); n != 3 {
		t.Fatalf("release returned %d blocks, want 3", n)
	}
	if m.Free() != 7 || m.Tokens(0) != 0 || m.Table(0) != nil {
		t.Fatalf("after release: free=%d tokens=%d table=%v", m.Free(), m.Tokens(0), m.Table(0))
	}
	if n := m.Release(0); n != 0 {
		t.Fatalf("second release returned %d, want 0", n)
	}
	if n := m.Release(42); n != 0 {
		t.Fatalf("release of unknown seq returned %d, want 0", n)
	}
	// LIFO: the freed table comes back in its own order.
	_ = m.Reserve(2, 48)
	if !slices.Equal(m.Table(2), []BlockID{0, 1, 2}) {
		t.Fatalf("table after reuse = %v, want [0 1 2]", m.Table(2))
	}
}

// Internal fragmentation is the partly filled last block of each sequence.
func TestStatsSlack(t *testing.T) {
	m := newManager(t, 16, 8)
	_ = m.Reserve(0, 17) // 2 blocks, 15 empty cells
	_ = m.Reserve(1, 32) // 2 blocks, full
	_ = m.Reserve(2, 1)  // 1 block, 15 empty cells

	s := m.Stats()
	want := Stats{Blocks: 8, Used: 5, Free: 3, Seqs: 3, Tokens: 50, Slack: 30}
	if s != want {
		t.Fatalf("stats = %+v, want %+v", s, want)
	}
	if u := s.Utilization(16); u != 50.0/128 {
		t.Fatalf("utilization = %v, want %v", u, 50.0/128)
	}
}

func TestNeededAsksWithoutTaking(t *testing.T) {
	m := newManager(t, 16, 8)
	if n := m.Needed(0, 33); n != 3 {
		t.Fatalf("new seq, 33 tokens: needed %d, want 3", n)
	}
	_ = m.Reserve(0, 20)
	if n := m.Needed(0, 33); n != 1 {
		t.Fatalf("20 -> 33 tokens: needed %d, want 1", n)
	}
	if n := m.Needed(0, 30); n != 0 {
		t.Fatalf("20 -> 30 tokens (same blocks): needed %d, want 0", n)
	}
	if m.Free() != 6 {
		t.Fatalf("Needed changed the free list: %d, want 6", m.Free())
	}
}

// Check must actually catch each corruption it claims to — an invariant check
// that never fires proves nothing.
func TestCheckCatchesCorruption(t *testing.T) {
	corrupt := map[string]func(m *Manager){
		"double owner":   func(m *Manager) { m.tables[1].blocks[0] = m.tables[0].blocks[0] },
		"free and owned": func(m *Manager) { m.free = append(m.free, m.tables[0].blocks[0]) },
		"leaked block":   func(m *Manager) { m.free = m.free[:len(m.free)-1] },
		"too few blocks": func(m *Manager) { m.tables[0].tokens = 40 },
		"out of range":   func(m *Manager) { m.tables[1].blocks[0] = 99 },
		"refs too high":  func(m *Manager) { m.refs[m.tables[0].blocks[0]]++ },
		"stale cache":    func(m *Manager) { m.cache[42] = m.free[0] },
		// a "shared" block one table could still append to: not full in seq 1
		"shared partial": func(m *Manager) {
			m.tables[1].blocks[0] = m.tables[0].blocks[1]
			m.refs[m.tables[0].blocks[1]]++
			m.shared++
		},
	}
	for name, f := range corrupt {
		m := newManager(t, 16, 8)
		_ = m.Reserve(0, 20)
		_ = m.Reserve(1, 5)
		if err := m.Check(); err != nil {
			t.Fatalf("%s: healthy manager failed Check: %v", name, err)
		}
		f(m)
		if err := m.Check(); err == nil {
			t.Errorf("%s: Check did not notice", name)
		}
	}
}

// TestRandomOpsKeepInvariants drives the manager the way a scheduler under
// memory pressure would — sequences arriving, growing token by token in
// bursts, finishing — against a shadow model of what each should hold, and
// checks every invariant after every operation. A small pool forces the
// out-of-blocks path to happen often, not just exist.
func TestRandomOpsKeepInvariants(t *testing.T) {
	const size, blocks, seqs, ops = 16, 24, 8, 10_000
	m := newManager(t, size, blocks)
	rng := rand.New(rand.NewPCG(1, 0))
	shadow := map[engine.SeqID]int{} // seq -> tokens it should hold
	var grew, refused, released int

	for i := 0; i < ops; i++ {
		seq := engine.SeqID(rng.IntN(seqs))
		if rng.IntN(5) == 0 { // finish
			want := m.blocksFor(shadow[seq])
			if got := m.Release(seq); got != want {
				t.Fatalf("op %d: release(%d) returned %d blocks, want %d", i, seq, got, want)
			}
			delete(shadow, seq)
			released++
		} else { // grow: a prompt on first touch, a decode burst after
			target := shadow[seq] + 1 + rng.IntN(40)
			before := m.Stats()
			switch err := m.Reserve(seq, target); {
			case err == nil:
				shadow[seq] = target
				grew++
			case errors.Is(err, ErrOutOfBlocks):
				if m.Stats() != before {
					t.Fatalf("op %d: refused reserve changed stats %+v -> %+v", i, before, m.Stats())
				}
				refused++
			default:
				t.Fatalf("op %d: reserve: %v", i, err)
			}
		}

		if err := m.Check(); err != nil {
			t.Fatalf("op %d: %v", i, err)
		}
		total := 0
		for s, tokens := range shadow {
			if m.Tokens(s) != tokens {
				t.Fatalf("op %d: seq %d holds %d tokens, shadow says %d", i, s, m.Tokens(s), tokens)
			}
			total += tokens
		}
		if st := m.Stats(); st.Tokens != total || st.Seqs != len(shadow) || st.Slack >= size*max(st.Seqs, 1) {
			t.Fatalf("op %d: stats %+v disagree with shadow (tokens %d, seqs %d)", i, st, total, len(shadow))
		}
	}
	// The test is only as good as the paths it exercised.
	if grew < 1000 || refused < 100 || released < 100 {
		t.Fatalf("weak coverage: grew=%d refused=%d released=%d", grew, refused, released)
	}
	t.Logf("grew=%d refused=%d released=%d", grew, refused, released)
}

// seq i's prompt: 10 tokens, so 2 full blocks of 4 and a partial third.
func prompt(first ...int32) []int32 {
	p := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	copy(p, first)
	return p
}

// Sharing is counting once: two tables, one copy of the prefix.
func TestShareCountsSharedBlocksOnce(t *testing.T) {
	m := newManager(t, 4, 8)
	if err := m.Reserve(0, 10); err != nil { // 3 blocks
		t.Fatal(err)
	}
	if err := m.Share(1, 0, 2); err != nil {
		t.Fatal(err)
	}
	if err := m.Reserve(1, 11); err != nil { // its own third block
		t.Fatal(err)
	}
	if err := m.Check(); err != nil {
		t.Fatal(err)
	}
	// 8 shared tokens + seq 0's 2 + seq 1's 3 = 13 cells, in 4 blocks, not 6
	if st := m.Stats(); st.Used != 4 || st.Shared != 2 || st.Tokens != 13 || st.Slack != 3 {
		t.Fatalf("stats %+v, want 4 used, 2 shared, 13 tokens, slack 3", st)
	}
	if got := m.Table(1)[:2]; !slices.Equal(got, m.Table(0)[:2]) {
		t.Fatalf("shared tables differ: %v vs %v", m.Table(0), m.Table(1))
	}
	// The shared blocks outlive their first holder.
	if n := m.Release(0); n != 1 {
		t.Fatalf("release(0) freed %d blocks, want 1 (only its own tail)", n)
	}
	if n := m.Release(1); n != 3 || m.Free() != 8 {
		t.Fatalf("release(1) freed %d, %d free — want 3, the pool whole", n, m.Free())
	}
	if err := m.Check(); err != nil {
		t.Fatal(err)
	}
}

func TestShareOnlyFullBlocksIntoEmptyTables(t *testing.T) {
	m := newManager(t, 4, 8)
	_ = m.Reserve(0, 6) // one full block, one partial
	if err := m.Share(1, 0, 2); err == nil {
		t.Fatal("sharing a partial block must fail: its owner could still append to it")
	}
	if err := m.Share(1, 0, 1); err != nil {
		t.Fatal(err)
	}
	if err := m.Share(1, 0, 1); err == nil {
		t.Fatal("sharing into a table that already holds blocks must fail")
	}
}

func TestMatchFindsTheLongestVerifiedPrefix(t *testing.T) {
	m := newManager(t, 4, 8)
	p := prompt()
	h := PrefixHashes(p[:len(p)-1], 4) // 9 tokens: 2 full blocks
	if len(h) != 2 {
		t.Fatalf("%d hashes for 9 tokens in blocks of 4, want 2", len(h))
	}
	_ = m.Reserve(3, 10)
	m.Register(3, p, h)

	for name, tc := range map[string]struct {
		toks []int32
		want int
	}{
		"same prompt":          {prompt(), 2},
		"differs in block 1":   {prompt(1, 2, 3, 4, 99), 1},
		"differs in block 0":   {prompt(99), 0},
		"same blocks, new end": {prompt(1, 2, 3, 4, 5, 6, 7, 8, 42), 2},
	} {
		n, src := m.Match(tc.toks, PrefixHashes(tc.toks[:len(tc.toks)-1], 4))
		if n != tc.want || (n > 0 && src != 3) {
			t.Errorf("%s: match %d blocks from seq %d, want %d from seq 3", name, n, src, tc.want)
		}
	}

	// A hash collision, simulated: the hash matches, the stored tokens do not.
	// The match must stop there instead of handing out the wrong KV.
	m.content[m.Table(3)[1]][0] = 77
	if n, _ := m.Match(p, h); n != 1 {
		t.Fatalf("collision on block 1: matched %d blocks, want 1", n)
	}
}

// A cached prefix lives exactly as long as some table holds it — and when two
// sequences computed it independently, losing one copy keeps the other.
func TestCacheFollowsTheLastHolder(t *testing.T) {
	m := newManager(t, 4, 8)
	p := prompt()
	h := PrefixHashes(p[:9], 4)
	_ = m.Reserve(0, 10)
	m.Register(0, p, h)
	_ = m.Reserve(1, 10) // the same prompt, computed again
	m.Register(1, p, h)

	m.Release(0)
	if err := m.Check(); err != nil {
		t.Fatal(err)
	}
	if n, src := m.Match(p, h); n != 2 || src != 1 {
		t.Fatalf("after the first copy went: match %d from seq %d, want 2 from seq 1", n, src)
	}
	m.Release(1)
	if n, _ := m.Match(p, h); n != 0 || len(m.cache) != 0 {
		t.Fatalf("after the last copy went: match %d, %d cache entries — want none", n, len(m.cache))
	}
}

// Sharing under churn: sequences arrive (some forking a random holder's full
// blocks), grow, and leave, with every invariant checked after every op.
func TestRandomSharingKeepsInvariants(t *testing.T) {
	const size, blocks, seqs, ops = 4, 32, 10, 10_000
	m := newManager(t, size, blocks)
	rng := rand.New(rand.NewPCG(2, 0))
	var shares int
	for i := 0; i < ops; i++ {
		seq := engine.SeqID(rng.IntN(seqs))
		_, held := m.tables[seq]
		switch r := rng.IntN(6); {
		case r == 0:
			m.Release(seq)
		case !held && r <= 3:
			src := engine.SeqID(rng.IntN(seqs))
			if full := m.fullBlocks(src); full > 0 && src != seq {
				if err := m.Share(seq, src, 1+rng.IntN(full)); err != nil {
					t.Fatalf("op %d: share: %v", i, err)
				}
				shares++
			}
		default:
			if err := m.Reserve(seq, m.Tokens(seq)+1+rng.IntN(6)); err != nil && !errors.Is(err, ErrOutOfBlocks) {
				t.Fatalf("op %d: reserve: %v", i, err)
			}
		}
		if err := m.Check(); err != nil {
			t.Fatalf("op %d: %v", i, err)
		}
	}
	for seq := range engine.SeqID(seqs) {
		m.Release(seq)
	}
	if m.Free() != blocks || shares < 500 {
		t.Fatalf("after releasing everything: %d of %d free; %d shares exercised", m.Free(), blocks, shares)
	}
}

func TestTruncateFreesOnlyWhatNobodyElseHolds(t *testing.T) {
	m := newManager(t, 4, 8)
	_ = m.Reserve(0, 12) // 3 blocks
	_ = m.Share(1, 0, 3)
	_ = m.Reserve(2, 12)
	if _, err := m.Truncate(0, 6); err == nil {
		t.Fatal("truncating into the middle of a block must fail")
	}
	if n, err := m.Truncate(0, 4); err != nil || n != 0 {
		t.Fatalf("truncate shared tail: freed %d, %v — want 0, seq 1 still holds it", n, err)
	}
	if n, _ := m.Truncate(2, 4); n != 2 || m.Tokens(2) != 4 {
		t.Fatalf("truncate own tail: freed %d, %d tokens left — want 2, 4", n, m.Tokens(2))
	}
	if err := m.Check(); err != nil {
		t.Fatal(err)
	}
}
