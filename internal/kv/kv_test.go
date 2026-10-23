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
