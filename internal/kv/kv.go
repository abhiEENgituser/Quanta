// Package kv is the KV-cache block manager: Quanta's own accounting of who
// holds how much of the engine's KV pool. It is the page table and the frame
// allocator of the OS analogy, made literal.
//
// The pool is divided into fixed-size blocks. A sequence owns a block TABLE —
// its blocks in position order, the way a process's page table maps virtual
// pages to physical frames — and grows it one block at a time as its tokens
// cross block boundaries. Fixed-size blocks are the whole trick borrowed from
// virtual memory: any free block serves any sequence, so there is no external
// fragmentation, and the internal waste is bounded by one partly filled block
// per sequence instead of a worst-case reservation per slot.
//
// The honest boundary: this package does not place a single byte. llama.cpp
// chooses the physical cells itself (unified cache, one pool); block IDs here
// are accounting identities, not cell addresses. What this layer decides is
// who gets admitted and who must be preempted — the policy half of memory
// management. The mechanism half stays llama.cpp's.
//
// Like the scheduler that will own it, a Manager is single-threaded by
// construction: no mutexes, called only from the driver's goroutine.
package kv

import (
	"errors"
	"fmt"

	"github.com/abhiEENgituser/Quanta/internal/engine"
)

// BlockID names one block of the pool, 0..Blocks-1.
type BlockID int32

// ErrOutOfBlocks: the request needs more free blocks than exist. Nothing was
// changed — Reserve is all-or-nothing — so the caller can free memory
// (preempt someone) and retry.
var ErrOutOfBlocks = errors.New("kv: out of blocks")

type table struct {
	blocks []BlockID // position order: block i holds tokens [i*size, (i+1)*size)
	tokens int       // tokens the sequence holds; the last block may be partly filled
}

type Manager struct {
	size   int       // tokens per block
	total  int       // blocks in the pool
	free   []BlockID // LIFO stack: Release pushes, Reserve pops
	tables map[engine.SeqID]*table
	seen   []int // Check's scratch space
}

// New builds a pool of `blocks` blocks of `size` tokens each. The pool should
// match the engine's: blocks*size <= the shim's n_ctx, or this layer promises
// memory llama.cpp does not have.
func New(size, blocks int) (*Manager, error) {
	if size < 1 || blocks < 1 {
		return nil, fmt.Errorf("kv: block size and count must be >= 1 (got %d, %d)", size, blocks)
	}
	m := &Manager{size: size, total: blocks, tables: make(map[engine.SeqID]*table)}
	for i := blocks - 1; i >= 0; i-- { // pop order 0,1,2... for legibility
		m.free = append(m.free, BlockID(i))
	}
	return m, nil
}

// blocksFor is the ceiling division every rule here is built on.
func (m *Manager) blocksFor(tokens int) int { return (tokens + m.size - 1) / m.size }

// Needed reports how many MORE blocks Reserve(seq, tokens) would take, without
// taking them — the admission question asked before committing anything.
func (m *Manager) Needed(seq engine.SeqID, tokens int) int {
	have := 0
	if t, ok := m.tables[seq]; ok {
		have = len(t.blocks)
	}
	if n := m.blocksFor(tokens) - have; n > 0 {
		return n
	}
	return 0
}

// Reserve grows seq's table to cover `tokens` tokens in total (an absolute
// count, not a delta: callers state what the sequence will hold, and a
// repeated call is harmless). All or nothing: if the free list cannot cover
// the growth, nothing changes and the error is ErrOutOfBlocks.
func (m *Manager) Reserve(seq engine.SeqID, tokens int) error {
	if tokens < 1 {
		return fmt.Errorf("kv: reserve %d tokens for seq %d: must be >= 1", tokens, seq)
	}
	t, ok := m.tables[seq]
	if ok && tokens < t.tokens {
		// Shrinking is a different operation (dropping a suffix) with its own
		// engine call; letting Reserve do it silently would hide a caller bug.
		return fmt.Errorf("kv: reserve %d tokens for seq %d: already holds %d", tokens, seq, t.tokens)
	}
	need := m.Needed(seq, tokens)
	if need > len(m.free) {
		return fmt.Errorf("%w: seq %d needs %d more, %d free", ErrOutOfBlocks, seq, need, len(m.free))
	}

	if !ok {
		t = &table{}
		m.tables[seq] = t
	}
	for ; need > 0; need-- {
		b := m.free[len(m.free)-1]
		m.free = m.free[:len(m.free)-1]
		t.blocks = append(t.blocks, b)
	}
	t.tokens = tokens
	return nil
}

// Release returns every block seq holds to the free list and forgets the
// sequence. Returns how many blocks came back; releasing an unknown sequence
// returns 0, as evicting an empty one does in the engine.
func (m *Manager) Release(seq engine.SeqID) int {
	t, ok := m.tables[seq]
	if !ok {
		return 0
	}
	// Reverse order, so the next Reserve pops this sequence's first block
	// first: a stack, read both ways, keeps block IDs legible in tests.
	for i := len(t.blocks) - 1; i >= 0; i-- {
		m.free = append(m.free, t.blocks[i])
	}
	delete(m.tables, seq)
	return len(t.blocks)
}

// Tokens reports how many tokens seq holds (0 if unknown).
func (m *Manager) Tokens(seq engine.SeqID) int {
	if t, ok := m.tables[seq]; ok {
		return t.tokens
	}
	return 0
}

// Table returns a copy of seq's block table, in position order.
func (m *Manager) Table(seq engine.SeqID) []BlockID {
	t, ok := m.tables[seq]
	if !ok {
		return nil
	}
	return append([]BlockID(nil), t.blocks...)
}

func (m *Manager) Free() int      { return len(m.free) }
func (m *Manager) BlockSize() int { return m.size }

// Stats is a snapshot of the pool, for metrics and sweeps.
type Stats struct {
	Blocks int // pool size
	Used   int // blocks owned by some sequence
	Free   int
	Seqs   int // sequences holding blocks
	Tokens int // tokens actually held
	// Slack is internal fragmentation: cells inside owned blocks that hold no
	// token yet, Used*size - Tokens. At most size-1 per sequence — the bound
	// fixed-size blocks buy, against the per-slot worst case reserved before.
	Slack int
}

// Utilization is the share of the pool's cells holding a token.
func (s Stats) Utilization(size int) float64 {
	return float64(s.Tokens) / float64(s.Blocks*size)
}

func (m *Manager) Stats() Stats {
	s := Stats{Blocks: m.total, Free: len(m.free), Seqs: len(m.tables)}
	for _, t := range m.tables {
		s.Used += len(t.blocks)
		s.Tokens += t.tokens
	}
	s.Slack = s.Used*m.size - s.Tokens
	return s
}

// Check verifies every invariant the manager promises, and is cheap enough to
// run after every mutation in tests (and in the scheduler's assertion mode):
//
//  1. every block is in exactly one place: the free list or one table
//  2. each table holds exactly ceil(tokens/size) blocks, so slack < size
func (m *Manager) Check() error {
	// Reused across calls; names are formatted only on failure. Check runs
	// every tick in the simulator, so allocating per block would dominate it.
	if len(m.seen) != m.total {
		m.seen = make([]int, m.total)
	}
	where := m.seen // number of places each block was found
	clear(where)
	const freeList = engine.SeqID(-1)
	owner := func(seq engine.SeqID) string {
		if seq == freeList {
			return "free list"
		}
		return fmt.Sprintf("seq %d", seq)
	}
	mark := func(b BlockID, seq engine.SeqID) error {
		if b < 0 || int(b) >= m.total {
			return fmt.Errorf("kv: %s holds out-of-range block %d", owner(seq), b)
		}
		if where[b]++; where[b] > 1 {
			return fmt.Errorf("kv: block %d is in two places (second: %s)", b, owner(seq))
		}
		return nil
	}

	for _, b := range m.free {
		if err := mark(b, freeList); err != nil {
			return err
		}
	}
	for seq, t := range m.tables {
		if t.tokens < 1 || len(t.blocks) != m.blocksFor(t.tokens) {
			return fmt.Errorf("kv: seq %d holds %d blocks for %d tokens, want %d",
				seq, len(t.blocks), t.tokens, m.blocksFor(t.tokens))
		}
		for _, b := range t.blocks {
			if err := mark(b, seq); err != nil {
				return err
			}
		}
	}
	for b, n := range where {
		if n == 0 {
			return fmt.Errorf("kv: block %d leaked: neither free nor owned", b)
		}
	}
	return nil
}
