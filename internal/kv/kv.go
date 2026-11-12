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
// Blocks can be SHARED, like pages mapped into two processes: two sequences
// whose prompts begin with the same tokens hold the same blocks for that
// prefix, counted once. Each block carries a reference count (the tables
// holding it) and returns to the free list only when its last holder lets go.
// Only full blocks are ever shared, at the same position in every table, so a
// shared block is read-only by construction: nobody can append to it, and
// copy-on-write is never needed.
//
// Which prefixes exist is found by hashing (see PrefixHashes): a full block's
// hash covers its own tokens and everything before it, so equal hashes mean
// an equal prefix, not just an equal block. A match is then confirmed against
// the stored tokens — a hash says "probably", the tokens say "certainly".
//
// The honest boundary: this package does not place a single byte. llama.cpp
// chooses the physical cells itself (unified cache, one pool); block IDs here
// are accounting identities, not cell addresses. What this layer decides is
// who gets admitted and who must be preempted — the policy half of memory
// management. The mechanism half stays llama.cpp's, including the sharing
// itself: seq_cp tags the same cells with a second sequence.
//
// Like the scheduler that will own it, a Manager is single-threaded by
// construction: no mutexes, called only from the driver's goroutine.
package kv

import (
	"errors"
	"fmt"
	"hash/fnv"
	"slices"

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

	refs    []int32   // per block: how many tables hold it (0 = free)
	hash    []uint64  // per block: prefix hash, valid when content != nil
	content [][]int32 // per block: its tokens, once registered as a cached prefix
	cache   map[uint64]BlockID
	shared  int // blocks with refs > 1; zero means no sharing, and the fast paths apply

	seen  []int // Check's scratch space
	cells []int // Cells' scratch space
}

// New builds a pool of `blocks` blocks of `size` tokens each. The pool should
// match the engine's: blocks*size <= the shim's n_ctx, or this layer promises
// memory llama.cpp does not have.
func New(size, blocks int) (*Manager, error) {
	if size < 1 || blocks < 1 {
		return nil, fmt.Errorf("kv: block size and count must be >= 1 (got %d, %d)", size, blocks)
	}
	m := &Manager{
		size: size, total: blocks, tables: make(map[engine.SeqID]*table),
		refs: make([]int32, blocks), hash: make([]uint64, blocks), content: make([][]int32, blocks),
		cache: make(map[uint64]BlockID),
	}
	for i := blocks - 1; i >= 0; i-- { // pop order 0,1,2... for legibility
		m.free = append(m.free, BlockID(i))
	}
	return m, nil
}

// blocksFor is the ceiling division every rule here is built on.
func (m *Manager) blocksFor(tokens int) int { return (tokens + m.size - 1) / m.size }

// Blocks reports how many blocks `tokens` tokens take.
func (m *Manager) Blocks(tokens int) int { return m.blocksFor(tokens) }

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
// the growth, nothing changes and the error is ErrOutOfBlocks. New blocks are
// always the sequence's own; growth never writes into a shared block, because
// only full blocks are shared.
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
		m.refs[b] = 1
		t.blocks = append(t.blocks, b)
	}
	t.tokens = tokens
	return nil
}

// Share gives dst the first n blocks of src's table — the same blocks, not
// copies — as the engine's Fork gives it src's cells. dst must hold nothing,
// and the n blocks must be full: a shared block can never be appended to.
func (m *Manager) Share(dst, src engine.SeqID, n int) error {
	s, ok := m.tables[src]
	if !ok || n < 1 || n*m.size > s.tokens {
		return fmt.Errorf("kv: share %d blocks of seq %d: it holds %d full", n, src, m.fullBlocks(src))
	}
	if _, busy := m.tables[dst]; busy {
		return fmt.Errorf("kv: share into seq %d: it already holds blocks", dst)
	}
	t := &table{blocks: slices.Clone(s.blocks[:n]), tokens: n * m.size}
	for _, b := range t.blocks {
		if m.refs[b]++; m.refs[b] == 2 {
			m.shared++
		}
	}
	m.tables[dst] = t
	return nil
}

func (m *Manager) fullBlocks(seq engine.SeqID) int {
	if t, ok := m.tables[seq]; ok {
		return t.tokens / m.size
	}
	return 0
}

// Release drops seq's hold on every block in its table and forgets the
// sequence. Blocks nobody else holds return to the free list, and their cached
// prefixes are forgotten with them; shared blocks stay, held by the others.
// Returns how many blocks came back to the free list.
func (m *Manager) Release(seq engine.SeqID) int {
	t, ok := m.tables[seq]
	if !ok {
		return 0
	}
	delete(m.tables, seq)
	freed := 0
	// Reverse order, so the next Reserve pops this sequence's first block
	// first: a stack, read both ways, keeps block IDs legible in tests.
	for i := len(t.blocks) - 1; i >= 0; i-- {
		b := t.blocks[i]
		switch m.refs[b]--; m.refs[b] {
		case 1:
			m.shared--
		case 0:
			m.forget(b)
			m.free = append(m.free, b)
			freed++
		}
	}
	return freed
}

// Truncate drops seq's blocks past `tokens` (which must be whole blocks it
// already holds, at least one): the accounting side of evicting a suffix.
// Blocks nobody else holds are freed. Returns how many were.
func (m *Manager) Truncate(seq engine.SeqID, tokens int) (int, error) {
	t, ok := m.tables[seq]
	if !ok || tokens < m.size || tokens%m.size != 0 || tokens > t.tokens {
		return 0, fmt.Errorf("kv: truncate seq %d to %d tokens: want whole blocks it holds", seq, tokens)
	}
	keep := tokens / m.size
	freed := 0
	for i := len(t.blocks) - 1; i >= keep; i-- {
		b := t.blocks[i]
		switch m.refs[b]--; m.refs[b] {
		case 1:
			m.shared--
		case 0:
			m.forget(b)
			m.free = append(m.free, b)
			freed++
		}
	}
	t.blocks, t.tokens = t.blocks[:keep], tokens
	return freed, nil
}

// forget drops a freed block's cache entry. If another live block holds the
// same prefix (two requests computed it before either was cached), the entry
// moves to it rather than vanishing.
func (m *Manager) forget(b BlockID) {
	if m.content[b] == nil {
		return
	}
	h := m.hash[b]
	m.content[b] = nil
	if m.cache[h] != b {
		return
	}
	delete(m.cache, h)
	for o := range m.total {
		if m.refs[o] > 0 && m.content[o] != nil && m.hash[o] == h {
			m.cache[h] = BlockID(o)
			return
		}
	}
}

// PrefixHashes hashes each FULL block of tokens: block i's hash covers tokens
// [0, (i+1)*size), chained through the previous block's hash. The partial
// tail is not hashed — only full blocks are ever shared.
//
// FNV-1a, not a random-seeded hash: the simulator must be deterministic
// across runs. Collisions are not trusted to be impossible; Match confirms
// every block against its stored tokens.
func PrefixHashes(tokens []int32, size int) []uint64 {
	out := make([]uint64, 0, len(tokens)/size)
	var prev uint64
	buf := make([]byte, 8+4*size)
	for i := 0; (i+1)*size <= len(tokens); i++ {
		for j := range 8 {
			buf[j] = byte(prev >> (8 * j))
		}
		for j, tok := range tokens[i*size : (i+1)*size] {
			for k := range 4 {
				buf[8+4*j+k] = byte(uint32(tok) >> (8 * k))
			}
		}
		h := fnv.New64a()
		h.Write(buf)
		prev = h.Sum64()
		out = append(out, prev)
	}
	return out
}

// Register records seq's first len(hashes) blocks as cached prefixes, once
// their KV exists in the engine (after the prefill that wrote them). A prefix
// already cached keeps its existing entry.
func (m *Manager) Register(seq engine.SeqID, tokens []int32, hashes []uint64) {
	t, ok := m.tables[seq]
	if !ok {
		return
	}
	for i, h := range hashes {
		if i >= len(t.blocks) || (i+1)*m.size > t.tokens {
			return
		}
		b := t.blocks[i]
		if m.content[b] == nil {
			m.hash[b] = h
			m.content[b] = slices.Clone(tokens[i*m.size : (i+1)*m.size])
		}
		if _, ok := m.cache[h]; !ok {
			m.cache[h] = b
		}
	}
}

// Match finds the longest cached prefix of tokens: how many leading full
// blocks are cached, and a sequence that holds all of them, to Share and Fork
// from. Every matched block's stored tokens are compared, so a hash collision
// shortens a match instead of corrupting one. The source is the lowest
// sequence id holding the prefix, so a simulation picks the same one every run.
func (m *Manager) Match(tokens []int32, hashes []uint64) (n int, src engine.SeqID) {
	var last BlockID
	for i, h := range hashes {
		b, ok := m.cache[h]
		if !ok || !slices.Equal(m.content[b], tokens[i*m.size:(i+1)*m.size]) {
			break
		}
		n, last = i+1, b
	}
	if n == 0 {
		return 0, -1
	}
	src = -1
	for seq, t := range m.tables {
		if len(t.blocks) >= n && t.blocks[n-1] == last && t.tokens >= n*m.size && (src < 0 || seq < src) {
			src = seq
		}
	}
	if src < 0 {
		return 0, -1 // unreachable while Check holds: a cached block is a held block
	}
	return n, src
}

// Holds reports whether seq's table has block b at index i — which, for a
// block of a cached prefix, means seq holds that whole prefix.
func (m *Manager) Holds(seq engine.SeqID, i int, b BlockID) bool {
	t, ok := m.tables[seq]
	return ok && i < len(t.blocks) && t.blocks[i] == b
}

// Refs reports how many tables hold block b.
func (m *Manager) Refs(b BlockID) int { return int(m.refs[b]) }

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
	return slices.Clone(t.blocks)
}

func (m *Manager) Free() int      { return len(m.free) }
func (m *Manager) BlockSize() int { return m.size }

// Cells counts distinct KV cells, given how many tokens each sequence has
// actually filled (fill(seq) <= its reservation). A shared block is counted
// once, however many tables hold it. With nothing shared it is a plain sum.
func (m *Manager) Cells(fill func(engine.SeqID) int) int {
	n := 0
	if m.shared == 0 {
		for seq := range m.tables {
			n += fill(seq)
		}
		return n
	}
	if len(m.cells) != m.total {
		m.cells = make([]int, m.total)
	}
	clear(m.cells)
	for seq, t := range m.tables {
		f := fill(seq)
		for i, b := range t.blocks {
			c := min(m.size, f-i*m.size)
			if c <= 0 {
				break
			}
			m.cells[b] = max(m.cells[b], c)
		}
	}
	for _, c := range m.cells {
		n += c
	}
	return n
}

// Stats is a snapshot of the pool, for metrics and sweeps.
type Stats struct {
	Blocks int // pool size
	Used   int // blocks held by at least one sequence
	Free   int
	Seqs   int // sequences holding blocks
	Tokens int // distinct token cells reserved: a shared block counts once
	Shared int // blocks held by more than one sequence
	// Slack is internal fragmentation: cells inside held blocks that hold no
	// token yet, Used*size - Tokens. At most size-1 per sequence — the bound
	// fixed-size blocks buy, against the per-slot worst case reserved before.
	Slack int
}

// Utilization is the share of the pool's cells holding a token.
func (s Stats) Utilization(size int) float64 {
	return float64(s.Tokens) / float64(s.Blocks*size)
}

func (m *Manager) Stats() Stats {
	s := Stats{Blocks: m.total, Free: len(m.free), Used: m.total - len(m.free), Seqs: len(m.tables), Shared: m.shared}
	s.Tokens = m.Cells(func(seq engine.SeqID) int { return m.tables[seq].tokens })
	s.Slack = s.Used*m.size - s.Tokens
	return s
}

// Check verifies every invariant the manager promises, and is cheap enough to
// run after every mutation in tests (and in the scheduler's assertion mode):
//
//  1. every block is either free (refs 0) or held exactly refs[b] times — a
//     table holding one block twice counts twice, and fails the match
//  2. each table holds exactly ceil(tokens/size) blocks, so slack < size
//  3. a shared block is full in every table holding it, at the same position
//     in each: read-only, and the same prefix for everyone
//  4. every cache entry names a held block registered under that hash
func (m *Manager) Check() error {
	// Reused across calls; names are formatted only on failure. Check runs
	// every tick in the simulator, so allocating per block would dominate it.
	if len(m.seen) != m.total {
		m.seen = make([]int, m.total)
	}
	where := m.seen // tables holding each block
	clear(where)
	var at map[BlockID]int // index each shared block sits at; nil until something is shared
	for _, b := range m.free {
		if b < 0 || int(b) >= m.total {
			return fmt.Errorf("kv: free list holds out-of-range block %d", b)
		}
		if where[b] != 0 {
			return fmt.Errorf("kv: block %d is on the free list twice", b)
		}
		where[b] = -1
		if m.refs[b] != 0 || m.content[b] != nil {
			return fmt.Errorf("kv: free block %d has refs %d / a cached prefix", b, m.refs[b])
		}
	}
	for seq, t := range m.tables {
		if t.tokens < 1 || len(t.blocks) != m.blocksFor(t.tokens) {
			return fmt.Errorf("kv: seq %d holds %d blocks for %d tokens, want %d",
				seq, len(t.blocks), t.tokens, m.blocksFor(t.tokens))
		}
		for i, b := range t.blocks {
			if b < 0 || int(b) >= m.total {
				return fmt.Errorf("kv: seq %d holds out-of-range block %d", seq, b)
			}
			if where[b] < 0 {
				return fmt.Errorf("kv: block %d is both free and held by seq %d", b, seq)
			}
			where[b]++
			if m.refs[b] < 2 {
				continue
			}
			if (i+1)*m.size > t.tokens {
				return fmt.Errorf("kv: shared block %d is not full in seq %d", b, seq)
			}
			if at == nil {
				at = make(map[BlockID]int)
			}
			if j, ok := at[b]; ok && j != i {
				return fmt.Errorf("kv: shared block %d sits at position %d in one table, %d in seq %d", b, j, i, seq)
			}
			at[b] = i
		}
	}
	shared := 0
	for b, n := range where {
		switch {
		case n == 0:
			return fmt.Errorf("kv: block %d leaked: neither free nor held", b)
		case n > 0 && int(m.refs[b]) != n:
			return fmt.Errorf("kv: block %d has refs %d, held by %d tables", b, m.refs[b], n)
		}
		if n > 1 {
			shared++
		}
	}
	if shared != m.shared {
		return fmt.Errorf("kv: shared count %d, %d blocks actually shared", m.shared, shared)
	}
	for h, b := range m.cache {
		if m.refs[b] == 0 || m.content[b] == nil || m.hash[b] != h {
			return fmt.Errorf("kv: cache entry %x names block %d, which does not hold it", h, b)
		}
	}
	return nil
}
