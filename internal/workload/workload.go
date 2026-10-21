// Package workload generates the open-loop request schedule shared by the
// simulator (quanta-sim) and the real load generator (quanta-bench). ONE
// generator, not two that promise to draw in the same order: the same seed
// then gives the same arrivals and output lengths on both sides by
// construction, so a real run and a simulated run are the same experiment
// with only the engine swapped.
package workload

import (
	"math/rand/v2"
	"time"
)

// Gen yields Poisson arrivals with uniform output lengths in [outMin, outMax].
// Not safe for concurrent use: draw the schedule from one goroutine.
type Gen struct {
	rng            *rand.Rand
	rate           float64
	outMin, outMax int
	at             time.Duration
}

// New: rate in requests/second; outMin == outMax gives fixed-length outputs
// (the draw still happens, so the stream stays aligned whatever the range).
func New(seed uint64, rate float64, outMin, outMax int) *Gen {
	return &Gen{rng: rand.New(rand.NewPCG(seed, 0)), rate: rate, outMin: outMin, outMax: outMax}
}

// Next returns the next request: its arrival offset from the start of the run
// and its max_tokens. Exponential gaps with mean 1/rate — independent users,
// with the natural bursts that make queues form.
func (g *Gen) Next() (at time.Duration, maxTokens int) {
	g.at += time.Duration(g.rng.ExpFloat64() / g.rate * float64(time.Second))
	return g.at, g.outMin + g.rng.IntN(g.outMax-g.outMin+1)
}
