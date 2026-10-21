package workload

import (
	"math"
	"testing"
	"time"
)

func TestSameSeedSameSchedule(t *testing.T) {
	a, b := New(7, 0.5, 16, 256), New(7, 0.5, 16, 256)
	for i := 0; i < 1000; i++ {
		at1, m1 := a.Next()
		at2, m2 := b.Next()
		if at1 != at2 || m1 != m2 {
			t.Fatalf("request %d differs: (%v,%d) vs (%v,%d)", i, at1, m1, at2, m2)
		}
	}
}

// The schedule is what it claims: mean rate within a few percent over many
// arrivals, output lengths inside the range and covering both ends.
func TestRateAndRange(t *testing.T) {
	const n, rate = 20000, 0.25
	g := New(1, rate, 16, 256)
	var last time.Duration
	lo, hi := math.MaxInt, 0
	for i := 0; i < n; i++ {
		at, m := g.Next()
		if at < last {
			t.Fatalf("arrivals went backwards at %d", i)
		}
		last = at
		lo, hi = min(lo, m), max(hi, m)
	}
	if got := n / last.Seconds(); math.Abs(got-rate)/rate > 0.03 {
		t.Errorf("mean rate %.4f, want %.2f ±3%%", got, rate)
	}
	if lo != 16 || hi != 256 {
		t.Errorf("output lengths span [%d, %d], want [16, 256]", lo, hi)
	}
}
