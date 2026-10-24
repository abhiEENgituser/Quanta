package costmodel

import (
	"math"
	"path/filepath"
	"testing"
	"time"
)

func TestFitRecoversExactLine(t *testing.T) {
	// y = 1000 + 6·x, exactly. The fit must recover it and report R²=1.
	xs := []float64{16, 64, 128, 256, 512}
	ys := make([]float64, len(xs))
	for i, x := range xs {
		ys[i] = 1000 + 6*x
	}

	l, err := Fit(xs, ys)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(l.InterceptUS-1000) > 1e-6 || math.Abs(l.SlopeUS-6) > 1e-9 {
		t.Fatalf("got y = %.3f + %.6f·x, want 1000 + 6·x", l.InterceptUS, l.SlopeUS)
	}
	if l.R2 < 0.999999 || l.MaxAbsResUS > 1e-6 {
		t.Fatalf("exact data should fit exactly: r2=%v maxres=%v", l.R2, l.MaxAbsResUS)
	}
}

func TestFitReportsImperfection(t *testing.T) {
	// Superlinear data (quadratic term) fitted with a line: R² should stay
	// high — the trap our real prefill fit demonstrated — while the residual
	// gives the game away. Both diagnostics must survive into the result.
	xs := []float64{16, 64, 128, 256, 512}
	ys := make([]float64, len(xs))
	for i, x := range xs {
		ys[i] = 1000 + 6*x + 0.004*x*x
	}

	l, err := Fit(xs, ys)
	if err != nil {
		t.Fatal(err)
	}
	if l.R2 > 0.99999 {
		t.Fatalf("curved data reported as a perfect line: r2=%v", l.R2)
	}
	if l.MaxAbsResUS < 10 {
		t.Fatalf("curvature should show in residuals, got max %v", l.MaxAbsResUS)
	}
}

func TestLineAtClampsNegative(t *testing.T) {
	// Our real prefill fit produced intercept -68ms. A cost model must never
	// hand the simulator a negative duration for a tiny prompt.
	l := Line{InterceptUS: -68000, SlopeUS: 6000}
	if d := l.At(5); d != 0 {
		t.Fatalf("At(5) = %v, want clamp to 0", d)
	}
	if d := l.At(100); d != 532*time.Millisecond {
		t.Fatalf("At(100) = %v, want 532ms", d)
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	p := Params{}
	p.Prefill = Line{InterceptUS: 30000, SlopeUS: 6800, R2: 0.99, N: 20}
	p.Step = Line{InterceptUS: 16500, SlopeUS: 17, R2: 0.97, N: 120}
	p.Meta.Source = "test"
	p.Meta.EngineArgs = "-t 3"

	path := filepath.Join(t.TempDir(), "params.json")
	if err := p.Save(path); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Prefill != p.Prefill || got.Step != p.Step {
		t.Fatalf("round trip changed params:\n got %+v\nwant %+v", got, p)
	}
}

func TestLoadRejectsUnfitted(t *testing.T) {
	path := filepath.Join(t.TempDir(), "params.json")
	if err := (Params{}).Save(path); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("empty params loaded without error — synthetic would run on zeros")
	}
}

func TestFitLinearRecoversExactPlane(t *testing.T) {
	// A known step model, sampled on the shape of the real calibration: a
	// filler grid (short contexts, n_kv swept) plus a context grid (B in
	// {2,4,6}, own contexts long). The fit must recover every coefficient —
	// which is also the proof that this design can tell the terms apart.
	const bmax = 8
	bases := []float64{24000, 31400, 50300, 51800, 70700, 73700, 92500, 95400}
	model := func(b, att, nkv int) float64 { return bases[b-1] + 6*float64(att) + 0.4*float64(b*nkv) }
	var xs [][]float64
	var ys []float64
	add := func(b, ctx, fill int) {
		cells := fill + b*(ctx+1)
		att, nkv := StepAttended(b*ctx, b), NKV(cells)
		xs = append(xs, StepX(b, att, nkv, bmax))
		ys = append(ys, model(b, att, nkv))
	}
	for _, fill := range []int{0, 448, 896, 1344} {
		for b := 1; b <= bmax; b++ {
			for ctx := 32; ctx < 80; ctx += 16 {
				add(b, ctx, fill)
			}
		}
	}
	for _, b := range []int{2, 4, 6} {
		for _, ctx := range []int{128, 160, 256, 288} {
			add(b, ctx, 0)
		}
	}
	l, err := FitLinear(StepTerms(bmax), xs, ys)
	if err != nil {
		t.Fatal(err)
	}
	u := Unified{Step: l, BatchMax: bmax}
	for b := 1; b <= bmax; b++ {
		if math.Abs(u.Base(b)-bases[b-1]) > 1e-6 {
			t.Errorf("base(B=%d) = %v, want %v", b, u.Base(b), bases[b-1])
		}
	}
	if c := l.CoefUS[bmax-1]; math.Abs(c-6) > 1e-9 {
		t.Errorf("attended coef = %v, want 6", c)
	}
	if c := l.CoefUS[bmax]; math.Abs(c-0.4) > 1e-9 {
		t.Errorf("B*n_kv coef = %v, want 0.4", c)
	}
	if l.R2 < 0.999999 || l.MaxAbsResUS > 1e-6 {
		t.Errorf("exact data should fit exactly: r2=%v maxres=%v", l.R2, l.MaxAbsResUS)
	}
	// Past the table, the base extends the mean slope across it.
	if got, want := u.Base(10), bases[7]+2*(bases[7]-bases[0])/7; math.Abs(got-want) > 1e-6 {
		t.Errorf("base(10) = %v, want %v", got, want)
	}
}

func TestFitLinearRefusesCollinearTerms(t *testing.T) {
	// Every point at n_kv = 256 and a fixed context — what a sweep without
	// the filler and the context grid would produce. B·n_kv is then just 256
	// times B, which the per-B table already says, and attended moves in
	// lockstep with B: the fit must refuse rather than split one effect
	// between several coefficients.
	var xs [][]float64
	var ys []float64
	for b := 1; b <= 8; b++ {
		for i := 0; i < 2; i++ {
			xs = append(xs, StepX(b, StepAttended(b*32, b), 256, 8))
			ys = append(ys, 20000+3000*float64(b))
		}
	}
	if _, err := FitLinear(StepTerms(8), xs, ys); err == nil {
		t.Fatal("fit of collinear terms returned coefficients")
	}
}

func TestNKVMatchesLlamaPadding(t *testing.T) {
	for _, c := range []struct{ cells, want int }{
		{0, 256}, {1, 256}, {256, 256}, {257, 512}, {1024, 1024}, {1025, 1280}, {2048, 2048},
	} {
		if got := NKV(c.cells); got != c.want {
			t.Errorf("NKV(%d) = %d, want %d", c.cells, got, c.want)
		}
	}
}

func TestLoadRejectsUnifiedFromAnotherModel(t *testing.T) {
	p := Params{}
	p.Prefill = Line{InterceptUS: 30000, SlopeUS: 6800, N: 6}
	p.Step = Line{InterceptUS: 16500, SlopeUS: 17, N: 120}
	p.Unified = &Unified{
		Step:     Linear{Terms: []string{"B", "n_kv", "B*n_kv"}, CoefUS: []float64{1, 2, 3}, N: 9},
		Prefill:  Linear{Terms: PrefillTerms, CoefUS: []float64{1, 2, 3}, N: 9},
		BatchMax: 2,
	}
	path := filepath.Join(t.TempDir(), "params.json")
	if err := p.Save(path); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("unified block fitted on other terms loaded without error")
	}
	p.Unified.Step.Terms, p.Unified.Step.CoefUS = StepTerms(2), []float64{1, 2, 3}
	if err := p.Save(path); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Unified == nil || got.Unified.StepAt(2, 300, 302) != p.Unified.StepAt(2, 300, 302) {
		t.Fatalf("unified block did not round-trip: %+v", got.Unified)
	}
}
