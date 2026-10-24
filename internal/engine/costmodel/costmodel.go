// Package costmodel holds the fitted cost parameters that let a calibrated
// sleep() impersonate the real engine, plus the least-squares fitting used to
// produce them.
//
// The model is two lines, both demanded by measured data (docs/baseline.md):
//
//	prefill(n)  = a + b·n    n   = prompt tokens submitted in one Prefill
//	step(ctx)   = c + d·ctx  ctx = tokens already cached when the step runs
//
// Decode is NOT a constant — the context-length term exists because a single
// n=1 "20.27ms" claim died on repeats while the growth itself (17→24ms over
// 40→440 ctx) survived them.
//
// Both lines were measured on a split cache, where each sequence attends over
// its own partition. A unified cache (Phase 4) shares one pool, and has its
// own model: the Unified block below — a per-batch-size base, the attention
// actually computed, and a mask scan across the whole shared pool.
//
// Params are calibrated against Backend OP durations measured through the
// real shim client — socket round-trip included — because the synthetic
// backend's job is to impersonate the engine as the scheduler sees it, not as
// a bare-metal probe sees it.
package costmodel

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"time"
)

// Line is y = Intercept + Slope·x, in microseconds, with its fit diagnostics
// carried alongside — a parameter file you cannot judge is a parameter file
// you cannot trust.
type Line struct {
	InterceptUS float64 `json:"intercept_us"`
	SlopeUS     float64 `json:"slope_us_per_token"`
	R2          float64 `json:"r2"`
	N           int     `json:"n_points"`
	MaxAbsResUS float64 `json:"max_abs_residual_us"`
}

// At evaluates the line, clamped at zero — a fitted negative intercept must
// never produce a negative duration for tiny x.
func (l Line) At(x float64) time.Duration {
	us := l.InterceptUS + l.SlopeUS*x
	if us < 0 {
		us = 0
	}
	return time.Duration(us) * time.Microsecond
}

type Params struct {
	// Prefill duration as a function of prompt tokens.
	Prefill Line `json:"prefill"`
	// Single decode-step duration as a function of current context length.
	Step Line `json:"step"`
	// Batched decode-step duration as a function of batch size, measured at
	// BatchRefCtx tokens of context per sequence. The sublinearity of this
	// line versus B × Step is the entire economic case for batching.
	// Optional until the batch sweep has run (Phase 3).
	StepBatch   Line `json:"step_batch,omitempty"`
	BatchRefCtx int  `json:"batch_ref_ctx,omitempty"`

	// Unified prices a unified KV cache (shim -U), where every op attends over
	// the whole shared pool. The lines above describe a split cache and stay
	// as they are: Phase 3's results were measured on one. Optional until the
	// unified calibration has run (Phase 4).
	Unified *Unified `json:"unified,omitempty"`

	Meta struct {
		FittedAt   string  `json:"fitted_at"`
		Source     string  `json:"source"`
		EngineArgs string  `json:"engine_args"`
		MHzMean    float64 `json:"mhz_mean,omitempty"`
		MHzMin     float64 `json:"mhz_min,omitempty"`
		Notes      string  `json:"notes,omitempty"`
	} `json:"meta"`
}

func Load(path string) (Params, error) {
	var p Params
	data, err := os.ReadFile(path)
	if err != nil {
		return p, fmt.Errorf("costmodel: %w", err)
	}
	if err := json.Unmarshal(data, &p); err != nil {
		return p, fmt.Errorf("costmodel: parse %s: %w", path, err)
	}
	if p.Prefill.N == 0 || p.Step.N == 0 {
		return p, fmt.Errorf("costmodel: %s has unfitted lines — run make calibrate", path)
	}
	if u := p.Unified; u != nil {
		// Coefficients are only meaningful against the features they were
		// fitted on; a file from a different model version must not be
		// evaluated with this one's.
		if u.BatchMax < 2 || !sameTerms(u.Step.Terms, StepTerms(u.BatchMax)) || !sameTerms(u.Prefill.Terms, PrefillTerms) {
			return p, fmt.Errorf("costmodel: %s unified terms %v / %v, this build expects %v / %v — recalibrate",
				path, u.Step.Terms, u.Prefill.Terms, StepTerms(max(u.BatchMax, 2)), PrefillTerms)
		}
	}
	return p, nil
}

// LoadLines loads a params file for a calibrator that is about to replace
// its unified block: the split lines must be fitted, and whatever unified
// block is there — perhaps from an older model shape Load would refuse — is
// dropped.
func LoadLines(path string) (Params, error) {
	var p Params
	data, err := os.ReadFile(path)
	if err != nil {
		return p, fmt.Errorf("costmodel: %w", err)
	}
	if err := json.Unmarshal(data, &p); err != nil {
		return p, fmt.Errorf("costmodel: parse %s: %w", path, err)
	}
	if p.Prefill.N == 0 || p.Step.N == 0 {
		return p, fmt.Errorf("costmodel: %s has unfitted lines — run make calibrate", path)
	}
	p.Unified = nil
	return p, nil
}

func sameTerms(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func (p Params) Save(path string) error {
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

// Fit computes ordinary least squares for y = a + b·x, with R² and the
// largest absolute residual. The residual matters as much as R²: our own
// prefill fit scored R²=0.995 while hiding real curvature — R² near 1 is
// necessary, never sufficient. Callers print residuals; humans judge them.
func Fit(xs, ys []float64) (Line, error) {
	n := len(xs)
	if n != len(ys) {
		return Line{}, fmt.Errorf("costmodel: %d xs vs %d ys", n, len(ys))
	}
	if n < 3 {
		return Line{}, fmt.Errorf("costmodel: need >=3 points, got %d", n)
	}

	var sx, sy float64
	for i := range xs {
		sx += xs[i]
		sy += ys[i]
	}
	mx, my := sx/float64(n), sy/float64(n)

	var sxx, sxy float64
	for i := range xs {
		dx := xs[i] - mx
		sxx += dx * dx
		sxy += dx * (ys[i] - my)
	}
	if sxx == 0 {
		return Line{}, fmt.Errorf("costmodel: all x identical — cannot fit a slope")
	}

	b := sxy / sxx
	a := my - b*mx

	var ssRes, ssTot, maxRes float64
	for i := range xs {
		res := ys[i] - (a + b*xs[i])
		ssRes += res * res
		d := ys[i] - my
		ssTot += d * d
		if r := math.Abs(res); r > maxRes {
			maxRes = r
		}
	}
	r2 := 1.0
	if ssTot > 0 {
		r2 = 1 - ssRes/ssTot
	}

	return Line{InterceptUS: a, SlopeUS: b, R2: r2, N: n, MaxAbsResUS: maxRes}, nil
}

// Linear is y = Intercept + Σ Coef[i]·x[i] over named terms, in microseconds:
// Line's sibling for costs with more than one driver. The term names travel
// with the coefficients so a params file says what it is a function of.
type Linear struct {
	Terms       []string  `json:"terms"`
	InterceptUS float64   `json:"intercept_us"`
	CoefUS      []float64 `json:"coef_us"`
	R2          float64   `json:"r2"`
	N           int       `json:"n_points"`
	MaxAbsResUS float64   `json:"max_abs_residual_us"`
}

// At evaluates the model, clamped at zero like Line.At.
func (l Linear) At(x ...float64) time.Duration {
	us := l.InterceptUS
	for i, c := range l.CoefUS {
		us += c * x[i]
	}
	if us < 0 {
		us = 0
	}
	return time.Duration(us) * time.Microsecond
}

// FitLinear is ordinary least squares for y = a + Σ b_i·x_i. Each row of xs
// is one point's term values. Columns are centred before solving the normal
// equations: B (~8) and B·n_kv (~16000) differ by three orders of magnitude,
// and centring is what keeps that system well conditioned. Same diagnostics
// as Fit, same caveat: R² near 1 is necessary, never sufficient.
func FitLinear(terms []string, xs [][]float64, ys []float64) (Linear, error) {
	n, k := len(xs), len(terms)
	if n != len(ys) {
		return Linear{}, fmt.Errorf("costmodel: %d rows vs %d ys", n, len(ys))
	}
	if n < k+2 {
		return Linear{}, fmt.Errorf("costmodel: need >= %d points for %d terms, got %d", k+2, k, n)
	}
	mx := make([]float64, k)
	var my float64
	for i, row := range xs {
		if len(row) != k {
			return Linear{}, fmt.Errorf("costmodel: row %d has %d values, want %d", i, len(row), k)
		}
		for j, v := range row {
			mx[j] += v / float64(n)
		}
		my += ys[i] / float64(n)
	}

	// 1. Normal equations on centred data: (XᵀX) b = Xᵀy, k×k.
	a := make([][]float64, k)
	for j := range a {
		a[j] = make([]float64, k+1) // augmented: last column is Xᵀy
	}
	for i, row := range xs {
		for j := 0; j < k; j++ {
			dj := row[j] - mx[j]
			for l := 0; l < k; l++ {
				a[j][l] += dj * (row[l] - mx[l])
			}
			a[j][k] += dj * (ys[i] - my)
		}
	}

	// 2. Gaussian elimination with partial pivoting. A pivot near zero means
	//    two terms carry the same information at the measured points — the
	//    data cannot tell their coefficients apart, so refuse to invent them.
	spread := make([]float64, k) // each column's own sum of squares, the scale a pivot is judged on
	for j := range spread {
		spread[j] = a[j][j]
	}
	for c := 0; c < k; c++ {
		p := c
		for r := c + 1; r < k; r++ {
			if math.Abs(a[r][c]) > math.Abs(a[p][c]) {
				p = r
			}
		}
		a[c], a[p] = a[p], a[c]
		if math.Abs(a[c][c]) <= 1e-10*spread[c] {
			return Linear{}, fmt.Errorf("costmodel: terms %v are collinear at these points", terms)
		}
		for r := 0; r < k; r++ {
			if r == c {
				continue
			}
			f := a[r][c] / a[c][c]
			for l := c; l <= k; l++ {
				a[r][l] -= f * a[c][l]
			}
		}
	}
	coef := make([]float64, k)
	icept := my
	for j := range coef {
		coef[j] = a[j][k] / a[j][j]
		icept -= coef[j] * mx[j]
	}

	// 3. Diagnostics, as Fit.
	var ssRes, ssTot, maxRes float64
	for i, row := range xs {
		pred := icept
		for j, v := range row {
			pred += coef[j] * v
		}
		res := ys[i] - pred
		ssRes += res * res
		d := ys[i] - my
		ssTot += d * d
		if r := math.Abs(res); r > maxRes {
			maxRes = r
		}
	}
	r2 := 1.0
	if ssTot > 0 {
		r2 = 1 - ssRes/ssTot
	}
	return Linear{Terms: append([]string(nil), terms...), InterceptUS: icept, CoefUS: coef,
		R2: r2, N: n, MaxAbsResUS: maxRes}, nil
}

// KVPad is llama.cpp's attention padding (llama-kv-cache.cpp, get_n_kv): an
// op attends over the cache's used cells rounded UP to a multiple of 256, and
// never fewer than 256, so the compute graph keeps its shape between steps.
const KVPad = 256

// NKV is the attention width of an op when `cells` cells of a unified cache
// are occupied (counting the cells the op itself writes). llama.cpp measures
// the highest occupied cell, not the count: the two agree while placement is
// compact, and holes left by finished sequences make the real value larger.
// Counting is what Quanta can know; the churn validation measures the gap.
func NKV(cells int) int {
	return max(KVPad, (cells+KVPad-1)/KVPad*KVPad)
}

// The unified model's shape, as measured (docs/costmodel.md). Three parts:
//
//   - a base cost per op shape. For a step that is a TABLE over batch size,
//     not a line: on this CPU cost rises in pairs (B=3 costs about what B=4
//     does), and a line through that staircase misprices every B by ±10%.
//   - attended: the cells the op's query tokens actually compute against.
//     The CPU flash-attention kernel skips every masked cell, so a sequence
//     pays for its OWN context, not for its neighbours'.
//   - the mask scan: every query still reads the mask across all n_kv cells
//     of the shared pool. That, and only that, is what memory a sequence
//     does not own costs it.
//
// The term names are stored with the coefficients; Load refuses a file whose
// terms differ, because coefficients mean nothing against other features.
var PrefillTerms = []string{"n", "attended", "n*n_kv"}

// StepTerms: the intercept is B=1's base; "B=k" is k's base on top of it.
func StepTerms(batchMax int) []string {
	var t []string
	for b := 2; b <= batchMax; b++ {
		t = append(t, fmt.Sprintf("B=%d", b))
	}
	return append(t, "attended", "B*n_kv")
}

// StepAttended counts what a decode step computes against: each sequence's
// new token attends its ctx cached positions plus itself.
func StepAttended(ctxSum, batch int) int { return ctxSum + batch }

// PrefillAttended counts it for n prompt tokens placed at start..start+n-1:
// token i attends start+i+1 positions (causal), n·start + n(n+1)/2 in all.
// A fresh prompt's is quadratic in n: self-attention over the prompt itself.
func PrefillAttended(n, start int) int { return n*start + n*(n+1)/2 }

// StepX is one step's term values; b must be within 1..batchMax.
func StepX(b, attended, nkv, batchMax int) []float64 {
	x := make([]float64, batchMax+1)
	if b >= 2 {
		x[b-2] = 1
	}
	x[batchMax-1] = float64(attended)
	x[batchMax] = float64(b * nkv)
	return x
}

func PrefillX(n, attended, nkv int) []float64 {
	return []float64{float64(n), float64(attended), float64(n * nkv)}
}

// Unified is the unified-cache cost model.
type Unified struct {
	Step    Linear `json:"step"`    // one decode call: B sequences, one token each
	Prefill Linear `json:"prefill"` // n tokens of one sequence

	// The calibrated range. Outside it the model extrapolates; callers warn.
	BatchMax  int `json:"batch_max"`
	PoolCells int `json:"pool_cells"`

	// Conditions during recording, as for the lines.
	MHzMean float64 `json:"mhz_mean,omitempty"`
	MHzMin  float64 `json:"mhz_min,omitempty"`
}

// Base is the step's per-B cost at zero attention: the intercept plus B's
// table entry. Past the table it extends the mean slope across it — the
// staircase beyond BatchMax is unmeasured, so this is a guess, and the
// simulator warns when it is used.
func (u Unified) Base(b int) float64 {
	at := func(b int) float64 {
		if b < 2 {
			return u.Step.InterceptUS
		}
		return u.Step.InterceptUS + u.Step.CoefUS[b-2]
	}
	if b <= u.BatchMax {
		return at(b)
	}
	slope := (at(u.BatchMax) - at(1)) / float64(u.BatchMax-1)
	return at(u.BatchMax) + slope*float64(b-u.BatchMax)
}

// StepAt prices a decode call over `batch` sequences whose cached contexts
// sum to ctxSum, with `cells` occupied once this step's tokens are placed.
func (u Unified) StepAt(batch, ctxSum, cells int) time.Duration {
	k := u.BatchMax
	us := u.Base(batch) +
		u.Step.CoefUS[k-1]*float64(StepAttended(ctxSum, batch)) +
		u.Step.CoefUS[k]*float64(batch*NKV(cells))
	return Linear{InterceptUS: us}.At()
}

// PrefillAt prices n tokens placed at start (0 for a fresh prompt; the
// cached prefix length for a continuation), with `cells` occupied once placed.
func (u Unified) PrefillAt(n, start, cells int) time.Duration {
	return u.Prefill.At(PrefillX(n, PrefillAttended(n, start), NKV(cells))...)
}
