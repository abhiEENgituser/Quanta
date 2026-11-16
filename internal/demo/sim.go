package demo

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"
)

// Every simulator run is the same seeded thousand requests, so the same
// sliders always give the same numbers. The page reports both.
const (
	SimSeed     = 1
	SimRequests = 1000
)

// SimParams are the workload and machine the page's sliders describe.
type SimParams struct {
	PromptTokens int     `json:"prompt_tokens"`
	SharedPrefix int     `json:"shared_prefix"` // leading prompt tokens every request has in common
	OutMax       int     `json:"out_max"`       // most tokens a request generates
	Rate         float64 `json:"rate"`          // arrivals per second
	Pool         int     `json:"pool"`          // KV pool, in tokens
	Slots        int     `json:"slots"`         // concurrent sequences in the batching stages
}

// Validate keeps the simulator inside the range its cost model was fitted on
// (prompts to 1024 tokens, pools to 2048, batches to 8). Outside it the
// simulator would still answer, but the answer would be a guess.
func (p SimParams) Validate() error {
	switch {
	case p.PromptTokens < 16 || p.PromptTokens > 1024:
		return fmt.Errorf("prompt_tokens must be in [16, 1024], got %d", p.PromptTokens)
	case p.SharedPrefix < 0 || p.SharedPrefix >= p.PromptTokens:
		return fmt.Errorf("shared_prefix must be in [0, prompt_tokens), got %d", p.SharedPrefix)
	case p.OutMax < 16 || p.OutMax > 256:
		return fmt.Errorf("out_max must be in [16, 256], got %d", p.OutMax)
	case p.Rate < 0.05 || p.Rate > 2:
		return fmt.Errorf("rate must be in [0.05, 2] requests/s, got %g", p.Rate)
	case p.Pool < 256 || p.Pool > 2048:
		return fmt.Errorf("pool must be in [256, 2048] tokens, got %d", p.Pool)
	case p.Slots < 1 || p.Slots > 8:
		return fmt.Errorf("slots must be in [1, 8], got %d", p.Slots)
	case p.PromptTokens+p.OutMax > p.Pool:
		return fmt.Errorf("a request (%d prompt + %d output) does not fit the %d-token pool",
			p.PromptTokens, p.OutMax, p.Pool)
	}
	return nil
}

// Stage is one rung of the waterfall: the same workload, one more feature on.
type Stage struct {
	ID    string
	Name  string
	Flags []string // quanta-sim flags that differ from the rung below
}

// Stages returns the four rungs, each adding to the one before:
// naive serving, then continuous batching, then on-demand KV, then the
// prefix cache. The settings are the KV sweep's (bench/configs/kv_sweep.sh):
// a watermark of a quarter of the pool, and two cache holders.
func Stages(p SimParams) []Stage {
	n := strconv.Itoa(p.Slots)
	wm := strconv.Itoa(p.Pool / 16 / 4)
	onDemand := []string{"-slots", n, "-memory", "on-demand", "-watermark", wm}
	return []Stage{
		{"naive", "Naive serving", []string{"-slots", "1"}},
		{"batching", "+ Continuous batching", []string{"-slots", n}},
		{"ondemand", "+ On-demand KV", onDemand},
		{"cache", "+ Prefix cache", append(append([]string{}, onDemand...), "-prefix-cache", "-holders", "2")},
	}
}

// common is every flag the four stages share: the workload itself. The shared
// prefix is passed to all of them, because on its own it changes no price
// (TestSharedPrefixAloneChangesNothing); only the cache stage uses it.
func (p SimParams) common(params string) []string {
	return []string{
		"-params", params,
		"-ctx", strconv.Itoa(p.Pool),
		"-rate", strconv.FormatFloat(p.Rate, 'f', -1, 64),
		"-prompt-tokens", strconv.Itoa(p.PromptTokens),
		"-shared-prefix", strconv.Itoa(p.SharedPrefix),
		"-out-min", strconv.Itoa(min(16, p.OutMax)),
		"-out-max", strconv.Itoa(p.OutMax),
		"-seed", strconv.Itoa(SimSeed), "-requests", strconv.Itoa(SimRequests), "-csv",
	}
}

// StageResult is one rung's summary row, column name to value.
type StageResult struct {
	ID   string         `json:"id"`
	Name string         `json:"name"`
	Row  map[string]any `json:"row"`
}

// RunSim runs the four stages with quanta-sim, side by side. The simulator
// never reads the wall clock, so the same parameters always give the same
// numbers; and one run takes about a tenth of a second.
func RunSim(ctx context.Context, bin, params string, p SimParams) ([]StageResult, error) {
	header, err := exec.CommandContext(ctx, bin, "-csv-header").Output()
	if err != nil {
		return nil, fmt.Errorf("sim header: %w", runErr(err))
	}
	cols := strings.Split(strings.TrimSpace(string(header)), ",")

	stages := Stages(p)
	out := make([]StageResult, len(stages))
	errs := make([]error, len(stages))
	var wg sync.WaitGroup
	for i, st := range stages {
		wg.Add(1)
		go func() {
			defer wg.Done()
			args := append(append([]string{}, st.Flags...), p.common(params)...)
			raw, err := exec.CommandContext(ctx, bin, args...).Output()
			if err != nil {
				errs[i] = fmt.Errorf("%s: %w", st.ID, runErr(err))
				return
			}
			row, err := ParseRow(cols, string(raw))
			if err != nil {
				errs[i] = fmt.Errorf("%s: %w", st.ID, err)
				return
			}
			out[i] = StageResult{ID: st.ID, Name: st.Name, Row: row}
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// runErr adds the program's own stderr to an exit error: "exit status 1"
// alone says nothing about which flag it disliked.
func runErr(err error) error {
	var ee *exec.ExitError
	if errors.As(err, &ee) && len(ee.Stderr) > 0 {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(string(ee.Stderr)))
	}
	return err
}

// ParseRow pairs a CSV row with its header. Numbers become numbers and
// true/false become booleans, so the page can use them without parsing.
func ParseRow(cols []string, line string) (map[string]any, error) {
	vals := strings.Split(strings.TrimSpace(line), ",")
	if len(vals) != len(cols) {
		return nil, fmt.Errorf("row has %d fields, header has %d", len(vals), len(cols))
	}
	row := make(map[string]any, len(cols))
	for i, c := range cols {
		switch v := vals[i]; {
		case v == "true":
			row[c] = true
		case v == "false":
			row[c] = false
		default:
			if f, err := strconv.ParseFloat(v, 64); err == nil {
				row[c] = f
			} else {
				row[c] = v
			}
		}
	}
	return row, nil
}
