package demo

import (
	"context"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

func goodParams() SimParams {
	return SimParams{PromptTokens: 128, SharedPrefix: 96, OutMax: 256, Rate: 0.5, Pool: 1024, Slots: 8}
}

func TestSimValidate(t *testing.T) {
	if err := goodParams().Validate(); err != nil {
		t.Fatalf("defaults must be valid: %v", err)
	}
	bad := map[string]func(*SimParams){
		"prompt too long":        func(p *SimParams) { p.PromptTokens = 2000 },
		"shared covers prompt":   func(p *SimParams) { p.SharedPrefix = p.PromptTokens },
		"output too long":        func(p *SimParams) { p.OutMax = 1000 },
		"rate zero":              func(p *SimParams) { p.Rate = 0 },
		"pool past calibration":  func(p *SimParams) { p.Pool = 4096 },
		"batch past calibration": func(p *SimParams) { p.Slots = 16 },
		"request never fits":     func(p *SimParams) { p.Pool = 256; p.OutMax = 256 },
	}
	for name, mutate := range bad {
		p := goodParams()
		mutate(&p)
		if p.Validate() == nil {
			t.Errorf("%s: want an error, got none", name)
		}
	}
}

func TestStagesAreCumulative(t *testing.T) {
	st := Stages(goodParams())
	if len(st) != 4 {
		t.Fatalf("want 4 stages, got %d", len(st))
	}
	has := func(s Stage, flag string) bool { return slices.Contains(s.Flags, flag) }

	if !slices.Equal(st[0].Flags, []string{"-slots", "1"}) {
		t.Errorf("naive must run one request at a time: %v", st[0].Flags)
	}
	if has(st[1], "-memory") || has(st[1], "-prefix-cache") {
		t.Errorf("batching alone must not turn on later features: %v", st[1].Flags)
	}
	if !has(st[2], "on-demand") || has(st[2], "-prefix-cache") {
		t.Errorf("on-demand stage: %v", st[2].Flags)
	}
	if !has(st[3], "on-demand") || !has(st[3], "-prefix-cache") {
		t.Errorf("cache stage keeps on-demand and adds the cache: %v", st[3].Flags)
	}
}

func TestParseRow(t *testing.T) {
	row, err := ParseRow([]string{"policy", "throughput_tps", "prefix_cache"}, "continuous,41.44,true\n")
	if err != nil {
		t.Fatal(err)
	}
	if row["policy"] != "continuous" || row["throughput_tps"] != 41.44 || row["prefix_cache"] != true {
		t.Fatalf("got %v", row)
	}
	if _, err := ParseRow([]string{"a", "b"}, "1"); err == nil {
		t.Fatal("a short row must be an error")
	}
}

// The real simulator, if it has been built: the numbers must come back, the
// cache stage must hit on a shared prefix, and the others must not.
func TestRunSimWithRealBinary(t *testing.T) {
	const bin = "../../bench/bin/quanta-sim"
	if _, err := os.Stat(bin); err != nil {
		t.Skip("quanta-sim not built")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	res, err := RunSim(ctx, bin, "../engine/costmodel/params.json", goodParams())
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 4 {
		t.Fatalf("want 4 stages, got %d", len(res))
	}
	for _, r := range res {
		if tps, ok := r.Row["throughput_tps"].(float64); !ok || tps <= 0 {
			t.Fatalf("%s: throughput_tps = %v", r.ID, r.Row["throughput_tps"])
		}
	}
	if hit := res[3].Row["hit_pct"].(float64); hit <= 0 {
		t.Errorf("cache stage on a shared prefix: hit_pct = %v", hit)
	}
	for _, r := range res[:3] {
		if hit := r.Row["hit_pct"].(float64); hit != 0 {
			t.Errorf("%s has no cache, yet hit_pct = %v", r.ID, hit)
		}
	}
	if !strings.Contains(res[0].Name, "Naive") {
		t.Errorf("first stage should be naive: %q", res[0].Name)
	}
}
