// Command quanta-swapbench measures the two ways to survive a preemption on
// the real engine: throw the KV away and recompute it (one prefill of n
// tokens), or park it in memory and bring it back (swap_out + swap_in).
//
// For each context size, over -reps repeats on an otherwise idle engine:
//
//	recompute  Prefill(n tokens)               wall time at the client
//	swap       SwapOut(seq) + SwapIn(seq')     wall time at the client, and
//	                                           the shim's own time inside it
//
// Then the arithmetic that generalises past this machine: swap beats
// recompute exactly when prefill throughput (tokens/s) is below
// bandwidth / (2 × KV bytes per token), because a swap moves the KV out and
// back and a recompute moves nothing. The bandwidth is an ASSUMPTION for any
// link that is not memcpy (-link-gbps); only memcpy is measured here.
//
// Honest limit: the engine is a CPU, so "host memory" and the KV pool are the
// same RAM and a swap is a memcpy. This is swap's best case, not a verdict for
// a GPU, where the buffer sits across PCIe. The break-even line is how to read
// this result for one.
//
// Start the shim first:  ./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -s /tmp/quanta-swap.sock -t 3 -q 2 -U
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/abhiEENgituser/Quanta/internal/engine/shim"
)

func main() {
	var (
		socket = flag.String("socket", "/tmp/quanta-swap.sock", "shim unix socket")
		sizes  = flag.String("sizes", "16,64,128,256,384", "context sizes (tokens) to measure")
		reps   = flag.Int("reps", 10, "repeats per size; medians are reported")
		warm   = flag.Int("warmup", 2, "discarded repeats per size")
		link   = flag.Float64("link-gbps", 12, "ASSUMED bandwidth of a non-memcpy swap link, GB/s (PCIe 3.0 x16 is ~12 effective); not measured")
		out    = flag.String("out", "bench/results/swapbench.csv", "CSV output ('' = none)")
	)
	flag.Parse()

	c, err := shim.Dial(*socket)
	if err != nil {
		log.Fatalf("quanta-swapbench: %v (start the shim: see the file's doc)", err)
	}
	defer c.Close()
	info, err := c.Info()
	if err != nil || info.NSeqMax < 2 {
		log.Fatalf("quanta-swapbench: need a shim with -q 2 or more (info %+v, err %v)", info, err)
	}

	// Token values never change a prefill's cost; only the count does.
	base, err := c.Tokenize("The capital of France is", true)
	if err != nil {
		log.Fatal(err)
	}
	prompt := func(n int) []int32 {
		t := make([]int32, 0, n)
		for len(t) < n {
			t = append(t, base...)
		}
		return t[:n]
	}

	f, err := openCSV(*out)
	if err != nil {
		log.Fatal(err)
	}
	if f != nil {
		defer f.Close()
		fmt.Fprintln(f, "n,reps,prefill_ms,prefill_min_ms,prefill_max_ms,swap_ms,swap_min_ms,swap_max_ms,swap_out_ms,swap_in_ms,shim_out_ms,shim_in_ms,bytes,bytes_per_token,speedup")
	}

	fmt.Printf("shim: unified=%v n_ctx=%d  reps=%d (+%d warmup)\n\n", info.Unified, info.NCtx, *reps, *warm)
	fmt.Printf("%6s | %-26s | %-26s | %-18s | %9s | %8s\n", "tokens", "recompute (prefill)", "swap (out + in)", "inside the shim", "KV size", "speedup")
	var bytesPerTok float64
	var lastPrefillTPS float64
	for _, n := range parseInts(*sizes) {
		toks := prompt(n)
		var pre, sw, swOut, swIn, shOut, shIn []float64
		var bytes int
		for r := 0; r < *reps+*warm; r++ {
			must0(c.Evict(0, 0, -1)) // an idle engine: nothing beside the sequence measured
			t0 := time.Now()
			must(c.Prefill(0, toks, 0))
			dPre := time.Since(t0) // the recompute: a fresh prefill of n tokens

			t0 = time.Now()
			s, err := c.SwapOut(0)
			dOut := time.Since(t0)
			must(err)
			t0 = time.Now()
			i, err := c.SwapIn(1, s.Handle)
			dIn := time.Since(t0)
			must(err)
			must0(c.Evict(1, 0, -1))

			if r < *warm {
				continue
			}
			pre = append(pre, ms(dPre))
			sw = append(sw, ms(dOut+dIn))
			swOut, swIn = append(swOut, ms(dOut)), append(swIn, ms(dIn))
			shOut, shIn = append(shOut, float64(s.Micros)/1000), append(shIn, float64(i.Micros)/1000)
			bytes = s.Bytes
		}
		bytesPerTok = float64(bytes) / float64(n)
		pm, sm := median(pre), median(sw)
		lastPrefillTPS = float64(n) / (pm / 1000)
		fmt.Printf("%6d | %8.1f ms [%6.1f–%6.1f] | %8.2f ms [%6.2f–%6.2f] | out %5.2f in %5.2f ms | %6.2f MB | %7.0f×\n",
			n, pm, slices.Min(pre), slices.Max(pre), sm, slices.Min(sw), slices.Max(sw),
			median(shOut), median(shIn), float64(bytes)/1e6, pm/sm)
		if f != nil {
			fmt.Fprintf(f, "%d,%d,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.0f,%.1f\n", n, *reps, pm,
				slices.Min(pre), slices.Max(pre), sm, slices.Min(sw), slices.Max(sw), median(swOut), median(swIn),
				median(shOut), median(shIn), bytes, bytesPerTok, pm/sm)
		}
	}

	// The break-even, in tokens per second of prefill.
	be := (*link * 1e9) / (2 * bytesPerTok)
	fmt.Printf("\nKV size: %.0f bytes per token (%.1f KB).\n", bytesPerTok, bytesPerTok/1e3)
	fmt.Printf("Swap beats recompute when prefill runs below  bandwidth / (2 x KV bytes per token).\n")
	fmt.Printf("  over a %.0f GB/s link (ASSUMED, not measured): break-even %.0f tokens/s of prefill\n", *link, be)
	fmt.Printf("  this CPU's prefill: ~%.0f tokens/s  ->  swap wins by a factor of ~%.0f\n", lastPrefillTPS, be/lastPrefillTPS)
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

func median(x []float64) float64 {
	y := slices.Clone(x)
	slices.Sort(y)
	return y[len(y)/2]
}

func parseInts(list string) []int {
	var out []int
	for _, f := range strings.Split(list, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < 1 {
			log.Fatalf("quanta-swapbench: bad size %q", f)
		}
		out = append(out, n)
	}
	return out
}

func openCSV(path string) (*os.File, error) {
	if path == "" {
		return nil, nil
	}
	return os.Create(path)
}

func must(err error) {
	if err != nil {
		log.Fatalf("quanta-swapbench: %v", err)
	}
}
func must0[T any](_ T, err error) { must(err) }
