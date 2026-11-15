# Phase 4: memory management for LLM inference

Quanta is a Go control plane over a C++ shim around llama.cpp, serving
Qwen2.5-0.5B (Q4_K_M) on a 4-core CPU laptop. Phase 4 replaces fixed KV-cache
slots with a shared, block-managed pool, in the way an operating system manages
memory: a block allocator, admission control, preemption, and a prefix cache.

This page leads with what the work found, then how it was measured, then
where the claims end. Every number traces to a committed file (listed at the
end); the long-form detail is in [memory.md](memory.md) and
[costmodel.md](costmodel.md).

## What it found

**1. On this workload, only one change moved throughput: removing prefill.**
Memory policy alone (a shared pool, on-demand growth, preemption) changed
throughput by less than 5% once the pool held 1024+ tokens. The prefix cache
raised capacity by **42%** (46.0 → 65.1 tok/s at a 2048-token pool, simulated,
past saturation), and on the real engine cut time-to-first-token by **8×** at
the median (947 → 117 ms) and **13×** at p99 (2945 → 220 ms).

The reason is that the workload is prefill-bound: about 1 s of prefill per
128-token prompt, against decode steps of tens of milliseconds. More memory
lets more requests sit in the engine; it does not make the engine faster.
Memory limits throughput only while the pool is small (about 32 tok/s at a
512-token pool rising to about 45 by 1536); after that the engine is the
limit, and only removing its work raises the ceiling.

**2. Preemption by recompute works, is correct, and is expensive.** On the
real engine, 45 preemptions and recomputes produced **zero bookkeeping drift**
(positions checked against llama.cpp on every tick, on two separate
runs). A recompute averaged 132 tokens and 1.15 s, and took 10.8% of the
engine's time in the tight-pool configuration. Without an admission watermark
the policy thrashes: 450 preemptions per 1000 requests, p99 time-to-first-token
of 49.6 s against 17.4 s for worst-case reservation. The simulator predicted
the sign and the rate to within 4–13% (390 predicted vs 450 measured), and
under-predicted the tail.

**3. A preempted request is the same model, not the same bits.** A recompute
re-derives the KV through a different kernel (a batched prefill instead of
one-token decodes), so the cached values differ in the last bits, and the
greedy output flipped at a near-tie in 2 of 6 preemption points tested. A
prefix-cache hit and a swap-out/swap-in both copy the saved values and were
**bit-exact** in every case tested (`TestPrefixHitTextMatchesUncached`,
`TestSwapIsExact`). And swap is also **430–1750× cheaper** than recompute on
this CPU, where it is a memcpy (best case; see the GPU caveat below).

**4. A shared pool has a cost model of its own.** A step costs a base that
rises in pairs (B=3 ≈ B=4, 5 ≈ 6, 7 ≈ 8), plus the sequence's own attended
context, plus a small scan over every cell in the pool, because flash
attention skips masked cells but still reads the mask. The fitted model
reaches R² = 0.999 and passes validation against the real engine under churn
(net of an idle-engine control: −3.8% on prefill, −4.9% on steps).

## What each step bought

| Step | Built | Result |
|---|---|---|
| Shared pool | one unified KV cache, 16-token blocks, per-request block tables, reference counts, an invariant checker | 6.3 requests in flight at a 2048 pool, against 4.0 for fixed slots; no change in throughput |
| Cost model | per-batch-size base, attended context, mask scan; churn validation with a control | R² 0.999; validation passed |
| Preemption | on-demand growth, newest-first victim, admission watermark, recompute | zero drift on the real engine; thrash without a watermark |
| Prefix cache | verified block hashes, shared blocks, fork on hit, LRU holder sequences | +42% capacity (simulated); 8× faster first token (real) |
| Swap vs recompute | `swap_out` / `swap_in` in the shim, a microbenchmark | exact; 430–1750× cheaper than recompute on this CPU (below) |

### Throughput and tail against KV capacity

Four ways to spend the same pool, simulated on the one-session cost model, 3
seeds per point ([kv_sweep.png](../bench/results/sim/kv_sweep.png)). Capacity
is throughput at 0.60 req/s; the tail is time-to-first-token p99 at 0.25 req/s:

| pool (tokens) | split slots | reserve | on-demand | on-demand + prefix cache |
|---|---|---|---|---|
| 1024: tok/s | 38.8 | 39.6 | 40.7 | **56.8** |
| 1024: TTFT p99 | 40.3 s | 35.1 s | 30.4 s | **5.3 s** |
| 2048: tok/s | 44.8 | 46.0 | 45.9 | **65.1** |
| 2048: TTFT p99 | 21.6 s | 18.3 s | 17.4 s (1 seed clamped) | **0.7 s** |
| 2048: requests in flight | 3.99 | 6.31 | 7.09 | 7.98 |

Memory policy changes how many requests are in flight (3.99 → 7.09) and the
share of the pool they use; it does not change throughput. The prefix cache
changes both.

## Swap vs recompute

The question: when the pool runs out, is it cheaper to discard a request's KV
and recompute it (step 5), or to park it in memory and copy it back?

**Exactness is measured:** swap restores the saved bytes, so generation
continues bit for bit at every preemption point tested, including the two
where recompute flipped a token.

**Cost, measured** (`make bench-swap`, 2026-11-15, quiet machine, idle engine,
medians of 15 runs, range in brackets; `bench/results/swapbench.csv`):

| context | recompute (prefill) | swap (out + in) | KV moved | swap is |
|---|---|---|---|---|
| 16 tokens | 135 ms [123–233] | 0.31 ms [0.24–0.37] | 0.20 MB | 433× cheaper |
| 64 | 470 ms [459–481] | 0.49 ms [0.44–0.53] | 0.79 MB | 949× |
| 128 | 930 ms [919–1023] | 0.71 ms [0.68–0.76] | 1.57 MB | 1315× |
| 256 | 1860 ms [1858–1867] | 1.11 ms [1.07–1.22] | 3.15 MB | 1682× |
| 384 | 2826 ms [2815–2844] | 1.61 ms [1.56–1.66] | 4.72 MB | 1753× |

- **Swap is three orders of magnitude cheaper here.** Recompute is linear in
  tokens (about 7.4 ms each); swap is a copy of 12.3 KB per token, through
  llama.cpp's state save/restore, at about 7 GB/s inside the shim
  (0.77 ms out + 0.62 ms in for 4.72 MB each way). The ranges are narrow:
  there is no overlap anywhere.
- **What that means for the preemption run.** The measured 45 recomputes
  averaged 132 tokens and 1.15 s each, 51.7 s in all, 10.8% of the engine's
  time. At the swap costs above the same 45 events would take roughly 0.03 s.
  That is arithmetic on the measured costs, **not a run**: the scheduler has no
  swap mode, and a swapped request would also need host memory accounted for
  and a queue of swapped requests.
- **The KV size matches the estimate:** 12,302 bytes per token against the 12,288
  from the architecture (24 layers × K and V × 2 KV heads × 64 × 2 bytes).

**Reading it for a GPU.** Swap wins when prefill throughput (tokens per second)
is below `link bandwidth / (2 × KV bytes per token)`. Over an *assumed* 12 GB/s
link, that is about 490,000 tokens/s for this model; this CPU prefills at about
136 tokens/s, so swap wins by a factor of about 3,600. On a GPU the same
arithmetic holds with a fast prefill and a slow link, and the answer can flip.
Both of those numbers belong to that machine and were not measured here, so the
benchmark gives swap's **best case** (a memcpy, because "host memory" and the
KV pool are the same RAM), not a verdict for GPUs. The formula is the part that
carries over: the decision is prefill speed against link speed per KV byte, and
a larger model raises KV bytes per token and lowers prefill speed together.

**Not measured:** swap next to running neighbours (this was an idle engine: a
recompute inside a loaded batch also pays the mask scan), swap at pool
pressure (it needs room to come back in), and swap inside the scheduler.

## Where the boundary is

The roadmap asked for this to be stated honestly: the block allocator and the
eviction policy are Quanta's; the paging mechanism is llama.cpp's.

**Quanta's:**
- the block allocator, block tables and reference counts (`internal/kv`);
- admission control, the on-demand growth rule, the watermark, the victim
  policy (newest first), preemption and recompute (`internal/sched`);
- prefix hashing with token verification, and the holder sequences that keep
  a prefix alive (`internal/kv`, `internal/sched`);
- a bookkeeping check against the engine on every tick (`PosRange`);
- the cost model and the simulator (`internal/engine/costmodel`,
  `internal/engine/synthetic`, `cmd/quanta-sim`).

**llama.cpp's:**
- where each KV cell physically lives: it places tokens in any free cell
  (`find_slot`), so Quanta's block IDs are accounting identities, not
  addresses;
- the attention kernels, including the masked-cell skip behind the pool-scan
  cost;
- `seq_cp` (a fork is a tag on existing cells, with no failure signal), and
  `llama_state_seq_get_data` / `set_data` behind swap.

**What the boundary cost.**
- **No real paging.** There are no PagedAttention-style block-indexed kernels,
  so a "shared block" is shared accounting plus tagged cells. Fragmentation in
  the real cache (holes after churn) is not modelled; the churn validation
  found no measurable effect from them.
- **A cached prefix needs an owner.** llama.cpp keeps KV only while some
  sequence id owns it, so the prefix cache spends spare sequence ids as
  "holders", a mechanism a paged engine would not need.
- **Pool-wide coupling.** Every sequence pays a scan over every cell in the
  pool (0.31 µs per query per cell, about 5% of a full-batch step at a full pool); a
  per-sequence cache would not.
- **Failures are silent.** `seq_cp` returns nothing, and a wrong accounting
  surfaces as garbled text rather than an error, which is why the per-tick
  check against `PosRange` exists. It has found zero drift in every run.

## Where these claims end

- **One machine, one small model.** A 4-core laptop CPU, a 0.5B model, 105–128
  token prompts, outputs of 16–256 tokens. The prefill-bound finding is a
  property of that cost structure. On a GPU, where prefill is cheap relative to
  decode, memory would matter more and the cache less.
- **Capacity claims are simulated.** The real-engine runs are at 0.2 req/s,
  below capacity, so they confirm correctness, hit rate and latency, not the
  +42%. A past-saturation real run was not made.
- **Real runs are one seed of 100 requests.** A p99 at that size is close to
  the single worst request. The medians and rates are comparable with the
  simulator; the tails are not. The simulator's tail is lighter than the real
  one in the thrash case, and a single seed cannot say how much is luck.
- **The prefix workload is the best case.** Every request in the real run
  shares one prompt (99 of 100 lookups hit, 0 evictions). Several prefixes with
  eviction are simulated, not run.
- **One fitted coefficient is unexplained.** A sequence's own-context cost
  moved from 2.81 to 5.27 µs per cell between two calibrations while totals
  agreed within a few percent at the contexts used. At long contexts the
  difference would matter.
- **Recompute prefills up to 384 tokens are priced past the calibrated
  range** (256), by extrapolation.
- **Only greedy decoding was tested** for exactness. With sampling, the
  recompute difference would be invisible against run-to-run variance.

## Reproduce

```bash
make test                       # unit tests, race detector, lint-clock
make calibrate && make validate # fit the cost model (quiet machine, about half an hour) and referee it
make bench-preempt              # real engine: reserve vs on-demand, -verify on   (~20 min)
make bench-prefix               # real engine: prefix cache off vs on, -verify on (~20 min)
make bench-swap                 # real engine: swap vs recompute                  (a few minutes)
./bench/configs/kv_sweep.sh && python3 bench/plot/plot_kv.py   # the sweep, seconds
```

The real-engine runs refuse to start unless the governor is `performance` and
the machine is on AC power; they warn when load is high. Simulator runs are
deterministic: the same `params.json` and seeds give byte-identical CSVs.

| Claim | File |
|---|---|
| Capacity and tail vs KV pool | `bench/results/sim/kv_sweep.csv` |
| Real preemption run | `bench/results/preempt/*.json`, `sim_*.csv` |
| Real prefix-cache run | `bench/results/prefix/*.json`, `sim_*.csv` |
| Cost model fit | `internal/engine/costmodel/params.json`, `bench/results/calibrate_shim_*.log` |
| Validation under churn | `bench/results/validation_churn.csv` |
| Swap vs recompute | `bench/results/swapbench.csv`, `swapbench.log` |
