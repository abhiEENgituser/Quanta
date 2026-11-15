# KV memory policy: reservation, on-demand growth, preemption by recompute

Phase 4 moved the engine onto one shared KV pool (`-U`), accounted for in
fixed-size blocks by `internal/kv`. This document is about the policy on top
of it: **when a request gets memory, and what happens when there is none.**
The mechanism (where the K/V bytes live, which cells are used) stays
llama.cpp's; everything here is Quanta's.

## The two policies

`sched.Config.Memory` picks one.

| | `reserve` (step 3) | `on-demand` (step 5) |
|---|---|---|
| admits when | prompt + `max_tokens` is free | prompt + 1 token is free (+ the watermark) |
| holds | the whole worst case, for life | what it has written, plus one token |
| grows | never | one block when its output crosses a block boundary |
| runs out | cannot | preempts the most recently admitted request |
| wastes | pool reserved for output not written yet, or ever | prefill work redone after a preemption |

Under `reserve`, nothing can run out mid-decode, so nothing is ever
preempted. The cost is memory held for tokens that don't exist yet. When a
client sends a cap (`max_tokens: 512`) and the answer stops by EOS at 80
tokens, it holds memory that is never written at all. A client can't send its
answer's length, so in real serving the waste is the gap between cap and
answer. That gap is exactly what vLLM set out to remove.

Under `on-demand`, memory is held only once it is written. Concurrency is then
limited by what requests actually use, but the pool can now run out, so
something has to give way.

## Preemption by recompute

When a running request needs a block and none is free:

1. **Choose a victim:** the most recently admitted request. Under FCFS that is
   also the latest arrival, and the one with the least progress to lose.
2. **Evict:** `seq_rm` its whole sequence in llama.cpp, release its blocks,
   free its sequence id.
3. **Requeue at the head**, carrying the token ids it has produced. It is the
   next request admitted, ahead of later arrivals.
4. **Recompute** on readmission: one prefill of prompt + output so far. The
   rebuilt cache holds exactly the lost positions, and the token sampled from
   the re-prefill is the one the preemption interrupted. The request loses
   time, and keeps its output so far. Its *future* output is the same model's,
   but not always the same text (see "Same model, not same bits" below).

Three decisions in `internal/sched` hold this together.

- **Growth before admission, within a tick.** Running requests get first claim
  on free blocks; admission spends only what is left. In the other order, a
  request would be admitted (a ~1 s prefill) into memory the batch needs in the
  same tick, then preempted straight back out.
- **Oldest-first growth, newest-first eviction** is the progress guarantee.
  The oldest request is never a victim while anyone else runs. Alone, it
  always fits, because `Submit` checked prompt + `max_tokens` against the pool.
  So it always finishes, and the next-oldest takes its place. No livelock.
- **No retry path for `ErrNoKVSlot`.** llama.cpp places tokens in *any* free
  cells (`find_slot(ubatch, cont=false)`), and the accounted pool is at most
  `n_ctx`. So the engine cannot run out before the block manager does. If it
  ever did, the accounting would be wrong: a bug to surface, not pressure to
  absorb.

Correctness is checked three ways:

- **Exact trace** (`TestPreemptionByRecomputeExactTrace`). The synthetic
  engine's token id is the position it was written at. A recompute that
  repeated or skipped a token would break the sequence `[3 4 5 6 7]`.
- **Every tick under `Verify`.** Each active sequence must hold exactly
  `[0, written)` in the engine, and under on-demand its reservation must
  *equal* what it wrote.
- **The real model** (`TestRecomputeIsSameModelNotSameBits`, shim suite).
  Preempt after k tokens for several k, recompute, and compare with the
  uninterrupted run token by token. It asserts that the first token after the
  recompute is the interrupted one: that is the token a bookkeeping bug (a
  wrong position, a dropped or repeated token) breaks. Beyond that token it
  measures, because there is nothing exact to assert.

### Same model, not same bits

The test preempts a 20-token greedy generation after k tokens, recomputes,
and compares with the uninterrupted run:

| preempted after k | tokens 1–20 vs uninterrupted |
|---|---|
| 1, 2, 4, 12 | identical |
| 8, 16 | identical up to token 20, then the same flip both times |

    uninterrupted: " ... and the second largest in the world. It is also"
    recomputed:    " ... and the second largest in the world. It is located"

The first token after every recompute matched, which is what rules out a
bookkeeping bug. The divergence also doesn't grow with k: k=12 survives while
8 and 16 flip, at the same token, to the same alternative. This text has one
fragile spot, a near-tie at token 20. Whether a recompute lands on the other
side of it is rounding noise, not error that accumulates.

Why rounding differs at all: the uninterrupted run built the generated
positions one decode at a time; the recompute builds them in one prefill of
prompt + k tokens. That is a
different kernel (a batched matrix multiply instead of a matrix-vector one)
with a different summation order, and floating-point addition is not
associative. So the cached K/V values differ in their last bits. Where two
candidate tokens nearly tie, as " also" and " located" do here, greedy's
argmax can land on the other one.

So recompute rebuilds the same model state, not the same bits. Under greedy
decoding, a request's text can depend on whether it was preempted. With
sampling (temperature > 0) the run-to-run variance is far larger and nobody
would notice. vLLM's recompute has the same property; closing it takes
batch-invariant kernels, at a speed cost.

Fork is exact by contrast: `seq_cp` copies the cells, and
`TestForkSharesPrefix` matches the golden text exactly. So is swapping KV out
and back in: `TestSwapIsExact` swaps at k = 1, 2, 4, 8, 12 and 16 (back into a
*different* sequence id) and all 20 tokens match the uninterrupted run every
time, including k = 8 and 16 where recompute flipped. That gives the
swap-vs-recompute comparison (`docs/phase4.md`) a correctness side as well as a cost
side.

## The watermark

Admitting into the last free block is a trap. The running batch crosses block
boundaries every few steps, so the new admission is preempted almost at once,
and its prefill is paid twice. `Config.Watermark` is the number of blocks
admission must leave free, as headroom for the batch to grow into. (vLLM has
the same knob, as a fraction of the pool.)

The exact trace shows its limit. Four requests in a 4-block pool:

- **Watermark 1** still admits a third request on the last spare block, and it
  is preempted 25 ms later.
- **Watermark 2** covers the growth, and the run is identical to `reserve`,
  millisecond for millisecond.

Headroom only helps if it covers the growth.

## What the simulator says

The setup is the standard workload: 8 sequences, a unified cache, 128-token
prompts, outputs uniform in 16–256. Each cell is one 1000-request run at seed 1.

- **Capacity** is throughput at 0.6 req/s, past every configuration's limit.
- **Latency** is measured at 0.2 req/s.
- **cap 512**: every request declares `max_tokens: 512` and stops at its drawn
  length by EOS (`-max-tokens-cap`, simulated by `eosBackend` in quanta-sim).
- **exact**: `max_tokens` *is* the drawn length. That is Phase 3's workload,
  and what the real engine runs with EOS ignored.

| pool | max_tokens | memory | capacity tok/s | in flight | preempt /1k | recompute share | TTFT p99 @0.2 |
|---|---|---|---|---|---|---|---|
| 2048 | exact | reserve | 43.4 | 6.33 | 0 | 0 | 8.8 s |
| 2048 | exact | on-demand w0 | 42.8 | 7.91 | 75 | 3.6% | 5.4 s |
| 2048 | exact | on-demand w16 | 43.4 | 7.75 | 33 | 1.7% | 5.9 s |
| 2048 | cap 512 | reserve | 37.8 | 3.00 | 0 | 0 | 21.5 s |
| 2048 | cap 512 | on-demand w16 | 43.4 | 7.75 | 33 | 1.7% | 5.9 s |
| 1024 | exact | reserve | 38.7 | 2.99 | 0 | 0 | 18.4 s |
| 1024 | exact | on-demand w0 | 31.7 | 4.36 | 838 | 25.2% | 37.8 s (8 saturated) |
| 1024 | exact | on-demand w16 | 39.9 | 3.57 | 98 | 4.8% | 15.5 s |
| 1024 | cap 512 | reserve | 29.4 | 1.00 | 0 | 0 | saturated (p50 12.4 s) |
| 1024 | cap 512 | on-demand w16 | 39.9 | 3.57 | 98 | 4.8% | 15.5 s |

On-demand rows are identical with and without the cap. It never reads
`max_tokens`, and `TestOnDemandIgnoresTheCap` holds the results to byte
equality.

Reading it:

- **When clients send a cap, on-demand wins by a lot.** Reserve holds
  prompt + 512 per request: 3 in flight in a 2048 pool, 1 in a 1024 pool.
  On-demand in the 2048 pool has 15% more capacity and a 3.6× lower TTFT p99.
  In the 1024 pool, a load that reserve cannot carry at all, on-demand serves.
- **When lengths are exact and memory is roomy, they tie on throughput.** The
  workload is prefill-bound (see `costmodel.md`, "First fit of this design").
  On-demand still holds more requests and cuts TTFT p99, because requests stop
  queueing behind memory reserved for future tokens.
- **When memory is tight and there is no watermark, on-demand thrashes.** In a
  1024 pool there are 0.84 preemptions per request, recompute takes a quarter
  of the engine, and capacity falls 18% below reserve's. A
  16-block watermark (a quarter of this pool) cuts preemptions 8.6× and edges
  past reserve.

**Why recompute is this expensive here.** By the cost model, a 128-token
prefill costs 1.08 s on this CPU, about ten decode steps of a full batch of 8.
A recompute of prompt + 100 generated tokens costs 1.9 s, and one at the
longest (384 tokens) costs 3.2 s. Every running request stalls behind it.
On a GPU, prefill is cheap relative to decode and the same policy costs far
less. That cost structure is why the
alternative, swapping KV out instead of recomputing it, is worth measuring
(step 8).

## Prefix cache (step 6)

Requests that start with the same tokens (a system prompt, say) have identical
KV for that prefix. With `PrefixCache` on:

- **Hashing.** Each full 16-token block of a prompt is hashed together with
  everything before it. A match is confirmed against the stored tokens, so a
  hash collision can only shorten a match.
- **A hit** forks the matched blocks (`seq_cp`, no compute; exact, unlike
  recompute) and prefills only the rest. The last prompt token is never
  cached: the engine needs it prefilled to produce the first output.
- **Shared blocks** are reference-counted and counted once in memory. Only
  full blocks are shared, so nobody ever appends to a shared block.
- **Holders** are spare sequence ids that keep a prefix alive after its last
  request finishes. A request that missed keeps its whole prompt. The first
  hit trims the holder to what was actually shared. When memory is short,
  holders are evicted first, least recently used, before anyone waits or is
  preempted.

Simulated, 8 sequences in a 2048-token pool, 128-token prompts, reserve
memory. Capacity is throughput at 0.6 req/s; latency is at 0.25 req/s.

| shared prefix | cache | holders | capacity tok/s | TTFT p50 | TTFT p99 | ITL p99 | prompt tokens from cache |
|---|---|---|---|---|---|---|---|
| any | off | – | 46.3 | 1108 ms | 18.3 s | 1099 ms | 0 |
| 64 | on | 0 | 56.9 | 648 ms | 3.2 s | 585 ms | 37.1% |
| 64 | on | 2 | 56.9 | 589 ms | 3.2 s | 585 ms | 50.0% |
| 96 | on | 0 | 65.6 | 387 ms | 1.3 s | 337 ms | 53.6% |
| 96 | on | 2 | 65.6 | 337 ms | 0.73 s | 320 ms | 75.0% |

(Fitted 2026-11-13, one session for all three cost-model phases.)

- **This is the first Phase 4 change that raises throughput.** Prefill is the
  bottleneck, and the cache removes prefill: +42% capacity at a 96-token
  prefix. TTFT p99 drops 25×, and ITL p99 drops too, because each admission
  stalls the batch for a shorter prefill.
- **Holders matter below capacity, not at it.** At 0.25 req/s the engine
  often empties, and without a holder the prefix dies with its last request.
  At overload someone is always running with it.
- **Limits:**
  - only prompts are cached, not generated tokens;
  - a hit is priced by the continuation prefill model, which step 4 found
    underprices long starts. The real run below prices a hit about 25%
    too high rather than too low, so no recalibration was needed for this
    claim;
  - capacity (past saturation) is the simulator's claim: the real run below
    is at 0.2 req/s, below capacity.

### On the real engine

`make bench-prefix` (2026-11-13, quiet machine, `bench/results/prefix/`):
the same 105-token prompt on every request, 100 requests at 0.2 req/s, seed 1,
8 sequences + 2 holders, a 2048-token pool, `-verify` on, cache off then on,
each beside the simulator on the same workload.

| cache | side | tok/s | TTFT p50 | TTFT p99 | ITL p99 | prompt tokens from cache |
|---|---|---|---|---|---|---|
| off | real | 27.0 | 947 ms | 2945 ms | 955 ms | 0 |
| off | sim | 26.9 | 899 ms | 2988 ms | 892 ms | 0 |
| on | real | 27.0 | 117 ms | 220 ms | 93 ms | 90.5% |
| on | sim | 27.0 | 147 ms | 256 ms | 77 ms | 90.5% |

- **The text is unchanged by a hit.** `TestPrefixHitTextMatchesUncached`
  (96 of the 105 prompt tokens forked, the last 9 prefilled): all 20 generated
  tokens are identical to the uncached run. A hit is exact because the fork
  copies cells and the suffix prefill sees the same K/V; the recompute flip
  does not appear.
- **Correct, and used:** 99 of 100 lookups hit (the first has nothing to hit),
  9504 of 10500 prompt tokens came from cache, zero bookkeeping drift with
  forks and holders checked against llama.cpp every tick, every request
  finished.
- **The saving is real:** TTFT p50 falls 8× (947 → 117 ms) and p99 13×
  (2945 → 220 ms). The ITL p99 falls 10× too: each admission stalled the
  running batch for a ~0.9 s prefill, and now stalls it for ~0.1 s.
- **The hit rate is exact** (90.5% both sides): block hashing and the
  simulator's accounting agree. The simulator **overprices a hit by ~25%**
  on the median (147 vs 117 ms) and 16% at p99 (256 vs 220): conservative, so the capacity predictions above
  are, if anything, low.
- **Throughput is identical on purpose.** 0.2 req/s is below capacity, so
  both runs serve everything that arrives. The capacity gain is the
  simulator's prediction; a real run past saturation (0.4–0.6 req/s, where
  tails are clamped at 60 s) would test it. Not run.
- **One request only (100 requests with one prompt, so one prefix)** exercises
  the best case: every lookup after the first hits and nothing is evicted
  (0 evictions, 1 retained). Several prefixes with fewer holders, which
  evicts, is simulated (the 4-group run) but not run on the real engine.

## Throughput and tail against KV capacity (step 7a)

Run `./bench/configs/kv_sweep.sh && python3 bench/plot/plot_kv.py`
writes `bench/results/sim/kv_sweep.{csv,png}` in seconds, deterministically
(a rerun is byte-identical). Five pool sizes, 3 seeds each, 1000 requests,
four ways to spend the same pool on the same workload:

- **split**: fixed slots of pool/384 tokens each, at most 4 (a request needs up to
  128 + 256 tokens; a 1024 pool seats 2, not 4);
- **reserve** and **on-demand** (watermark = a quarter of the pool): unified pool;
- **on-demand + prefix cache** (2 holders): the same, on prompts that share a
  96-token system prompt. A shared prefix alone changes no price, so the other
  three see the same requests.

Capacity is throughput at 0.60 req/s (past every configuration's limit); the
tail is TTFT p99 at 0.25 req/s. Medians of 3 seeds, fitted 2026-11-13 with all
three cost-model phases (split, batch, unified) in one session, tok/s:

| pool | split | reserve | on-demand | on-demand + prefix cache |
|---|---|---|---|---|
| 512 | 31.9 | 32.0 | 33.4 | 43.7 |
| 768 | 38.8 | 40.6 | 37.2 | 51.4 |
| 1024 | 38.8 | 39.6 | 40.7 | 56.8 |
| 1536 | 44.8 | 44.5 | 44.2 | 64.3 |
| 2048 | 44.8 | 46.0 | 45.9 | 65.1 |

TTFT p99 at 0.25 req/s, seconds ("sat" = seeds of 3 that hit the 60 s
histogram ceiling, so the value is clamped, not measured):

| pool | split | reserve | on-demand | on-demand + prefix cache |
|---|---|---|---|---|
| 512 | 60 (sat 3) | 60 (sat 3) | 60 (sat 3) | 28.8 |
| 768 | 40.3 | 33.3 | 46.5 (sat 3) | 10.3 |
| 1024 | 40.3 | 35.1 | 30.4 | 5.3 |
| 1536 | 21.6 | 20.9 | 22.4 | 0.8 |
| 2048 | 21.6 | 18.3 | 17.4 (sat 1) | 0.7 |

What it says:

- **On this workload, memory policy alone moves throughput only a little.**
  Split, reserve and on-demand sit within about 5% of each other from 1024 up
  (45–46 tok/s at 2048) and within 9% below that: at 768, on-demand is 8%
  under reserve. Seeds spread by about 1 tok/s. The workload is prefill-bound:
  giving requests more or less KV changes how many are in flight (a pool of
  2048 holds 6.3 reserved vs 4.0 split), not how fast the engine prefills.
- **The prefix cache is the only line that separates:** +42% capacity over
  reserve at 2048 and +31% over on-demand even at 512, because it removes
  prefill work. Its tail is lower by 1–2 orders of magnitude from 1024 up.
- **Tight pools hurt on-demand:** at 768 it is 8% below reserve (37.2 vs
  40.6) and preempts 146 times per 1000 requests; at 512, 291. The price shows
  in panel (c); prefix-cache runs preempt more at small pools (578 at 512;
  probably because more requests fit, which was not tested) and fall to ~0 at
  2048.
- **Small pools saturate everyone at 0.25 req/s.** At 512 every non-cache
  configuration hits the 60 s ceiling: that load is past what a 512-token
  pool can serve.
- **Split plateaus at 1536** because it is capped at 4 slots (its batch curve
  was calibrated to 6, and the workload seats 4 at 1536).

Caveats specific to this sweep:

- **Exact output lengths only.** Real clients send a cap, and reserve is much
  worse under a cap (see "What the simulator says"): this sweep deliberately
  keeps Phase 3's workload.
- **The split and unified prices now come from one session**, so the gaps
  between split, reserve and on-demand are policy, not calibration drift.
  (The first sweep, on prices from different days, put all three within
  15%; the one-session fit moved every capacity up 2–6% and left the shape
  unchanged.)
- **The prefix-cache line is a prediction at capacity.** The real run covers
  the below-capacity part (previous section): hits, correctness and TTFT.

## Where these claims end

- **The EOS model is the simulator's.** The real engine runs with EOS ignored
  (`-E`), so the cap rows have no real counterpart. They rest on the cost
  model, and on the scheduler never reading `max_tokens` under on-demand
  (tested).
- **Recompute prefills reach 384 tokens**, but the unified prefill fit was
  measured up to n = 256. The longest recomputes are priced by extrapolation
  along a modelled quadratic, not measured.
- **The watermark is in blocks, not a fraction**, and the best value depends
  on the pool and the batch's growth rate. The table shows w0 and w16 only;
  the curve, with KV capacity on the x-axis, is step 7.
- **Recompute is not bit-exact** on the real engine (above). The simulator's
  synthetic tokens cannot show that, and the bench's `-verify` checks
  positions, not text.
- **One victim policy.** Newest-first only. Fewest-blocks-first or
  least-progress-first were not explored.
- **The real-engine check is one seed of 100 requests** (below). Its medians
  and preemption rate are comparable with the simulator's; its p99s are
  close to the single worst request, and are not.

## On the real engine

`make bench-preempt`, run twice on 2026-11-06 (browser open) and 2026-11-13
(quiet machine: AC power, battery full, governor `performance`, browser and
chat apps closed). Artefacts in `bench/results/preempt/` are the quiet run.

- **Engine:** a unified shim with 8 sequences and 2048 cells, EOS ignored.
- **Pool:** `quantad` accounts for 1024 tokens, so the block manager runs out
  before llama.cpp does.
- **Workload:** 100 requests at 0.2 req/s with seed 1, the first 20 s not
  recorded. 105-token prompts, outputs uniform in 16–256.
- **`-verify` on:** every tick checks every sequence's positions against
  llama.cpp.
- **Simulator:** the same workload, priced by the cost model fitted the same
  session (`make calibrate`, then `make validate`: churn net of control
  −3.8% prefill, −4.9% steps).

Quiet run:

| memory | side | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | preempt /1k | recompute share |
|---|---|---|---|---|---|---|---|---|
| reserve | real | 26.9 | 909 ms | 17.4 s | 45 ms | 85 ms | 0 | 0 |
| reserve | sim | 26.9 | 921 ms | 13.7 s | 52 ms | 75 ms | 0 | 0 |
| on-demand w0 | real | 26.9 | 1037 ms | 49.6 s | 59 ms | 1954 ms | 450 | 10.8% |
| on-demand w0 | sim | 26.9 | 940 ms | 30.1 s | 54 ms | 1760 ms | 390 | 8.9% |

- **Correctness: zero drift, twice.** Quiet run: 45 real preemptions, 45
  recomputes, 5937 tokens re-prefilled, bookkeeping checked against llama.cpp
  after every tick. The earlier run: 47 preemptions, 6119 tokens, same result.
  Every recorded request ended by length in both runs (94 of 94), and none
  failed.
- **The preemption rate is predicted, with a bias:** real 450 and 470 per 1000
  requests (quiet, browser-open) against 390 and 450 simulated. The simulator
  is low by 4–13%. Recompute share is 10.8% vs 8.9% (quiet), 12.1% vs 10.3%
  (browser-open). A real recompute averaged 132 tokens and 1.15 s.
- **Medians and throughput match the simulator** (TTFT p50 within 12%, ITL p50
  within 15%, throughput identical: 0.2 req/s is below capacity, so both
  policies serve what arrives).
- **The policy's sign is predicted.** Without a watermark, on-demand is worse
  on every tail, real and simulated: TTFT p99 (49.6 s vs 17.4 s real), 8
  requests over 60 s end to end, and an ITL p99 of ~2 s, which is the whole
  batch stalled behind a recompute. This 1024-pool, w0 configuration is the
  thrash case from the table above; it was chosen to exercise recompute as
  hard as possible, not to flatter it.
- **The real tail is heavier than the simulated one**, in both runs (49.6 vs
  30.1 s here). With 94 recorded requests a p99 is close to the single worst
  request, and near thrash a small underestimate of recompute cost compounds
  through the queue: preempted requests wait longer, so more arrive, so there
  is more pressure. The simulator underpredicting preemptions by ~10% is
  enough to start that. A single seed cannot say how much of the gap is this
  and how much is luck.
- **An earlier explanation did not hold.** The browser-open run's heavier tail
  was blamed on a 9% lower mean clock. In the quiet run the clock sampler
  read the *opposite* difference (reserve 1783 MHz, on-demand 2079 MHz) with
  the same tail pattern. The sampler averages every logical CPU, idle ones
  included, so it is not a measure of engine speed; the tail gap is the
  policy's, not the machine's.
