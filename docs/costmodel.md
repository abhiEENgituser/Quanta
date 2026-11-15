# Cost model

The calibrated `sleep()` that replaces the real engine in simulations. This
document records how it was fitted, how well it validates, and — most
importantly — where its claims end.

## Why it exists: the 40-hour arithmetic

A policy sweep worth running is ~20 configs × 5 repeats × 500 requests. At
~128 output tokens per request and ~25 ms/step under load, that is roughly
**40 hours of continuous decode** on a 4-core laptop that thermally cannot
hold peak clocks for 40 hours — the instrument would drift more than the
policies differ. Against the model on a virtual clock, the same sweep is
minutes, and *exact*: in a discrete-event system nothing happens between
events, so skipping the waiting loses no information.

## The model

Two lines, both in microseconds (`internal/engine/costmodel/params.json`,
regenerate with `make calibrate`):

```
prefill(n)  = a + b·n      n   = prompt tokens in one Prefill call
step(ctx)   = c + d·ctx    ctx = tokens already cached when the step runs
```

The context term in `step` is not optional: measured decode grows from ~17 to
~24 ms/step across 40→440 tokens of context, because each step's attention
scans every cached key. (An earlier n=1 claim that decode was flat died on
repeats; the growth survived them.)

## What is calibrated, exactly

**Backend op durations, measured through the real shim client** — socket
round-trip and JSON included — because the synthetic backend must impersonate
the engine *as the scheduler sees it*, not as a bare-metal probe sees it.

Conditions are part of the definition: `-t 3`, engine pinned to cores 0–2,
calibrator on core 3, performance governor (enforced by
`bench/configs/calibrate.sh`), and **thermal steady state** — 60 s of
sustained load before anything is recorded, because a serving engine is
continuously hot and hot equilibrium is the honest operating point. The
fitted parameters carry their own conditions (`meta.mhz_mean`, `engine_args`)
so a future reader can tell what machine state they describe.

## The calibration failure worth remembering (v1)

The first calibrator measured on a machine that heated as the sweep ran:
prefill@512 drifted 3243 → 4165 ms across sweeps (+21%). Worse, lengths ran
in ascending order, so **heat correlated with context length and poisoned the
step slope itself** — a confounded variable, R² 0.44, slope meaningless. The
diagnostics caught it; the fix became the method: thermal warmup to
equilibrium, per-sweep shuffled length order, MHz sampled during recording
with a decline warning, per-x medians across sweeps.

## Fit quality (current params)

```
prefill(n) = -9737us + 8355.8us·n    R² = 0.9998   max|res| = 43.9ms @ n≤512
step(ctx)  = 24122us + 9.02us·ctx    R² = 0.7637   max|res| = 3.2ms
```

- Prefill's negative intercept is the line absorbing mild superlinearity, not
  a real negative cost; `Line.At()` clamps at zero.
- Step's R² is mediocre and flagged at fit time. Per-step samples carry
  RTT/scheduler jitter and post-prefill turbo dips that medians of three
  sweeps cannot fully remove. Validation (below) is the arbiter of whether it
  matters.
- Hot steady state is slower than the cold numbers in `docs/baseline.md`
  (prefill slope 8.4 vs 6.0 µs/token; step intercept 24 vs ~17 ms). Neither is
  wrong — they describe different thermal regimes, and the model deliberately
  describes the serving regime.

## The batch curve (Phase 3): sublinearity quantified

One `llama_decode` advancing B sequences at once, B = 1..6, at a fixed
128-token context per sequence (fixed on purpose: step cost also grows with
ctx, and letting both vary in one sweep would confound them — the v1 lesson,
applied). Shim at `-q 6`; note llama.cpp divides `n_ctx` among sequence slots.

```
step_batch(B) = 14654us + 10883us·B    R² = 0.961    (at ctx≈128)

batch   cost/call   cost/sequence   vs B×solo
  1       25.7ms        25.7ms        100%
  2       32.8ms        16.4ms         64%
  4       55.0ms        13.7ms         54%
  6       76.7ms        12.8ms         50%
```

**Batch 6 costs 50% of six separate calls — batching doubles throughput on
this hardware.** The decomposition: ~14.7 ms fixed per call (the shared weight
read and dispatch) + ~10.9 ms per sequence. The asymptotic ceiling is
slope/solo ≈ 42%, i.e. **~2.4× maximum batching gain on this CPU** — modest
against GPU serving stacks (whose per-sequence slope is tiny relative to the
fixed cost, hence 10–20× gains) because a 4-core CPU is partly compute-bound
even in decode. Same physics, different constants.

Observed artifact, unexplained: cost grows in steps of two — large jumps at
B 2→3 (+20ms) and 4→5 (+19ms), near-flat at 3→4 and 5→6. Presumably a kernel
tiling or thread work-split granularity at `-t 3`. If it holds, even batch
sizes are better value than odd. Worth a look someday; the line fits anyway.

How the synthetic backend prices a batched step: `StepBatch.At(B)` plus the
Step line's per-token slope applied to aggregate context deviation from the
128-token calibration reference. That correction leans on the least-stable
coefficient (below); it amounts to a few percent on top of stable intercepts.

## Known instability: the step-vs-ctx slope

Two calibrations produced slopes of 9.0 and 4.7 µs/ctx (intercepts stable:
24.1 vs 24.9 ms). Across ctx 16→535 the slope contributes only ~2–5 ms of
signal against ±3–4 ms of per-step jitter at hot steady state — **weakly
identified on this hardware at these lengths**. The effect itself is real
(Phase 1 stack ITL grew 17→24 ms over ctx 40→440, unambiguously). Validation
passes with either coefficient because the intercepts dominate; treat
absolute step predictions at extreme contexts with corresponding suspicion.

## The unified model (Phase 4): what a shared pool really costs

Everything above was measured on a **split** cache: each sequence attends over
its own partition. A **unified** cache (shim `-U`) is one shared pool, and
llama.cpp runs every op's attention over

```
n_kv = max(256, pad256(highest occupied cell + 1))     (llama-kv-cache.cpp, get_n_kv)
```

cells of it. The first guess was that a sequence therefore pays for its
neighbours' memory. **On this CPU it mostly does not.** Flash attention is on
(`flash_attn = auto` resolves to enabled), and the CPU kernel skips every cell
the mask hides (`ggml-cpu/ops.cpp`: `if (mv == -INFINITY) continue;`). A query
computes against its own sequence's cells; the rest of the pool costs it only
a scan of the mask. So the model has three parts, the same for both ops:

```
step    = base[B] + α·attended + β·B·n_kv
prefill = a + b·n + α'·attended + β'·n·n_kv

attended (step)    = Σ (ctx_i + 1)              each new token attends its context and itself
attended (prefill) = n·start + n(n+1)/2         causal: token i attends start + i + 1 positions
```

- **base[B] is a table, not a line.** Step cost rises in pairs: B=3 costs about
  what B=4 does, B=5 about what B=6 does (the "steps of two" artifact noted in
  the batch curve, now unambiguous). A straight line through that staircase
  misprices every batch size by ±10%, and a mis-shaped term drags the others
  with it: fitted with a line in B, the n_kv coefficients came out with the
  wrong story. If the staircase holds, **even batch sizes are nearly free
  upgrades from the odd size below them** — a scheduling fact, not just a
  modelling one.
- **attended** is the real attention work, and it explains prefill's
  curvature: a fresh prompt attends itself, n(n+1)/2 cells. A continuation
  (chunked prefill, or the uncached suffix after a prefix-cache hit) pays
  n·start more, and is calibrated directly.
- **B·n_kv** is the mask scan, the only price of memory a sequence does not own.

**How it is measured** (`quanta-calibrate -mode unified`, Phase C of
`make calibrate`; run alone with `PHASES=unified`). Each term needs its own
evidence, so there are three grids:

- **Filler grid.** A filler sequence is prefilled to a chosen size and never
  stepped: it raises n_kv without joining any batch, and without being attended
  to. Own contexts stay short (32 tokens + a 48-step ramp). This pins base[B]
  and β.
- **Context grid.** No filler; B ∈ {2, 4, 6} with own contexts of 128 and 256
  tokens. This pins α.
- **Prefill probes.** Fresh prompts of 16–256 tokens beside fillers of
  0–1536 cells, and the same lengths as continuations of the filler itself
  (start = fill).

Without the filler the terms could not be told apart; `FitLinear` refuses
collinear terms instead of inventing coefficients, and a unit test proves the
grid shape identifies every coefficient. Per-bucket medians, seeded shuffles,
thermal warmup and MHz sampling as for the lines; the report prints residuals
by (B, n_kv), by (B, own context), and for fresh and continued prefills. A row
or column all of one sign means a missing term, whatever R² says.

**What the synthetic backend charges** (`synthetic.NewUnified`): the model at
each op's own contexts, with n_kv from the cells *counted* across all
sequences. Two simplifications, both named in the code: holes (real n_kv
follows the highest occupied cell; the mask scan is the only term they could
move, and it is small) and prefix sharing (a forked sequence is counted as
owning its prefix; step 6).

**Validated under churn, against a control** (`quanta-validate -mode churn`,
Phase 2 of `make validate`). The real scheduler drives a unified shim with 8
sequences of random prompt and output lengths finishing in any order. A
*shadow* backend sends every op to the engine and replays it on a synthetic
twin with its own virtual clock: the twin sees the exact call sequence, so its
state moves in lockstep (cross-checked through PosRange every tick), and the
virtual time each op advances is exactly what the simulator would charge.

The first run failed at −14%, and taught the method its missing piece: prefill
came out 10% slow too, at lengths where the fit was within 1% — the machine,
not the model (the laptop had just been plugged in and was charging). So the
churn is now bracketed by a **control**: shapes the calibration measured, run
on the idle engine just before and after. The verdict is on churn *net of*
the control (does the model's shape hold?), and a control off by more than 5%
is reported as the machine being out of its calibrated state.

**First fit of this design** (B = 1..8, pool 2048, 3 sweeps):

```
step base[B] (ms):  1: 25.5   2: 32.1   3: 52.6   4: 53.6   5: 73.2   6: 76.3   7: 99.2   8: 97.4
step:     +2.81 us per attended cell, +0.47 us per B·n_kv            R² = 0.973  (94 buckets)
prefill:  52.5 ms + 6.92 ms·n + 1.22 us·attended + 1.00 us·n·n_kv     R² = 0.994  (28 buckets)
```

- **The staircase, a third time:** B=3 ≈ B=4, B=5 ≈ B=6, B=7 ≈ B=8.
- **The step model has no pattern left.** Residuals by (B, own context) are
  all within ±3%. By (B, n_kv), they are within ±8%, apart from two thin
  edge buckets.
- **What the shared pool costs a step:** the mask scan, 0.47 µs per query per
  cell. At B=8 over the full pool (2048 cells) that is 7.7 ms, about 8% of the
  step.
- **What a sequence's own context costs:** 2.8 µs per cell. At B=6 with 256
  tokens each that is 4.3 ms.
- **Prefill is the weaker fit, with known structure:**
  - 16-token prompts are overpriced by 15–27%.
  - Continuations from a 1536-token start are underpriced by 12–17% for
    n ≤ 128.
  - Fresh 16-token prompts cost the same with 0 or 1536 cells beside them, so
    the n·n_kv coefficient is probably absorbing drift, not a real mask cost.
  - Each prefill bucket has one sample per sweep. The machine's clock fell
    from 2425 to 1951 MHz during recording (battery charging; the calibrator
    warned), so drift lands straight in those medians.
  - Step 6 (prefix cache) makes continuations the main prefill shape, and
    recalibrates them with repeats and a settled machine.

**Churn validation** (8 slots, 4 minutes, 75 requests; control before and
after):

| | churn total | control before / after | churn net of control |
|---|---|---|---|
| prefill | −1.8% | −3.6% / −3.8% | +1.9% |
| step | −3.0% | +2.0% / +0.7% | −4.2% |

**PASSED.** Step errors by n_kv bucket are flat (−1.8% to −3.9% from 1024 to
1792 cells), so the holes that churn leaves in the pool do not show up in
the measurements. By batch size the errors stay within −5.0% to +1.1%.

**What it changes for step 3's result.** Rerun with each cache shape priced
by its own model: rate 0.6 req/s, 128-token prompts, 16–256 output tokens.

| | in flight | tokens/s | ITL p50 |
|---|---|---|---|
| split, 4 slots | 3.99 | 43.1 | 60 ms |
| unified, 8 slots | 6.31 | 42.9 | 85 ms |

The unified pool holds 58% more requests at once, and **gains no throughput**.
This workload is prefill-bound: at about 1 s per prompt, prefill is most of
the engine's time. On this CPU a bigger batch is also only slightly cheaper
per token: about 12.2 ms per sequence at B=8 against 13.4 ms at B=4, because
the batch curve is steep. More memory buys concurrency. Throughput needs
cheaper prefill (the prefix cache, step 6) or a workload that spends more of
its time in decode. The split and unified rows also come from two
calibration sessions, so differences of a few percent between them are
noise.

The simulator prices unified runs with this model and split runs (`-split`)
with the lines. Phase 3's sweep and spot check model a split cache, because
that is what their real runs used, so they pass `-split` and stay
byte-identical. Comparing split against unified in the simulator compares two
calibrations; unless both were fitted in the same session, the comparison
carries the drift between them (B=1 at ctx 64 is the same computation in both
modes, yet the two models differed by 7% across two sessions).

### Refit, 2026-11-13: one session for all three phases

Step 7 recalibrated split lines, the batch curve, and the unified model in a
single session (`make calibrate`, then `make validate` and the real benches in
the same sitting), so split and unified prices no longer carry day-to-day
drift between them.

```
step base[B] (ms):  1: 23.7   2: 30.6   3: 49.3   4: 50.6   5: 69.1   6: 71.1   7: 90.7   8: 92.2
step:     +5.27 us per attended cell, +0.31 us per B·n_kv           R² = 0.999
prefill:  42.1 ms + 7.41 ms·n + 1.44 us·attended + 0.13 us·n·n_kv    R² = 0.999
```

- **Better fit than the first one** (R² 0.973 → 0.999 for steps, 0.994 →
  0.999 for prefill), on a settled machine. The first fit's known prefill
  problems (drift in single-sample buckets) are not visible in the new R²;
  the churn validation below is the check that counts.
- **The staircase held a fourth time:** B=3 ≈ B=4, 5 ≈ 6, 7 ≈ 8.
- **One coefficient moved a lot and I do not know why:** a sequence's own
  context cost 5.27 µs per cell, against 2.81 before; the mask scan fell from
  0.47 to 0.31 µs. The bases moved the other way (B=1: 25.5 → 23.7 ms). The
  two fits attribute time differently between "base", "own context" and
  "pool scan", and at the contexts this project runs (~200–400 tokens per
  sequence) the totals agree within a few percent, but at long contexts the
  doubled own-context term would matter. The sampler's mean clock (1731 vs
  2188 MHz) averages every logical CPU including idle ones, so it does not
  explain this either. Treat the new split between terms as unexplained until
  a calibration at longer contexts separates them.
- **Churn validation PASSED** on the new fit (8 slots, 4 min): net of control,
  prefill −3.8% and steps −4.9% (before: +1.9%, −4.2%). The controls before
  and after churn read −0.5% / −4.4% for prefill and +0.0% / −0.5% for steps.
- **Consequences for earlier results:** capacities in the simulator rose 3–6%
  and tails shrank ~10%, with no change in any conclusion. The Phase 3 sweep
  (`sweep.csv`) was regenerated from the new fit: the continuous-batching ITL
  cliff still sits at 0.20 req/s, and static's TTFT p99 reaches the 60 s
  ceiling at 0.30 req/s instead of 0.28. One test that sat exactly on that cliff
  (`TestContinuousTradesITLForTTFT`, at 0.20) was moved to 0.22: the cliff is
  a threshold (prefill stalls crossing 1% of gaps), and a few percent of
  clock shifts which side of it a given sample lands on.

## Validation: held-out lengths, hard threshold

`make validate` measures the real engine at prompt lengths **24/96/192/384 —
never used in fitting** — and compares against pure prediction. Agreement on
training points would prove only that least squares works; agreement in the
gaps tests the claim that cost is actually linear. Exit code is the verdict
(worst end-to-end error > 10% fails). Result:

| length | measured | predicted | error |
|---|---|---|---|
| 24 | 1015.7 ms | 1004.6 ms | −1.1% |
| 96 | 1646.9 ms | 1608.9 ms | −2.3% |
| 192 | 2468.5 ms | 2414.6 ms | −2.2% |
| 384 | 4364.5 ms | 4025.9 ms | −7.8% |

**PASSED** (worst −7.8%, mean 3.3%). Plot: `bench/results/validation.png`.
An earlier calibration also passed (worst −9.1%, mean 5.7%) with the error
pattern inverted — worst at short prompts instead of long. The two runs
bracket reality from opposite sides, which is what "a ±5–8% model" means in
practice.

Two properties of the error worth knowing when reading simulated results:

- **The bias is systematic and optimistic**: the model underpredicts latency
  by 3–9%, worst at short prompts (the fixed-overhead end of the lines).
  Absolute simulated latencies are ~5% rosy; *relative* comparisons between
  policies under the same model are largely unaffected.
- Per-op errors reach −14% but partially cancel over a full generation;
  end-to-end — the quantity a simulation integrates — stays within −9%.

## Where the model's claims end

Valid (split lines): single-sequence prefill and decode, prompt lengths ~16–512, context
to ~544, hot steady state, `-t 3` pinned config, this machine, this model
file. Outside that, it is guessing:

- **Batch size**: split batches are priced from the batch curve (B = 1..6
  measured; the sim warns beyond), unified ones from the unified model (B = 1..8).
  Without the matching curve or block, the synthetic backend refuses to price
  them rather than guess.
- **Chunked prefill** (split) is priced as an independent prefill of the
  chunk; attention back into the existing cache is not modelled. Unified
  pricing does see it, through n_kv.
- **Tokenize** is not cost-modelled (microseconds against 25 ms steps); token
  counts are approximated one-per-word, exact for the canonical test prompts.
- **Extrapolation** past ~550 context is unvalidated; the superlinearity that
  bent prefill's intercept will bend further out.
- **EOG**: the synthetic never finishes a sequence on its own — output length
  is policy, owned above the Backend interface.

Recalibrate (`make calibrate` + `make validate`) after: llama.cpp version
bumps, model file changes, thread-config changes, or any hardware change.
The params file's `meta` block says what it was fitted on; trust nothing it
does not claim.
