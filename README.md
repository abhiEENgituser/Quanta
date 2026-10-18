# Quanta

**An operating system control plane for LLM inference.**

One model. One machine. More demand than capacity. Quanta is the scheduler and memory manager that decides which requests run, who gets KV cache, who gets preempted when memory runs out, and how to stop one heavy tenant from starving everyone else.

---

## The Problem

`llama.cpp` gives you one primitive: *advance these sequences by one step*. It is an execution engine, not a server—no queues, no tenants, no concept that anyone is waiting.

On a local CPU (`Qwen2.5-0.5B-Q4_K_M`), a single decode step takes **~18 ms**. A typical 128-token answer takes **~2.3 seconds**. 

Now let 20 clients send a request at the exact same second. Serve them the naive way—first-come, first-served, running each to completion before starting the next:

| Client | Sees their first word (TTFT) at |
|---|---|
| 1st | 0.1 s |
| 10th | ~21.0 s |
| 20th | **~44.0 s** |

Nothing is broken and the model is not slow. **Nobody is deciding anything.** That is the gap Quanta fills.

Three physical realities make LLM scheduling genuinely hard rather than merely fiddly:

1. **Memory demand grows while a job runs:** Every active request’s KV cache expands by one token per decode step. Memory is a moving target, not a static reservation made at admission.
2. **Output lengths are unknown a priori:** You cannot know if a request will generate 10 tokens or 2,000 until it emits an EOS token. Without known job durations, textbook shortest-job-first scheduling is impossible.
3. **Prefill and decode interfere with each other:** Admitting a new request with a 1,000-token prompt requires a heavy, compute-bound prefill pass. If you run it unchunked, every active streaming user freezes until that prompt finishes processing.

You are allocating a dynamically growing resource to jobs of unknown duration, in real time, with strict latency targets.

---

## What Quanta Decides

| Subsystem | The question it answers every cycle |
|---|---|
| **Admission Control** | Can we meet this request's latency SLO? Start now, queue, or shed load (`HTTP 429`)? |
| **Continuous Batching** | Which queued requests join the active set this step? How large is the prefill chunk budget? |
| **KV Cache Tracking** | How much KV cell capacity is free, who holds what, and which prefixes can be shared? |
| **Preemption & Eviction** | Memory is full mid-generation—whose sequence gets killed, and how do we recover it later? |
| **Multi-Tenant Fairness** | Tenant A just dumped 500 batch jobs. How does Tenant B's interactive chat still get served in $<200\text{ ms}$? |

Concretely, Quanta is a tight control loop. Every iteration:

```text
anybody hit EOS or max_tokens?  → retire sequence, free its KV cells
KV capacity dangerously low?    → pick a victim (lowest priority / youngest), preempt & evict
queued requests waiting?        → run Virtual Token Counter (VTC) fairness check
                                → admit prefill chunks up to the step token budget
                                → pack active decode sequences + prefill chunks into a single batch
                                → dispatch binary step command to the C++ engine
```

Every one of those decisions trades one pain for another:
* **Batch more sequences** → system throughput rises, but Inter-Token Latency (ITL) gets choppier for everyone currently streaming.
* **Admit large prompts eagerly** → Time-To-First-Token (TTFT) improves for newcomers, but active streams suffer head-of-line blocking unless prefill is chunked.
* **Preempt under memory pressure** → you prevent an Out-Of-Memory stall right now, but pay double compute to prefill that evicted sequence again later.

**There is no configuration that eliminates these tensions.** The deliverable of this repository is not a single "optimized" number—it is the measured Pareto curves across these tradeoffs and a defensible argument for where to sit on them.

---

## Why This Is a Systems Project, Not an AI Project

The Go control plane never reads a string, never touches a logit, and never multiplies a weight matrix. The only facts it knows about a request are:
* It belongs to `tenant_id` under `SLO_Class` (`Interactive` vs. `Batch`).
* It holds $N$ tokens of KV cache.
* It has waited $W$ milliseconds in the queue and consumed $C$ units of virtual service.

Those are the exact facts an operating system kernel knows about a process:

| Operating System | Quanta Control Plane |
|---|---|
| Process / Thread | Inference Request |
| CPU Time Slice | Step Token Budget (Chunked Prefill + Decode) |
| Physical RAM Pages | `llama_kv_cache` Cell Ranges |
| Page Tables | Per-Sequence Logical-to-Physical Cell Map |
| OOM Killer / Swap Out | Sequence Preemption & KV Eviction |
| `EAGAIN` / Fork Refusal | Admission Load Shedding |
| CFS (Completely Fair Scheduler) | Virtual Token Counter (VTC) across Tenants |

### Dual-Backend Execution: Real Engine vs. Calibrated Cost Model

Running a single parameter sweep across eviction and fairness policies takes ~40 hours of wall-clock inference on a 4-core laptop CPU. Furthermore, a laptop CPU is *compute-bound* at small batch sizes, whereas production GPUs are *memory-bandwidth-bound* (where decoding 16 tokens takes nearly the same wall time as decoding 1 token).

To test scheduling policies under both regimes without waiting days, Quanta swaps out the C++ engine for a **calibrated piecewise cost model**:

$$T_{\text{step}}(B_{\text{decode}}, N_{\text{prefill}}) = c_0 + c_1 \cdot B_{\text{decode}} + c_2 \cdot N_{\text{prefill}}$$

The scheduler executes the exact same code path against two hardware profiles:
1. **Profile A (Measured Local CPU):** Calibrated directly from `llama.cpp` benchmarks on `Qwen2.5-0.5B`.
2. **Profile B (Simulated A100 GPU):** Parameterized from published vLLM latency curves, including simulated PCIe bandwidth penalties for KV swap-vs-recompute comparisons.

---

## Borrowed vs. Built Here

* **Borrowed (`llama.cpp`):** The C++ library executes the forward pass (`llama_decode`) and owns physical KV buffer storage (`llama_kv_self_*`). Rewriting SIMD/AVX matrix kernels in Go would be pointless.
* **Built Here (`Quanta`):** Everything that decides *policy* over that mechanism. Dynamic batch formation, chunked prefill budgeting, logical KV cell allocation, victim selection, multi-tenant fair queuing, and SLO-aware load shedding.

> **The boundary in one line:** `llama.cpp` is the MMU and ALU; Quanta is the kernel scheduler and memory allocator.

*(Note: `llama-server` is deliberately excluded. It bundles its own internal continuous batching loop, which would mean benchmarking someone else's scheduling policy and calling it ours.)*

---

## Architecture

```text
               HTTP / SSE Clients (Multi-Tenant Load Generator)
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Go Control Plane                                                        │
│                                                                         │
│  ┌─────────────────────┐      ┌──────────────────────────────────────┐  │
│  │  Admission Control  │─────▶│         Multi-Tenant Queues          │  │
│  │ (SLO & Quota Check) │      │ (Interactive Priority / Batch VTC)   │  │
│  └─────────────────────┘      └──────────────────┬───────────────────┘  │
│                                                  │                      │
│                                                  ▼                      │
│  ┌─────────────────────┐      ┌──────────────────────────────────────┐  │
│  │  KV Cell Allocator  │◀────▶│      Step Scheduler & Preemptor      │  │
│  │ (Logical Slot Map & │      │ (Iteration Batching, Chunked Prefill,│  │
│  │  Watermarks)        │      │  Victim Selection: Drop & Recompute) │  │
│  └─────────────────────┘      └──────────────────┬───────────────────┘  │
└──────────────────────────────────────────────────┼──────────────────────┘
                                                   │
                         Unix Domain Socket        │ (Length-Prefixed Binary
                         IPC Boundary              │  Protocol — Zero JSON GC)
                                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ C++ Execution Shim (`quanta-worker`)                                    │
│  • Stateless policy executor: translates step commands to `llama_batch` │
│  • Executes `llama_kv_cache_seq_rm` on evicted sequence cell ranges     │
│  • Calls `llama_decode()` and samples next token ID                     │
├─────────────────────────────────────────────────────────────────────────┤
│ `libllama.so` (llama.cpp core)                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Implementation Details

* **Zero-Policy C++ Shim over Binary IPC:** The Go scheduler talks to a lightweight C++ wrapper around `libllama` over a Unix domain socket using a compact, fixed-layout binary wire protocol (`encoding/binary`). Avoiding CGo prevents Go runtime thread-pinning overhead, and avoiding JSON eliminates serialization jitter on the 18ms hot path.
* **Explicit KV Cache Manipulation:** Go maintains the source-of-truth logical allocation table and watermarks. When preemption occurs, Go issues explicit `OP_KV_EVICT` opcodes instructing the C++ shim to invoke `llama_kv_cache_seq_rm(ctx, seq_id, p0, p1)` before constructing the next `llama_batch`.
* **Asymmetric Cost Accounting (VTC):** Because prefill tokens and decode tokens have vastly different compute footprints, tenant fairness cannot simply count requests or raw tokens. Quanta tracks tenant usage via a **Virtual Token Counter**, weighting prefill tokens ($w_p$) against decode tokens ($w_d$) so prompt-heavy tenants and generation-heavy tenants share capacity fairly.

---

## Honest Positioning

Production engines like **vLLM** and **SGLang** already do all of this—and much more—across ~100,000+ lines of Python and custom CUDA kernels. 

Quanta is **~5,000 lines of Go and C++** built for the exact same reason systems engineers write a toy OS kernel or a B-tree from scratch: to strip away framework sprawl and isolate the scheduling policy space. There is no claim of inventing PagedAttention or iteration-level batching. 

Where this project goes deepest is **multi-tenant fairness across competing SLO classes under memory pressure**—a corner of the design space that remains surprisingly brittle even in mature open-source serving stacks.

---

## Experiments & Tradeoff Curves

All benchmarks are reproducible in under 3 minutes using the calibrated simulator (`make bench-sim`) or verifiable end-to-end against `Qwen2.5-0.5B` (`make bench-e2e`).

1. **The Head-of-Line Blocking Cure (Chunked Prefill):** Measuring p99 Inter-Token Latency (ITL) for active streaming users when a 2,048-token prompt arrives mid-stream, sweeping chunk sizes from `64` to `2048` (unchunked).
2. **Preemption Policy Under OOM Pressure:** Comparing **FCFS-Drop-Youngest** vs. **Longest-Prefix-Preservation** when active sequences exceed physical KV capacity by $1.5\times$.
3. **Noisy Neighbor Isolation:** Tenant A floods the server with 100-request bursts of long-context batch jobs while Tenant B sends steady, 1 QPS interactive requests. Comparing **FIFO**, **Strict Priority**, and **Weighted Virtual Token Counter (VTC)** on Tenant B's p99 TTFT and Tenant A's starvation rate.

---

## Quick Start

```bash
# 1. Build the C++ llama.cpp worker shim and the Go control plane
make build MODEL=models/qwen2.5-0.5b-instruct-q4_k_m.gguf

# 2. Run the real end-to-end inference server + C++ worker
./bin/quanta-server --socket /tmp/quanta.sock --kv-cells 4096 --policy vtc

# 3. Run the fast policy sweep using the calibrated hardware cost models
./bin/quanta-sim --profile gpu-a100 --workload traces/multi_tenant_burst.json --out results/
```

---
---
