# Quanta

Quanta is a scheduler and KV-cache memory manager for LLM inference. The control plane is Go, and it drives llama.cpp through a small C++ shim. I built it to see how much of what vLLM does can be rebuilt at small scale, and to measure what each piece buys.

llama.cpp can advance a batch of sequences by one token and that's it. It has no queue, no memory policy, and no idea anyone is waiting. Quanta adds those: batching, a block-based KV allocator, preemption when memory runs out, and a prefix cache. It runs on the real engine (Qwen2.5-0.5B-Instruct, Q4_K_M, on a 4-core laptop CPU) and on a simulator that runs the same scheduler code against a cost model fitted to that engine.

## Why a scheduler matters

A decode step takes about 18 ms on this machine, so a 128-token answer takes about 2.3 s. Serve 20 simultaneous requests one at a time and the 10th person waits around 21 s for the first word, the 20th around 44 s. The model isn't slow. Nobody is deciding anything.

## What works

- Static and continuous batching
- A KV block manager with per-sequence block tables, reference counts and an invariant checker
- On-demand memory growth, with preemption by recompute and an admission watermark
- A prefix cache that shares blocks between requests with the same prompt start
- Swap-out and swap-in in the shim, measured against recompute
- A cost model fitted to the real engine and checked on prompt lengths it wasn't fitted on
- A virtual-clock simulator (`quanta-sim`) that runs the real scheduler
- An HTTP/SSE server (`quantad`) and a demo page that races Quanta against naive one-at-a-time serving

## What doesn't exist yet

Chunked prefill, multi-tenant fairness and admission control, a comparison against llama-server, and any GPU profile. The roadmap has them, the code doesn't.

## Results

"Measured" is the real engine. "Simulated" is `quanta-sim` on the fitted cost model.

| | | | source |
|---|---|---|---|
| Prompt tokens served from the prefix cache | 90.5% | measured | `bench/results/prefix/cache_on.json` |
| Median first-token time, cache off → on | 947 → 117 ms | measured | `bench/results/prefix/` |
| Swap vs recompute of a sequence's KV | 433–1,753× cheaper | measured | `bench/results/swapbench.csv` |
| Throughput at a 2,048-token pool, prefix cache on | +42% | simulated | `bench/results/sim/kv_sweep.csv` |
| Bookkeeping drift over 45 preemptions | 0 | measured | `bench/results/preempt/` |

The surprise was that memory policy barely moved throughput once the pool held about 1,000 tokens. On this CPU the workload is dominated by prefill, so the only thing that helped was not doing the prefill at all, which is what the prefix cache does. A GPU would change that balance. The write-up is in [docs/phase4.md](docs/phase4.md).

One more finding worth knowing: a request that gets preempted and recomputed is the same model but not always the same output. Recompute goes through a different kernel than one-token decoding, and greedy output flipped at a near-tie in 2 of 6 test cases. Prefix-cache hits and swaps copy saved values, and they were bit-exact.

## How it fits together

```mermaid
flowchart TD
    client(["HTTP client"]) -->|"POST /v1/generate (SSE)"| api["quantad: API handlers"]
    api -->|"channel"| drv["Driver: one goroutine"]
    drv --> sched["sched.Scheduler: Tick loop"]
    sched <--> kv["kv.Manager: blocks, refcounts, prefix hashes"]
    sched --> be{{"engine.Backend (the seam)"}}

    subgraph real ["Real engine"]
        shimc["shim client"] -->|"unix socket, JSON"| shim["C++ shim"]
        shim --> llama["llama.cpp"]
    end

    subgraph simulated ["Simulated engine"]
        syn["synthetic backend"]
        cost["cost model (params.json)"] --> syn
        clk["virtual clock"] --> syn
    end

    be --> shimc
    be --> syn
    sim["quanta-sim workload"] --> sched
```

The scheduler only talks to the `Backend` interface, so the same scheduler and KV manager run against the real engine and against the simulator. Every call that touches time goes through a `Clock`, and `make lint-clock` fails if code below `cmd/` calls `time.Now` directly, since one stray call would quietly break the simulator.

The shim does no scheduling. A `step` call advances exactly one decode pass, so the Go side decides everything. They talk over a unix socket, with a 4-byte length prefix and a JSON body ([docs/protocol.md](docs/protocol.md)).

The KV "blocks" are bookkeeping. llama.cpp puts tokens in any free cell, and with `-verify` Quanta checks its records against the positions the engine actually holds.

## Running it

You need Go 1.26+, CMake and a C++ compiler, Node 18+ for the demo page, and a Qwen2.5-0.5B-Instruct Q4_K_M GGUF at `models/qwen2.5-0.5b-q4km.gguf`.

```bash
git clone --recurse-submodules https://github.com/abhiEENgituser/Quanta
cd Quanta
make shim
make test
```

The demo page:

```bash
make demo-build
taskset -c 0-2 ./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -s /tmp/quanta-demo.sock -t 3 -q 12 -c 2048 -U
taskset -c 3 ./bench/bin/quanta-demo -socket /tmp/quanta-demo.sock
```

Then open http://127.0.0.1:8090.

The server on its own:

```bash
go run ./cmd/quantad -socket /tmp/quanta.sock -slots 8 -policy continuous \
  -memory on-demand -watermark 2 -prefix-cache -holders 4 -max-context 2048
curl -N localhost:8080/v1/generate -d '{"prompt":"Why is the sky blue?","max_tokens":64}'
```

(start the shim first with the same flags as above, pointed at `/tmp/quanta.sock`.) `GET /v1/metrics` and `GET /v1/sched` show latency histograms and scheduler state.

The simulator needs no model: `make sim-sweep` compares static and continuous batching across arrival rates in about 25 seconds.

To reproduce the measurements:

```bash
make calibrate && make validate   # fit the cost model, then test it on held-out lengths
make bench-preempt                # about 20 min
make bench-prefix                 # about 20 min
make bench-swap                   # a few minutes
```

The real-engine runs refuse to start unless the CPU governor is `performance` and the laptop is plugged in, because contention and throttling change the numbers. Simulator runs are deterministic, so the same params and seeds give identical CSVs. The rules I follow when measuring, and the mistakes that produced them, are in [docs/baseline.md](docs/baseline.md).

## Limits

- One machine, one small model, short prompts. The results describe a prefill-bound CPU workload, not GPUs.
- The +42% figure is from the simulator. The real-engine runs were below saturation, so they check correctness, hit rate and latency but not capacity.
- Real runs are a single seed of 100 requests, so the tail numbers are close to single worst cases.
- The prefix-cache run is the best case: every request shares one prompt.
- There is no paged-attention kernel. This is the policy layer on top of llama.cpp, not a replacement for vLLM.

More detail in [docs/phase4.md](docs/phase4.md#where-these-claims-end).

## Docs

[baseline](docs/baseline.md) for reference measurements, [protocol](docs/protocol.md) for the shim wire format, [costmodel](docs/costmodel.md) for the fit and its validation, [memory](docs/memory.md) for preemption and the prefix cache, [phase4](docs/phase4.md) for the memory-management results, and [web/README.md](web/README.md) for the demo page.
