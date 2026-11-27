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

The whole system. Everything inside the Go box sees only `engine.Backend`, so the same scheduler runs against the real engine and the simulated one.

```mermaid
flowchart TB
    client(["Client<br/>HTTP + SSE"])

    subgraph go ["Go control plane"]
        direction TB
        api["<b>API handlers</b><br/>validate · tokenize · check KV capacity<br/>stream tokens back as SSE"]
        drv["<b>Driver</b><br/>one goroutine owns the scheduler"]
        subgraph core ["Scheduling and memory"]
            direction LR
            sched["<b>sched.Scheduler</b><br/>Tick: reap · grow · admit · step · retire<br/>Static or Continuous<br/>Reserve or OnDemand memory"]
            kv["<b>kv.Manager</b><br/>16-token blocks · block tables<br/>refcounts · prefix hashes<br/>holder sequences (LRU)"]
        end
        met["<b>metrics</b><br/>HDR histograms: ttft, queue wait,<br/>prefill, itl, e2e"]
        seam{{"<b>engine.Backend</b>  (the seam)<br/>Tokenize · Prefill · Step · Evict · PosRange · Fork"}}
    end

    subgraph real ["Real engine"]
        direction TB
        shimc["<b>shim client</b><br/>one request, one reply"]
        shim["<b>C++ shim</b><br/>per-sequence state · pending token<br/>rollback if a decode fails"]
        llama["<b>llama.cpp</b><br/>unified KV cache<br/>Qwen2.5-0.5B Q4_K_M"]
        shimc -->|"unix socket<br/>4-byte length + JSON"| shim --> llama
    end

    subgraph simulated ["Simulated engine"]
        direction TB
        syn["<b>synthetic backend</b><br/>same interface, sleeps<br/>instead of computing"]
        cost["<b>cost model</b><br/>params.json"]
        clk["<b>virtual clock</b><br/>Sleep jumps, never waits"]
        cost --> syn
        clk --> syn
    end

    subgraph tools ["Offline tools"]
        direction TB
        cal["<b>quanta-calibrate</b><br/>fit params.json on the real engine"]
        val["<b>quanta-validate</b><br/>check the fit on held-out lengths"]
        sim["<b>quanta-sim</b><br/>generated workload, virtual time"]
    end

    client -->|"POST /v1/generate"| api
    client -.->|"GET /v1/metrics, /v1/sched"| api
    api -->|"channel"| drv
    drv -->|"Tick()"| sched
    sched <--> kv
    sched -.->|"timestamps"| met
    sched --> seam
    seam --> shimc
    seam --> syn

    cal -.->|"measures"| shimc
    cal -.->|"writes"| cost
    val -.->|"compares"| shimc
    val -.->|"against"| syn
    sim -->|"drives"| sched

    classDef edge fill:#e0e7ff,stroke:#6366f1,color:#1e1b4b
    classDef ctl fill:#dbeafe,stroke:#3b82f6,color:#172554
    classDef seamc fill:#ede9fe,stroke:#8b5cf6,color:#2e1065
    classDef realc fill:#fef3c7,stroke:#f59e0b,color:#451a03
    classDef simc fill:#dcfce7,stroke:#22c55e,color:#052e16
    classDef toolc fill:#f3f4f6,stroke:#9ca3af,color:#111827
    class client edge
    class api,drv,sched,kv,met ctl
    class seam seamc
    class shimc,shim,llama realc
    class syn,cost,clk simc
    class cal,val,sim toolc
```

What happens inside one scheduling cycle. The order matters: running requests get first claim on memory, and admission spends only what is left.

```mermaid
flowchart TD
    start(["Tick()"]) --> reap["<b>1. Reap cancelled</b><br/>drop queued and running requests<br/>whose client has gone"]
    reap --> mem{"OnDemand<br/>memory?"}
    mem -->|"no (Reserve)"| admit
    mem -->|"yes"| grow["<b>2. Grow</b><br/>each running request, oldest first,<br/>needs room for its next token"]
    grow --> short{"pool short?"}
    short -->|"no"| admit
    short -->|"yes"| fix["free a block:<br/>drop an LRU prefix holder first,<br/>else <b>preempt the newest request</b><br/>(KV dropped, rejoins queue head)"]
    fix --> admit

    admit["<b>3. Admit</b><br/>Static: only when the engine is empty<br/>Continuous: fill every free slot, first come first served"] --> fit{"head of queue fits?<br/>blocks needed − shared prefix<br/>+ watermark ≤ free"}
    fit -->|"yes"| place["fork the shared prefix from a holder (if any),<br/>prefill the rest"]
    fit -->|"no, a holder can go"| evict["evict the LRU holder<br/>(never the one about to be forked)"] --> fit
    fit -->|"no"| wait["wait: nothing behind the head is admitted"]
    place --> step
    wait --> step

    step["<b>4. Step</b><br/>one decode call for all running sequences"] --> ok{"step failed?"}
    ok -->|"yes"| fail["fail every active request<br/>(a bookkeeping bug, not memory pressure)"]
    ok -->|"no"| retire["<b>5. Per token</b><br/>record metrics, stream to the client<br/>finish on end-of-text or max_tokens"]
    retire --> verify["<b>6. Verify</b> (optional)<br/>compare bookkeeping with the engine's real positions"]
    verify --> next(["next tick"])

    classDef stage fill:#dbeafe,stroke:#3b82f6,color:#172554
    classDef decide fill:#fef3c7,stroke:#f59e0b,color:#451a03
    classDef bad fill:#fee2e2,stroke:#ef4444,color:#450a0a
    class reap,grow,admit,step,retire,verify,place,fix,evict,wait stage
    class mem,short,fit,ok decide
    class fail bad
```

One request from arrival to the last token.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as API handler
    participant D as Driver
    participant S as Scheduler
    participant B as Backend
    participant E as Engine

    C->>H: POST /v1/generate
    H->>B: Tokenize(prompt)
    B->>E: tokenize
    E-->>H: token ids
    Note over H: check prompt + max_tokens fit the KV pool
    H->>D: request (channel)
    D->>S: Submit, then Tick
    S->>B: Fork shared prefix (on a cache hit)
    S->>B: Prefill the rest of the prompt
    B->>E: prefill, sample the first token
    loop every tick while running
        S->>B: Step(all running sequences)
        B->>E: one decode pass for the whole batch
        E-->>S: one token per sequence
        S-->>H: OnToken
        H-->>C: SSE data: text
    end
    S->>B: Evict (prefix may stay cached as a holder)
    S-->>H: OnDone
    H-->>C: SSE done: tokens, finish_reason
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
