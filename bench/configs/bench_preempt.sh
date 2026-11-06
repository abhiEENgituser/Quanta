#!/usr/bin/env bash
# bench_preempt.sh — preemption by recompute on the real engine (Phase 4 step 5).
#
# The simulator says on-demand memory preempts, recomputes, and comes out
# ahead or behind depending on the watermark. This checks the two things only
# the real engine can show, on a workload small enough to run in ~20 minutes:
#
#   1. Correctness: quantad runs with -verify, so every tick asserts the block
#      manager's view against llama.cpp's PosRange — through every preemption,
#      evict and recompute. Any drift fails requests, and this script says so.
#      (Recomputed TEXT is checked by the shim suite: TestRecomputeContinuesTheText.)
#   2. The sim's prediction: same seed, same workload (internal/workload is
#      shared), both memory policies — preemptions per 1000 requests and the
#      latency they cost, real beside simulated.
#
# The pool is clamped in quantad (-max-context 1024) while the shim keeps its
# 2048 cells: the block manager, not llama.cpp, is what runs out — which is the
# arrangement in production, and why the engine never sees a full cache.
#
# Usage: ./bench/configs/bench_preempt.sh   (writes bench/results/preempt/)
set -eu
cd "$(dirname "$0")/../.."

MODEL=models/qwen2.5-0.5b-q4km.gguf
SOCK=/tmp/quanta-preempt.sock
ADDR=127.0.0.1:8089
OUT=bench/results/preempt
SLOTS=8
SHIM_CTX=2048
POOL=1024               # what quantad accounts for: the clamp under test
RATE=0.2
REQUESTS=100            # ~8 min per run at 0.2 req/s
WARM_S=20
PROMPT_REPEAT=21        # 105 tokens; the real count is read back for the sim
OUT_MIN=16
OUT_MAX=256
SEED=1
RUNS="reserve:0 on-demand:0"   # memory:watermark — w0 preempts most, exercising recompute hardest

# ---- pre-flight ---------------------------------------------------------------
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
[ "$gov" = "performance" ] || {
    echo "REFUSING: governor is '$gov' — sudo cpupower frequency-set -g performance" >&2; exit 1; }
on_ac=$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || echo "?")
[ "$on_ac" = "1" ] || { echo "REFUSING: not on AC power" >&2; exit 1; }
bat=$(cat /sys/class/power_supply/BAT*/status 2>/dev/null | head -1 || true)
[ "$bat" = "Charging" ] && echo "WARNING: battery charging — better to wait until it is full" >&2
swap=$(vmstat 1 2 | tail -1 | awk '{print $7+$8}')
[ "$swap" = "0" ] || { echo "REFUSING: swap active" >&2; exit 1; }
load=$(cut -d' ' -f1 /proc/loadavg)
awk "BEGIN{exit !($load < 0.6)}" || echo "WARNING: load=$load — close the browser; it competes for the engine's cores, memory bandwidth and power budget" >&2

mkdir -p "$OUT" bench/bin
go build -o bench/bin/quantad ./cmd/quantad
go build -o bench/bin/quanta-bench ./cmd/quanta-bench
go build -o bench/bin/quanta-sim ./cmd/quanta-sim
cmake --build shim/build -j3 >/dev/null

cleanup() {
    [ -n "${QPID:-}" ] && kill "$QPID" 2>/dev/null || true
    [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# Fresh shim + quantad per run: engine state and server counters start clean.
# $1 = memory, $2 = watermark, $3 = log tag
start_engine() {
    rm -f "$SOCK"
    taskset -c 0-2 ./shim/build/quanta_shim -m "$MODEL" -s "$SOCK" -t 3 \
        -q "$SLOTS" -c "$SHIM_CTX" -U -E 2>"$OUT/shim_$3.log" &
    SPID=$!
    for _ in $(seq 1 150); do [ -S "$SOCK" ] && break; sleep 0.1; done
    [ -S "$SOCK" ] || { echo "FATAL $3: shim never bound (see $OUT/shim_$3.log)"; exit 1; }

    taskset -c 3 bench/bin/quantad -socket "$SOCK" -listen "$ADDR" -slots "$SLOTS" \
        -max-context "$POOL" -memory "$1" -watermark "$2" -verify 2>"$OUT/quantad_$3.log" &
    QPID=$!
    local ready=0
    for _ in $(seq 1 50); do
        curl -sf "http://$ADDR/v1/sched" >/dev/null 2>&1 && { ready=1; break; }
        kill -0 "$QPID" 2>/dev/null || break
        sleep 0.1
    done
    [ "$ready" = "1" ] || { echo "FATAL $3: quantad not ready (see $OUT/quantad_$3.log)"; exit 1; }
}
stop_engine() { kill "$QPID" "$SPID" 2>/dev/null || true; wait 2>/dev/null || true; QPID=""; SPID=""; }

# ---- thermal warmup: heat-soak with the engine itself, discarded ---------------
echo "thermal warmup: 45s  $(date +%H:%M)"
start_engine on-demand 0 warmup
taskset -c 3 bench/bin/quanta-bench -target "http://$ADDR" -rate 0.3 -duration 45s -warmup 0s \
    -seed 999 -out-min 128 -out-max 256 -prompt-repeat "$PROMPT_REPEAT" -out /dev/null 2>"$OUT/warmup.log" || true
stop_engine

# ---- real runs, then the sim on the same workload -------------------------------
for run in $RUNS; do
    mem=${run%:*}; wm=${run#*:}; tag="${mem}_w${wm}"
    start_engine "$mem" "$wm" "$tag"
    echo "run: $tag  ($REQUESTS requests at $RATE req/s, ~$(awk "BEGIN{printf \"%d\", $REQUESTS / $RATE / 60}") min + drain)  $(date +%H:%M)"
    taskset -c 3 bench/bin/quanta-bench -target "http://$ADDR" -rate "$RATE" -requests "$REQUESTS" \
        -warmup "${WARM_S}s" -seed "$SEED" -out-min "$OUT_MIN" -out-max "$OUT_MAX" \
        -prompt-repeat "$PROMPT_REPEAT" -out "$OUT/$tag.csv" -summary "$OUT/$tag.json" 2>"$OUT/$tag.log" \
        || { echo "FATAL $tag: bench reported no successful requests"; exit 1; }
    stop_engine

    ptoks=$(awk -F, 'NR==2 {print $3}' "$OUT/$tag.csv")
    sim() { bench/bin/quanta-sim -slots "$SLOTS" -ctx "$POOL" -rate "$RATE" -requests "$REQUESTS" \
        -prompt-tokens "$ptoks" -out-min "$OUT_MIN" -out-max "$OUT_MAX" -seed "$SEED" \
        -memory "$mem" -watermark "$wm" -csv "$@"; }
    # Latencies over the same recorded window as the bench; preemptions over the
    # whole run (warmup 0), because quantad's counters cover the whole run too.
    echo "$(bench/bin/quanta-sim -csv-header)" > "$OUT/sim_$tag.csv"
    sim -warmup "${WARM_S}s" >> "$OUT/sim_$tag.csv"
    sim -warmup 0s >> "$OUT/sim_$tag.csv"
done

# ---- report -------------------------------------------------------------------
python3 - "$OUT" $RUNS <<'EOF'
import csv, json, sys
out, runs = sys.argv[1], sys.argv[2:]
ms = lambda ns: ns / 1e6
ok = True
print(f"\n{'run':<14} {'side':<5} {'tok/s':>6} {'ttft p50':>9} {'ttft p99':>9} {'itl p50':>8} {'itl p99':>8} {'preempt/1k':>10} {'recompute':>9}")
for run in runs:
    mem, wm = run.split(":")
    tag = f"{mem}_w{wm}"
    s = json.load(open(f"{out}/{tag}.json"))
    sched, server, client = s.get("sched") or {}, s["server"] or {}, s["client"]
    pre = sched.get("preemption", {})
    occ = sched.get("occupancy", {})
    per1k = 1000 * pre.get("Preempted", 0) / max(s["sent"], 1)
    recomp = 100 * pre.get("RecomputeTime", 0) / 1e9 / occ["Seconds"] if occ.get("Seconds") else 0
    print(f"{tag:<14} {'real':<5} {s['throughput_tps']:>6.1f} {ms(client['ttft']['P50']):>8.0f}ms {ms(client['ttft']['P99']):>8.0f}ms "
          f"{ms(server['itl']['P50']):>7.0f}ms {ms(server['itl']['P99']):>7.0f}ms {per1k:>10.0f} {recomp:>8.1f}%")
    rows = list(csv.DictReader(open(f"{out}/sim_{tag}.csv")))
    lat, whole = rows[0], rows[1]
    print(f"{'':<14} {'sim':<5} {float(lat['throughput_tps']):>6.1f} {float(lat['ttft_p50_ms']):>8.0f}ms {float(lat['ttft_p99_ms']):>8.0f}ms "
          f"{float(lat['itl_p50_ms']):>7.0f}ms {float(lat['itl_p99_ms']):>7.0f}ms {float(whole['preempt_per_1k']):>10.0f} {float(whole['recompute_pct']):>8.1f}%")

    fin = s["finish"]
    if s["failed"] or set(fin) != {"length"}:
        ok = False
        print(f"  FAIL {tag}: {s['failed']} failed, finish {fin} — want every request to end by length")
    drift = [l for l in open(f"{out}/quantad_{tag}.log") if "sched: verify" in l]  # not the startup line's verify=true
    if drift:
        ok = False
        print(f"  FAIL {tag}: {len(drift)} bookkeeping-drift errors, first: {drift[0].strip()}")
    if mem == "on-demand" and pre.get("Preempted", 0) == 0:
        print(f"  NOTE {tag}: nothing was preempted — the clamp did not bind; the drift check covered no recompute")
print("\nPASSED: zero drift through every preemption and recompute" if ok else "\nFAILED")
sys.exit(0 if ok else 1)
EOF
