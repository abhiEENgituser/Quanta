#!/usr/bin/env bash
# bench_policies.sh — the real-engine spot check of the simulated policy sweep.
#
# The simulator's claim (bench/results/sim/policies.png) is only worth what it
# predicts about the real engine. This runs static and continuous on the real
# shim at the rates the sweep flagged, then runs quanta-sim on THE SAME
# workload: internal/workload is shared, so seed $SEED gives identical arrival
# times and output lengths on both sides. Sim seeds 1..$SIM_SEEDS give the
# spread a workload of this size has by luck alone; the real run is judged
# against that spread, not against one number.
#
#   0.10 req/s — before the knee: both policies are mostly the cost model
#   0.20 req/s — continuous's ITL p99 cliff (prefill stalls cross 1% of gaps)
#   0.26 req/s — static at the edge of its capacity
#
# Workload fidelity — what makes the comparison valid at all:
#   - shim -E: no early EOS, so every request generates exactly its max_tokens
#     (the sim never stops early); the summary's finish counts must be all "length"
#   - prompt length: the sim is run with the REAL tokenized length
#   - fresh shim + quantad per run: server histograms accumulate since start
#   - policy order alternates per rate, so slow thermal drift can't favour one
#
# Usage:
#   make bench-policies                         # full run, ~2.8 hours
#   DRY=1 ./bench/configs/bench_policies.sh     # ~6 min smoke test, one rate
# Output: bench/results/policies/ — per-run CSV/summary/logs, sim.csv, compare.png
set -eu

cd "$(dirname "$0")/../.."          # repo root, wherever invoked from

MODEL=models/qwen2.5-0.5b-q4km.gguf
SOCK=/tmp/quanta-policies.sock      # private socket — never fights a dev shim
ADDR=127.0.0.1:8088
SLOTS=4
CTX=2048                            # 512 per slot >= 105 prompt + 256 output
THREADS=3
ENGINE_CORES=0-2                    # control plane (quantad + bench) on core 3
PROMPT_REPEAT=21                    # 105 tokens; the real count is read back below
OUT_MIN=16
OUT_MAX=256
SEED=1
SIM_SEEDS=20

if [ "${DRY:-0}" = "1" ]; then
    OUT=bench/results/policies_dry
    RATES="0.20"; WARM_S=20; RUN_S=120
else
    OUT=bench/results/policies
    RATES="0.10 0.20 0.26"; WARM_S=60; RUN_S=1500
fi

# ---- pre-flight: conditions are requirements, not suggestions ---------------
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
if [ "$gov" != "performance" ]; then
    echo "REFUSING: governor is '$gov', need performance:" >&2
    echo "    sudo cpupower frequency-set -g performance" >&2
    exit 1
fi
on_ac=$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || echo "?")
[ "$on_ac" = "1" ] || { echo "REFUSING: not on AC power" >&2; exit 1; }
swap=$(vmstat 1 2 | tail -1 | awk '{print $7+$8}')
[ "$swap" = "0" ] || { echo "REFUSING: swap active (si+so=$swap)" >&2; exit 1; }
load=$(cut -d' ' -f1 /proc/loadavg)
awk "BEGIN{exit !($load < 0.6)}" || echo "WARNING: load=$load — close the browser" >&2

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

# Arrivals over warmup + measured window; the sim gets exactly the same count.
requests_for() { awk "BEGIN{printf \"%d\", $1 * ($WARM_S + $RUN_S)}"; }

# Fresh shim + quantad for one run. $1 = policy, $2 = log tag.
start_engine() {
    rm -f "$SOCK"   # a killed shim leaves its socket file behind

    taskset -c "$ENGINE_CORES" ./shim/build/quanta_shim \
        -m "$MODEL" -s "$SOCK" -t "$THREADS" -q "$SLOTS" -c "$CTX" -E 2>"$OUT/shim_$2.log" &
    SPID=$!
    for _ in $(seq 1 150); do [ -S "$SOCK" ] && break; sleep 0.1; done
    [ -S "$SOCK" ] || { echo "FATAL $2: shim never bound (see $OUT/shim_$2.log)"; exit 1; }

    taskset -c 3 bench/bin/quantad -socket "$SOCK" -listen "$ADDR" \
        -slots "$SLOTS" -max-context "$CTX" -policy "$1" 2>"$OUT/quantad_$2.log" &
    QPID=$!
    local ready=0
    for _ in $(seq 1 50); do
        curl -sf "http://$ADDR/v1/metrics" >/dev/null 2>&1 && { ready=1; break; }
        kill -0 "$QPID" 2>/dev/null || break   # quantad already died (slot check?)
        sleep 0.1
    done
    [ "$ready" = "1" ] || { echo "FATAL $2: quantad not ready (see $OUT/quantad_$2.log)"; exit 1; }
}

stop_engine() {
    kill "$QPID" "$SPID" 2>/dev/null || true
    wait 2>/dev/null || true
    QPID=""; SPID=""
}

# ---- thermal warmup -----------------------------------------------------------
# A cold laptop CPU runs at its boost clock until the package heats up and the
# power limit engages; a dry run once measured the engine ~20% faster than the
# (heat-soaked) cost model for exactly this reason. Runs 2..6 start warm (10s
# cooldowns); without this, run 1 alone would be measured boosted. Heated with
# the engine itself, not a busy loop: power draw depends on the instruction mix.
if [ "${DRY:-0}" != "1" ]; then
    echo "thermal warmup: 60s of real load, discarded  $(date +%H:%M)"
    start_engine continuous warmup
    taskset -c 3 bench/bin/quanta-bench -target "http://$ADDR" -rate 0.35 -duration 60s -warmup 0s \
        -seed 999 -out-min 128 -out-max 256 -prompt-repeat "$PROMPT_REPEAT" \
        -out /dev/null 2>"$OUT/warmup.log" || true
    stop_engine
fi

# ---- real runs ----------------------------------------------------------------
order="static continuous"
for rate in $RATES; do
    n=$(requests_for "$rate")
    for policy in $order; do
        tag="${policy}_r${rate}"
        start_engine "$policy" "$tag"

        echo "run: $tag  ($n requests, ~$(( (WARM_S + RUN_S) / 60 )) min + drain)  started $(date +%H:%M)"
        taskset -c 3 bench/bin/quanta-bench \
            -target "http://$ADDR" -rate "$rate" -requests "$n" -warmup "${WARM_S}s" \
            -seed "$SEED" -out-min "$OUT_MIN" -out-max "$OUT_MAX" -prompt-repeat "$PROMPT_REPEAT" \
            -out "$OUT/$tag.csv" -summary "$OUT/$tag.json" 2>"$OUT/$tag.log" \
            || { echo "FATAL $tag: bench reported no successful requests"; exit 1; }
        stop_engine

        # Fidelity gates: every request ran to its full length, none failed.
        bad=$(awk -F, 'NR>1 && $7=="true" && ($8!="" || $10!="length") {n++} END{print n+0}' "$OUT/$tag.csv")
        [ "$bad" = "0" ] || echo "WARNING $tag: $bad recorded rows failed or stopped early — see $OUT/$tag.csv"
        grep -h "^drift:" "$OUT/$tag.log" | sed "s/^/    /"
        sleep 10   # cooldown
    done
    # Alternate who goes first, so slow thermal drift can't favour one policy.
    if [ "$order" = "static continuous" ]; then order="continuous static"; else order="static continuous"; fi
done

# ---- the same workload, simulated ------------------------------------------
# Prompt length as the REAL tokenizer counted it (every request uses the same prompt).
pt=$(awk -F, 'NR>1 && $3>0 {print $3; exit}' "$OUT/static_r${RATES%% *}.csv")
[ -n "$pt" ] || { echo "FATAL: no prompt_tokens in $OUT/static_r${RATES%% *}.csv"; exit 1; }
echo "sim: prompt_tokens=$pt, seeds 1..$SIM_SEEDS (seed $SEED = the real runs' exact workload)"
echo "seed,$(bench/bin/quanta-sim -csv-header)" > "$OUT/sim.csv"
for rate in $RATES; do
    n=$(requests_for "$rate")
    for policy in static continuous; do
        for s in $(seq 1 "$SIM_SEEDS"); do
            echo "$s,$(bench/bin/quanta-sim -split -policy "$policy" -rate "$rate" -seed "$s" \
                -requests "$n" -warmup "${WARM_S}s" -slots "$SLOTS" -ctx "$CTX" \
                -prompt-tokens "$pt" -out-min "$OUT_MIN" -out-max "$OUT_MAX" -csv)" >> "$OUT/sim.csv"
        done
    done
done

python3 bench/plot/compare_policies.py "$OUT"
