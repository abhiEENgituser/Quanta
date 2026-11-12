#!/usr/bin/env bash
# bench_prefix.sh — the prefix cache on the real engine (Phase 4 step 6c).
#
# quanta-bench sends every request the same prompt (the canonical one x21,
# 105 tokens), so with the cache on, every request after the first can fork
# the prompt's 6 full blocks (96 tokens) and prefill only the last 9. Two runs
# on the same seeded workload, cache off then on, each beside quanta-sim:
#
#   1. Correctness: -verify checks every sequence (holders included) against
#      llama.cpp every tick. (Cached-vs-uncached TEXT is the shim suite's:
#      TestPrefixHitTextMatchesUncached.)
#   2. Pricing: a hit is priced by the cost model's continuation prefill.
#      Real TTFT next to simulated TTFT says how well.
#
# Usage: ./bench/configs/bench_prefix.sh   (writes bench/results/prefix/, ~20 min)
set -eu
cd "$(dirname "$0")/../.."

MODEL=models/qwen2.5-0.5b-q4km.gguf
SOCK=/tmp/quanta-prefix.sock
ADDR=127.0.0.1:8090
OUT=bench/results/prefix
SLOTS=8
CTX=2048
RATE=0.2
REQUESTS=100            # ~8 min per run at 0.2 req/s
WARM_S=20
PROMPT_REPEAT=21
OUT_MIN=16
OUT_MAX=256
SEED=1
RUNS="off:0 on:2"       # cache:holders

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

# Fresh shim + quantad per run. $1 = cache on|off, $2 = holders, $3 = log tag
start_engine() {
    local pfx=false; [ "$1" = "on" ] && pfx=true
    rm -f "$SOCK"
    taskset -c 0-2 ./shim/build/quanta_shim -m "$MODEL" -s "$SOCK" -t 3 \
        -q $((SLOTS + $2)) -c "$CTX" -U -E 2>"$OUT/shim_$3.log" &
    SPID=$!
    for _ in $(seq 1 150); do [ -S "$SOCK" ] && break; sleep 0.1; done
    [ -S "$SOCK" ] || { echo "FATAL $3: shim never bound (see $OUT/shim_$3.log)"; exit 1; }

    taskset -c 3 bench/bin/quantad -socket "$SOCK" -listen "$ADDR" -slots "$SLOTS" -max-context "$CTX" \
        -prefix-cache="$pfx" -holders "$2" -verify 2>"$OUT/quantad_$3.log" &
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
start_engine off 0 warmup
taskset -c 3 bench/bin/quanta-bench -target "http://$ADDR" -rate 0.3 -duration 45s -warmup 0s \
    -seed 999 -out-min 128 -out-max 256 -prompt-repeat "$PROMPT_REPEAT" -out /dev/null 2>"$OUT/warmup.log" || true
stop_engine

# ---- real runs, then the sim on the same workload -------------------------------
for run in $RUNS; do
    cache=${run%:*}; holders=${run#*:}; tag="cache_${cache}"
    start_engine "$cache" "$holders" "$tag"
    echo "run: $tag  ($REQUESTS requests at $RATE req/s, ~$(awk "BEGIN{printf \"%d\", $REQUESTS / $RATE / 60}") min + drain)  $(date +%H:%M)"
    taskset -c 3 bench/bin/quanta-bench -target "http://$ADDR" -rate "$RATE" -requests "$REQUESTS" \
        -warmup "${WARM_S}s" -seed "$SEED" -out-min "$OUT_MIN" -out-max "$OUT_MAX" \
        -prompt-repeat "$PROMPT_REPEAT" -out "$OUT/$tag.csv" -summary "$OUT/$tag.json" 2>"$OUT/$tag.log" \
        || { echo "FATAL $tag: bench reported no successful requests"; exit 1; }
    stop_engine

    # Every real prompt is identical, so the sim shares all but the last token.
    ptoks=$(awk -F, 'NR==2 {print $3}' "$OUT/$tag.csv")
    pfx=false; [ "$cache" = "on" ] && pfx=true
    sim() { bench/bin/quanta-sim -slots "$SLOTS" -ctx "$CTX" -rate "$RATE" -requests "$REQUESTS" \
        -prompt-tokens "$ptoks" -shared-prefix $((ptoks - 1)) -prefix-cache="$pfx" -holders "$holders" \
        -out-min "$OUT_MIN" -out-max "$OUT_MAX" -seed "$SEED" -csv "$@"; }
    # Latencies over the bench's recorded window; hit rate over the whole run,
    # as quantad's counters are.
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
print(f"\n{'run':<10} {'side':<5} {'tok/s':>6} {'ttft p50':>9} {'ttft p99':>9} {'itl p99':>8} {'from cache':>10}")
for run in runs:
    cache, holders = run.split(":")
    tag = f"cache_{cache}"
    s = json.load(open(f"{out}/{tag}.json"))
    sched, server, client = s.get("sched") or {}, s["server"] or {}, s["client"]
    pfx = sched.get("prefix", {})
    hit = 100 * pfx.get("HitTokens", 0) / pfx["PromptTokens"] if pfx.get("PromptTokens") else 0
    print(f"{tag:<10} {'real':<5} {s['throughput_tps']:>6.1f} {ms(client['ttft']['P50']):>8.0f}ms "
          f"{ms(client['ttft']['P99']):>8.0f}ms {ms(server['itl']['P99']):>7.0f}ms {hit:>9.1f}%")
    rows = list(csv.DictReader(open(f"{out}/sim_{tag}.csv")))
    lat, whole = rows[0], rows[1]
    print(f"{'':<10} {'sim':<5} {float(lat['throughput_tps']):>6.1f} {float(lat['ttft_p50_ms']):>8.0f}ms "
          f"{float(lat['ttft_p99_ms']):>8.0f}ms {float(lat['itl_p99_ms']):>7.0f}ms {float(whole['hit_pct']):>9.1f}%")

    fin = s["finish"]
    if s["failed"] or set(fin) != {"length"}:
        ok = False
        print(f"  FAIL {tag}: {s['failed']} failed, finish {fin} — want every request to end by length")
    drift = [l for l in open(f"{out}/quantad_{tag}.log") if "sched: verify" in l]
    if drift:
        ok = False
        print(f"  FAIL {tag}: {len(drift)} bookkeeping-drift errors, first: {drift[0].strip()}")
    if cache == "on" and hit == 0:
        ok = False
        print(f"  FAIL {tag}: the cache never hit")
print("\nPASSED: zero drift, every request complete" if ok else "\nFAILED")
sys.exit(0 if ok else 1)
EOF
