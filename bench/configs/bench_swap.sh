#!/usr/bin/env bash
# bench_swap.sh — swap vs recompute on the real engine (Phase 4 step 8).
#
# One idle shim, pinned like calibration (-t 3 on cores 0-2, the benchmark on
# core 3), then quanta-swapbench: for each context size, a real prefill of n
# tokens (the recompute cost) against swap_out + swap_in of the same sequence,
# medians over repeats. A few minutes. Quiet machine for the timings; the
# exactness of swap is the shim suite's (TestSwapIsExact).
#
# Usage: ./bench/configs/bench_swap.sh   (writes bench/results/swapbench.{csv,log})
set -eu
cd "$(dirname "$0")/../.."

MODEL=models/qwen2.5-0.5b-q4km.gguf
SOCK=/tmp/quanta-swap.sock
OUT=bench/results

gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
[ "$gov" = "performance" ] || {
    echo "REFUSING: governor is '$gov' — sudo cpupower frequency-set -g performance" >&2; exit 1; }
on_ac=$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || echo "?")
[ "$on_ac" = "1" ] || { echo "REFUSING: not on AC power" >&2; exit 1; }
swap=$(vmstat 1 2 | tail -1 | awk '{print $7+$8}')
[ "$swap" = "0" ] || { echo "REFUSING: swap active" >&2; exit 1; }
load=$(cut -d' ' -f1 /proc/loadavg)
awk "BEGIN{exit !($load < 0.6)}" || echo "WARNING: load=$load — close the browser and chat apps" >&2

mkdir -p "$OUT" bench/bin
go build -o bench/bin/quanta-swapbench ./cmd/quanta-swapbench
cmake --build shim/build -j3 >/dev/null

cleanup() { [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT

rm -f "$SOCK"
taskset -c 0-2 ./shim/build/quanta_shim -m "$MODEL" -s "$SOCK" -t 3 -q 2 -U 2>"$OUT/swapbench_shim.log" &
SPID=$!
for _ in $(seq 1 150); do [ -S "$SOCK" ] && break; sleep 0.1; done
[ -S "$SOCK" ] || { echo "FATAL: shim never bound (see $OUT/swapbench_shim.log)" >&2; exit 1; }

# Thermal warmup: heat the package with the engine itself, discarded.
echo "thermal warmup: 30s  $(date +%H:%M)"
taskset -c 3 bench/bin/quanta-swapbench -socket "$SOCK" -sizes 256 -reps 15 -warmup 0 -out "" >/dev/null || true

taskset -c 3 bench/bin/quanta-swapbench -socket "$SOCK" -reps 15 -out "$OUT/swapbench.csv" | tee "$OUT/swapbench.log"
