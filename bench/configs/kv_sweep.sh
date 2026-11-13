#!/usr/bin/env bash
# kv_sweep.sh — throughput and tail latency as a function of KV capacity
# (Phase 4 step 7), in the simulator. No pre-flight, no pinning: quanta-sim
# never reads the wall clock, so the same params.json and seeds give the same
# CSV on any machine — rerunning this IS the regression check.
#
# Four ways to spend the same pool, on the same seeded workload per (pool, seed):
#
#   split         fixed slots, each pool/slots tokens. A request needs 128 + up
#                 to 256 tokens, so slots = pool / 384, at most 4: what a
#                 fixed-slot design can actually seat at that size
#   reserve       unified pool, worst case (prompt + max_tokens) booked up front
#   on-demand     unified pool, grow block by block, preempt by recompute,
#                 watermark = a quarter of the pool
#   on-demand+pc  the same, plus the prefix cache (2 holders) on a workload
#                 whose prompts share a 96-token system prompt. A shared prefix
#                 alone changes no price (TestSharedPrefixAloneChangesNothing),
#                 so the other three see the same requests, unshared
#
# Two loads: 0.60 req/s is past every configuration's capacity, so its
# throughput IS the capacity; 0.25 req/s is the load tail latency is judged at.
#
# Prices come from params.json — split and unified blocks calibrated on
# different days unless both were fitted in one session (step 7b). The CSV
# does not know; docs/memory.md says which calibration a plot used.
#
# Usage:
#   ./bench/configs/kv_sweep.sh            # writes bench/results/sim/kv_sweep.csv
#   python3 bench/plot/plot_kv.py          # reads it, writes kv_sweep.png
set -eu
cd "$(dirname "$0")/../.."

OUT=bench/results/sim/kv_sweep.csv
POOLS="512 768 1024 1536 2048"
SEEDS="1 2 3"
LOADS="0.60 0.25"
REQUESTS=1000

mkdir -p bench/bin "$(dirname "$OUT")"
go build -o bench/bin/quanta-sim ./cmd/quanta-sim
sim=bench/bin/quanta-sim

echo "config,pool,seed,$($sim -csv-header)" > "$OUT"
for pool in $POOLS; do
    split_slots=$(( pool / 384 )); [ "$split_slots" -gt 4 ] && split_slots=4
    wm=$(( pool / 16 / 4 ))      # blocks of 16: a quarter of the pool
    for seed in $SEEDS; do
        for rate in $LOADS; do
            common="-ctx $pool -rate $rate -seed $seed -requests $REQUESTS -csv"
            row() { echo "$1,$pool,$seed,$($sim $2 $common)" >> "$OUT"; }
            row split        "-split -slots $split_slots"
            row reserve      "-slots 8"
            row on-demand    "-slots 8 -memory on-demand -watermark $wm"
            row on-demand+pc "-slots 8 -memory on-demand -watermark $wm -prefix-cache -holders 2 -shared-prefix 96"
        done
    done
    echo "pool $pool done" >&2
done
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) rows)" >&2
