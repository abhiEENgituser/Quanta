#!/usr/bin/env bash
# sim_sweep.sh — static vs continuous across arrival rates, in the simulator.
#
# No pre-flight, no pinning, no cooldown: quanta-sim never reads the wall
# clock, so machine state cannot move its numbers. The same params.json and
# seeds give the same CSV on any machine — rerunning this IS the regression
# check. Seeds give the spread; a seed is one workload (arrival times and
# output lengths), and the policies at a given (rate, seed) see the SAME one.
#
# Rates are dense around the knee (~0.2–0.35 req/s with 4 slots), where the
# policies separate; sparse at low load, where both are just the cost model.
#
# Usage:
#   ./bench/configs/sim_sweep.sh            # writes bench/results/sim/sweep.csv
#   python3 bench/plot/plot_policies.py     # reads it, writes policies.png
set -eu

OUT=bench/results/sim/sweep.csv
RATES="0.02 0.05 0.10 0.15 0.20 0.22 0.24 0.26 0.28 0.30 0.32 0.35 0.40"
SEEDS="1 2 3"
POLICIES="static continuous"

mkdir -p bench/bin "$(dirname "$OUT")"
go build -o bench/bin/quanta-sim ./cmd/quanta-sim

# quanta-sim's row has no seed column (one run, one seed); the sweep adds it.
# -split: this sweep models the cache its real spot check ran on (the shim
# without -U), priced by the split lines. The unified model is Phase 4's.
echo "seed,$(bench/bin/quanta-sim -csv-header)" > "$OUT"
for rate in $RATES; do
    for seed in $SEEDS; do
        for policy in $POLICIES; do
            echo "$seed,$(bench/bin/quanta-sim -split -policy "$policy" -rate "$rate" -seed "$seed" -csv)" >> "$OUT"
        done
    done
    echo "rate $rate done" >&2
done
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) rows)" >&2
