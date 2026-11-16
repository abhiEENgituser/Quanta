.PHONY: build test shim clean lint-clock bench-single calibrate validate sim-sweep bench-policies bench-preempt bench-prefix bench-swap

# Real-engine spot check of the sim sweep: static vs continuous at 3 rates on
# the real shim, then quanta-sim on the SAME workload (shared generator) for
# comparison. Same refusals as bench-single (governor, AC, swap). ~2.7 hours.
# Smoke-test it first: DRY=1 ./bench/configs/bench_policies.sh (~6 min).
bench-policies:
	systemd-inhibit --what=sleep:idle --why="quanta policy bench" \
	  ./bench/configs/bench_policies.sh

# Preemption by recompute on the real engine: reserve vs on-demand memory in a
# clamped pool, -verify on (bookkeeping checked against llama.cpp every tick),
# beside quanta-sim on the same workload. Exits nonzero on drift. ~20 minutes.
bench-preempt:
	systemd-inhibit --what=sleep:idle --why="quanta preemption bench" \
	  ./bench/configs/bench_preempt.sh

# Prefix cache on the real engine: cache off vs on (2 holders), shared system
# prompt, -verify on, beside quanta-sim on the same workload. Exits nonzero on
# drift, an incomplete request, or a cache that never hits. Quiet machine for
# the latency numbers; the hit and drift checks hold regardless.
bench-prefix:
	systemd-inhibit --what=sleep:idle --why="quanta prefix bench" \
	  ./bench/configs/bench_prefix.sh

# Swap vs recompute on the real engine: prefill of n tokens against swap_out +
# swap_in of the same sequence, medians over repeats. A few minutes; quiet
# machine for the timings.
bench-swap:
	systemd-inhibit --what=sleep:idle --why="quanta swap bench" \
	  ./bench/configs/bench_swap.sh

# Static vs continuous across arrival rates, in the simulator. No inhibit, no
# pinning: virtual time can't be corrupted by a suspend or a busy core, and
# the same params.json gives the same CSV on any machine. ~25 seconds.
sim-sweep:
	./bench/configs/sim_sweep.sh
	python3 bench/plot/plot_policies.py bench/results/sim/sweep.csv

# Referee for the cost model: real engine at HELD-OUT prompt lengths vs pure
# prediction. Exits nonzero if worst end-to-end error exceeds 10%. ~4 minutes.
validate:
	systemd-inhibit --what=sleep:idle --why="quanta validation" \
	  ./bench/configs/validate.sh

# Fit the cost model against the real engine at the standard config (-t 3,
# pinned). Writes internal/engine/costmodel/params.json — an inspectable
# artifact, committed, with fit diagnostics embedded. ~4 minutes.
calibrate:
	systemd-inhibit --what=sleep:idle --why="quanta calibration" \
	  ./bench/configs/calibrate.sh

# Phase 1 exit runs: single-stream baselines across prompt length x threads.
# Refuses to run under bad conditions (governor, AC, swap). ~30 minutes.
# systemd-inhibit blocks idle-suspend for the session's duration: a locked
# screen once suspended the machine mid-run, freezing a run invisibly — the
# monotonic clock stops during suspend, so the data looks plausible instead
# of broken, which is the worst kind of wrong.
bench-single:
	systemd-inhibit --what=sleep:idle --why="quanta bench run" \
	  ./bench/configs/bench_single.sh
	python3 bench/plot/plot_single.py bench/results/single

build:
	go build ./...

# The demo: its server and the simulator it runs land in bench/bin, the page
# in web/dist. Then start the shim and the server (see web/README.md).
demo-build:
	go build -o bench/bin/quanta-demo ./cmd/quanta-demo
	go build -o bench/bin/quanta-sim ./cmd/quanta-sim
	cd web && npm install && npm run build

test: lint-clock
	go test -race ./...

# No direct time use below cmd/. One stray time.Now() in the request path
# silently breaks the Phase 2 virtual-clock simulator — code must receive
# timestamps (or, later, a Clock) from its caller instead.
lint-clock:
	@! grep -rn "time\.Now()\|time\.Sleep(\|time\.After(" internal/ \
	  --include="*.go" | grep -v "internal/clock/" | grep -v "_test.go" \
	  || (echo "direct time use outside internal/clock:"; \
	      grep -rn "time\.Now()\|time\.Sleep(\|time\.After(" internal/ \
	        --include="*.go" | grep -v "internal/clock/" | grep -v "_test.go"; exit 1)

shim:
	cmake -S shim -B shim/build && cmake --build shim/build

clean:
	rm -rf shim/build
