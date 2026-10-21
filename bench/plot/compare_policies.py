#!/usr/bin/env python3
"""Real engine vs simulator, same workload, from bench_policies.sh output.

For every (rate, policy): the real run, the simulator on the SAME workload
(seed 1 — identical arrivals and output lengths), and the simulator across
seeds 1..N — the spread a workload this size shows by luck alone. A real
number inside that spread is as close as this sample size can tell.

Two questions, answered separately:
  1. absolute: does each real metric land inside the sim's seed spread?
     (the cost model is known to run ~3–9% optimistic — expect real >= sim)
  2. relative: does the real engine order the policies the way the sim does?
     That is the claim the sim actually makes, and the one Phase 3 rests on.

Usage: python3 bench/plot/compare_policies.py [bench/results/policies]
"""

import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COLOR = {"static": "#2a78d6", "continuous": "#eb6834"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NS_PER_MS = 1e6

# (label, real getter, sim column, unit divisor for display, log axis)
METRICS = [
    ("throughput tok/s", lambda j: j["throughput_tps"], "throughput_tps", 1, False),
    ("ttft p50 s", lambda j: j["client"]["ttft"]["P50"] / NS_PER_MS, "ttft_p50_ms", 1000, True),
    ("ttft p99 s", lambda j: j["client"]["ttft"]["P99"] / NS_PER_MS, "ttft_p99_ms", 1000, True),
    ("qwait p50 s*", lambda j: j["server"]["ttft_queue_wait"]["P50"] / NS_PER_MS, "qwait_p50_ms", 1000, True),
    ("itl p50 ms", lambda j: j["client"]["itl"]["P50"] / NS_PER_MS, "itl_p50_ms", 1, True),
    ("itl p99 ms", lambda j: j["client"]["itl"]["P99"] / NS_PER_MS, "itl_p99_ms", 1, True),
]


def load(d):
    sim = defaultdict(dict)  # (policy, rate) -> seed -> row
    with open(os.path.join(d, "sim.csv")) as f:
        for row in csv.DictReader(f):
            sim[(row["policy"], float(row["rate"]))][int(row["seed"])] = row
    real = {}
    for (policy, rate) in sim:
        path = os.path.join(d, f"{policy}_r{rate:.2f}.json")
        if os.path.exists(path):
            with open(path) as f:
                real[(policy, rate)] = json.load(f)
    return sim, real


def fmt(v, div):
    v = v / div
    return f"{v:.3g}" if v < 100 else f"{v:.0f}"


def table(sim, real):
    rates = sorted({r for (_, r) in sim})
    print("real vs sim — same workload (sim seed 1) and sim seed spread [min–max]")
    print("* qwait is server-side and includes warmup requests; the sim's excludes them\n")
    print(f"{'rate':>5} {'policy':<11} {'metric':<17} {'real':>8} {'sim s1':>8} {'sim spread':>17} {'':>3}")
    for rate in rates:
        for pol in ("static", "continuous"):
            j = real.get((pol, rate))
            seeds = sim[(pol, rate)]
            if j is None:
                print(f"{rate:5.2f} {pol:<11} (no real run)")
                continue
            for label, get, col, div, _ in METRICS:
                vals = [float(r[col]) for r in seeds.values()]
                rv, s1 = get(j), float(seeds[1][col])
                # 1% slack: the edges of the spread are themselves rounded histogram values
                inside = ("ok" if min(vals) * 0.99 <= rv <= max(vals) * 1.01
                          else ("HI" if rv > max(vals) else "LO"))
                print(f"{rate:5.2f} {pol:<11} {label:<17} {fmt(rv, div):>8} {fmt(s1, div):>8} "
                      f"{fmt(min(vals), div):>8}–{fmt(max(vals), div):<8} {inside:>3}")
            fin = j.get("finish", {})
            if set(fin) - {"length"}:
                print(f"{'':5} {'':<11} WARNING finish counts {fin}: workload differs from the sim's")
            sat = j["client"]["e2e"]["Saturated"]
            if sat:
                print(f"{'':5} {'':<11} NOTE {sat} requests hit the 60s ceiling: tail values are clamped")
        print()

    print("policy ordering (the sim's actual claim):")
    for rate in rates:
        if ("static", rate) not in real or ("continuous", rate) not in real:
            continue
        for label, get, col, _, _ in (METRICS[2], METRICS[5]):
            s_st, s_co = float(sim[("static", rate)][1][col]), float(sim[("continuous", rate)][1][col])
            r_st, r_co = get(real[("static", rate)]), get(real[("continuous", rate)])
            sim_says = "continuous < static" if s_co < s_st else "continuous >= static"
            agree = (s_co < s_st) == (r_co < r_st)
            print(f"  {rate:.2f} {label:<11} sim: {sim_says:<21} real: "
                  f"{'continuous < static' if r_co < r_st else 'continuous >= static':<21} "
                  f"{'AGREE' if agree else 'DISAGREE'}")


def plot(sim, real, d):
    rates = sorted({r for (_, r) in sim})
    panels = [METRICS[0], METRICS[2], METRICS[5]]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.6))
    # Rates as evenly spaced columns, policies side by side within each.
    off = {"static": -0.15, "continuous": 0.15}
    for ax, (label, get, col, div, log) in zip(axes, panels):
        ys = []
        for pol in ("static", "continuous"):
            c = COLOR[pol]
            for i, rate in enumerate(rates):
                vals = [float(r[col]) / div for r in sim[(pol, rate)].values()]
                x = i + off[pol]
                # sim spread: thick translucent bar; sim on the same workload: hollow diamond
                ax.plot([x, x], [min(vals), max(vals)], color=c, lw=6, alpha=0.25, solid_capstyle="round")
                ys += vals
                ax.plot(x, float(sim[(pol, rate)][1][col]) / div, "D", ms=7, mfc="white", mec=c, mew=2)
                if (pol, rate) in real:
                    ax.plot(x, get(real[(pol, rate)]) / div, "o", ms=7, color=c, mec="white", mew=1)
                    ys.append(get(real[(pol, rate)]) / div)
        ax.set_title(label, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("offered load (requests/s)", color=INK_MUTED)
        ax.set_xticks(range(len(rates)), [f"{r:.2f}" for r in rates])
        ax.set_xlim(-0.6, len(rates) - 0.4)
        # Log only when the data spans a decade or more (ITL: 50ms steps vs 1s
        # stalls); a narrower range reads better, and labels better, linear.
        if log and min(ys) > 0 and max(ys) / min(ys) >= 10:
            ax.set_yscale("log")
            # Plain numbers at 1-2-5, never "1e+03" or a crowd of minor labels.
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else ""))
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED)

    h = [plt.Line2D([], [], color=COLOR[p], lw=0, marker="o", ms=7, label=p) for p in ("static", "continuous")]
    h += [plt.Line2D([], [], color=INK_MUTED, lw=0, marker="o", ms=7, label="real engine"),
          plt.Line2D([], [], color=INK_MUTED, lw=0, marker="D", ms=7, mfc="white", mew=2,
                     label="sim, same workload"),
          plt.Line2D([], [], color=INK_MUTED, lw=6, alpha=0.25, label="sim, seed spread")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, labelcolor=INK)
    fig.suptitle("Real engine vs simulator on the same workload", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(d, "compare.png")
    fig.savefig(out, dpi=140, facecolor="white")
    print(f"\nwrote {out}")


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "bench/results/policies"
    sim, real = load(d)
    table(sim, real)
    plot(sim, real, d)


if __name__ == "__main__":
    main()
