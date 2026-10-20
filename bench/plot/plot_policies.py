#!/usr/bin/env python3
"""Static vs continuous batching, from sim_sweep.sh output.

Two panels, one claim each:
  (a) what each policy BUYS — tail TTFT against the throughput it serves at;
  (b) what continuous PAYS  — the ITL tail, the prefill stall every admission
      injects into the running batch.

Each point is the median of the seeds at that rate; whiskers are min–max.
Hollow markers: at least one seed saturated (requests hit the 60s histogram
ceiling), so the tail value there is clamped, not measured — past capacity
the queue grows without bound and no finite p99 exists.

Usage: python3 bench/plot/plot_policies.py [sweep.csv]
"""

import csv
import os
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

# Categorical slots 1–2 of the reference palette (validated light-mode steps).
COLOR = {"static": "#2a78d6", "continuous": "#eb6834"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CEILING_MS = 60_000  # metrics histograms stop at 60s


def load(path):
    # (policy, rate) -> list of per-seed rows
    runs = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            runs[(row["policy"], float(row["rate"]))].append(row)
    return runs


def series(runs, policy, x_col, y_col):
    """Per rate: median x, median y, y min/max, saturated flag."""
    out = []
    for (pol, rate), rows in sorted(runs.items()):
        if pol != policy:
            continue
        xs = [float(r[x_col]) if x_col != "rate" else rate for r in rows]
        ys = [float(r[y_col]) for r in rows]
        out.append((statistics.median(xs), statistics.median(ys), min(ys), max(ys),
                    any(int(r["saturated"]) > 0 for r in rows)))
    return out


def draw(ax, pts, policy, ms_to_s, label_at, label_dy):
    k = 1000 if ms_to_s else 1
    xs = [p[0] for p in pts]
    ys = [p[1] / k for p in pts]
    c = COLOR[policy]
    ax.plot(xs, ys, "-", color=c, lw=2, zorder=2)
    ax.errorbar(xs, ys, yerr=[[(p[1] - p[2]) / k for p in pts], [(p[3] - p[1]) / k for p in pts]],
                fmt="none", ecolor=c, elinewidth=1, alpha=0.6, zorder=2)
    for x, y, p in zip(xs, ys, pts):
        ax.plot(x, y, "o", ms=6, mec=c, mew=2, mfc="white" if p[4] else c, zorder=3)
    # Direct label where the two lines are far apart: identity never rests on color alone.
    i = 0 if label_at == "first" else len(pts) - 1
    ax.annotate(policy, (xs[i], ys[i]), xytext=(0, label_dy), textcoords="offset points",
                ha="left" if i == 0 else "right", va="center", color=INK, fontsize=10, fontweight="bold")


def style(ax, title, xlabel, ylabel, ticks):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_yscale("log")
    # Plain latency numbers on the log axis — "10¹" is not how anyone reads a p99.
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "bench/results/sim/sweep.csv"
    runs = load(path)
    first = next(iter(runs.values()))[0]
    seeds = len(next(iter(runs.values())))

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))

    for pol, dy in (("static", 12), ("continuous", -12)):
        draw(a, series(runs, pol, "throughput_tps", "ttft_p99_ms"), pol, True, "first", dy)
        draw(b, series(runs, pol, "rate", "itl_p99_ms"), pol, False, "last", -dy)

    a.axhline(CEILING_MS / 1000, color=INK_MUTED, lw=1, ls="--", zorder=1)
    a.annotate("60s histogram ceiling — values here are clamped", (0, CEILING_MS / 1000),
               xycoords=("axes fraction", "data"), xytext=(4, -12), textcoords="offset points",
               color=INK_MUTED, fontsize=8)
    style(a, "(a) What each policy buys: tail TTFT vs throughput served",
          "throughput (generated tokens/s)", "TTFT p99 (s, log)", [1, 2, 5, 10, 20, 60])
    style(b, "(b) What continuous pays: ITL tail (prefill stalls)",
          "offered load (requests/s, Poisson)", "ITL p99 (ms, log)", [20, 50, 100, 200, 500, 1000])

    # Legend carries the encoding the direct labels don't: hollow = saturated.
    handles = [plt.Line2D([], [], color=COLOR[p], lw=2, marker="o", ms=6, label=p)
               for p in ("static", "continuous")]
    handles.append(plt.Line2D([], [], color=INK_MUTED, lw=0, marker="o", ms=6, mfc="white",
                              mew=2, label="overloaded (≥1 seed's requests hit the 60s ceiling)"))
    b.legend(handles=handles, loc="center right", frameon=False, labelcolor=INK)

    fig.suptitle(f"Static vs continuous batching — simulated on the cost model, {first['slots']} slots, "
                 f"{seeds} seeds per point (median; whiskers min–max)", color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(path), "policies.png")
    fig.savefig(out, dpi=140, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
