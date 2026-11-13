#!/usr/bin/env python3
"""Throughput and tail latency against KV capacity, from kv_sweep.sh output.

Three panels, one claim each, the same four configurations in each:
  (a) capacity   — throughput at 0.60 req/s, past every configuration's limit;
  (b) tail       — TTFT p99 at 0.25 req/s, the load a tail is judged at;
  (c) the price  — preemptions per 1000 requests at 0.60 req/s (on-demand only:
                   split and reserve never preempt).

Each point is the median of the seeds; whiskers are min–max. In (b), hollow
markers: at least one seed saturated (requests hit the 60s histogram ceiling),
so the tail value there is clamped, not measured. Panels (a) and (c) run past
saturation on purpose — their values are throughput and counts, not tails.

Usage: python3 bench/plot/plot_kv.py [kv_sweep.csv]
"""

import csv
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

CONFIGS = ["split", "reserve", "on-demand", "on-demand+pc"]
LABEL = {"split": "split (fixed slots)", "reserve": "unified, reserve",
         "on-demand": "unified, on-demand", "on-demand+pc": "on-demand + prefix cache"}
# Colour is never the only channel: each config also has its own marker and a direct label.
COLOR = {"split": "#52514e", "reserve": "#2a78d6", "on-demand": "#eb6834", "on-demand+pc": "#2f9e6b"}
MARK = {"split": "s", "reserve": "o", "on-demand": "^", "on-demand+pc": "D"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CEILING_S = 60


def load(path):
    runs = defaultdict(list)  # (config, pool, rate) -> per-seed rows
    with open(path) as f:
        for r in csv.DictReader(f):
            runs[(r["config"], int(r["pool"]), float(r["rate"]))].append(r)
    return runs


def series(runs, cfg, rate, col, scale=1.0):
    out = []
    for (c, pool, rt), rows in sorted(runs.items()):
        if c != cfg or rt != rate:
            continue
        ys = [float(r[col]) / scale for r in rows]
        out.append((pool, statistics.median(ys), min(ys), max(ys), any(int(r["saturated"]) > 0 for r in rows)))
    return out


def draw(ax, pts, cfg, label_dy=0, hollow=False):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    c = COLOR[cfg]
    ax.plot(xs, ys, color=c, lw=2, ls="--" if cfg == "split" else "-", zorder=2)
    ax.errorbar(xs, ys, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                fmt="none", ecolor=c, elinewidth=1, alpha=0.6, zorder=2)
    for x, y, p in zip(xs, ys, pts):
        ax.plot(x, y, MARK[cfg], ms=6, mec=c, mew=2, mfc="white" if hollow and p[4] else c, zorder=3)
    ax.annotate(LABEL[cfg], (xs[-1], ys[-1]), xytext=(6, label_dy), textcoords="offset points",
                ha="left", va="center", color=INK, fontsize=9)


def style(ax, title, ylabel, log=False, ticks=None):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("KV pool (tokens)", color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_xticks([512, 768, 1024, 1536, 2048])
    ax.set_xlim(430, 2600)
    if log:
        ax.set_yscale("log")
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
    path = sys.argv[1] if len(sys.argv) > 1 else "bench/results/sim/kv_sweep.csv"
    runs = load(path)
    seeds = len(next(iter(runs.values())))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 4.8))
    # Nudge direct labels apart where the lines end close together.
    dy_a = {"split": 14, "reserve": 0, "on-demand": -14, "on-demand+pc": 0}
    dy_b = {"split": 14, "reserve": 0, "on-demand": -14, "on-demand+pc": 0}
    dy_c = {"on-demand": 10, "on-demand+pc": -10}
    for cfg in CONFIGS:
        draw(a, series(runs, cfg, 0.6, "throughput_tps"), cfg, dy_a[cfg])
        draw(b, series(runs, cfg, 0.25, "ttft_p99_ms", 1000), cfg, dy_b[cfg], hollow=True)
    for cfg in ("on-demand", "on-demand+pc"):
        draw(c, series(runs, cfg, 0.6, "preempt_per_1k"), cfg, dy_c[cfg])

    style(a, "(a) Capacity: throughput past saturation", "generated tokens/s")
    style(b, "(b) Tail: TTFT p99 at 0.25 req/s", "TTFT p99 (s, log)", True, [0.5, 1, 2, 5, 10, 20, 60])
    b.axhline(CEILING_S, color=INK_MUTED, lw=1, ls="--", zorder=1)
    b.annotate("60s histogram ceiling — clamped", (1, CEILING_S), xycoords=("axes fraction", "data"),
               xytext=(-4, 6), textcoords="offset points", ha="right", color=INK_MUTED, fontsize=8)
    style(c, "(c) The price: preemptions per 1000 requests (0.60 req/s)", "preemptions / 1000 requests")
    handles = [plt.Line2D([], [], color=INK_MUTED, lw=0, marker="o", ms=6, mfc="white", mew=2,
                          label="≥1 seed hit the 60s ceiling")]
    b.legend(handles=handles, loc="lower left", frameon=False, labelcolor=INK, fontsize=8)

    fig.suptitle(f"Throughput and tail latency vs KV capacity — simulated on the cost model, 8 sequences (split: pool/384, max 4), "
                 f"{seeds} seeds per point (median; whiskers min–max)", color=INK, fontsize=11)
    fig.tight_layout()
    out = path.rsplit(".", 1)[0] + ".png"
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
