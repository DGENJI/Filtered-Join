#!/usr/bin/env python3
"""eps-similarity join: recall vs. latency, SimJoin vs. baseline HNSW, on SIFT.

x = latency (ms/join point, log), y = average recall. Upper-left is better.
Data from ACORN/demos/simjoin.cpp  `simjoin -1 50000 0`  (efSearch sweep).
Recall is deterministic (hnswlib fixed seed, reproduces exactly).
Latency is the MEDIAN of 3 single-thread runs (per-point ms; +/- ~10% run-to-run).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter

# ef, HNSW recall, HNSW ms/pt, SimJoin recall, SimJoin ms/pt   (median of 3 runs)
rows = [
    (8,    0.9426, 0.02506, 0.9496, 0.01937),
    (16,   0.9698, 0.03129, 0.9724, 0.02251),
    (32,   0.9927, 0.04071, 0.9811, 0.02910),
    (64,   0.9962, 0.06427, 0.9811, 0.04272),
    (128,  0.9971, 0.08596, 0.9819, 0.06890),
    (256,  0.9973, 0.14238, 0.9819, 0.11778),
    (512,  0.9973, 0.26065, 0.9819, 0.21254),
    (1024, 0.9973, 0.44604, 0.9819, 0.37196),
]
ef    = [r[0] for r in rows]
h_rec = [r[1] for r in rows]
h_ms  = [r[2] for r in rows]
s_rec = [r[3] for r in rows]
s_ms  = [r[4] for r in rows]

INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
HNSW, SIMJ = "#2a78d6", "#0f9e6e"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})

fig, ax = plt.subplots(figsize=(9.4, 6.0))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")

ax.axhline(0.9819, color=SIMJ, ls="--", lw=1.1, alpha=0.55, zorder=1)
ax.text(0.5, 0.9832, "SimJoin recall ceiling (~0.982)", color=SIMJ, fontsize=9,
        va="bottom", ha="right")

ax.plot(h_ms, h_rec, "-o", color=HNSW, lw=2.2, ms=6.5, mec="white", mew=1.4,
        label="HNSW — selection-based range query", zorder=3)
ax.plot(s_ms, s_rec, "-o", color=SIMJ, lw=2.2, ms=6.5, mec="white", mew=1.4,
        label="SimJoin — window sliding + MST order", zorder=3)

for i in (0, 2, 3, 7):
    ax.annotate(f"ef{ef[i]}", (h_ms[i], h_rec[i]), textcoords="offset points",
                xytext=(4, -13), ha="left", fontsize=8.5, color=INK2)
for i in (0, 2, 7):
    ax.annotate(f"ef{ef[i]}", (s_ms[i], s_rec[i]), textcoords="offset points",
                xytext=(0, -14), ha="center", fontsize=8.5, color=INK2)

ax.annotate("HNSW", (h_ms[3], h_rec[3]), textcoords="offset points",
            xytext=(10, 6), color=HNSW, fontsize=13, fontweight="bold")
ax.annotate("SimJoin", (s_ms[1], s_rec[1]), textcoords="offset points",
            xytext=(6, -20), color=SIMJ, fontsize=13, fontweight="bold")

ax.set_xscale("log")
ax.set_xlim(0.015, 0.55)
ax.set_ylim(0.94, 1.001)
ax.xaxis.set_major_locator(LogLocator(base=10, subs=(0.2, 0.3, 0.5, 1.0), numticks=12))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12))
ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.set_xlabel("latency — ms / join point   (log scale)", color=INK2)
ax.set_ylabel("average recall", color=INK2)
ax.tick_params(colors=MUTED)
ax.grid(True, which="major", color=GRID, lw=1.0, zorder=0)
ax.grid(True, which="minor", color=GRID, lw=0.5, alpha=0.6, zorder=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

ax.annotate("", xy=(0.0162, 0.9995), xytext=(0.0245, 0.9955),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3))
ax.text(0.0248, 0.9945, "better", color=MUTED, fontsize=9.5, style="italic",
        va="top", ha="left")

ax.set_title("Recall vs. latency — SimJoin vs. baseline HNSW",
             color=INK, fontsize=14, fontweight="bold", pad=26, loc="left")
ax.text(0.0, 1.045, "SIFT · |X|=|Y|=50,000 · ε≈209 · single-thread · efSearch sweep 8–1024",
        transform=ax.transAxes, color=MUTED, fontsize=10, ha="left")

leg = ax.legend(loc="lower right", frameon=False, fontsize=10.5)
for t in leg.get_texts():
    t.set_color(INK2)

fig.text(0.012, 0.028,
         "Recall is deterministic (hnswlib fixed seed); latency = median of 3 "
         "single-thread runs. Precision = 1.000 for both.",
         color=MUTED, fontsize=8, ha="left")
fig.text(0.012, 0.009,
         "At this ε ≈70% of X points have empty join windows; among non-empty "
         "windows ≈90% of SimJoin's are computed by sliding from a parent.",
         color=MUTED, fontsize=8, ha="left")

fig.tight_layout(rect=(0, 0.05, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eps_recall_latency.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", out)
