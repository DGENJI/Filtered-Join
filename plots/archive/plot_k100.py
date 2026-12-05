#!/usr/bin/env python3
"""k-similarity join (k=100): total recall vs. latency, SimJoin vs. baseline HNSW.

x = latency (ms/join point, log), y = total (pooled) recall@100. Upper-left = better.
Data from ACORN/demos/simjoin.cpp  `simjoin 0 50000 0 1000 32 100`.
Recall is deterministic (hnswlib fixed seed); latency = median of 3 single-thread runs.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter

# ef, HNSW recall, HNSW ms/pt, SimJoin recall, SimJoin ms/pt   (median of 3 runs)
rows = [
    (128, 0.9711, 0.08054, 0.4373, 0.04793),   # SimJoin collapses (ef < ~2.5k)
    (200, 0.9872, 0.11786, 0.4691, 0.07800),   # SimJoin collapses
    (256, 0.9915, 0.14518, 0.9943, 0.11314),
    (384, 0.9949, 0.20557, 0.9971, 0.16717),
    (512, 0.9960, 0.26733, 0.9980, 0.21444),
    (768, 0.9965, 0.36890, 0.9985, 0.30705),
]
h  = [(r[2], r[1], r[0]) for r in rows]                 # (ms, recall, ef) all HNSW
s_ok = [(r[4], r[3], r[0]) for r in rows if r[3] > 0.9]  # SimJoin, valid regime

INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
HNSW, SIMJ = "#2a78d6", "#0f9e6e"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})

fig, ax = plt.subplots(figsize=(9.4, 6.0))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")

ax.plot([p[0] for p in h], [p[1] for p in h], "-o", color=HNSW, lw=2.2, ms=6.5,
        mec="white", mew=1.4, label="HNSW — selection-based top-k search", zorder=3)
ax.plot([p[0] for p in s_ok], [p[1] for p in s_ok], "-o", color=SIMJ, lw=2.2,
        ms=6.5, mec="white", mew=1.4, label="SimJoin — k-join window sliding + MST order",
        zorder=3)

for ms, rec, ef in h:
    ax.annotate(f"ef{ef}", (ms, rec), textcoords="offset points", xytext=(1, -14),
                ha="center", fontsize=8.5, color=INK2)
for ms, rec, ef in s_ok:
    ax.annotate(f"ef{ef}", (ms, rec), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8.5, color=INK2)

ax.text(0.150, 0.99945, "SimJoin", color=SIMJ, fontsize=13, fontweight="bold",
        ha="center")
ax.text(0.205, 0.99270, "HNSW", color=HNSW, fontsize=13, fontweight="bold",
        ha="center")

# collapse disclosure (the two low-ef SimJoin points live off-chart at ~0.44/0.47)
ax.annotate("SimJoin ef≤200 collapses\n(recall 0.44 / 0.47, off-chart):\ntop-k "
            "reuse needs ef ≳ 2.5k",
            xy=(0.083, 0.9668), xytext=(0.083, 0.976),
            fontsize=9, color=SIMJ, ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color=SIMJ, lw=1.1))

ax.set_xscale("log")
ax.set_xlim(0.07, 0.42)
ax.set_ylim(0.965, 1.0006)
ax.xaxis.set_major_locator(LogLocator(base=10, subs=(0.1, 0.2, 0.3, 0.5, 1.0), numticks=12))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12))
ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.set_xlabel("latency — ms / join point   (log scale)", color=INK2)
ax.set_ylabel("total recall @ 100", color=INK2)
ax.tick_params(colors=MUTED)
ax.grid(True, which="major", color=GRID, lw=1.0, zorder=0)
ax.grid(True, which="minor", color=GRID, lw=0.5, alpha=0.6, zorder=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

ax.annotate("", xy=(0.0725, 1.0004), xytext=(0.0855, 0.9990),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3))
ax.text(0.0875, 0.99885, "better", color=MUTED, fontsize=9.5, style="italic",
        va="top", ha="left")

ax.set_title("k-similarity join (k=100) — SimJoin vs. baseline HNSW",
             color=INK, fontsize=14, fontweight="bold", pad=26, loc="left")
ax.text(0.0, 1.045, "SIFT · |X|=|Y|=50,000 · top-100 join · single-thread · total (pooled) recall",
        transform=ax.transAxes, color=MUTED, fontsize=10, ha="left")

leg = ax.legend(loc="lower right", frameon=False, fontsize=10.5)
for t in leg.get_texts():
    t.set_color(INK2)

fig.text(0.012, 0.028,
         "Recall is deterministic (hnswlib fixed seed); latency = median of 3 "
         "single-thread runs. Every point reuses a parent window (fresh = 1/50,000).",
         color=MUTED, fontsize=8, ha="left")
fig.text(0.012, 0.009,
         "In the ef ≥ 256 regime SimJoin is Pareto-better: ~1.2–1.3x faster at "
         "equal recall and reaches higher max recall (0.9985 vs 0.9965).",
         color=MUTED, fontsize=8, ha="left")

fig.tight_layout(rect=(0, 0.05, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k100_recall_latency.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", out)
