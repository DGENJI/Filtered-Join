#!/usr/bin/env python3
"""k=10 vs k=100 top-k join on the REAL SIFT datasets (no split), ef=512.

After fixing the reuse collapse (kjoin_slide now also seeds a greedy-descent
entry, so reuse never underperforms a fresh query), SimJoin matches the HNSW
baseline recall and is modestly faster. Grouped bars: total recall@k, HNSW vs
SimJoin, per (dataset, k); speedup annotated above each pair.

Recall deterministic; latency single single-thread run (1M builds are slow).
Data from ACORN/demos/simjoin.cpp (descent-fixed kjoin_slide).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
HNSW, SIMJ = "#2a78d6", "#0f9e6e"

# (label, HNSW recall, SimJoin recall, speedup HNSW/SimJoin)   ef=512
CELLS = [
    ("query x base\n1M · k=10",  0.9960, 0.9960, 1.10),
    ("query x base\n1M · k=100", 0.9856, 0.9860, 1.07),
    ("self-join\n1M · k=10",     0.9954, 0.9958, 1.19),
    ("self-join\n1M · k=100",    0.9881, 0.9895, 1.20),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})
fig, ax = plt.subplots(figsize=(9.2, 5.6))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")

import numpy as np
labels = [c[0] for c in CELLS]
x = np.arange(len(CELLS))
w = 0.38
for i, (lab, hr, sr, sp) in enumerate(CELLS):
    if hr is None:
        ax.text(i, 0.905, "pending", ha="center", va="bottom", color=MUTED,
                fontsize=9, style="italic")
        continue
    ax.bar(i - w/2, hr, w, color=HNSW, label="HNSW baseline" if i == 0 else None,
           zorder=3)
    ax.bar(i + w/2, sr, w, color=SIMJ, label="SimJoin (fixed reuse)" if i == 0 else None,
           zorder=3)
    ax.text(i - w/2, hr + 0.002, f"{hr:.3f}", ha="center", va="bottom",
            fontsize=8.5, color=INK2)
    ax.text(i + w/2, sr + 0.002, f"{sr:.3f}", ha="center", va="bottom",
            fontsize=8.5, color=INK2)
    ax.text(i, 0.9075, f"{sp:.2f}x\nfaster", ha="center", va="bottom",
            fontsize=9, color="white", fontweight="bold", zorder=4)

ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5, color=INK2)
ax.set_ylim(0.90, 1.005)
ax.set_ylabel("total recall @ k", color=INK2)
ax.tick_params(colors=MUTED)
ax.grid(True, axis="y", color=GRID, lw=1.0, zorder=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title("Real-dataset top-k join (ef=512) — SimJoin matches baseline recall, "
             "runs faster", color=INK, fontsize=13, fontweight="bold", pad=22, loc="left")
ax.text(0.0, 1.035, "SIFT · no dataset split · after fixing the skip-descent reuse "
        "collapse · single-thread", transform=ax.transAxes, color=MUTED,
        fontsize=9.5, ha="left")
leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2,
                frameon=False, fontsize=10.5)
for t in leg.get_texts():
    t.set_color(INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
out = os.path.join(HERE, "kcompare.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", out)
