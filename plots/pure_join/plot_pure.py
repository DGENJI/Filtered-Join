#!/usr/bin/env python3
"""
SimJoin vs VBASE on an UNFILTERED similarity self-join (SIFT 1M x 1M, k=10).

Two panels: recall vs latency, and recall vs distance computations. Both axes
log. Only three ef points per method, so the lines are a shape, not a fit.
Reads plots/pure_join/pure_self_k10.log (PLOT + DIST rows).
"""
import collections, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

D = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
SERIES = [("noreuse",    "plain HNSW beam (no reuse)",            "#8a8d94", "--", "o", False),
          ("simjoin",    "SimJoin, shipped (warm-start descent)", "#eb6834", "--", "s", False),
          ("simjoin_nd", "SimJoin, descent skipped (Alg. 3)",     "#1baf7a", "-",  "D", True),
          ("vbase",      "VBASE (relaxed monotonicity)",          "#c81e5a", "-",  "*", True)]

lat, dis = collections.defaultdict(dict), collections.defaultdict(dict)
LOG = sys.argv[1] if len(sys.argv) > 1 else "pure_self_k10.log"
for line in open(os.path.join(D, LOG)):
    r = line.strip().split(",")
    if len(r) < 6: continue
    if r[0] == "PLOT": lat[r[2]][int(r[3])] = (float(r[4]), float(r[5]))
    if r[0] == "DIST": dis[r[2]][int(r[3])] = (float(r[4]), float(r[5]))

fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
fig.patch.set_facecolor("white")
for ax, src, xlab in ((axes[0], lat, "ms per probe (log)"),
                      (axes[1], dis, "distance computations per probe (log)")):
    ax.set_facecolor("white")
    for m, lbl, c, ls, mk, fill in SERIES:
        pts = sorted(src[m].items())
        xs = [v[1] for _, v in pts]; ys = [v[0] for _, v in pts]
        ax.plot(xs, ys, ls=ls, marker=mk, color=c, lw=2.0, ms=9 if mk == "*" else 7,
                mfc=c if fill else "white", mec=c, mew=1.4, label=lbl, zorder=3)
        for (ef, v) in pts:                      # annotate each ef
            ax.annotate(f"ef={ef}", (v[1], v[0]), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=7.5, color=c)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.968, 1.001)
    ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlab, fontsize=10, color=INK2)
axes[0].set_ylabel("recall@10", fontsize=10.5, color=INK2)
axes[0].legend(frameon=False, fontsize=9.2, labelcolor=INK, loc="lower right")
fig.suptitle("Pure similarity join, no filter  —  SIFT 1M × 1M self-join, k=10",
             fontsize=13.5, color=INK, weight="bold", y=0.98)
fig.text(0.5, 0.005,
         "Upper-left is better. Latency over all 1,000,000 probes; recall on 1,000 even-stride probes\n"
         "against exact brute-force top-10. Three ef points per method — the lines show shape, not a fit.\n"
         "The two SimJoin curves differ ONLY in whether a fresh greedyDescend entry is appended to the\n"
         "parent window (demos/simjoin_core.h:117-118).",
         ha="center", fontsize=9, color=MUTED)
fig.tight_layout(rect=[0.01, 0.105, 0.99, 0.94])
out = os.path.join(D, sys.argv[2] if len(sys.argv) > 2 else "pure_join_k10.png")
fig.savefig(out, dpi=150, facecolor="white"); plt.close(fig)
print("wrote", out)
