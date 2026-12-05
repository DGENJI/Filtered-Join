#!/usr/bin/env python3
"""Figures for the explore/ ideas. Writes into plots/explore/."""
import collections, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

# folder as argv[1] (a bare name resolves under plots/); default plots/explore
_a = sys.argv[1] if len(sys.argv) > 1 else "explore"
D = _a if os.path.isabs(_a) else f"/home/zjc/theta/ACORN/plots/{_a}"
_SUFS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["", "_subset"]
MIN_RECALL = 0.50
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
DATASETS = [("sift","SIFT  1M × 128"),("glove","GLOVE  1.19M × 200"),("gist","GIST  1M × 960")]
SERIES = [("post","post-filter, no reuse (method 1)","#2a78d6","--","v",False),
          ("post_kruskal","post-filter + SimJoin reuse (method 2)","#2a78d6","-","v",True),
          ("noreuse","two-hop, no reuse (ACORN-1 style)","#8a8d94","--","o",False),
          ("kruskal","SimJoin + two-hop (Kruskal)  — baseline","#0b0d10","-","s",True),
          ("amst_d20","SimJoin + AMST δ=20","#eb6834",":","^",False),
          ("famst_F1000","foundation AMST F=1000","#8e44ad",":","v",False),
          ("ancestors","NEW idea 3: ancestor seeding","#9b59b6","--","o",False),
          ("preexpand","NEW idea 4: pre-expanded seeds","#e8a33d","--","^",False),
          ("combo","NEW idea 5: combo","#1baf7a","-","D",True),
          # VBASE (OSDI'23), ported in demos/vbase_search.h and run in the same
          # process as combo. No reuse variant -- its stream is unpruned, so
          # parent seeds measured identical on all three datasets.
          ("vbase","VBASE (relaxed monotonicity)","#c81e5a","-","*",True)]

def load(fn, col):
    d = collections.defaultdict(dict)
    for l in open(os.path.join(D, fn)):
        _, t, m, ef, r, v = l.strip().split(",")
        d[(t.split("_")[1], m)][int(ef)] = (float(r), float(v))
    return d

def draw(d, xlab, out, title):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
    fig.patch.set_facecolor("white")
    for ax, (ds, t) in zip(axes, DATASETS):
        ax.set_facecolor("white")
        for m, lbl, c, ls, mk, fill in SERIES:
            # points below MIN_RECALL are dropped: that is the regime where a
            # method has not yet returned enough passing neighbours to be doing
            # the job, and on a log cost axis they stretch the panel for nothing
            pts = sorted((p for p in d[(ds, m)].values() if p[0] >= MIN_RECALL),
                         key=lambda p: p[1])
            if not pts: continue
            ax.plot([p[1] for p in pts], [p[0] for p in pts], ls=ls, marker=mk,
                    color=c, lw=2.0, ms=6, mfc=c if fill else "white", mec=c,
                    mew=1.4, label=lbl, zorder=3)
        # the ceiling the baseline cannot pass at any ef
        kb = max(p[0] for p in d[(ds, "kruskal")].values())
        ax.axhline(kb, color=MUTED, lw=1.2, ls=":", zorder=1)
        ax.text(0.98, kb, " baseline ceiling", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.set_ylim(bottom=MIN_RECALL - 0.02)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_title(t, fontsize=11.5, color=INK, pad=6)
        ax.set_xlabel(xlab, fontsize=10, color=INK2)
    axes[0].set_ylabel("recall@100", fontsize=10.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=8.6, labelcolor=INK, loc="lower right")
    fig.suptitle(title, fontsize=13.5, color=INK, weight="bold", y=0.98)
    fig.text(0.5, 0.01, f"VecBench E2E queries, k=100. Only points with recall >= "
             f"{MIN_RECALL:.0%} are drawn. The dotted line is the best recall the "
             "Kruskal baseline reaches at ANY ef — it saturates there, so points "
             "above it are unreachable by spending more beam.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.035, 0.99, 0.94])
    fig.savefig(os.path.join(D, out), dpi=150, facecolor="white"); plt.close(fig)
    print("wrote", os.path.join(D, out))

if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    _labs = {"": "VecBench E2E queries (~100 probes)",
             "_subset": "10,000-probe subset"}
    for suf in _SUFS:
        lab = _labs.get(suf, suf.lstrip("_") or "")
        if not os.path.exists(os.path.join(D, f"all_plots{suf}.csv")):
            print("skip", suf or "(main)"); continue
        draw(load(f"all_plots{suf}.csv", 5), "ms per probe (log)",
             f"explore_latency{suf}_k100.png",
             f"combo vs every prior method  —  recall vs latency  —  {lab}")
        draw(load(f"dist_counts{suf}.csv", 5),
             "distance computations per probe (log)",
             f"explore_dist{suf}_k100.png",
             f"combo vs every prior method  —  recall vs work done  —  {lab}")
