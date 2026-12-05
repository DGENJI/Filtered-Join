#!/usr/bin/env python3
"""Does a label-aware join-window order help the filtered SimJoin?

The order is an approximate MST grown during HNSW construction
(demos/mst_construct.h): each incoming point attaches to the nearest of its
first `delta` ANN candidates that shares its label, else to the nearest
candidate outright. `delta` sweeps the rule from label-agnostic (delta=1) to
strongly label-seeking (delta=32).

Left panel  -- what delta actually does to the tree: it buys same-label parents
               at the price of parent distance.
Right panel -- what that buys in the join: essentially nothing, and for ACORN
               slightly less than nothing.

Reads logs/delta_join_k10_sel5.log (MSTQ + PLOT lines emitted by simjoin_mst).
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
POST_C, ACORN_C, KNOB_C = "#2a78d6", "#eb6834", "#1baf7a"


def load(fn):
    q, rec = {}, {}
    for line in open(os.path.join(HERE, "logs", fn)):
        if line.startswith("MSTQ,"):
            _, _, dl, frac, dist, cost = line.strip().split(",")
            q[int(dl)] = (float(frac), float(dist))
        elif line.startswith("PLOT,"):
            _, tag, meth, ef, r, ms = line.strip().split(",")
            m = re.search(r"_d(\d+)$", tag)
            if m:
                rec.setdefault(meth, {})[int(m.group(1))] = float(r)
    return q, rec


def main():
    q, rec = load("delta_join_k10_sel5.log")
    ds = sorted(q)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    fig.patch.set_facecolor("white")

    # --- left: the knob ---
    a1.set_facecolor("white")
    a1.plot(ds, [q[d][0] * 100 for d in ds], "-o", color=KNOB_C, lw=2.2, ms=8,
            mec="white", mew=1.5, label="parents sharing the probe's label", zorder=3)
    a1.set_xscale("log", base=2)
    a1.set_xticks(ds)
    a1.set_xticklabels([str(d) for d in ds])
    a1.set_xlabel("delta  (how deep in the candidate list a same-label parent is accepted)",
                  fontsize=10, color=INK2)
    a1.set_ylabel("same-label parents (%)", fontsize=10.5, color=KNOB_C)
    a1.tick_params(axis="y", colors=KNOB_C)
    a1.set_ylim(0, 100)
    a1b = a1.twinx()
    a1b.plot(ds, [q[d][1] for d in ds], "--s", color=MUTED, lw=2.0, ms=7,
             mec="white", mew=1.4, label="mean parent distance", zorder=3)
    a1b.set_ylabel("mean parent distance (L2)", fontsize=10.5, color=INK2)
    a1b.tick_params(axis="y", colors=INK2)
    a1.set_title("delta buys label matches with parent distance",
                 fontsize=12, color=INK, pad=9)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a1b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9.5, labelcolor=INK,
              loc="upper left")

    # --- right: what it buys in the join ---
    a2.set_facecolor("white")
    for meth, colour, style, lbl in [
            ("mst_post", POST_C, "-o", "SimJoin post-filter, label-aware MST"),
            ("mst_acorn", ACORN_C, "-s", "SimJoin ACORN, label-aware MST")]:
        if meth in rec:
            a2.plot(ds, [rec[meth][d] for d in ds], style, color=colour, lw=2.2,
                    ms=8, mec="white", mew=1.5, label=lbl, zorder=3)
    for meth, colour, lbl in [
            ("kruskal_post", POST_C, "Kruskal order (label-agnostic)"),
            ("kruskal_acorn", ACORN_C, "Kruskal order (label-agnostic)")]:
        if meth in rec:
            v = list(rec[meth].values())[0]
            a2.axhline(v, color=colour, ls="--", lw=1.6, alpha=0.75, zorder=2)
            a2.annotate(lbl, (ds[0], v), textcoords="offset points",
                        xytext=(2, -13), ha="left", fontsize=8.5, color=colour)
    a2.set_xscale("log", base=2)
    a2.set_xticks(ds)
    a2.set_xticklabels([str(d) for d in ds])
    a2.set_xlabel("delta", fontsize=10, color=INK2)
    a2.set_ylabel("total recall@10", fontsize=10.5, color=INK2)
    a2.set_title("and buys nothing in the join", fontsize=12, color=INK, pad=9)
    a2.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="center right")

    for ax in (a1, a2, a1b):
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top",):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom", "right"):
            ax.spines[side].set_color("#c4c7ce")
        ax.tick_params(labelsize=9)
    a2.spines["right"].set_visible(False)

    fig.suptitle("Label-aware join-window order: the knob works, the join does not care",
                 fontsize=13.5, color=INK, weight="bold", y=0.985)
    fig.text(0.5, 0.02,
             "query x base, k=10, 5% selectivity (20 classes), |X| = 10,000, "
             "|Y| = 1M, ef 512 (post) / 128 (ACORN). Recall is deterministic.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.93])
    out = os.path.join(HERE, "delta_tradeoff.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})
    main()
