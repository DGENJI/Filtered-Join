#!/usr/bin/env python3
"""SimJoin window reuse on an ACORN-gamma graph, swept over selectivity.

Six methods, per-point predicates ({y : attr[y] == label(x)}), k=10:
  hnsw_post / kruskal_post / mst_post            plain HNSW graph, post-filter
  acorn_gamma / kruskal_acorn_gamma /            ACORN-gamma graph, two-hop
  mst_acorn_gamma
"kruskal_*" and "mst_*" are the same search driven by SimJoin reuse, ordered by
the offline Kruskal window order and by the incremental label-aware MST built
during HNSW construction.

Figures:
  recall_latency_<case>.png  2x4 selectivity panels, recall vs latency
  reuse_gain.png             the headline: recall lift from reuse vs selectivity
  mst_quality.png            what the label rule achieves as selectivity falls
  index_cost.png             index build time and graph size vs selectivity

Usage:  python plot.py [query_join|self_join]      (default query_join)
"""
import csv
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
# the two experiments write to separate folders (they are effectively different
# datasets); pass one on the command line, default query_join
import sys as _sys
_which = "query_join"
for _a in _sys.argv[1:]:
    if not _a.startswith("-"):
        _which = _a
LOGS = os.path.join(HERE, _which)
OUTDIR = LOGS
# which case tag this folder holds ("join_k10_c5" vs "self_k10_c5")
CASE = "self" if _which.startswith("self") else "join"
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
# Points below this recall are dropped everywhere. They are the part of a sweep
# where a method has not yet returned enough passing neighbours to be doing the
# job at all, and at low selectivity they dominate the axes. A method missing
# from a panel simply never reached it.
# Panels are scaled to their OWN data rather than to one fixed floor. A fixed
# floor does the wrong thing at both ends: at high selectivity every method sits
# above 0.95 and the curves collapse onto each other at the top of the panel, and
# at low selectivity every method is under the floor and the panel comes out
# empty. Instead each panel keeps the points within RECALL_WINDOW of the best
# recall IN THAT PANEL and fits the axis to what survives, so a panel where
# everything works is zoomed in and a panel where little works still shows it.
RECALL_WINDOW = 0.45


def panel_ylim(values, pad=0.02, min_span=0.06):
    """(keep_threshold, lo, hi) for one panel, from the recalls it would draw."""
    if not values:
        return 0.0, 0.0, 1.02
    best = max(values)
    thr = max(0.0, best - RECALL_WINDOW)
    kept = [v for v in values if v >= thr] or [best]
    lo, hi = min(kept), max(kept)
    if hi - lo < min_span:                      # don't zoom into pure noise
        mid = 0.5 * (lo + hi)
        lo, hi = mid - min_span / 2, mid + min_span / 2
    return thr, max(0.0, lo - pad), min(1.02, hi + pad)
POST_C, A1_C, AG_C = "#2a78d6", "#eb6834", "#1baf7a"

# colour = graph/filter family, line style = window order
#   dashed + hollow  no reuse       solid + filled  Kruskal      dotted  AMST
STYLE = {
    "hnsw_post":           ("HNSW + post-filter", POST_C, "--", "o", False),
    "kruskal_post":        ("  + reuse, Kruskal", POST_C, "-", "o", True),
    "mst_post":            ("  + reuse, AMST", POST_C, ":", "^", True),
    "acorn1":              ("ACORN-1 (HNSW graph, two-hop)", A1_C, "--", "s", False),
    "kruskal_acorn1":      ("  + reuse, Kruskal", A1_C, "-", "s", True),
    "mst_acorn1":          ("  + reuse, AMST", A1_C, ":", "D", True),
    "acorn_gamma":         ("ACORN-γ (own graph, two-hop)", AG_C, "--", "v", False),
    "kruskal_acorn_gamma": ("  + reuse, Kruskal", AG_C, "-", "v", True),
    "mst_acorn_gamma":     ("  + reuse, AMST", AG_C, ":", "P", True),
}
ORDER = ["hnsw_post", "kruskal_post", "mst_post",
         "acorn1", "kruskal_acorn1", "mst_acorn1",
         "acorn_gamma", "kruskal_acorn_gamma", "mst_acorn_gamma"]
NCLASS = [2, 5, 10, 20, 100, 200, 500, 1000]
CASES = [("join", "query × SIFT   (X = 10,000 SIFT queries)"),
         ("self", "SIFT × SIFT   (X = the whole 1,000,000-point base — a true self-join)")]
TAG = re.compile(r"^(join|self)_k(\d+)_c(\d+)$")
KS = ["10", "100"]
EFC = 200  # construction ef, fixed for every case

# The delta actually used per selectivity. Read it from the MSTQ rows the driver
# emitted rather than recomputing it here, so the caption can never drift from
# the run again (it did: this said min(40, c) long after efC moved 40 -> 200).
def load_deltas():
    dl = {}
    p = os.path.join(LOGS, "mst_quality.csv")
    if os.path.exists(p):
        for row in csv.reader(open(p)):
            if row and row[0] == "MSTQ":
                dl[int(row[2])] = int(row[3])
    return dl

DELTA = {}


def delta_of(c):
    return DELTA.get(c, min(EFC, c))


def sel_label(c):
    s = 100.0 / c
    return f"{s:g}%"


def load():
    d = defaultdict(list)
    p = os.path.join(LOGS, "all_plots.csv")
    if not os.path.exists(p):
        return d
    for row in csv.reader(open(p)):
        if not row or row[0] != "PLOT":
            continue
        _, tag, meth, ef, rec, ms = row
        m = TAG.match(tag)
        if m:
            d[(m.group(1), m.group(2), int(m.group(3)), meth)].append(
                (int(ef), float(rec), float(ms)))
    for v in d.values():
        v.sort()
    return d


def draw_case(d, case, kk, title, out):
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.4))
    fig.patch.set_facecolor("white")
    for i, c in enumerate(NCLASS):
        ax = axes[i // 4][i % 4]
        ax.set_facecolor("white")
        allr = [q[1] for meth in ORDER for q in d.get((case, kk, c, meth), [])]
        thr, ylo, yhi = panel_ylim(allr)
        for meth in ORDER:
            pts = [q for q in d.get((case, kk, c, meth), []) if q[1] >= thr]
            if not pts:
                continue
            lbl, col, ls, mk, fill = STYLE[meth]
            ax.plot([p[2] for p in pts], [p[1] for p in pts], ls=ls, marker=mk,
                    color=col, lw=1.9, ms=6.5, mfc=col if fill else "white",
                    mec=col, mew=1.4, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0),
                                              numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:g}" if v >= 1 else f"{v:.2g}"))
        ax.set_ylim(ylo, yhi)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c4c7ce")
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.set_title(f"selectivity {sel_label(c)}   (γ={min(c,64)}"
                     f"{'*' if c > 64 else ''}, δ={delta_of(c)})",
                     fontsize=10.5, color=INK, pad=6)
        if i % 4 == 0:
            ax.set_ylabel(f"total recall@{kk}", fontsize=10, color=INK2)
        if i // 4 == 1:
            ax.set_xlabel("ms per join point (log)", fontsize=9.5, color=INK2)
    handles = [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2],
                      marker=STYLE[m][3], lw=1.9, ms=6.5,
                      mfc=STYLE[m][1] if STYLE[m][4] else "white",
                      mec=STYLE[m][1], mew=1.4, label=STYLE[m][0])
               for m in ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.028))
    fig.suptitle(f"Filtered join, per-point predicates, k={kk} — nine methods",
                 fontsize=14, color=INK, weight="bold", y=0.985)
    fig.text(0.5, 0.945, title, ha="center", fontsize=10.5, color=INK2)
    fig.text(0.5, 0.012, "γ = min(1/selectivity, 64); * = capped, so the bottom "
             "row is γ-starved. δ = min(efC, 1/selectivity). Upper-left is "
             "better; recall is deterministic.",
             ha="center", fontsize=9, color=MUTED)
    fig.text(0.5, -0.004, f"Each panel is scaled to its own data: points more "
             f"than {RECALL_WINDOW:g} below that panel\u2019s best recall are "
             "dropped, so a panel where every method works is zoomed in and one "
             "where little works still shows it.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.135, 0.99, 0.935])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


KGAIN = "10"   # the reuse-gain summary is drawn for this k


def draw_gain(d, out):
    """Recall lift from reuse over the no-reuse baseline, at the widest ef."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (case, title) in zip(axes, CASES):
        ax.set_facecolor("white")
        for base, reuse, col, mk, lbl in [
                ("hnsw_post", "kruskal_post", POST_C, "o",
                 "post-filter: reuse (Kruskal) − baseline"),
                ("acorn1", "kruskal_acorn1", A1_C, "s",
                 "ACORN-1: reuse (Kruskal) − baseline"),
                ("acorn_gamma", "kruskal_acorn_gamma", AG_C, "v",
                 "ACORN-γ: reuse (Kruskal) − baseline"),
                ("acorn_gamma", "mst_acorn_gamma", AG_C, "P",
                 "ACORN-γ: reuse (AMST) − baseline")]:
            xs, ys = [], []
            for c in NCLASS:
                b = dict((p[0], p[1]) for p in d.get((case, KGAIN, c, base), []))
                r = dict((p[0], p[1]) for p in d.get((case, KGAIN, c, reuse), []))
                sh = sorted(set(b) & set(r))
                if sh:
                    e = sh[-1]
                    xs.append(100.0 / c)
                    ys.append(r[e] - b[e])
            ls = ":" if "mst" in reuse else "-"
            ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2.0, ms=7.5,
                    mec="white", mew=1.3, label=lbl, zorder=3)
        ax.axhline(0.0, color=MUTED, lw=1.2, ls="--", zorder=2)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks([50, 20, 10, 5, 1, 0.5, 0.2, 0.1])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("selectivity (log, decreasing →)", fontsize=10.5,
                      color=INK2)
        ax.set_title(title, fontsize=11.5, color=INK, pad=8)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c4c7ce")
        ax.tick_params(colors=INK2, labelsize=9.5)
    axes[0].set_ylabel("recall gained by reusing the parent's window",
                       fontsize=10.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper left")
    fig.suptitle("Window reuse pays off more as the predicate gets more "
                 "selective", fontsize=13.5, color=INK, weight="bold", y=0.98)
    fig.text(0.5, 0.02, "Recall difference at the widest ef on the grid, "
             "per-point predicates, k=10. Above 0 = reuse helps.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.93])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_mstq(out):
    p = os.path.join(LOGS, "mst_quality.csv")
    if not os.path.exists(p):
        return
    q = defaultdict(dict)
    for row in csv.reader(open(p)):
        if row and row[0] == "MSTQ":
            _, case, c, dl, frac, cost = row
            q[case][int(c)] = (int(dl), float(frac), float(cost))
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for case, title in CASES:
        cs = sorted(q.get(case, {}))
        if not cs:
            continue
        ax.plot([100.0 / c for c in cs], [q[case][c][1] * 100 for c in cs],
                "-o" if case == "join" else "--s", color=AG_C if case == "join" else POST_C,
                lw=2.0, ms=7.5, mec="white", mew=1.3, label=title.split("  ")[0],
                zorder=3)
    xs = [100.0 / c for c in NCLASS]
    ax.plot(xs, xs, ls=":", color=MUTED, lw=1.6,
            label="chance (= selectivity)", zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xticks([50, 20, 10, 5, 1, 0.5, 0.2, 0.1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel("selectivity (log, decreasing →)", fontsize=10.5, color=INK2)
    ax.set_ylabel("MST parents sharing the probe's label", fontsize=10.5, color=INK2)
    ax.set_title("What the label rule can achieve, δ = min(efC, 1/selectivity)",
                 fontsize=12.5, color=INK, weight="bold", pad=10)
    ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="lower left")
    ax.tick_params(colors=INK2, labelsize=9.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_index_cost(out):
    """Index build time and graph footprint, from index_cost.csv."""
    p = os.path.join(LOGS, "index_cost.csv")
    if not os.path.exists(p):
        return
    cost = defaultdict(dict)   # structure -> nclass -> (build_s, graph_bytes)
    for row in csv.reader(open(p)):
        if not row or row[0] != "INDEX":
            continue
        _, tag, c, name, bs, graph, total = row
        m = TAG.match(tag)
        # one row per structure per case; keep this folder's own case so
        # self_join gets a chart too (this said "join" and silently
        # produced nothing when run on self_join).
        if m and m.group(1) == CASE:
            cost[name][int(c)] = (float(bs), int(graph))
    if not cost:
        print("index_cost: no INDEX rows for case %r in %s" % (CASE, p))
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.patch.set_facecolor("white")
    series = [("hnsw_Y", POST_C, "o", "HNSW graph over Y"),
              ("acorn_gamma_Y", AG_C, "s", "ACORN-γ graph over Y"),
              ("order_mst_X", "#eb6834", "^", "label-aware MST order over X"),
              ("order_kruskal_X", MUTED, "D", "Kruskal order over X")]
    for ax, idx, ylab, title in [
            (a1, 0, "index build time (s, log)", "Build time"),
            (a2, 1, "graph size (MB, log)  — adjacency only", "Graph footprint")]:
        ax.set_facecolor("white")
        for name, col, mk, lbl in series:
            cs = sorted(cost.get(name, {}))
            if not cs:
                continue
            ys = [cost[name][c][idx] for c in cs]
            if idx == 1:
                ys = [y / (1024 * 1024) for y in ys]
            ys = [max(y, 1e-3) for y in ys]
            ax.plot([100.0 / c for c in cs], ys, "-", marker=mk, color=col,
                    lw=2.0, ms=7, mec="white", mew=1.2, label=lbl, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xticks([50, 20, 10, 5, 1, 0.5, 0.2, 0.1])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("selectivity (log, decreasing →)", fontsize=10.5, color=INK2)
        ax.set_ylabel(ylab, fontsize=10.5, color=INK2)
        ax.set_title(title, fontsize=12, color=INK, pad=8)
        ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9.5)
    a1.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper left")
    fig.suptitle("What each index costs (γ = min(1/selectivity, 64))",
                 fontsize=13.5, color=INK, weight="bold", y=0.98)
    fig.text(0.5, 0.02, "γ is capped at 64, so both curves flatten at and below "
             "1% selectivity. Build times measured with OMP_NUM_THREADS=32; "
             "searches are single-threaded.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.93])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_dist(out):
    """Recall vs distance computations per probe -- the hardware-independent
    half of the comparison, and the one that survives a contended machine."""
    p = os.path.join(LOGS, "dist_counts.csv")
    if not os.path.exists(p):
        return
    d = defaultdict(list)
    for row in csv.reader(open(p)):
        if not row or row[0] != "DIST":
            continue
        _, tag, meth, ef, rec, nd = row
        m = TAG.match(tag)
        if m:
            d[(m.group(1), m.group(2), int(m.group(3)), meth)].append(
                (int(ef), float(rec), float(nd)))
    for v in d.values():
        v.sort()
    for kk in KS:
        have = {key[2] for key in d if key[1] == kk}
        if len(have) < len(NCLASS) // 2:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.4))
        fig.patch.set_facecolor("white")
        for i, c in enumerate(NCLASS):
            ax = axes[i // 4][i % 4]
            ax.set_facecolor("white")
            allp = {m: (d.get(("join", kk, c, m), [])
                        or d.get(("self", kk, c, m), [])) for m in ORDER}
            thr, ylo, yhi = panel_ylim([q[1] for v in allp.values() for q in v])
            for meth in ORDER:
                pts = [q for q in allp[meth] if q[1] >= thr]
                if not pts:
                    continue
                lbl, col, ls, mk, fill = STYLE[meth]
                ax.plot([p2[2] for p2 in pts], [p2[1] for p2 in pts], ls=ls,
                        marker=mk, color=col, lw=1.9, ms=6.5,
                        mfc=col if fill else "white", mec=col, mew=1.4, zorder=3)
            ax.set_xscale("log")
            ax.set_ylim(ylo, yhi)
            ax.grid(True, color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for sd in ("top", "right"):
                ax.spines[sd].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.set_title(f"selectivity {sel_label(c)}", fontsize=10.5,
                         color=INK, pad=6)
            if i % 4 == 0:
                ax.set_ylabel(f"total recall@{kk}", fontsize=10, color=INK2)
            if i // 4 == 1:
                ax.set_xlabel("distance computations per probe (log)",
                              fontsize=9.5, color=INK2)
        handles = [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2],
                          marker=STYLE[m][3], lw=1.9, ms=6.5,
                          mfc=STYLE[m][1] if STYLE[m][4] else "white",
                          mec=STYLE[m][1], mew=1.4, label=STYLE[m][0])
                   for m in ORDER]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                   fontsize=9.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.004))
        fig.suptitle(f"Recall per distance computation, k={kk} — machine-independent",
                     fontsize=14, color=INK, weight="bold", y=0.985)
        fig.text(0.5, 0.945, f"Left is better: fewer distance evaluations for "
                 f"the same recall; unlike ms/pt this cannot be distorted by a "
                 f"busy machine. Each panel is scaled to its own data; points "
                 f"more than {RECALL_WINDOW:g} below the panel’s best are dropped.",
                 ha="center", fontsize=10, color=INK2)
        fig.tight_layout(rect=[0.01, 0.105, 0.99, 0.935])
        o = out.replace(".png", f"_k{kk}.png")
        fig.savefig(o, dpi=150, facecolor="white")
        plt.close(fig)
        print("wrote", o)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})
    DELTA.update(load_deltas())
    d = load()
    for case, title in CASES:
        for kk in KS:
            have = {key[2] for key in d if key[0] == case and key[1] == kk}
            if len(have) >= len(NCLASS) // 2:
                draw_case(d, case, kk, title + f"   |   k={kk}",
                          os.path.join(OUTDIR, f"recall_latency_{case}_k{kk}.png"))
    draw_gain(d, os.path.join(OUTDIR, "reuse_gain.png"))
    draw_mstq(os.path.join(OUTDIR, "mst_quality.png"))
    draw_index_cost(os.path.join(OUTDIR, "index_cost.png"))
    draw_dist(os.path.join(OUTDIR, "recall_per_distance.png"))
