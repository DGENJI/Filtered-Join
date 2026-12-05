#!/usr/bin/env python3
"""
Figures for the VecBench filtered-join study (demos/vecbench_join.cpp).

  vb_frontier_k<k>.png   recall vs latency, one panel per dataset: the four base
                         methods plus the best theta and best delta variants
  vb_dist_k<k>.png       the same against distance computations per probe --
                         the machine-independent half
  vb_orders_k<k>.png     does the window order matter? recall change relative
                         to plain Kruskal for every theta and every delta

VBASE (OSDI'23) is included as an external baseline -- the algorithm ported in
demos/vbase_search.h, measured in-process on the same HNSW graph. Its x extent
is 1-2 orders of magnitude to the right of everything else, which is the point
of the comparison, so the latency and distance axes are log-scaled.

Usage: plot_vb.py [results_folder]      (default: plots/vb)
"""
import collections
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
_a = sys.argv[1] if len(sys.argv) > 1 else "vb"
D = _a if os.path.isabs(_a) else os.path.join(HERE, _a)
TITLE = sys.argv[2] if len(sys.argv) > 2 else "VecBench E2E queries (equal filter, per-query selectivity)"

INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
POST_C, TWO_C, AKR_C, MST_C = "#2a78d6", "#eb6834", "#1baf7a", "#8e44ad"
VB_C = "#c81e5a"   # VBASE (OSDI'23), the external baseline
DATASETS = [("sift", "SIFT  1M × 128"), ("glove", "GLOVE  1.19M × 200"),
            ("gist", "GIST  1M × 960")]
TAG = re.compile(r"^[a-z]+_(sift|glove|gist)_k(\d+)$")
WINDOW = 0.45   # per-panel scaling, same rule as the SIFT figures

BASE = [  # method, label, colour, linestyle, marker, filled
    ("hnsw_post",      "1  HNSW + post-filter",             POST_C, "--", "o", False),
    ("kruskal_post",   "2  SimJoin + post-filter",          POST_C, "-",  "o", True),
    ("acorn1",         "3  ACORN-1 (two-hop on HNSW)",       TWO_C,  "--", "s", False),
    ("kruskal_acorn1", "4  SimJoin + two-hop (Kruskal)",     TWO_C,  "-",  "s", True),
    # VBASE sweeps ef with term_cond fixed at MSVBASE's default 50. Only the
    # no-reuse curve is drawn: kruskal_vbase is numerically indistinguishable
    # from it (the stream is unpruned, so parent seeds change nothing), and two
    # coincident lines read as a rendering fault rather than a result.
    ("vbase",          "9  VBASE (relaxed monotonicity)",    VB_C,   "-",  "*", True),
]


def load(name):
    p = os.path.join(D, name)
    d = collections.defaultdict(dict)
    if not os.path.exists(p):
        return d
    for line in open(p):
        r = line.strip().split(",")
        if len(r) < 6:
            continue
        m = TAG.match(r[1])
        if not m:
            continue
        d[(m.group(1), int(m.group(2)), r[2])][int(r[3])] = (float(r[4]), float(r[5]))
    return d


def mean_rec(pts, efs):
    return sum(pts[e][0] for e in efs) / len(efs) if all(e in pts for e in efs) else None


def best_variant(d, ds, k, prefix, backend="acorn1"):
    ref = d.get((ds, k, f"kruskal_{backend}"), {})
    efs = sorted(ref)
    best = None
    for (a, b, m), pts in d.items():
        if a == ds and b == k and m.startswith(prefix) and m.endswith("_" + backend):
            v = mean_rec(pts, efs)
            if v is not None and (best is None or v > best[0]):
                best = (v, m)
    return best[1] if best else None


def panel_ylim(vals):
    if not vals:
        return 0, 0, 1.02
    top = max(vals)
    thr = max(0.0, top - WINDOW)
    kept = [v for v in vals if v >= thr] or [top]
    lo, hi = min(kept), max(kept)
    if hi - lo < 0.06:
        mid = (lo + hi) / 2; lo, hi = mid - 0.03, mid + 0.03
    return thr, max(0.0, lo - 0.02), min(1.02, hi + 0.02)


def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c4c7ce")
    ax.tick_params(colors=INK2, labelsize=8.5)


def draw_frontier(d, k, xi, xlabel, out, fname_tag):
    dss = [(ds, t) for ds, t in DATASETS if (ds, k, "kruskal_acorn1") in d]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(5.6 * len(dss), 5.0), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (ds, title) in zip(axes[0], dss):
        style(ax)
        bt = best_variant(d, ds, k, "akr_t")
        bd = best_variant(d, ds, k, "mst_d")
        pt = best_variant(d, ds, k, "akr_t", "post")
        pd = best_variant(d, ds, k, "mst_d", "post")
        series = list(BASE)
        if pt:
            series.append((pt, f"7  post + attr-aware Kruskal (best θ={float(pt[5:10]):g})",
                           "#5fb3f0", "-.", "D", False))
        if pd:
            series.append((pd, f"8  post + AMST (best δ={pd.split('_')[1][1:]})",
                           "#8fa8c8", ":", "^", False))
        if bt:
            series.append((bt, f"5  + attr-aware Kruskal (best θ={float(bt[5:10]):g})",
                           AKR_C, "-", "D", True))
        if bd:
            series.append((bd, f"6  + AMST (best δ={bd.split('_')[1][1:]})",
                           MST_C, ":", "^", True))
        allv = [p[0] for m, *_ in series for p in d.get((ds, k, m), {}).values()]
        thr, lo, hi = panel_ylim(allv)
        for m, lbl, c, ls, mk, fill in series:
            pts = sorted(d.get((ds, k, m), {}).items())
            pts = [(v[xi], v[0]) for _, v in pts if v[0] >= thr]
            if not pts:
                continue
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk,
                    color=c, lw=1.9, ms=6, mfc=c if fill else "white", mec=c,
                    mew=1.3, label=lbl, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"
                                                   if str(f"{v:g}")[0] in "25" else ""))
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)
        ax.set_xlabel(xlabel, fontsize=10, color=INK2)
        # VBASE occupies the upper right and the rest the lower left, so the
        # free corner is upper left; "lower right" sat on top of the curves.
        ax.legend(frameon=False, fontsize=8.3, labelcolor=INK, loc="upper left")
    axes[0][0].set_ylabel(f"recall@{k}", fontsize=10.5, color=INK2)
    fig.suptitle(f"{TITLE}  |  k={k}", fontsize=13.5, color=INK, weight="bold", y=0.99)
    fig.text(0.5, 0.005, "Upper-left is better. Each panel is scaled to its own data "
             f"(points more than {WINDOW:g} below the panel's best are dropped). "
             "Best θ / δ chosen by mean recall over the two-hop ef grid.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.95])
    fig.savefig(os.path.join(D, f"{fname_tag}_k{k}.png"), dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(D, f"{fname_tag}_k{k}.png"))


def draw_orders(d, k, backend="acorn1"):
    dss = [(ds, t) for ds, t in DATASETS if (ds, k, f"kruskal_{backend}") in d
           and any(m.endswith("_" + backend) and m.startswith(("akr_t", "mst_d"))
                   for (a, b, m) in d if a == ds and b == k)]
    if not dss:
        return
    fig, axes = plt.subplots(2, len(dss), figsize=(5.4 * len(dss), 7.6),
                             squeeze=False, sharey="row")
    fig.patch.set_facecolor("white")
    span = 0.0
    cells = []
    for j, (ds, title) in enumerate(dss):
        ref = d[(ds, k, f"kruskal_{backend}")]
        efs = sorted(ref)
        for row, pfx, parse, xl in [
                (0, "akr_t", lambda m: float(m[5:10]), "θ  (0 = plain Kruskal)"),
                (1, "mst_d", lambda m: int(m.split("_")[1][1:]), "δ  (AMST label-scan depth)")]:
            ax = axes[row][j]
            style(ax)
            xs = sorted({parse(m) for (a, b, m) in d if a == ds and b == k
                         and m.startswith(pfx) and m.endswith("_" + backend)})
            for i, ef in enumerate(efs):
                ys, xv = [], []
                for x in xs:
                    name = (f"akr_t{x:.3f}_{backend}" if row == 0 else f"mst_d{x}_{backend}")
                    p = d.get((ds, k, name), {})
                    if ef in p:
                        xv.append(x); ys.append((p[ef][0] - ref[ef][0]) * 100)
                if not xv:
                    continue
                span = max(span, max(abs(y) for y in ys))
                cc = plt.cm.viridis(0.1 + 0.75 * i / max(1, len(efs) - 1))
                ax.plot(xv, ys, "-o", color=cc, lw=1.6, ms=4, label=f"ef={ef}", zorder=3)
            ax.axhline(0, color=INK2, lw=1.3, zorder=2)
            if row == 1:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlabel(xl, fontsize=9.5, color=INK2)
            if row == 0:
                ax.set_title(title, fontsize=11.5, color=INK, pad=6)
            cells.append(ax)
    span = max(span * 1.15, 0.3)
    for ax in cells:
        ax.set_ylim(-span, span)
        ax.axhspan(-span, 0, color="#f4f5f7", zorder=0)
    axes[0][0].set_ylabel("Δ recall vs Kruskal (points)\nattribute-aware Kruskal",
                          fontsize=9.5, color=INK2)
    axes[1][0].set_ylabel("Δ recall vs Kruskal (points)\nlabel-aware AMST",
                          fontsize=9.5, color=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    bname = "two-hop" if backend == "acorn1" else "post-filter"
    fig.suptitle(f"Does the window order matter?  ({bname}, k={k})",
                 fontsize=13.5, color=INK, weight="bold", y=0.99)
    fig.text(0.5, 0.045, f"Zero is plain Kruskal (method {4 if backend == 'acorn1' else 2}). Above the line the order "
             f"helped; shaded half is where it lost. One ±{span:.2f}-point span for "
             "every panel.", ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.07, 0.99, 0.95])
    out = os.path.join(D, f"vb_orders_k{k}.png" if backend == "acorn1"
                       else f"vb_orders_post_k{k}.png")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_variants(d, k, backend, xi, xlabel, fname):
    """Every theta and every delta as its own recall/cost curve.

    The frontier figures show only the best variant; this shows the whole
    family, so a sweep that is flat (all curves on top of the Kruskal
    reference) is visibly flat rather than summarised away.
    """
    dss = [(ds, t) for ds, t in DATASETS if (ds, k, f"kruskal_{backend}") in d]
    if not dss:
        return
    base = {"acorn1": "acorn1", "post": "hnsw_post"}[backend]
    rows = [("akr_t", "attribute-aware Kruskal, by θ", "θ"),
            ("mst_d", "label-aware AMST, by δ", "δ")]
    fig, axes = plt.subplots(2, len(dss), figsize=(5.4 * len(dss), 8.4),
                             squeeze=False)
    fig.patch.set_facecolor("white")
    for j, (ds, title) in enumerate(dss):
        for i, (pfx, rlab, sym) in enumerate(rows):
            ax = axes[i][j]
            style(ax)
            names = sorted(
                (m for (a, b, m) in d
                 if a == ds and b == k and m.startswith(pfx)
                 and m.endswith("_" + backend)),
                key=lambda m: (float(m[5:10]) if pfx == "akr_t"
                               else int(m.split("_")[1][1:])))
            allv = [p[0] for m in names for p in d[(ds, k, m)].values()]
            allv += [p[0] for m in (base, f"kruskal_{backend}")
                     for p in d.get((ds, k, m), {}).values()]
            thr, lo, hi = panel_ylim(allv)
            for n, m in enumerate(names):
                pts = sorted((v[xi], v[0]) for v in d[(ds, k, m)].values()
                             if v[0] >= thr)
                if not pts:
                    continue
                val = (f"{float(m[5:10]):g}" if pfx == "akr_t"
                       else m.split("_")[1][1:])
                ax.plot([q[0] for q in pts], [q[1] for q in pts], "-o",
                        color=plt.cm.viridis(0.08 + 0.82 * n / max(1, len(names) - 1)),
                        lw=1.6, ms=4.2, label=f"{sym}={val}", zorder=3)
            for m, c, ls, lbl in ((base, MUTED, "--", "no reuse"),
                                  (f"kruskal_{backend}", INK, "-", "Kruskal")):
                pts = sorted((v[xi], v[0]) for v in d.get((ds, k, m), {}).values()
                             if v[0] >= thr)
                if pts:
                    ax.plot([q[0] for q in pts], [q[1] for q in pts], ls=ls,
                            color=c, lw=2.2, zorder=2, label=lbl)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(lo, hi)
            ax.set_title(f"{title}\n{rlab}" if i == 0 else rlab,
                         fontsize=10.5, color=INK, pad=6)
            ax.set_xlabel(xlabel, fontsize=9.5, color=INK2)
            if j == 0:
                ax.set_ylabel(f"recall@{k}", fontsize=10.5, color=INK2)
            ax.legend(frameon=False, fontsize=7.6, labelcolor=INK,
                      loc="lower right", ncol=2)
    bname = "two-hop" if backend == "acorn1" else "post-filter"
    fig.suptitle(f"Every window-order variant ({bname}, k={k})",
                 fontsize=13.5, color=INK, weight="bold", y=0.99)
    fig.text(0.5, 0.008, "One curve per θ / per δ, against the two references: "
             "plain Kruskal (black) and no reuse (grey dashed). Panels are "
             "scaled to their own data.", ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.025, 0.99, 0.955])
    out = os.path.join(D, f"{fname}_{backend}_k{k}.png")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_oneshot(d, k):
    """one-shot, one curve per delta, against the methods it aims to replace."""
    dss = [(ds, t) for ds, t in DATASETS
           if any(m.startswith("oneshot_d") for (a, b, m) in d if a == ds and b == k)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(5.6 * len(dss), 5.2),
                             squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (ds, title) in zip(axes[0], dss):
        style(ax)
        names = sorted((m for (a, b, m) in d
                        if a == ds and b == k and m.startswith("oneshot_d")),
                       key=lambda m: int(m.split("_d")[1]))
        allv = [p[0] for m in names for p in d[(ds, k, m)].values()]
        for m in ("acorn1", "kruskal_acorn1", "mst_d20_acorn1"):
            allv += [p[0] for p in d.get((ds, k, m), {}).values()]
        thr, lo, hi = panel_ylim(allv)
        for n, m in enumerate(names):
            pts = sorted((v[1], v[0]) for v in d[(ds, k, m)].values() if v[0] >= thr)
            if pts:
                ax.plot([q[0] for q in pts], [q[1] for q in pts], "-o",
                        color=plt.cm.plasma(0.05 + 0.8 * n / max(1, len(names) - 1)),
                        lw=1.6, ms=4.2, zorder=3,
                        label=f"one-shot δ={m.split('_d')[1]}")
        for m, c, ls, lbl in (("acorn1", MUTED, "--", "no reuse"),
                              ("kruskal_acorn1", INK, "-", "SimJoin+two-hop (Kruskal)"),
                              ("mst_d20_acorn1", TWO_C, ":", "SimJoin+two-hop (AMST δ=20)")):
            pts = sorted((v[1], v[0]) for v in d.get((ds, k, m), {}).values() if v[0] >= thr)
            if pts:
                ax.plot([q[0] for q in pts], [q[1] for q in pts], ls=ls, color=c,
                        lw=2.2, zorder=2, label=lbl)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)
        ax.set_xlabel("ms per probe (log)", fontsize=10, color=INK2)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    axes[0][0].set_ylabel(f"recall@{k}", fontsize=10.5, color=INK2)
    fig.suptitle(f"Method 9: one-shot (skip the beam when the parent shares the "
                 f"attribute)   |   k={k}", fontsize=13.5, color=INK,
                 weight="bold", y=0.99)
    fig.text(0.5, 0.008, "δ controls how often the shortcut fires (δ=1 ≈ 7% of "
             "probes, δ=200 ≈ 76%). Recall falls monotonically as it fires more "
             "often, at every ef.", ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.94])
    out = os.path.join(D, f"vb_oneshot_k{k}.png")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_famst(d, k):
    """foundation AMST: one curve per (F, delta), against the orders it mixes."""
    dss = [(ds, t) for ds, t in DATASETS
           if any(m.startswith("famst_") for (a, b, m) in d if a == ds and b == k)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(5.6 * len(dss), 5.2), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (ds, title) in zip(axes[0], dss):
        style(ax)
        names = sorted(m for (a, b, m) in d
                       if a == ds and b == k and m.startswith("famst_"))
        allv = [p[0] for m in names for p in d[(ds, k, m)].values()]
        for m in ("acorn1", "kruskal_acorn1", "mst_d20_acorn1"):
            allv += [p[0] for p in d.get((ds, k, m), {}).values()]
        thr, lo, hi = panel_ylim(allv)
        for n, m in enumerate(names):
            pts = sorted((v[1], v[0]) for v in d[(ds, k, m)].values() if v[0] >= thr)
            if pts:
                ax.plot([q[0] for q in pts], [q[1] for q in pts], "-o",
                        color=plt.cm.winter(0.05 + 0.85 * n / max(1, len(names) - 1)),
                        lw=1.5, ms=3.8, zorder=3, label=m.replace("famst_", ""))
        for m, c, ls, lbl in (("acorn1", MUTED, "--", "no reuse"),
                              ("kruskal_acorn1", INK, "-", "Kruskal"),
                              ("mst_d20_acorn1", TWO_C, ":", "AMST δ=20")):
            pts = sorted((v[1], v[0]) for v in d.get((ds, k, m), {}).values() if v[0] >= thr)
            if pts:
                ax.plot([q[0] for q in pts], [q[1] for q in pts], ls=ls, color=c,
                        lw=2.2, zorder=2, label=lbl)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)
        ax.set_xlabel("ms per probe (log)", fontsize=10, color=INK2)
        ax.legend(frameon=False, fontsize=7.4, labelcolor=INK, loc="lower right", ncol=2)
    axes[0][0].set_ylabel(f"recall@{k}", fontsize=10.5, color=INK2)
    fig.suptitle(f"Method 10: foundation AMST (first F nodes get a full "
                 f"attribute-aware Kruskal MST)   |   k={k}",
                 fontsize=13, color=INK, weight="bold", y=0.99)
    fig.text(0.5, 0.008, "F is capped at |X|; F>=|X| is pure attribute-aware "
             "Kruskal and delta no longer applies (labelled dna).",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.94])
    out = os.path.join(D, f"vb_famst_k{k}.png")
    fig.savefig(out, dpi=150, facecolor="white"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    d = load("all_plots.csv")
    dd = load("dist_counts.csv")
    ks = sorted({k for _, k, _ in d})
    for k in ks:
        draw_frontier(d, k, 1, "ms per probe (log)", D, "vb_frontier")
        draw_frontier(dd, k, 1, "distance computations per probe (log)", D, "vb_dist")
        draw_orders(d, k)
        draw_orders(d, k, "post")
        draw_oneshot(d, k)
        draw_famst(d, k)
        for be in ("acorn1", "post"):
            draw_variants(d, k, be, 1, "ms per probe (log)", "vb_variants")
            draw_variants(dd, k, be, 1, "distance computations per probe (log)",
                          "vb_variantsdist")
