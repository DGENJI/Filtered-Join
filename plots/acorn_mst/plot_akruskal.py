#!/usr/bin/env python3
"""
Figures for the attribute-aware Kruskal window order (demos/akruskal.h).

  akr_structure.png    what theta does to the TREE: same-label parents, how many
                       edges move, and what that costs in total length
  akr_recall_<b>.png   does it pay off? recall vs theta at matched ef, per
                       backend, one panel per selectivity
  akr_frontier_<b>.png the usual recall/latency curves, best theta vs the three
                       orders already measured (none / Kruskal / AMST)

Palette and conventions are shared with plot.py so the figures read as one set.
Usage: plot_akruskal.py [folder]      (default plots/acorn_mst/akruskal)
"""
import csv
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
# Accept either a folder next to this script ("akruskal_fine") or any path
# ("../vecbench/glove_query", or an absolute one), so the VecBench runs plot
# with the same code rather than a near-copy of it.
_arg = sys.argv[1] if len(sys.argv) > 1 else "akruskal"
LOGS = _arg if os.path.isabs(_arg) else os.path.join(HERE, _arg)
if not os.path.isdir(LOGS):
    sys.exit(f"no such results folder: {LOGS}")
OUTDIR = LOGS
TITLE = os.path.basename(os.path.normpath(LOGS)).replace("_", " ")

INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
POST_C, A1_C, AG_C = "#2a78d6", "#eb6834", "#1baf7a"
KR_C, MST_C = "#8a8d94", "#eb6834"
NCLASS = [2, 5, 10, 20, 100, 200, 500, 1000]
# Each panel is scaled to its own data (same rule as plot.py): a fixed floor
# squashes the high-selectivity panels, where everything is above 0.95, and
# empties the low-selectivity ones, where nothing reaches it.
RECALL_WINDOW = 0.45


def panel_ylim(values, pad=0.02, min_span=0.06):
    """(keep_threshold, lo, hi) for one panel, from the recalls it would draw."""
    if not values:
        return 0.0, 0.0, 1.02
    best = max(values)
    thr = max(0.0, best - RECALL_WINDOW)
    kept = [v for v in values if v >= thr] or [best]
    lo, hi = min(kept), max(kept)
    if hi - lo < min_span:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - min_span / 2, mid + min_span / 2
    return thr, max(0.0, lo - pad), min(1.02, hi + pad)
TAG = re.compile(r"^(join|self)_k(\d+)_c(\d+)$")
AKR_M = re.compile(r"^akr_t([0-9.]+)_(post|acorn1|acorn_gamma)$")


def akr_name(t, backend):
    """Canonical key for an attribute-aware method.

    Method names are normalised to 4 decimals on load, so data written by
    the old %.2f driver ("akr_t0.10_post") and by the fixed %.3f driver
    ("akr_t0.100_post") both resolve to the same theta. Formatting the
    lookup key from theta directly is what made 0.005 and 0.01 collide.
    """
    return f"akr_t{t:.4f}_{backend}"
BACKENDS = [("post", POST_C, "HNSW + post-filter"),
            ("acorn1", A1_C, "two-hop on the HNSW graph (ACORN-1 style)"),
            ("acorn_gamma", AG_C, "ACORN-γ graph")]
BASE = {"post": "hnsw_post", "acorn1": "acorn1", "acorn_gamma": "acorn_gamma"}
KRUS = {"post": "kruskal_post", "acorn1": "kruskal_acorn1",
        "acorn_gamma": "kruskal_acorn_gamma"}
AMST = {"post": "mst_post", "acorn1": "mst_acorn1",
        "acorn_gamma": "mst_acorn_gamma"}


def sel_label(c):
    return f"{100.0 / c:g}%"


def theta_color(t, tmax=1.0):
    # one sequential ramp for theta, so the same theta is the same colour
    # everywhere; theta = 0 (plain Kruskal) is always the grey reference.
    return plt.cm.viridis(0.08 + 0.84 * (t / tmax if tmax else 0))


def load_structure():
    """AKR rows: case,nclass,theta,same_frac,changed,changed_frac,wt,wk,s"""
    p = os.path.join(LOGS, "akr_structure.csv")
    if not os.path.exists(p):
        return {}
    out = defaultdict(dict)
    for r in csv.reader(open(p)):
        if not r or r[0] != "AKR" or r[1] == "case":
            continue
        _, case, c, th, sf, ch, chf, wt, wk, _s = r
        out[int(c)][float(th)] = (float(sf), int(ch), float(chf), float(wt))
    return out


def load_plots():
    """PLOT rows -> (k, nclass, method) -> [(ef, recall, ms)]"""
    p = os.path.join(LOGS, "all_plots.csv")
    if not os.path.exists(p):
        return {}
    d = defaultdict(list)
    for r in csv.reader(open(p)):
        if not r or r[0] != "PLOT":
            continue
        _, tag, meth, ef, rec, ms = r
        m = TAG.match(tag)
        if not m:
            continue
        am = AKR_M.match(meth)
        if am:                       # normalise theta formatting on load
            meth = akr_name(float(am.group(1)), am.group(2))
        d[(m.group(2), int(m.group(3)), meth)].append(
            (int(ef), float(rec), float(ms)))
    for v in d.values():
        v.sort()
    return d


# --------------------------------------------------------------------------
def draw_structure(st, out):
    if not st:
        return
    cs = [c for c in NCLASS if c in st]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    fig.patch.set_facecolor("white")
    cmap = plt.cm.plasma
    for ax in axes:
        ax.set_facecolor("white")
    for i, c in enumerate(cs):
        ts = sorted(st[c])
        col = cmap(0.05 + 0.85 * i / max(1, len(cs) - 1))
        lbl = f"{sel_label(c)}"
        w0 = st[c][0.0][3] if 0.0 in st[c] else None
        axes[0].plot(ts, [st[c][t][0] * 100 for t in ts], "-o", color=col,
                     lw=1.9, ms=4.5, label=lbl, zorder=3)
        axes[1].plot(ts, [st[c][t][2] * 100 for t in ts], "-o", color=col,
                     lw=1.9, ms=4.5, label=lbl, zorder=3)
        if w0:
            axes[2].plot(ts, [(st[c][t][3] / w0 - 1) * 100 for t in ts], "-o",
                         color=col, lw=1.9, ms=4.5, label=lbl, zorder=3)
    for ax, yl, ti in [
            (axes[0], "MST parents sharing the probe's label (%)",
             "What the penalty buys"),
            (axes[1], "tree edges differing from plain Kruskal (%)",
             "How much of the tree moves"),
            (axes[2], "total tree length vs plain Kruskal (%)",
             "What it costs")]:
        ax.set_xlabel("θ  (cross-label edges sorted as (1+θ)·length)",
                      fontsize=10.5, color=INK2)
        ax.set_ylabel(yl, fontsize=10.5, color=INK2)
        ax.set_title(ti, fontsize=12, color=INK, pad=8)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK, ncol=2,
                   title="selectivity", title_fontsize=9)
    fig.suptitle(f"Attribute-aware Kruskal: the tree, before any search  —  {TITLE}",
                 fontsize=13.5, color=INK, weight="bold", y=0.98)
    fig.text(0.5, 0.015,
             "θ = 0 is plain Kruskal by construction (identical tree). "
             "Both the gain and the cost saturate by θ ≈ 0.5; below 1% "
             "selectivity the HNSW graph simply has too few same-label edges to "
             "offer, so the penalty has almost nothing to rewire.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.93])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------
def draw_recall_vs_theta(d, st, backend, col, blurb, kk, out):
    """Change in recall relative to plain Kruskal (theta = 0), in recall points.

    Plotted as a DELTA on a shared y-axis rather than as absolute recall: the
    absolute values differ by 60 points across panels, so per-panel autoscaling
    makes every curve look flat and hides how flat it actually is. Here zero is
    plain Kruskal everywhere and one span serves every panel, so the size of the
    effect is directly readable and comparable across selectivities.
    """
    cs = [c for c in NCLASS if any(k == kk and n == c for k, n, _ in d)]
    if not cs:
        return
    thetas = sorted({t for c in st for t in st[c] if t > 0})
    if not thetas:
        return
    # one symmetric span for every panel, set by the data itself
    span = 0.0
    for c in cs:
        kr = {e: r for e, r, _ in d.get((kk, c, KRUS[backend]), [])}
        for t in thetas:
            pts = {e: r for e, r, _ in
                   d.get((kk, c, akr_name(t, backend)), [])}
            for e, r in pts.items():
                if e in kr:
                    span = max(span, abs(r - kr[e]) * 100)
    span = max(span * 1.15, 0.25)

    ncol = 4
    nrow = (len(cs) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow),
                             squeeze=False, sharey=True)
    fig.patch.set_facecolor("white")
    efs_seen = []
    for i, c in enumerate(cs):
        ax = axes[i // ncol][i % ncol]
        ax.set_facecolor("white")
        kr = {e: r for e, r, _ in d.get((kk, c, KRUS[backend]), [])}
        efs = sorted(kr)
        efs_seen = efs or efs_seen
        ax.axhspan(-span, 0, color="#f4f5f7", zorder=0)
        ax.axhline(0, color=INK2, lw=1.3, zorder=2)
        for j, ef in enumerate(efs):
            xs, ys = [], []
            for t in thetas:
                pts = {e: r for e, r, _ in
                       d.get((kk, c, akr_name(t, backend)), [])}
                if ef in pts:
                    xs.append(t)
                    ys.append((pts[ef] - kr[ef]) * 100)
            if not xs:
                continue
            cc = plt.cm.viridis(0.12 + 0.72 * j / max(1, len(efs) - 1))
            ax.plot([0] + xs, [0.0] + ys, "-o", color=cc, lw=1.8, ms=4,
                    label=f"ef={ef}", zorder=3)
        ax.set_ylim(-span, span)
        ax.set_title(f"selectivity {sel_label(c)}", fontsize=10.5, color=INK,
                     pad=6)
        ax.grid(True, color=GRID, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.5)
        if i % ncol == 0:
            ax.set_ylabel("Δ recall vs plain Kruskal\n(recall points)",
                          fontsize=9.5, color=INK2)
        if i // ncol == nrow - 1:
            ax.set_xlabel("θ   (0 = plain Kruskal)", fontsize=9.5, color=INK2)
    for j in range(len(cs), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles = [Line2D([], [], color=plt.cm.viridis(
        0.12 + 0.72 * j / max(1, len(efs_seen) - 1)), lw=1.9, marker="o", ms=5,
        label=f"ef={e}") for j, e in enumerate(efs_seen)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"Does the penalty pay off?  {TITLE}  —  {blurb}   |   k={kk}",
                 fontsize=13.5, color=INK, weight="bold", y=0.985)
    fig.text(0.5, 0.055,
             "Above the black line the attribute-aware order beat plain "
             "Kruskal; the shaded half is where it lost. Every panel shares one "
             f"±{span:.2f}-point span, so the flatness is the result, not the "
             "scaling.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.085, 0.99, 0.94])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------
def best_theta(d, st, backend, kk):
    """For each selectivity, the theta with the best mean recall over the ef
    grid, and how it compares with plain Kruskal."""
    thetas = sorted({t for c in st for t in st[c] if t > 0})
    rows = []
    for c in NCLASS:
        kr = {e: r for e, r, _ in d.get((kk, c, KRUS[backend]), [])}
        if not kr:
            continue
        base = sum(kr.values()) / len(kr)
        best, bestv = 0.0, base
        for t in thetas:
            pts = {e: r for e, r, _ in
                   d.get((kk, c, akr_name(t, backend)), [])}
            common = [e for e in kr if e in pts]
            if len(common) != len(kr):
                continue
            v = sum(pts[e] for e in common) / len(common)
            if v > bestv:
                best, bestv = t, v
        rows.append((c, base, best, bestv))
    return rows


def draw_frontier(d, st, backend, col, blurb, kk, out):
    cs = [c for c in NCLASS if (kk, c, KRUS[backend]) in d]
    if not cs:
        return
    bt = {c: t for c, _, t, _ in best_theta(d, st, backend, kk)}
    ncol = 4
    nrow = (len(cs) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow),
                             squeeze=False)
    fig.patch.set_facecolor("white")
    for i, c in enumerate(cs):
        ax = axes[i // ncol][i % ncol]
        ax.set_facecolor("white")
        t = bt.get(c, 0.0)
        series = [(BASE[backend], MUTED, "--", "o", "no reuse"),
                  (KRUS[backend], KR_C, "-", "s", "Kruskal"),
                  (AMST[backend], MST_C, ":", "^", "AMST"),
                  (akr_name(t, backend) if t else None, col, "-", "D",
                   f"attr-aware θ={t:g}")]
        allr = [r for meth, _, _, _, _ in series if meth
                for _, r, _ in d.get((kk, c, meth), [])]
        thr, ylo, yhi = panel_ylim(allr)
        for meth, cc, ls, mk, lbl in series:
            if not meth:
                continue
            pts = [(m, r) for _, r, m in
                   [(e, r, m) for e, r, m in d.get((kk, c, meth), [])]
                   if r >= thr]
            if not pts:
                continue
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=mk,
                    color=cc, lw=1.9, ms=5.5, mec="white", mew=1.0, label=lbl,
                    zorder=3)
        ax.set_xscale("log")
        ax.set_ylim(ylo, yhi)
        ax.set_title(f"selectivity {sel_label(c)}"
                     + (f"   (best θ={t:g})" if t else "   (θ = 0 best)"),
                     fontsize=10.5, color=INK, pad=6)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if i % ncol == 0:
            ax.set_ylabel(f"total recall@{kk}", fontsize=10, color=INK2)
        if i // ncol == nrow - 1:
            ax.set_xlabel("ms per join point (log)", fontsize=9.5, color=INK2)
    for j in range(len(cs), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles = [Line2D([], [], color=c, ls=ls, marker=mk, lw=1.9, ms=6,
                      label=lbl)
               for c, ls, mk, lbl in [(MUTED, "--", "o", "no reuse"),
                                      (KR_C, "-", "s", "Kruskal (θ=0)"),
                                      (MST_C, ":", "^", "AMST"),
                                      (col, "-", "D", "attr-aware, best θ")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"Window orders compared:  {TITLE}  —  {blurb}   |   k={kk}",
                 fontsize=13.5, color=INK, weight="bold", y=0.985)
    fig.text(0.5, 0.05,
             f"Each panel is scaled to its own data: points more than "
             f"{RECALL_WINDOW:g} below that panel’s best recall are dropped, so "
             "a panel where everything works is zoomed in and one where little "
             "works still shows it. θ chosen per panel by mean recall over the "
             "ef grid.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.94])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})
    st = load_structure()
    d = load_plots()
    draw_structure(st, os.path.join(OUTDIR, "akr_structure.png"))
    ks = sorted({k for k, _, _ in d})
    for kk in ks:
        for b, col, blurb in BACKENDS:
            draw_recall_vs_theta(d, st, b, col, blurb, kk,
                                 os.path.join(OUTDIR,
                                              f"akr_recall_{b}_k{kk}.png"))
            draw_frontier(d, st, b, col, blurb, kk,
                          os.path.join(OUTDIR, f"akr_frontier_{b}_k{kk}.png"))
    # text summary
    for kk in ks:
        print(f"\n=== best theta by mean recall over the ef grid, k={kk} ===")
        for b, _, blurb in BACKENDS:
            rows = best_theta(d, st, b, kk)
            if not rows:
                continue
            print(f"  {blurb}")
            for c, base, t, v in rows:
                flag = "" if t else "   (no theta beat plain Kruskal)"
                print(f"    sel {sel_label(c):>6}  kruskal {base:.4f}  "
                      f"best theta {t:g} -> {v:.4f}  "
                      f"({(v - base) * 100:+.2f} pts){flag}")
