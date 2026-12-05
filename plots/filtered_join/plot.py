#!/usr/bin/env python3
"""Filtered k-similarity join: SimJoin reuse vs. its two selection-based baselines.

Four methods, two filtering strategies x two join drivers:

  hnsw_post      HNSW + post-filtering   (unfiltered beam of width ef, then keep
                 the k nearest of the ef candidates that pass the predicate)
  simjoin_post   the same, driven by SimJoin (MST window order, each search also
                 seeded with the parent point's window)
  acorn          ACORN-1 two-hop in-search filter over that same shared graph
                 (only passing nodes enter the queue; the walk bridges through
                 filtered-out nodes)
  simjoin_acorn  the same, driven by SimJoin
  acorn_gamma    ACORN-gamma: the real faiss::IndexACORNFlat on its OWN, denser
                 graph, gamma = 1/selectivity. Baseline only -- it cannot be
                 seeded from a parent window through faiss's public API

x = latency (ms per join point, log); y = total (pooled) recall@k. Upper-left is
better. Colour = filter strategy, line style + marker fill = baseline vs SimJoin,
so the 2x2 structure reads without relying on colour alone.

Reads the merged PLOT rows emitted by demos/run_simjoin_filtered.sh:
    logs/all_plots.csv
    PLOT,<mode>_<case>_k<k>_sel<pct>,<method>,<ef>,<recall>,<ms/pt>
and writes one figure per join case plus a speedup summary.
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
LOGS = os.path.join(HERE, "logs")

# Ink / grid tokens and two categorical hues (slots 1 and 2 of the reference
# palette; validated all-pairs, and identity is carried by style + marker too).
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
POST_C, ACORN_C, GAMMA_C = "#2a78d6", "#eb6834", "#1baf7a"

# method -> (label, colour, linestyle, marker, filled)
STYLE = {
    "hnsw_post":     ("HNSW + post-filter (baseline)", POST_C,  "--", "o", False),
    "simjoin_post":  ("SimJoin + post-filter",         POST_C,  "-",  "o", True),
    "acorn":         ("ACORN-1 two-hop (baseline)",    ACORN_C, "--", "s", False),
    "simjoin_acorn": ("SimJoin + ACORN-1",             ACORN_C, "-",  "s", True),
    "acorn_gamma":   ("ACORN-\u03b3 (own graph, baseline)", GAMMA_C, "--", "^", False),
}
ORDER = ["hnsw_post", "simjoin_post", "acorn", "simjoin_acorn", "acorn_gamma"]
CASE_TITLE = {
    "join": "query x base  -  X = all 10,000 SIFT queries,  Y = the whole 1M base",
    "self": "self-join  -  X = 50,000 even-stride probes drawn from the base,  Y = the whole 1M base",
}
SELS = ["20", "10", "5"]
KS = ["10", "100"]
CASES = ["join", "self"]

TAG_RE = re.compile(r"^(post|acorn)_(join|self)_k(\d+)_sel(\d+)$")


def load():
    """(case, k, sel, method) -> sorted [(ef, recall, ms), ...].

    Two CSVs, because ACORN-gamma is a separate binary on a separate graph:
    all_plots.csv (the four shared-graph methods) and acorn_gamma_plots.csv.
    Both are measured under the same 12-way concurrent single-threaded protocol.
    """
    data = defaultdict(list)
    paths = [os.path.join(LOGS, "all_plots.csv"),
             os.path.join(LOGS, "acorn_gamma_plots.csv")]
    rows = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows += list(csv.reader(f))
    if True:
        for row in rows:
            if not row or row[0] != "PLOT":
                continue
            _, tag, method, ef, recall, ms = row
            m = TAG_RE.match(tag)
            if not m:
                continue
            _, case, k, sel = m.groups()
            data[(case, k, sel, method)].append(
                (int(ef), float(recall), float(ms)))
    for v in data.values():
        v.sort()
    return data


def geomean(xs):
    p = 1.0
    for x in xs:
        p *= x
    return p ** (1.0 / len(xs)) if xs else float("nan")


def panel(ax, data, case, k, sel, methods=None):
    for method in (methods or ORDER):
        pts = data.get((case, k, sel, method), [])
        if not pts:
            continue
        label, colour, ls, marker, filled = STYLE[method]
        ax.plot([p[2] for p in pts], [p[1] for p in pts],
                ls=ls, marker=marker, color=colour, lw=2.0, ms=7.5,
                mfc=colour if filled else "white", mec=colour, mew=1.6,
                label=label, zorder=3)
    ax.set_xscale("log")
    # Plain decimals on the log axis: the default 3x10^-1 / 4x10^-1 minor labels
    # collide at this panel width.
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0),
                                          numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if v >= 1 else f"{v:.2g}"))
    ax.grid(True, which="major", color=GRID, lw=0.8, zorder=0)
    ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c4c7ce")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_title(f"k={k}   selectivity {sel}%", fontsize=11, color=INK, pad=7)


def draw_case(data, case, out, methods=None, suptitle=None, subtitle=None):
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6))
    fig.patch.set_facecolor("white")
    for r, k in enumerate(KS):
        # One y-range for the whole row, so the three selectivity panels can be
        # read against each other (that comparison is the point of the row).
        rec = [p[1] for sel in SELS for m in (methods or ORDER)
               for p in data.get((case, k, sel, m), [])]
        lo = max(0.0, min(rec) - 0.02) if rec else 0.0
        for c, sel in enumerate(SELS):
            ax = axes[r][c]
            ax.set_facecolor("white")
            panel(ax, data, case, k, sel, methods)
            if rec:
                ax.set_ylim(lo, 1.005)
            if c == 0:
                ax.set_ylabel(f"total recall@{k}", fontsize=10, color=INK2)
            else:
                ax.tick_params(labelleft=False)
            if r == 1:
                ax.set_xlabel("latency (ms per join point, log)",
                              fontsize=10, color=INK2)

    handles = [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2],
                      marker=STYLE[m][3], lw=2.0, ms=7.5,
                      mfc=STYLE[m][1] if STYLE[m][4] else "white",
                      mec=STYLE[m][1], mew=1.6, label=STYLE[m][0])
               for m in (methods or ORDER)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=10.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(suptitle or ("Filtered k-similarity join on SIFT1M  -  SimJoin "
                              "reuse vs. its selection-based baselines"),
                 fontsize=14, color=INK, x=0.5, y=0.985, weight="bold")
    fig.text(0.5, 0.945, subtitle or CASE_TITLE[case], ha="center",
             fontsize=10.5, color=INK2)
    fig.text(0.5, 0.055,
             "Each point is one efSearch. Upper-left is better; a solid curve "
             "left of its dashed twin is SimJoin reuse paying off. "
             "Single-threaded; recall is deterministic.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.085, 0.99, 0.935])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_speedup(data, out):
    """SimJoin / baseline latency ratio at matched ef, per strategy and config.

    A ratio centred on 1.0 is plotted as dots against a 1.0 reference line, not
    as bars: bars need a zero baseline, and from zero the whole 1.00-1.12 signal
    would be four percent of the panel height.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    fig.patch.set_facecolor("white")
    labels = [f"k={k}\n{sel}%" for k in KS for sel in SELS]
    allvals = []
    for ax, case in zip(axes, CASES):
        ax.set_facecolor("white")
        xs = list(range(len(labels)))
        prev_vals = []
        for i, (base, sim, colour, name, marker) in enumerate([
                ("hnsw_post", "simjoin_post", POST_C, "post-filter", "o"),
                ("acorn", "simjoin_acorn", ACORN_C, "ACORN", "s")]):
            vals = []
            for k in KS:
                for sel in SELS:
                    b = dict((p[0], p[2]) for p in
                             data.get((case, k, sel, base), []))
                    s_ = dict((p[0], p[2]) for p in
                              data.get((case, k, sel, sim), []))
                    shared = sorted(set(b) & set(s_))
                    vals.append(geomean([b[e] / s_[e] for e in shared])
                                if shared else float("nan"))
            allvals += [v for v in vals if v == v]
            off = -0.13 if i == 0 else 0.13
            px = [x + off for x in xs]
            ax.vlines(px, 1.0, vals, color=colour, lw=1.8, alpha=0.55, zorder=2)
            ax.plot(px, vals, marker, color=colour, ms=10, mec="white", mew=1.6,
                    ls="none", label=name, zorder=4)
            for j, (x, v) in enumerate(zip(px, vals)):
                if v != v:
                    continue
                # if the two strategies land on the same value, stagger the
                # labels instead of printing them on top of each other
                other = prev_vals[j] if i and j < len(prev_vals) else None
                dy = 11 if (other is None or abs(other - v) > 0.006 or i == 0) \
                    else -18
                ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points",
                            xytext=(0, dy), ha="center", fontsize=9, color=INK2)
            prev_vals = vals
        ax.axhline(1.0, color=MUTED, lw=1.2, ls="--", zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=10, color=INK2)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        ax.set_title("query x base  (|X| = 10k queries)" if case == "join"
                     else "self-join  (|X| = 50k probes from the base)",
                     fontsize=12, color=INK, pad=10)
        ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c4c7ce")
        ax.tick_params(colors=INK2, labelsize=9)
    hi = max(allvals) if allvals else 1.2
    axes[0].set_ylim(0.975, hi + 0.045)
    axes[0].set_ylabel("speedup   (baseline ms/pt / SimJoin ms/pt)",
                       fontsize=10.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=10.5, labelcolor=INK,
                   loc="lower left", ncol=2)
    fig.suptitle("SimJoin window reuse: speedup over the same filter strategy "
                 "run as independent per-point queries",
                 fontsize=13.5, color=INK, weight="bold", y=0.975)
    fig.text(0.5, 0.035,
             "Geometric mean over the efSearch grid, at matched ef - and at "
             "matched recall: reuse never lost recall in any config.\n"
             "Above the dashed line = reuse is faster. SimJoin's total includes "
             "building the MST window order; the one-time X-index build is not "
             "charged.",
             ha="center", va="center", fontsize=9, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=[0.01, 0.085, 0.99, 0.93])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def draw_xdensity(out):
    """Reuse speedup vs. how dense X is (Y fixed at the whole 1M base).

    SimJoin's win comes from the MST parent being a good warm start, which is a
    function of how close that parent is -- i.e. of |X|. Run uncontended, one
    process at a time, at a single ef per strategy (post 512 / ACORN 128); the
    1000 evaluated probes are the SAME base points at every |X| (the sample
    stride cancels the subsample stride), so these are directly comparable.
    """
    import glob
    pts = {}
    for f in sorted(glob.glob(os.path.join(LOGS, "xdensity", "nx*.log"))):
        nx = int(re.search(r"nx(\d+)", f).group(1))
        d = {}
        for line in open(f):
            if line.startswith("PLOT"):
                _, _, meth, _, rec, ms = line.strip().split(",")
                d[meth] = float(ms)
        if "hnsw_post" in d:
            pts[nx] = d
    if not pts:
        return
    xs = sorted(pts)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for base, sim, colour, name, marker in [
            ("hnsw_post", "simjoin_post", POST_C, "post-filter (ef=512)", "o"),
            ("acorn", "simjoin_acorn", ACORN_C, "ACORN (ef=128)", "s")]:
        ys = [pts[x][base] / pts[x][sim] for x in xs]
        ax.plot(xs, ys, ls="-", marker=marker, color=colour, lw=2.0, ms=8.5,
                mec="white", mew=1.5, label=name, zorder=3)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}x", (x, y), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=9, color=INK2)
    ax.axhline(1.0, color=MUTED, lw=1.2, ls="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x // 1000}k" for x in xs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("|X|  -  probes drawn on an even stride from the 1M base (log)",
                  fontsize=10.5, color=INK2)
    ax.set_ylabel("reuse speedup  (baseline / SimJoin)", fontsize=10.5,
                  color=INK2)
    ax.set_ylim(0.99, 1.28)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c4c7ce")
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.legend(frameon=False, fontsize=10.5, labelcolor=INK, loc="upper left")
    ax.set_title("SimJoin reuse pays off in proportion to how dense X is",
                 fontsize=13, color=INK, weight="bold", pad=12)
    fig.text(0.5, 0.042,
             "Self-join, k=10, 20% selectivity, Y = the whole 1M base.\n"
             "The baseline is flat across |X| (0.625-0.627 ms/pt); only "
             "SimJoin moves.",
             ha="center", va="center", fontsize=9, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=[0.01, 0.115, 0.99, 1.0])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": "#c4c7ce", "axes.linewidth": 1.0})
    d = load()
    for case in CASES:
        draw_case(d, case, os.path.join(HERE, f"recall_latency_{case}.png"))
    draw_speedup(d, os.path.join(HERE, "speedup.png"))
    draw_xdensity(os.path.join(HERE, "xdensity.png"))

    # Per-strategy deep dives, filed in the folders that already hold them.
    strategies = [
        ("post", ["hnsw_post", "simjoin_post"],
         "Post-filtering  -  HNSW baseline vs. SimJoin window reuse",
         "unfiltered beam of width ef, then keep the k nearest passing "
         "candidates"),
        ("acorn", ["acorn", "simjoin_acorn", "acorn_gamma"],
         "ACORN  -  ACORN-1 (shared graph) vs. SimJoin reuse vs. ACORN-\u03b3 "
         "(own graph)",
         "only passing nodes enter the queue; the walk bridges through "
         "filtered-out nodes"),
    ]
    for folder, methods, title, how in strategies:
        for case in CASES:
            draw_case(d, case,
                      os.path.join(HERE, folder,
                                   f"recall_latency_{case}.png"),
                      methods=methods, suptitle=title,
                      subtitle=f"{how}   |   {CASE_TITLE[case]}")
