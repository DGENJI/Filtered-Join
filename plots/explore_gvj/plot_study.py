#!/usr/bin/env python3
"""
Figures for the phase-1/phase-2 seed-selection study (explore/explore_join.cpp).
Reads every *.log in this folder (PLOT rows; tags q_<ds> = 100 E2E probes,
s_<ds> = 10,000-probe subset). Usage: plot_study.py <fig> [<fig> ...]
  A  nearest-T vs farthest-T pre-expansion
  B  filter-bridged seeds (idea 1) and the cap fix
  C  step-ball parent selection (idea 2), Kruskal and AMST
  P2 phase-2 methods vs combo and VBASE
"""
import collections, glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

D = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, GRID = "#0b0d10", "#52555c", "#8a8d94", "#e7e9ee"
DS = [("sift", "SIFT 1M×128"), ("glove", "GLOVE 1.19M×200"), ("gist", "GIST 1M×960")]
ROWS = [("q", "100 E2E probes"), ("s", "10,000-probe subset")]
# name: (label, colour, linestyle, marker, filled)
S = {
 "combo":            ("combo (ours: ancestors 3 + pre-expand 10), two-hop", "#1baf7a", "-", "D", True),
 "combo_amst_step3": ("AMST step-3 seeds (ours), two-hop",       "#b37fd6", "-",  "X", True),
 "jp_t300000":       ("join plan: batched exact per class (ours)", "#d4551f", "-", "s", True),
 "vbase":            ("VBASE (relaxed monotonicity)",           "#c81e5a", "-",  "*", True),
 "gvj":              ("NEW  GVJ: graph-Voronoi join, cell-major GEMM", "#0b0d10", "-", "o", True),
 "gvjL":             ("NEW  GVJ + graph-local Lloyd step",      "#2a78d6", "-",  "o", False),
}
FIGS = {
 "GVJ": ("Graph-Voronoi Join vs. our previous methods — filter y.attr = x.attr (VecBench)",
       ["combo", "combo_amst_step3", "vbase", "jp_t300000", "gvj", "gvjL"]),
}

def load():
    d = collections.defaultdict(dict)   # (row, ds, method) -> ef -> (rec, ms)
    for f in glob.glob(os.path.join(D, "*.log")):
        for line in open(f):
            r = line.strip().split(",")
            if len(r) < 6 or r[0] != "PLOT": continue
            row, ds = r[1].split("_", 1)
            m = r[2][2:] if r[2].startswith("n_") else r[2]   # old logs: n_<method>
            d[(row, ds, m)][int(r[3])] = (float(r[4]), float(r[5]))
    return d

def draw(d, key, extra=None):
    title, meths = FIGS[key] if key in FIGS else extra
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2))
    fig.patch.set_facecolor("white")
    for ri, (row, rlab) in enumerate(ROWS):
        for ci, (ds, dlab) in enumerate(DS):
            ax = axes[ri][ci]; ax.set_facecolor("white")
            ys = []
            for m in meths:
                pts = sorted(d.get((row, ds, m), {}).items())
                if not pts: continue
                lbl, c, ls, mk, fill = S[m]
                xs = [v[1] for _, v in pts]; yv = [v[0] for _, v in pts]
                ys += yv
                ax.plot(xs, yv, ls=ls, marker=mk, color=c, lw=1.9,
                        ms=9 if mk == "*" else 6.5, mfc=c if fill else "white",
                        mec=c, mew=1.3, label=lbl, zorder=3)
            if ys:
                lo = max(0.0, min(ys) - 0.02); hi = min(1.005, max(ys) + 0.015)
                ax.set_ylim(lo, hi)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.set_title(f"{dlab}  —  {rlab}", fontsize=10.5, color=INK, pad=5)
            if ci == 0: ax.set_ylabel("recall@100", fontsize=10, color=INK2)
            if ri == 1: ax.set_xlabel("ms per probe (log)", fontsize=9.5, color=INK2)
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), frameon=False,
               fontsize=9, labelcolor=INK)
    fig.suptitle(title, fontsize=13.5, color=INK, weight="bold", y=0.995)
    fig.text(0.5, 0.085, "Upper-left is better. VecBench data, filter y.attr = x.attr (500 Zipf labels; a probe passes 0.01–24% of the base), k=100.\nTop row: "
             "the ~100 E2E probes, ef ∈ {100..2048}. Bottom row: 10,000 "
             "probes sampled from the base, ef ∈ {256, 1024}. GVJ points: nprobe ∈ {32..512}. Best of 3 reps. Exact methods do not depend on ef (one point).\nAll methods of a panel ran in one process, "
             "single-threaded, same ground truth.", ha="center", fontsize=8.8, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.135, 0.99, 0.965])
    out = os.path.join(D, f"fig_{key}.png")
    fig.savefig(out, dpi=140, facecolor="white"); plt.close(fig)
    print("wrote", out)

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    d = load()
    for k in (sys.argv[1:] or ["A", "B", "C"]):
        draw(d, k)
