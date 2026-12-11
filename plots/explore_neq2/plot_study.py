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
 "kruskal":          ("SimJoin + two-hop (Kruskal) — baseline", "#0b0d10", "-",  "s", True),
 "combo":            ("combo (shipped: ancestors 3, farthest-10)", "#1baf7a", "-", "D", True),
 "combo_near":       ("combo, nearest-10 pre-expansion",        "#1baf7a", ":",  "D", False),
 "preexpand":        ("preexpand (shipped: farthest-10)",       "#e8a33d", "-",  "^", True),
 "preexp_near":      ("preexpand, nearest-10",                  "#e8a33d", ":",  "^", False),
 "combo_fb":         ("idea 1: filter-bridged seeds",           "#d4551f", "--", "v", False),
 "combo_fb_newcap":  ("idea 1 + new-passer cap",                "#d4551f", "-",  "v", True),
 "combo_newcap":     ("combo + new-passer cap",                 "#7a3fb0", "-",  "o", True),
 "combo_nodesc":     ("combo, no forced descent",               "#2a78d6", "-",  "o", True),
 "combo_step2":      ("idea 2: step-2 ball (Kruskal)",          "#2a78d6", "--", "P", False),
 "combo_step3":      ("idea 2: step-3 ball (Kruskal)",          "#2a78d6", "-",  "P", True),
 "combo_amst":       ("combo on AMST (ancestors 3)",            "#8e44ad", "-",  "X", True),
 "combo_amst_step1": ("AMST step-1 ball",                       "#8e44ad", ":",  "X", False),
 "combo_amst_step2": ("AMST step-2 ball",                       "#8e44ad", "--", "X", False),
 "combo_amst_step3": ("AMST step-3 ball",                       "#b37fd6", "-",  "X", True),
 "vbase":            ("VBASE (relaxed monotonicity)",           "#c81e5a", "-",  "*", True),
 "thx_combo":        ("thx_combo (fork; must equal combo)",     "#9be0c6", "-",  "o", False),
 "hyb_t2000":        ("hybrid: exact scan if class ≤ 2k",       "#2a78d6", ":",  "o", False),
 "hyb_t10000":       ("hybrid: exact scan if class ≤ 10k",      "#2a78d6", "--", "o", True),
 "hyb_t50000":       ("hybrid: exact scan if class ≤ 50k",      "#0d3f8a", "-",  "o", True),
 "hyb_t100000":      ("per-probe exact if class ≤ 100k",       "#2a78d6", "--", "o", False),
 "hyb_t300000":      ("per-probe exact, every class (pre-filter)", "#0d3f8a", ":", "o", False),
 "hybA3_t100000":    ("per-probe exact ≤ 100k, else AMST step-3", "#8e44ad", "--", "o", False),
 "jp_t50000":        ("join plan: batched exact ≤ 50k, else combo",  "#e8a33d", "--", "s", False),
 "jp_t100000":       ("join plan: batched exact ≤ 100k, else combo", "#e8a33d", "-",  "s", True),
 "jp_t300000":       ("join plan: batched exact, every class",   "#d4551f", "-",  "s", True),
 "jpA3_t100000":     ("join plan: batched ≤ 100k, else AMST step-3", "#7a3fb0", "-", "s", True),
 "fresh_beam":     ("HNSW search, no reuse (traverse all, keep passers)", "#8a8d94", "-", "o", False),
 "sj_beam":        ("SimJoin reuse + HNSW search",            "#0b0d10", "-",  "s", True),
 "combo_beam":     ("OURS combo seeds (Kruskal) + HNSW search",              "#1baf7a", "-",  "D", True),
 "fresh_2hop":     ("ACORN two-hop, no reuse",                "#e8a33d", ":",  "o", False),
 "sj_2hop":        ("SimJoin reuse + ACORN two-hop",          "#e8a33d", "-",  "s", True),
 "combo_2hop":     ("combo seeds + ACORN two-hop",            "#d4551f", "--", "D", False),
 "vbase":          ("VBASE (relaxed monotonicity)",           "#c81e5a", "-",  "*", True),
 "exact":          ("exact, one probe at a time",             "#2a78d6", "-",  "P", False),
 "bexact":         ("exact, batched sgemm (all probes × base)", "#0d3f8a", "-", "P", True),
 "step3_beam":     ("OURS step-3 seeds (Kruskal) + HNSW search",  "#6b3fc4", "-",  "^", True),
 "amst_combo_beam":("OURS AMST + combo seeds + HNSW search",      "#1f9bd1", "--", "v", True),
 "amst3_beam":     ("OURS AMST + step-3 seeds + HNSW search",     "#d81b9e", "-",  "^", True),
 "combo_anc6":       ("control: combo, 6 ancestors",            "#1baf7a", "--", "D", False),
 "combo_anc8":       ("control: combo, 8 ancestors",            "#0f7a55", "-",  "D", False),
}
FIGS = {
 "A": ("A — which 10 parent results to pre-expand: nearest or farthest?",
       ["kruskal", "combo", "combo_near", "preexpand", "preexp_near", "vbase"]),
 "B": ("B — idea 1: never score a seed that fails the filter; bridge through it",
       ["kruskal", "combo", "combo_fb", "combo_fb_newcap", "combo_newcap", "vbase"]),
 "P2a": ("Phase 2a — cap counts only new passers; idea 1 with that cap; no forced descent",
       ["kruskal", "combo", "thx_combo", "combo_newcap", "combo_fb_newcap", "combo_nodesc", "vbase"]),
 "P2b": ("Phase 2b — exact scan for small label classes, combo otherwise (pre-filter hybrid)",
       ["kruskal", "combo", "hyb_t2000", "hyb_t10000", "hyb_t50000", "vbase"]),
 "P3a": ("Phase 3a — is step-3 better seeds, or just more seeds? (ancestor-chain controls)",
       ["combo", "combo_anc6", "combo_anc8", "combo_step3", "combo_amst_step3"]),
 "P3b": ("Phase 3b — label-partitioned join plan: batched exact sub-joins vs graph",
       ["combo_amst_step3", "hyb_t50000", "hyb_t300000", "hybA3_t100000",
        "jp_t50000", "jp_t100000", "jp_t300000", "jpA3_t100000", "vbase"]),
 "NEQ": ("Filter y.attr ≠ x.attr — the join no longer splits by label",
       ["fresh_beam", "sj_beam", "combo_beam", "fresh_2hop", "sj_2hop",
        "combo_2hop", "vbase", "exact", "bexact"]),
 "NEQ2": ("Filter y.attr ≠ x.attr — our seed rules vs. baselines",
       ["fresh_beam", "sj_beam", "combo_beam", "step3_beam", "amst_combo_beam",
        "amst3_beam", "vbase", "bexact"]),
 "C": ("C — idea 2: step-ball parent selection, on the Kruskal tree and the AMST",
       ["combo", "preexpand", "combo_step2", "combo_step3",
        "combo_amst", "combo_amst_step1", "combo_amst_step2", "combo_amst_step3"]),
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
    fig.text(0.5, 0.085, "Upper-left is better. VecBench data, filter y.attr ≠ x.attr (each probe passes 76–99.9% of the base), k=100.\nTop row: "
             "the ~100 E2E probes, ef ∈ {100..2048}, best of 3 reps. Bottom row: 10,000 "
             "probes sampled from the base, ef ∈ {100, 256, 1024}, best of 3 reps. Exact methods do not depend on ef (one point).\nAll methods of a panel ran in one process, "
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
