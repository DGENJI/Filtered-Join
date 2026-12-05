#!/usr/bin/env python3
"""Markdown tables for the filtered k-join sweep -- the table view of the figures.

  python3 table.py            # full recall/latency grid
  python3 table.py --summary  # one row per config: best recall reached, and the
                              # reuse speedup

Reads logs/all_plots.csv (see plot.py, which draws the same data).
"""
import csv
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CSVS = [os.path.join(HERE, "logs", "all_plots.csv"),
        os.path.join(HERE, "logs", "acorn_gamma_plots.csv")]
TAG_RE = re.compile(r"^(post|acorn)_(join|self)_k(\d+)_sel(\d+)$")
PAIRS = [("hnsw_post", "simjoin_post"), ("acorn", "simjoin_acorn")]
SOLO = ["acorn_gamma"]  # no reuse partner: faiss exposes no seeded entry point
KS, SELS, CASES = ["10", "100"], ["20", "10", "5"], ["join", "self"]


def load():
    data = defaultdict(dict)  # (case,k,sel,method) -> {ef: (recall, ms)}
    for path in CSVS:
        if not os.path.exists(path):
            continue
        for row in csv.reader(open(path)):
            if not row or row[0] != "PLOT":
                continue
            _, tag, method, ef, recall, ms = row
            m = TAG_RE.match(tag)
            if m:
                _, case, k, sel = m.groups()
                data[(case, k, sel, method)][int(ef)] = (float(recall), float(ms))
    return data


def geomean(xs):
    p = 1.0
    for x in xs:
        p *= x
    return p ** (1.0 / len(xs)) if xs else float("nan")


def full(data):
    for case in CASES:
        print(f"\n### {case}\n")
        print("| k | sel | method | " + " | ".join(
            f"ef={e}" for e in ["(recall / ms per point)"]) + " |")
        print("|---|---|---|---|")
        for k in KS:
            for sel in SELS:
                for base, sim in PAIRS:
                    for method in (base, sim):
                        d = data.get((case, k, sel, method), {})
                        if not d:
                            continue
                        cells = "  ".join(
                            f"ef{e}: {d[e][0]:.4f}/{d[e][1]:.3f}"
                            for e in sorted(d))
                        print(f"| {k} | {sel}% | `{method}` | {cells} |")


def summary(data):
    print("| case | k | sel | strategy | best recall (base / SimJoin) | "
          "ms/pt at that ef | reuse speedup (geo-mean over ef) |")
    print("|---|---|---|---|---|---|---|")
    for case in CASES:
        for k in KS:
            for sel in SELS:
                for base, sim in PAIRS:
                    b = data.get((case, k, sel, base), {})
                    s = data.get((case, k, sel, sim), {})
                    shared = sorted(set(b) & set(s))
                    if not shared:
                        continue
                    top = shared[-1]
                    sp = geomean([b[e][1] / s[e][1] for e in shared])
                    name = "post-filter" if base == "hnsw_post" else "ACORN-1"
                    print(f"| {case} | {k} | {sel}% | {name} | "
                          f"{b[top][0]:.4f} / {s[top][0]:.4f} | "
                          f"{b[top][1]:.3f} / {s[top][1]:.3f} | {sp:.2f}x |")
                g = data.get((case, k, sel, "acorn_gamma"), {})
                if g:
                    top = max(g)
                    print(f"| {case} | {k} | {sel}% | ACORN-\u03b3 | "
                          f"{g[top][0]:.4f} / - | {g[top][1]:.3f} / - | "
                          f"n/a (baseline only) |")


if __name__ == "__main__":
    d = load()
    (summary if "--summary" in sys.argv else full)(d)
