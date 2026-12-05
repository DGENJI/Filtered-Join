# Label-aware join-window order built during HNSW construction

**Result: the construction does exactly what it was designed to do, and it does
not help the join.** Forcing MST parents to share the probe's label is a knob
that works (5% → 80% same-label parents), but SimJoin's window reuse turns out to
care about *parent proximity*, not parent label — and the two trade off against
each other almost exactly.

`delta_tradeoff.png` is the whole story in one figure.

## What was built

`../../demos/mst_construct.h` grows an approximate MST over X **during** HNSW
construction, without touching `hnswlib/`. HNSW is insertion-based, so the MST is
grown by the same insertions: before each `addPoint()` the incoming point runs one
ordinary public-API search over the prefix already inserted — the same candidate
set HNSW's own construction sees — and picks a parent from it:

1. take the `efC` approximate nearest already-inserted points, ordered by distance;
2. attach to the **nearest candidate sharing the probe's label**, looking only at
   the first `delta` candidates;
3. if none of those first `delta` share it, attach to candidate 0 — the nearest
   candidate regardless of label.

`attach_entry_point()` is the single online step: it inserts the index entry point
y0 by the same rule and re-roots the tree there, so the point y0 lands on is the
one independent query and everything else slides from its parent. Every edge
survives re-rooting, so tree quality is unchanged.

Everything downstream is the **unmodified SimJoin** — `filtered_slide` /
`filtered_fresh` come verbatim from `../../demos/simjoin_core.h`, shared with
`simjoin.cpp`, which keeps no copies of its own.

## Workload

Per-point predicates: each probe x carries a label and joins against
`{ y : attr[y] == label(x) }`. This is the only workload in which a label-aware
order can matter — with one fixed predicate for the whole join (the workload in
`../filtered_join/`) every parent trivially shares the child's predicate. The
dataset ships exact ground truth for it, verified to contain only ids matching
each probe's own attribute.

## The knob works

query × base, k=10, 5% selectivity (20 classes), |X| = 10,000, efC = 40:

| delta | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| same-label parents | 5.2% | 10.0% | 18.6% | 34.0% | 55.6% | **80.0%** |
| mean parent distance | 257.9 | 258.6 | 260.7 | 266.3 | 276.9 | **292.2** |

delta = 1 recovers the label-agnostic nearest-predecessor rule and lands at 5.2%
≈ chance (1/20), which is the control working correctly. delta = 32 reaches 80%
same-label parents — but the parents are **13% farther away**, and that is the
whole problem.

## The join does not care

Recall is deterministic, so these differences are exact, not noise.

| config | baseline | Kruskal order | label-aware MST (delta=32) |
|---|---|---|---|
| join k=10, post | 0.9740 | 0.9735 | 0.9740 |
| join k=10, ACORN | 0.9507 | **0.9531** | 0.9517 |
| join k=100, post | 0.9550 | 0.9551 | **0.9561** |
| join k=100, ACORN | 0.9750 | **0.9797** | 0.9768 |
| self k=100, post (\|X\|=50k) | 0.9627 | 0.9628 | **0.9643** |
| self k=100, ACORN (\|X\|=50k) | 0.9717 | **0.9816** | 0.9789 |

- **Post-filtering**: the label rule is worth **+0.001 to +0.0015 recall** over the
  Kruskal order. Real but tiny — an order of magnitude smaller than the gap
  between any two *methods* in `../filtered_join/`.
- **ACORN**: the label rule **costs** 0.0014–0.0027 recall, and the loss grows
  monotonically with delta. It is worse than doing nothing.

## Why — and the finding worth keeping

The decisive number is that **Kruskal, whose parents match the label only 5% of
the time (pure chance), gives the best ACORN recall of any order tested.** If
label matching were the lever, that could not happen.

What reuse actually wants is a *near* parent. Insisting on a same-label parent
pushes the parent 13% farther, and for ACORN that is strictly bad: the seeds land
in the bounded `MinimaxHeap` at moderate distances, and ACORN's
`count_below(d0) >= ef` stop fires earlier when the frontier is pre-loaded with
mediocre entries — the same frontier-saturation effect documented in
`../filtered_join/acorn/README.md`. Post-filtering has no such stop, so it keeps
the small benefit of passing seeds without paying for it.

Dense X does not rescue it. The self-join at |X| = 50,000 has closer parents
(mean distance 237.6 vs 257.9) and a bigger reuse win overall (1.16× vs 1.06×),
yet the label rule still loses to Kruskal in ACORN mode.

**Cost.** The incremental MST needs one extra ef=efC search per insertion, so
building it is ~1.9× the Kruskal path's offline cost (2.5 s vs 1.34 s at
|X| = 50,000; 0.30 s vs 0.17 s at |X| = 10,000). It is cheap in absolute terms —
under 3% of a single ef point's join time — but it is not free, and it buys
nothing.

## Reproduce

```
make -C build simjoin_mst
./demos/run_simjoin_mst.sh              # the three sweeps in logs/
venv/bin/python plots/mst_order/plot.py
```

`simjoin_mst` emits `MSTQ,<case>,<delta>,<same-label frac>,<mean parent dist>,<order build s>`
alongside the usual `PLOT` rows, plus `PLOTJ` rows giving join-only latency with
the one-time order build excluded.

## What would be worth trying instead

The mechanism points somewhere specific: reuse is limited by *parent distance*,
and by ACORN's frontier saturating with `k` pre-seeded entries. So the promising
knobs are (a) seeding only the best few of the parent's window rather than all
`k`, which directly targets the saturation, and (b) leaving the order
label-agnostic. Neither needs a new construction pass.
