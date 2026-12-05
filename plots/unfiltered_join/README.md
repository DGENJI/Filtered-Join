# Plain (unfiltered) k-join at 1M

The datasets are never split: **Y = the whole SIFT base (1M)**; **X = the whole
query set (10k)** for a join, or **X = Y = the whole base (1M)** for a self-join
(`simjoin.cpp`, `Ycap=0`, `self` flag). Provided top-100 GT for query×base;
brute-force GT sample for self-join.

`kcompare.png` — ef=512, **k=10 and k=100**. After the fix below, SimJoin
**matches the HNSW baseline recall and is 1.07–1.20× faster** in every case:

| config | k | HNSW recall | SimJoin recall | speedup |
|---|---|---|---|---|
| query × base (1M) | 10  | 0.9960 | 0.9960 | 1.10× |
| query × base (1M) | 100 | 0.9856 | 0.9860 | 1.07× |
| self-join (1M)    | 10  | 0.9954 | 0.9958 | 1.19× |
| self-join (1M)    | 100 | 0.9881 | 0.9895 | 1.20× |

**Bug found & fixed.** The k-join `kjoin_slide` originally seeded the base-layer
search *only* with the parent window (pure skip-descent reuse). That collapsed to
~0.48 recall at 1M scale (both configs, all k) — the parent cluster is a local basin
that strands the beam without the upper-layer descent — while working at ≤200k
(~0.99). The window order was verified complete (spans all points), so it was a
search bug, not an ordering bug. **Fix:** `kjoin_slide` now also seeds a
`greedyDescend` entry, so reuse can never do worse than a fresh query. Trade-off:
reuse now also descends, so the win is faster beam convergence from a warm start
(1.1× query×base, ~1.2× self-join), not skipping the descent; the dense self-join
warm-starts better, hence the larger speedup.


Regenerate (from the `ACORN/` root):
```
./build/demos/simjoin 0 0 512 1000 32 10        # query x base, k=10
./build/demos/simjoin 0 0 512 1000 32 100       # query x base, k=100
./build/demos/simjoin 0 0 512 500  32 10  0 1   # self-join, k=10
./build/demos/simjoin 0 0 512 500  32 100 0 1   # self-join, k=100
venv/bin/python plots/unfiltered_join/plot.py
```
`plot.py` embeds the measured values in a table at the top of the file (recall is
deterministic; latency is the median of 3 single-threaded runs).

The label-filtered version of this experiment — and the comparison against
HNSW+post-filtering and ACORN — is in [`../filtered_join/`](../filtered_join/).
