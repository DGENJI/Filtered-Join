# Filtered k-join — strategy (1): post-filtering (`hnsw_post` / `simjoin_post`)

Top-k join of each `x ∈ X` against `{ y ∈ Y : attr[y] == 1 }`, with the predicate
applied **after** the search:

1. run an ordinary, predicate-agnostic HNSW beam of width `ef` (seeded from a
   fresh descent for the baseline; from the descent **plus** the parent point's
   window for SimJoin);
2. from those `ef` candidates keep the `k` nearest that pass the filter.

`recall_latency_join.png` — X = all 10,000 SIFT queries, Y = 1M base.
`recall_latency_self.png` — X = 50,000 even-stride probes from the
base, Y = the same 1M base.
Each is 2 (k) × 3 (selectivity) panels. Source: `../../../demos/simjoin.cpp`
(`FilterMode::POST`), driven by `../../../demos/run_simjoin_filtered.sh`.
SIFT1M, M=32, single-threaded, `nq_eval=1000`, recall deterministic.

## The governing constraint: `ef` must buy `k` passers

An unfiltered beam of width `ef` contains about `selectivity · ef` passing points,
so post-filtering cannot return `k` results at all until `ef ≳ k / selectivity`,
and needs several times that for high recall. That is the whole shape of these
curves — the recall cliff moves right as selectivity falls:

| k | sel | ef for recall 0.99 (measured) | ef just to hold k passers (~k/sel) |
|---|-----|------------------------------|------------------------------------|
| 10 | 20% | ~530 | 50 |
| 10 | 10% | ~770 | 100 |
| 10 | 5%  | ~910 | 200 |
| 100 | 20% | ~1500 | 500 |
| 100 | 10% | ~2000 | 1000 |
| 100 | 5%  | ~3760 | 2000 |

At k=100 / 5% the low end of the grid is dramatic — the beam simply does not
contain enough passers yet:

| ef | 512 | 1024 | 2048 | 4096 | 8192 |
|----|-----|------|------|------|------|
| recall@100 | 0.256 | 0.512 | 0.958 | 0.995 | 0.999 |
| ms/pt | 1.19 | 2.18 | 3.67 | 6.17 | 9.85 |

## Result

**Post-filtering wins against ACORN-1 across the whole 5–20% selectivity range,
but only wins against ACORN-γ at 20%** — see `../README.md` for the three-way
head-to-head. Against ACORN-1 it is *not* because post-filtering is more
`ef`-efficient:
ACORN reaches recall 0.99 at a **smaller** `ef` in every config (k=100 / 5%:
ACORN ef≈1830 vs post ef≈3760, because ACORN's queue holds only passers). It wins
because each unit of `ef` is far cheaper — a plain beam step scans `M` neighbours,
an ACORN two-hop step scans neighbours-of-neighbours, and the bounded
`MinimaxHeap` it inherits from faiss is O(ef) per push/pop. At 5% selectivity that
trade does not pay: post reaches 0.99 at 1.85 ms/pt (k=10) / 5.5 ms/pt (k=100),
ACORN-1 at ~3.6 / 10–18 ms/pt.

> **But that is ACORN-1, i.e. ACORN's search on a graph that was never built for
> it.** Give ACORN the graph its paper specifies (ACORN-γ, γ = 1/selectivity) and
> the ordering flips at **10–20% selectivity**, not the ≲1% an earlier version of
> this page predicted: at 5% / k=100 ACORN-γ reaches recall 0.99 in 3.29 ms/pt
> against post-filtering's 5.78. Post-filtering's remaining win is confined to
> 20% selectivity, and it is narrow (1.02–1.42×). See `../acorn/README.md`.

## SimJoin reuse on top

Reuse is a small, consistent win at k=10 and roughly neutral at k=100:

| case | k=10, 20/10/5% | k=100, 20/10/5% |
|------|----------------|-----------------|
| query × base | 1.09× / 1.07× / 1.05× | 1.01× / 1.00× / 1.01× |
| self-join    | 1.12× / 1.11× / 1.10× | 1.08× / 1.05× / 1.04× |

Recall is matched throughout (SimJoin is within ±0.0002 of the baseline, usually
a hair above). The k=100 result is the interesting one: seeding the beam costs a
distance computation per seed, so a `k=100` parent window adds ~100 distance
computations to a search whose whole budget is `ef` — the warm start pays for
itself at k=10 but barely at k=100, and at the widest `ef` SimJoin is sometimes
marginally *slower* (the geometric mean over the grid stays ≥ 1.00).
