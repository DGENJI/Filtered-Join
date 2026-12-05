# Filtered *search* — hnswlib one-hop vs. ACORN two-hop

Not a join: this is the per-query filtered-search demo that the join work reuses
its search primitives from. Source: `../../demos/two-hop.cpp`, which calls
`hybrid::searchBaseLayer` in `ONE_HOP` and `TWO_HOP` mode (`../../demos/hybrid_hnsw.h`).

| figure | predicate |
|---|---|
| `recall_latency_attr5_20pct.svg` | `attr_5 == c`, ~20% selectivity (real SIFT attributes) |
| `recall_latency_synth_1pct.svg` | synthetic predicate, ~1% selectivity |

The 1% figure is the interesting one for interpreting the join results: it is the
sparse regime where two-hop navigation earns its cost. In
[`../filtered_join/`](../filtered_join/), at 20%–5% selectivity, post-filtering
beats ACORN on every configuration — the two are consistent, not contradictory.

Regenerate:
```
./build/demos/two-hop ...            # emits the plot data
python3 demos/plot_recall_latency.py <data-file> plots/two_hop_search
```

> **Note.** `hybrid_hnsw.h`'s `TWO_HOP` mode was corrected after these SVGs were
> produced: hitting the 2·M `num_found` cap inside a second-hop scan used to abort
> the whole neighbour expansion, whereas ACORN's `keep_expanding` ends only that
> inner scan. The fix is worth about +0.010 recall at 20% selectivity for ~3% more
> time, so these two figures slightly *understate* two-hop. Regenerate them if you
> need exact numbers.
