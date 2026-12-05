# Experiment results

One folder per study. Each holds its own figures, the script that regenerates
them, and a README with the findings. The demo **code** lives in `../demos/`
(`simjoin.cpp` + shared `bench_utils.h` / `hybrid_hnsw.h`); this tree holds only
outputs and their plotters.

> **Start at [`../demos/SIMJOIN.md`](../demos/SIMJOIN.md)** — the handoff guide
> (file map, build/run, the seeding rule every reuse path must obey, the bug
> list). This tree is the evidence behind it.

| folder | study | status |
|---|---|---|
| [`filtered_join/`](filtered_join/) | **Label-filtered k-join** — SimJoin vs. HNSW+post-filtering vs. ACORN-1 vs. ACORN-γ, over 2 join cases × k∈{10,100} × selectivity∈{20%,10%,5%} | **current headline** |
| [`unfiltered_join/`](unfiltered_join/) | Plain k-join at 1M — SimJoin vs. the selection-based HNSW baseline | current |
| [`mst_order/`](mst_order/) | **Label-aware join-window order** built during HNSW construction — does forcing MST parents to share the probe's label help the filtered join? (No.) | current |
| [`two_hop_search/`](two_hop_search/) | Filtered *search* (not join): hnswlib one-hop vs. ACORN two-hop, from `../demos/two-hop.cpp` | current, separate demo |
| [`archive/`](archive/) | ε-join and k=100 sweeps on a **disjoint 50k X/Y split** | **superseded methodology** — read the folder README before quoting |

## Conventions shared by every study here

- **Recall is deterministic** (hnswlib fixed seed), so it is exactly reproducible
  and is the primary quantity. Latency is not — read the methodology note in each
  study's README before comparing ms/pt across runs.
- Figures are recall vs. latency, **x = ms per point on a log axis, upper-left is
  better**. Colour = method family (blue post-filter, orange ACORN-1, green
  ACORN-γ), dashed + hollow marker = selection-based baseline, solid + filled
  marker = SimJoin reuse.
- The C++ emits machine-readable `PLOT,<tag>,<method>,<ef>,<recall>,<ms/pt>` rows;
  plot scripts consume those (`filtered_join/` reads a merged CSV; the older
  scripts embed median-of-3 tables inline).
- Plotting needs matplotlib, which is **not vendored**:
  `python3 -m venv venv && venv/bin/pip install matplotlib numpy` in `ACORN/`.
