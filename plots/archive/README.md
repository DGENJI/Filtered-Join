# ARCHIVE — superseded 50k disjoint-split runs

> **Do not quote these numbers as current.** Both plots use a *disjoint* 50k X/Y
> split. The current work never splits the dataset — Y is always the whole 1M SIFT
> base and X is drawn from the query set or the base itself (see the DATASET RULE
> in `../../demos/SIMJOIN.md`). They are kept because the ε-join findings below are
> still the only ε-join evidence in the repo, and because the k=100 collapse they
> show is what led to finding the skip-descent seeding bug.
>
> Current results: [`../unfiltered_join/`](../unfiltered_join/) (plain k-join) and
> [`../filtered_join/`](../filtered_join/) (the filtered study).

Source: `../../demos/simjoin.cpp`. Recall is deterministic (hnswlib fixed seed);
latencies are the **median of 3 single-thread runs**. SIFT, |X|=|Y|=50,000.

| image | experiment | regenerate |
|-------|------------|------------|
| `eps_recall_latency.png` | ε-similarity join, ε≈209, efSearch sweep 8–1024. Recall = average recall over non-empty windows. | `simjoin -1 50000 0` → `python plot_eps.py` |
| `k100_recall_latency.png` | k-similarity (top-100) join, efSearch sweep. Recall = total (pooled) recall@100. | `simjoin 0 50000 0 1000 32 100` → `python plot_k100.py` |

The C++ emits machine-readable `PLOT,<tag>,<method>,<ef>,<recall>,<ms>` lines;
the plot scripts embed the median-aggregated values (see the table at the top of
each script). Plotting needs matplotlib (not vendored — `python3 -m venv venv &&
venv/bin/pip install matplotlib`).

Key findings:
- **ε-join:** SimJoin is ~1.2–1.5× faster than HNSW at matched recall but plateaus
  at recall ≈0.982 (window-expansion ceiling on a pruned HNSW graph). At this ε
  ≈70% of X points have empty windows; among non-empty windows ≈90% of SimJoin's
  are computed by sliding from a parent.
- **k=100 join:** every point reuses a parent window (no empty windows). For
  ef ≥ 256 (≈2.5·k) SimJoin is Pareto-better — ~1.2–1.3× faster and higher max
  recall (0.9985 vs 0.9965). Below ef ≈ 2.5·k the k-NN seed set saturates the beam
  and recall collapses (ef=128 → 0.44), so top-k reuse needs beam headroom > k.


> **The k=100 collapse below was a bug, not a property of reuse.** "Below ef ≈ 2.5·k
> the k-NN seed set saturates the beam and recall collapses" was the skip-descent
> seeding bug in `kjoin_slide` (seeding the base layer with the parent window
> *only*, no `greedyDescend` entry). It is fixed; reuse no longer loses recall at
> any ef. See the seeding rule in `../../demos/SIMJOIN.md`.
