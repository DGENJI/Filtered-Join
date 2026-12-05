# Filtered k-join — SimJoin vs. HNSW+post-filter vs. ACORN

The filtered study: a **label-filtered** k-similarity join, `top-k of
{ y ∈ Y : attr[y] == 1 }` for every `x ∈ X`, over **five** methods —
{post-filtering, ACORN-1 two-hop} × {selection-based baseline, SimJoin reuse},
all four sharing one vanilla hnswlib HNSW graph, plus **ACORN-γ** on its own
purpose-built graph (baseline only).

| method | graph | filter applied |
|---|---|---|
| `hnsw_post` / `simjoin_post` | shared hnswlib HNSW, M=32 | after the beam |
| `acorn` / `simjoin_acorn` | the *same* shared graph | inside the walk (two-hop, γ=1) |
| `acorn_gamma` | **its own** `faiss::IndexACORNFlat`, γ = 1/selectivity, M_β = 32 | inside the walk |

The first four are a controlled comparison of *search strategies* on one graph.
ACORN-γ cannot join that: its thesis is the **graph** — denser upper levels
(M·γ neighbours per level), a level-0 list of M_β + 1.5·M built with
neighbour-of-neighbour pruning instead of HNSW's RNG heuristic. So it is the real
`faiss::IndexACORNFlat`, not a port, and it gets its own index and binary.

| | figure |
|---|---|
| query × base — X = all 10k SIFT queries, Y = the whole 1M base | `recall_latency_join.png` |
| self-join — X = 50k even-stride probes from the base, Y = the same 1M base | `recall_latency_self.png` |
| reuse speedup, every config | `speedup.png` |
| reuse speedup vs. how dense X is | `xdensity.png` |
| per-strategy deep dives | [`post/`](post/), [`acorn/`](acorn/) |

Each figure is 2 (k ∈ {10, 100}) × 3 (selectivity ∈ {20%, 10%, 5%}) panels of
recall vs. latency. SIFT1M, M=32, efConstruction=40, single-threaded,
`nq_eval=1000` exact-GT probes, recall = total (pooled) recall@k and is
deterministic. Attribute sets: `attr_5` / `attr_10` / `attr_20` (uniform over
{1..C}, so `attr==1` has selectivity 1/C).

Regenerate everything (from the `ACORN/` root):
```
./demos/run_simjoin_filtered.sh                    # 4 shared-graph methods, 12 configs
./demos/run_acorn_gamma.sh                         # ACORN-gamma, same 12 configs
./demos/run_simjoin_xdensity.sh                    # the |X|-density sweep
venv/bin/python plots/filtered_join/plot.py        # all 8 figures
python3 plots/filtered_join/table.py --summary     # the table view
```

| file | what it is |
|---|---|
| `plot.py` | draws every figure in this folder and in `post/` + `acorn/` |
| `table.py` | the same data as markdown (`--summary` for one row per config) |
| `logs/` | the 12 per-config sweep logs + `all_plots.csv` (240 rows) — the four shared-graph methods |
| `logs/acorn_gamma_*.log` | the ACORN-γ sweep + `acorn_gamma_plots.csv` (60 rows) |
| `logs/xdensity/` | the \|X\|-density sweep (`xdensity.png`), run uncontended one process at a time |
| `logs/verify/` | the serial re-run used to check the concurrency methodology |

`all_plots.csv` is merged from `logs/{join,self}_k*_sel*.log` only — the density
and verification runs reuse the same PLOT tags at a different \|X\|, so they are
deliberately kept out of it.

### Finding 1 — ACORN-γ overturns the ACORN-1 result; the crossover is ~10-20% selectivity

Latency to reach total recall 0.99 (ms per join point, log-interpolated on the
ef grid; `>` = not reached on the grid):

| case | k | sel | HNSW+post | ACORN-1 | **ACORN-γ** | γ vs 1 | γ vs post |
|------|---|-----|-----------|---------|-------------|--------|-----------|
| query×base | 10 | 20% | **1.25** | 4.56 | 1.77 | 2.58× | 1.42× |
| query×base | 10 | 10% | 1.65 | 3.87 | **1.44** | 2.68× | 0.87× |
| query×base | 10 | 5%  | 1.95 | > | **1.57** | – | 0.80× |
| query×base | 100 | 20% | **2.84** | 7.51 | 3.04 | 2.47× | 1.07× |
| query×base | 100 | 10% | 3.60 | 6.79 | **2.98** | 2.28× | 0.83× |
| query×base | 100 | 5%  | 5.78 | 18.42 | **3.29** | 5.60× | 0.57× |
| self | 10 | 20% | **1.04** | 2.75 | 1.16 | 2.37× | 1.12× |
| self | 10 | 10% | 1.37 | 2.69 | **1.23** | 2.19× | 0.90× |
| self | 10 | 5%  | 1.64 | > | **1.44** | – | 0.88× |
| self | 100 | 20% | **2.49** | 6.20 | 2.54 | 2.44× | 1.02× |
| self | 100 | 10% | 3.09 | 6.07 | **2.39** | 2.53× | 0.77× |
| self | 100 | 5%  | 5.39 | 13.96 | **2.77** | 5.04× | 0.51× |

**ACORN-γ beats ACORN-1 by 2.2–5.6× at iso-recall in every config.** The denser
graph is doing exactly what the paper claims it does.

**Against post-filtering the ordering flips with selectivity:**
- **20%** — post-filtering still wins, but only just (1.02–1.42×).
- **10%** — ACORN-γ wins by 10–23%.
- **5%** — ACORN-γ wins by 12–49%, and the margin is widest at k=100 (**2×**).

> **This supersedes an earlier claim on this page.** With only ACORN-1 measured,
> this study reported "post-filtering beats ACORN in all 12 configs by 2–4×" and
> guessed the flip would come "below ~1% selectivity". Both were artefacts of
> γ=1 being a weak *configuration* of ACORN rather than a property of ACORN's
> approach. Measured properly, the crossover is already at ~10–20%. The general
> lesson stands and is now quantified: two-hop navigation only pays once the
> graph is dense enough that a filtered subgraph is still navigable, and γ is
> what buys that.

ACORN-γ is also far less `ef`-sensitive — at the narrowest `ef` on the grid it is
already at recall 0.87–0.95 where post-filtering is at 0.26–0.63, so it is the
better choice when the latency budget is tight or `ef` cannot be tuned per query.

### Finding 2 — SimJoin reuse helps ACORN-1 most exactly where ACORN-1 is weakest

Reuse lifts ACORN-1's recall at **every** `ef`, and the lift grows as selectivity
falls. Self-join, k=100, 5% selectivity:

| ef | 128 | 256 | 512 | 1024 | 2048 |
|----|-----|-----|-----|------|------|
| ACORN-1 | 0.8813 | 0.9448 | 0.9747 | 0.9870 | 0.9909 |
| SimJoin + ACORN-1 | **0.9000** | **0.9535** | **0.9791** | **0.9899** | **0.9935** |

Because the ACORN curve is steep near the top, that small recall gain is a large
iso-recall saving — 13.96 → 6.80 ms/pt, ~2×, against a matched-`ef` speedup of
only 1.04×. The mechanism is specific: at low selectivity the scarce resource for
a two-hop walk is *filter-passing nodes near the query*, and a parent's window is
exactly `k` already-passing, already-near seeds. Post-filtering gets no such
benefit — its beam is predicate-agnostic, so the parent's passers are just `k`
more ordinary candidates.

**Open question this raises.** ACORN-γ's denser graph supplies passing neighbours
by construction — the same scarcity that reuse was relieving. So the natural test
is whether SimJoin's lift survives on the γ graph, or whether the two are
substitutes. It is untested here: faiss keeps `hybrid_search_from_candidates`
in the `.cpp`, so seeding ACORN-γ from a parent window needs a new method on
`faiss::ACORN`, which was deliberately not added in order to keep the reference
implementation provably unmodified.

### Finding 3 — matched-`ef` reuse speedup is 1.00–1.12×, and tracks |X| density

Geometric mean over the ef grid, at matched ef (recall is matched throughout —
SimJoin never lost recall in any of the 12 configs):

| case | strategy | k=10: 20/10/5% | k=100: 20/10/5% |
|------|----------|----------------|-----------------|
| query × base | post-filter | 1.09 / 1.07 / 1.05 | 1.01 / 1.00 / 1.01 |
| query × base | ACORN | 1.04 / 1.05 / 1.08 | 1.03 / 1.04 / 1.04 |
| self-join | post-filter | 1.12 / 1.11 / 1.10 | 1.08 / 1.05 / 1.04 |
| self-join | ACORN | 1.08 / 1.09 / 1.12 | 1.06 / 1.05 / 1.04 |

These are modest because reuse is a *warm start*, not a skipped descent — see the
seeding rule in `../../demos/SIMJOIN.md`. The win is smaller at k=100 than k=10
because seeding costs one distance computation per seed, so a `k=100` parent
window spends ~100 of the search's `ef` budget before it starts.

`xdensity.png` isolates the driver. Holding everything else
fixed (self-join, k=10, 20%, single ef, run uncontended one process at a time) and
sweeping |X|:

| \|X\| | 5k | 20k | 50k | 200k |
|------|----|-----|-----|------|
| post-filter | 1.08× | 1.04× | 1.13× | **1.18×** |
| ACORN | 1.08× | 1.07× | 1.11× | **1.22×** |

The baseline is flat across all of these (0.625–0.627 ms/pt); only SimJoin moves.
Denser X ⇒ closer MST parent ⇒ better warm start. The 1000 evaluated probes are
literally the same base points at every |X| (the recall-sample stride cancels the
subsample stride), so these are directly comparable. This is why the self-join
beats query×base, and it means the |X|=50k self-join figures **understate** a true
1M × 1M self-join.

### Methodology notes

- The 12 configs run as 12 concurrent single-threaded processes — the ACORN-γ
  sweep uses the same protocol, which is what lets the two CSVs be merged. Within
  a simjoin process the four shared-graph methods are interleaved ef-by-ef, and
  each baseline runs immediately before its SimJoin counterpart, so every
  compared pair sees identical machine conditions.
- **Verified twice** by re-running a config alone. Shared-graph methods
  (`logs/verify/serial_join_k10_sel20.log`): recall bit-identical, speedups
  matched (post 1.094× concurrent vs 1.093× serial; ACORN-1 1.037× vs 1.068×).
  ACORN-γ (`logs/verify/serial_acorn_gamma_join_k10_sel20.log`): recall
  bit-identical at all five ef, contention factor **1.58–1.64** — squarely inside
  the 1.5–1.8× band the other methods showed. Absolute latencies run ~1.6× high
  under 12-way concurrency, so **read the ms/pt axis as relative, not absolute**.
  The x-density runs above were done uncontended.

### ACORN-γ specifics

- **Its graph is built once and cached** to `dataset/sift/acorn_cache/` (~0.9 GB
  each; γ = 5 / 10 / 20 serve all twelve configs, since the graph depends on
  neither k nor which X is joined). A build takes 87 s (γ=5) to 268 s (γ=20) on
  32 threads and must never overlap a timed search, so it is a prepass.
- **ACORN's construction is non-deterministic** — it is OpenMP-parallel, so the
  graph depends on thread scheduling. Two independent γ=5 builds gave recall
  0.8842 and 0.8791 at the same ef (≈ ±0.005). Searching a *cached* index is
  fully deterministic, and all twelve configs share the same three cached graphs,
  so everything reported here is internally consistent — but quote ACORN-γ recall
  with that build-to-build variance in mind. The hnswlib methods have none
  (single-threaded, fixed seed).
- **The search must be pinned to one thread.** faiss opens an OpenMP parallel
  region per `search()` call, so with `n=1` queries and the default thread count
  the region setup dominates: it inflated ACORN-γ by 2.4–3.5× before being
  pinned. `acorn_gamma.cpp` calls `omp_set_num_threads(1)` after the build.
- Ground truth is brute-forced once and cached to `dataset/sift/gt_cache/`; the
  timed sweep runs with `OMP_NUM_THREADS=1`. The GT is exact and therefore
  index-independent, so ACORN-γ is scored against literally the same files. This
  matters — see the GT-contention warning in `../../demos/SIMJOIN.md`.
- SimJoin's reported time includes building the MST window order (18 ms for
  |X|=10k, 94 ms for 50k — negligible). It does **not** include building the
  proximity graph over X (0.32 s for 10k, 3.0 s for 50k), which is a one-time
  offline cost the paper also assumes; at |X|=10k that is comparable to a single
  ef point's join time, so for a one-shot join of a small X it would erase the
  win.
- SimJoin's reuse is inherently **sequential** in X (each point waits for its MST
  parent), while the baseline is embarrassingly parallel. Everything here is
  single-threaded, which is the comparison that isolates the algorithm; a
  multi-threaded deployment would need to weigh that against the ~1.1× win.
