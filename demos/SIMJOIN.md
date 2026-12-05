# SimJoin — continuation / handoff guide

Everything a fresh session needs to pick up the SimJoin work. Replicates **"Fast
Approximate Similarity Join in Vector Databases"** (Xie/Yu/Liu, SIGMOD '25) on the
header-only hnswlib HNSW, and benchmarks its **filtered** k-join against the two
standard filtered-ANN baselines. Read this first, then the file map below.

## What SimJoin is (one paragraph)

Given datasets X and Y, compute the join `{(x,y) : dist(x,y) ≤ ε}` (ε-join) or, per
x, its top-k nearest in Y (k-join). The baseline treats each x as an **independent**
range/kNN query. SimJoin instead **slides** an already-computed window from a nearby
parent x_p (seed x's base-layer search with the parent's result) and processes X in
an order (MST over X's proximity graph, rooted at the Y entry point) that makes every
parent precede its children. Distances are squared L2 (hnswlib `L2Space`), so the
threshold is ε².

## THE SEEDING RULE (the bug class that has bitten every reuse path)

**A parent window is a warm start, never a replacement for the descent.** Every
reuse search — `kjoin_slide`, `join_slide`, `filtered_slide` — seeds the base
layer with *the parent window **plus** a fresh `greedyDescend` entry*.

Seeding from the parent window alone ("skip-descent") looks fine at small |Y| and
collapses as |Y| grows: the parent's cluster is a local basin that strands the
base-layer beam with no upper-layer descent to escape it.

| path | pure skip-descent | with the descent seed | baseline |
|---|---|---|---|
| `kjoin_slide`, 1M, k=10/100 | ~0.48 | 0.996 | 0.996 |
| `filtered_slide`, 100k, k=10, POST | 0.4445 | 0.9795 | 0.9790 |
| `filtered_slide`, 100k, k=10, ACORN | 0.4885 | 0.9940 | 0.9940 |

Passing an **empty** seed set therefore reproduces the selection-based baseline
exactly, which is how the baselines are implemented — `knn_query`, `range_query`
and `filtered_fresh` are one-line wrappers. Keep that property: it is what makes
"SimJoin vs. baseline" a controlled comparison (identical code path, the reuse run
differs only by the extra seeds) and it guarantees reuse is never worse than a
fresh query. The trade-off is that reuse also pays for the descent, so the win is
faster beam convergence from a warm start, not a skipped descent — hence speedups
of ~1.0–1.2× rather than the larger numbers a skip-descent implementation appears
to show before you check its recall.

## File map (all simjoin-related files/folders)

Code — `ACORN/demos/`:
- `simjoin.cpp` — **the implementation** (ε-join, k-join, filtered k-join). Its top
  comment documents the algorithm + the full CLI + the environment overrides.
- `run_simjoin_filtered.sh` — **the filtered experiment driver**: 12 configs
  (2 join cases × k∈{10,100} × selectivity∈{20%,10%,5%}), a ground-truth prepass,
  then the timed sweep. Writes `plots/filtered_join/logs/`.
- `simjoin_core.h` — the pieces of the filtered k-join that more than one driver
  needs (`filtered_slide`, `filtered_fresh`, `total_recall`, `WindowOrder`,
  `build_window_order`, `exact_topk_filtered`), moved out of simjoin.cpp
  **verbatim** so two drivers cannot drift from the algorithm being compared.
  simjoin.cpp keeps no copies; recall was bit-identical after the move.
- `mst_construct.h` + `simjoin_mst.cpp` + `run_simjoin_mst.sh` — an approximate
  MST grown **during** HNSW construction (hnswlib untouched) as a label-aware
  replacement for the offline Kruskal window order, on a per-point-predicate
  workload. Negative result: the knob works (5%→80% same-label parents) but
  costs 13% parent distance, and reuse cares about distance, not labels. See
  `../plots/mst_order/README.md`.
- `acorn_gamma.cpp` + `run_acorn_gamma.sh` — the **ACORN-γ baseline**, the 5th
  method. Uses the REAL `faiss::IndexACORNFlat` (this target links faiss, unlike
  the hnswlib demos) because ACORN-γ's claim is about its graph, so porting it
  would defeat the purpose. Same X, same sample, same cached exact GT, same
  12-way concurrent protocol as the sweep above; graphs cached in
  `dataset/sift/acorn_cache/`.
- `bench_utils.h` — shared IO (fvecs/ivecs), index build, timing, recall, brute-force
  GT. Used by simjoin.cpp (also by two-hop.cpp/reuse.cpp). Not simjoin-specific.
- `hybrid_hnsw.h` — reusable HNSW search primitives: `greedyDescend`,
  `searchBaseLayer` (BEAM / ONE_HOP / TWO_HOP), `heapInternalIds`. simjoin.cpp calls
  these instead of reimplementing search. TWO_HOP is the ACORN replication.
- `CMakeLists.txt` — registers the header-only `simjoin` target. OpenMP is linked
  **only** for the brute-force ground truth; every timed join is single-threaded.

Results — `ACORN/plots/` (one folder per study; each has its own README):
- `plots/filtered_join/` — **the filtered headline**. `recall_latency_join.png` and
  `recall_latency_self.png` are 2×3 panels (k × selectivity) of recall vs latency
  for all four methods; `speedup.png` is the reuse speedup per config;
  `xdensity.png` is the |X|-density sweep. `plot.py` regenerates all of them from
  `plots/filtered_join/logs/all_plots.csv` (240 rows, the single source of truth); `table.py --summary`
  prints the same data as markdown. `post/` and `acorn/` hold the per-strategy
  deep dives.
- `plots/unfiltered_join/` — `kcompare.png`, the plain k-join headline.
- `plots/two_hop_search/` — filtered *search* (not join) from `two-hop.cpp`.
- `plots/archive/` — ε-join + k=100 sweeps on a **disjoint 50k X/Y split**
  (superseded methodology; the folder README says why they are kept).
- `plots/README.md` — the index of the four studies.

Data — `dataset/`:
- `sift/` — SIFT1M (1M base ×128, 10k queries; fvecs), `sift_groundtruth.ivecs`.
- `sift/attr_5/`, `attr_10/`, `attr_20/` — per-vector attribute in {1..C}, uniform,
  so `attr == 1` has selectivity **20% / 10% / 5%**. `attr_5` shipped with the repo;
  the other two are generated by `dataset/make_attrs.py` (fixed seed).
- `sift/gt_cache/` — cached brute-force filtered ground truth (auto-written).

## Build & run

```
cmake -B build && make -C build simjoin      # header-only target
./build/demos/simjoin [eps] [Ycap] [efSearch] [nq_eval] [M] [k] [filter_c] [self] \
                      [nclass] [Xcap]
```
- `eps`≤0 ⇒ auto (ignored when k>0). `Ycap`=0 ⇒ whole base. `efSearch`=0 ⇒ sweep and
  emit `PLOT,<tag>,<method>,<ef>,<recall>,<ms/pt>`. `k`>0 ⇒ k-join. `filter_c`>0 ⇒
  filtered k-join on `attr==filter_c`. `self`=1 ⇒ X drawn from the base. `nclass` ⇒
  selectivity 1/nclass (5/10/20). `Xcap` ⇒ cap |X| by an even stride.
- Environment: `SIMJOIN_EFS`, `SIMJOIN_EFS_POST`, `SIMJOIN_EFS_ACORN` (ef grids),
  `SIMJOIN_MODES` (`post`/`acorn`), `SIMJOIN_GT_ONLY=1` (cache GT and exit).

The whole filtered study is one command (~40 min wall, 12 concurrent processes):

```
./demos/run_simjoin_filtered.sh
venv/bin/python plots/filtered_join/plot.py
python3 plots/filtered_join/table.py --summary
```

Unfiltered headline runs:
```
./build/demos/simjoin 0 0 512 1000 32 10          # query×base k=10
./build/demos/simjoin 0 0 512 1000 32 100         # query×base k=100
./build/demos/simjoin 0 0 512 500  32 10  0 1     # self-join   k=10
```

## DATASET RULE

**Y is always the whole SIFT base (1M)** — the data is never split, and X is never
disjoint from it. X is the whole 10k query set (`self=0`) or is drawn from the base
itself (`self=1`). `Xcap` subsamples X **on an even stride over the whole of X**, not
a prefix: it caps how many join *probes* are run without touching Y or biasing which
region of X is probed. The filtered self-join uses `Xcap=50000` because a true
1M × 1M ACORN k=100 join is several hours per ef point; state the cap whenever you
report a self-join number. The older eps/k100 plots predate this rule.

## Current state — unfiltered k-join (confirmed)

ef=512, single-thread, recall deterministic (hnswlib fixed seed):

| config            | k   | HNSW   | SimJoin | speedup |
|-------------------|-----|--------|---------|---------|
| query×base (1M)   | 10  | 0.9960 | 0.9960  | 1.10×   |
| query×base (1M)   | 100 | 0.9856 | 0.9860  | 1.07×   |
| self-join (1M)    | 10  | 0.9954 | 0.9958  | 1.19×   |
| self-join (1M)    | 100 | 0.9881 | 0.9895  | 1.20×   |

## Current state — filtered k-join

Full narrative in `../plots/filtered_join/README.md`; per-strategy detail in
its `post/` and `acorn/` subfolders.
**Five** methods: the 2×2 of {post-filter, ACORN-1 two-hop} × {baseline, SimJoin}
— all four on ONE shared vanilla hnswlib graph, which is what makes them a
controlled comparison of search strategies — plus **ACORN-γ** on its own
purpose-built faiss graph (baseline only; γ = 1/selectivity, M_β = M = 32).
Over 2 join cases × k∈{10,100} × selectivity∈{20%,10%,5%}: 240 + 60 points.

1. **ACORN-γ beats ACORN-1 by 2.2–5.6× at iso-recall, and that reverses the
   headline.** Against post-filtering: ACORN-1 loses in all 12 configs (2–4×), but
   ACORN-γ **wins below ~10–20% selectivity** — by 10–23% at 10%, and by up to 2×
   at 5% with k=100. Post-filtering's remaining win is confined to 20%
   selectivity and is narrow (1.02–1.42×).
   An earlier version of this file reported "post-filtering beats ACORN
   everywhere, expect a flip below ~1%". Both halves were artefacts of γ=1 being
   a weak *configuration* of ACORN, not a property of ACORN. The lesson, now
   measured: two-hop navigation only pays once the graph is dense enough that the
   filtered subgraph is still navigable, and γ is what buys that.
2. **SimJoin reuse helps ACORN-1 most where ACORN-1 is weakest.** At low
   selectivity it lifts ACORN-1's recall at *every* `ef` (k=100/5% self-join:
   0.9909 → 0.9935 at ef=2048, and at every smaller ef too), worth ~2× at
   iso-recall. The parent's window is `k` already-passing, already-near seeds —
   exactly the scarce resource for a two-hop walk. Post-filtering gets no such
   benefit. **Untested:** whether that lift survives on ACORN-γ's graph, which
   supplies passing neighbours by construction and may make reuse redundant.
   Testing it needs a seeded entry into `faiss::ACORN`
   (`hybrid_search_from_candidates` is `.cpp`-private); adding one was skipped to
   keep the reference implementation provably unmodified.
3. **Matched-`ef` speedup is 1.00–1.12×, and it tracks how dense X is.** Recall is
   matched in every config (SimJoin never lost recall). Sweeping |X| with
   everything else fixed: 5k → 1.08×, 20k → 1.04–1.07×, 50k → 1.11–1.13×,
   200k → **1.18–1.22×**, with a flat baseline throughout. So the |X|=50k
   self-join numbers *understate* a true 1M × 1M self-join.

## Gotchas specific to ACORN-γ

- **Non-deterministic construction.** ACORN's build is OpenMP-parallel, so the
  graph depends on thread scheduling: two γ=5 builds gave recall 0.8842 vs 0.8791
  at the same ef (≈ ±0.005). Searching a *cached* index is deterministic, and the
  twelve configs share three cached graphs, so results are internally consistent
  — but the hnswlib methods have no such variance and ACORN-γ recall should be
  quoted with it.
- **Pin the search to one thread.** faiss opens an OpenMP region per `search()`
  call; with `n=1` queries the region setup dominated and inflated ACORN-γ by
  2.4–3.5× before `omp_set_num_threads(1)` was added after the build.
- **Cache the graph.** 87 s (γ=5) to 268 s (γ=20) even on 32 threads, and a build
  must never overlap a timed search. `write_index`/`read_index` work on
  `IndexACORNFlat` (`read_ACORN`/`write_ACORN` exist in faiss's index IO);
  a cached load is 0.3 s.
- Building faiss may hit a transient GCC ICE on
  `IndexIVFAdditiveQuantizerFastScan.cpp`; simply re-running `make faiss` cleared
  it.

## Bugs found and fixed (this session)

1. **`filtered_slide` skip-descent** — the pending bug the previous handoff
   flagged. Recall 0.44 (post) / 0.49 (ACORN) vs 0.98 / 0.99 for the baseline at
   |Y|=100k, k=10. Fixed by the seeding rule above.
2. **`join_slide` skip-descent** (ε-join) — same latent bug, same fix.
3. **`expand_window` seed-order dependence** (ε-join) — an out-of-ε seed that had
   already been marked visited by an *earlier* seed's bridge scan would never
   bridge itself, so the window depended on seed order. Now two passes: offer
   every seed, then bridge the ones that fell outside ε.
4. **ACORN two-hop fidelity** (`hybrid_hnsw.h`) — hitting the 2·M `num_found` cap
   inside a second-hop scan aborted the entire neighbour expansion, whereas
   ACORN's `keep_expanding` ends only that inner scan. Now faithful: +0.010 recall
   at 20% selectivity for ~3% more time, i.e. a strictly stronger ACORN baseline.
5. **Missing `ef = max(ef, k)` clamp** in the filtered branch — the unfiltered
   path had it and ACORN itself uses `max(efSearch, k)`; a beam narrower than `k`
   cannot hold the answer.
6. **A measurement bug in the harness, caught before it reached the plots** — the
   first sweep timed post-filtering as *faster* at ef=128 than at ef=256. Cause:
   cheap configs reached their first ef points while expensive ones were still
   brute-forcing ground truth on 4 OpenMP threads each. Fixed with the
   `SIMJOIN_GT_ONLY` prepass + `OMP_NUM_THREADS=1`; recall was bit-identical
   across the contended and clean passes, which is what identified it as timing
   rather than logic.

## Infrastructure added

- Selectivity control: `nclass` argument + `dataset/make_attrs.py` generating
  `attr_10` (10%) and `attr_20` (5%) alongside the shipped `attr_5` (20%).
- `Xcap`: even-stride subsampling of X (see the DATASET RULE).
- Disk-cached brute-force ground truth (`dataset/sift/gt_cache/`).
- Per-strategy ef grids (`SIMJOIN_EFS_POST` / `SIMJOIN_EFS_ACORN`), mode selection,
  and PLOT tags that carry the whole config (`<mode>_<case>_k<k>_sel<pct>`).
- `run_simjoin_filtered.sh` (the 12-config sweep) and `run_simjoin_xdensity.sh`.

## Known limitation (not a bug) — the ε-join recall ceiling

`join_slide`'s overlap fast-path (Algorithm 3 lines 1–2) expands the ε-ball by BFS
over the HNSW graph instead of searching. Corollary 4.1 (a join window is a
connected subgraph) holds for the *exact* adjacency graph but not for a pruned ANN
graph, so a split ε-ball cannot always be rejoined by the one-hop bridging. At
|Y|=100k the ε-join reuse sits at recall 0.977 against a 0.998 baseline. This is
inherent to the algorithm on a pruned graph, not a seeding bug — it survives both
fixes above. Fixing it properly means always running the seeded beam search rather
than trusting the overlap shortcut, at the cost of the shortcut's speed.

## Reproduction notes / gotchas

- **Long runs die on session teardown** if launched as tracked background jobs.
  Detach them: `nohup ... & disown`, then poll the output files.
- **Never time a join against someone else's ground truth.** The first filtered
  sweep measured post-filtering as *faster* at ef=128 than at ef=256, purely
  because the cheap configs reached their first ef points while the expensive ones
  were still brute-forcing GT on 4 OpenMP threads each. `run_simjoin_filtered.sh`
  now runs a `SIMJOIN_GT_ONLY=1` prepass and sets `OMP_NUM_THREADS=1` for the timed
  sweep. Recall is deterministic, so it is the cross-check: it was bit-identical
  between the contended and the clean pass.
- stdout is block-buffered into a log; `run_fm` flushes after each ef block, so a
  running config shows nothing until its first result. This is normal.
- **matplotlib is not vendored.** `python3 -m venv venv && venv/bin/pip install
  matplotlib numpy` (the scratchpad is wiped between sessions).
- Don't `pkill -f "simjoin ..."` — the pattern matches your own shell. Use
  `pkill -x simjoin` / `pgrep -c -x simjoin`.
- 1M HNSW single-thread build ≈55 s alone, ≈120 s with 12 concurrent builds.
