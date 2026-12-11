# Filtered-Join: filtered similarity joins over vector data

This repository studies the **filtered top-k similarity join**:

> Given probes **X**, base vectors **Y**, an attribute on every vector, and a
> predicate `pass(x.attr, y.attr)`, return for each probe x its k nearest
> neighbours among the rows of Y that pass the predicate.

It started as a fork of [ACORN](https://github.com/guestrin-lab/ACORN) (SIGMOD '24),
whose original README is kept [at the end](#original-acorn-readme). On top of it, it
adds:

- a replication of **SimJoin** ("Fast Approximate Similarity Join in Vector
  Databases", SIGMOD '25) on header-only hnswlib;
- a filtered-join benchmark of SimJoin against HNSW post-filtering, ACORN-1,
  ACORN-γ and VBASE (OSDI '23), on SIFT1M and on VecBench (SIFT, GloVe, GIST);
- new join methods: window-reuse seed rules (*combo*, *step-3*, *AMST*), a
  label-partitioned **batched exact join**, and **GVJ (Graph-Voronoi Join)**.

FAISS/ACORN and the vendored `hnswlib/` are used **unmodified**. All new code
lives in `demos/` and `explore/`.

---

## Repository map

| path | what it holds |
|---|---|
| [`demos/SIMJOIN.md`](demos/SIMJOIN.md) | **Start here.** The handoff guide for the SimJoin and filtered-join study on SIFT1M: file map, CLI, the dataset rule, results, bug list and gotchas. |
| `demos/simjoin.cpp`, `demos/simjoin_core.h` | SimJoin ε-join, k-join and filtered k-join. `filtered_slide_if` is the generic filtered beam search seeded with a parent window. |
| `demos/vecbench_join.cpp`, `run_vb.sh` | The filtered join on VecBench's own equality-filter workload (8 methods on one HNSW graph). |
| `demos/hybrid_hnsw.h`, `demos/twohop_x.h` | HNSW search primitives: greedy descent, plus base-layer BEAM, ONE_HOP and ACORN-style TWO_HOP search. |
| `demos/akruskal.h`, `demos/foundation_amst.h`, `demos/mst_construct.h` | Window orders (join trees): Kruskal MST, attribute-aware Kruskal, and the label-aware approximate MST (AMST). |
| `demos/vbase_search.h` | VBASE relaxed-monotonicity filtered top-k. |
| `demos/acorn_gamma.cpp` | ACORN-γ baseline on the real `faiss::IndexACORNFlat`. |
| [`explore/`](explore/) | New filtered-join methods, each tested against the baselines **in the same process**. |
| `explore/filters.h` | **The join predicate, defined once.** A filter is a struct with `static bool pass(int x_attr, int y_attr)`; ground truth, graph search, exact scans and plans all derive from it. Ships `eq` and `neq`. |
| `explore/explore_join.cpp` | The exploration driver: every method below, run with `EX_FILTER=<name>`. |
| `explore/blockjoin.h` | Batched exact join: probes grouped by passing set, MKL `sgemm` plus per-probe top-k heaps. |
| `explore/gvj.h` | **GVJ, the Graph-Voronoi Join** (see below). |
| `explore/fkruskal.h` | Filter-aware Kruskal: the edge penalty is the Jaccard distance between the endpoints' passing sets. |
| `explore/run_*.sh` | One runner per study (see [Reproducing](#reproducing)). |
| [`plots/`](plots/) | One folder per study: logs, figures and the plot script that regenerates them. See [`plots/README.md`](plots/README.md). |
| `faiss/`, `benchs/`, `c_api/`, `tests/`, … | Upstream ACORN/FAISS, unchanged. |
| `hnswlib/` | Vendored hnswlib, unchanged. |

---

## Methods

All graph methods share one plain HNSW graph over Y (M = 32, efConstruction = 200).

| family | method (name in logs) | idea |
|---|---|---|
| independent queries | `fresh_beam`, `hnsw_post`, `acorn1` | One filtered HNSW query per probe: beam search with in-walk filtering, post-filtering, or ACORN-1 two-hop expansion. |
| | ACORN-γ | ACORN's own predicate-agnostic dense graph (faiss). |
| | `vbase` | VBASE relaxed-monotonicity iterator. |
| SimJoin reuse | `sj_beam`, `kruskal_*` | Process probes in Kruskal-MST order and seed each probe's base-layer search with its parent's result window, plus a fresh descent entry. |
| our seed rules | `combo` | Seeds = the windows of the last 3 ancestors, plus the level-0 neighbours of the parent's 10 farthest results. |
| | `step3` / `combo_step3` | Seeds = the windows of every tree node within 3 steps (capped ball), plus the same pre-expansion. |
| | `amst_*` | The same rules on the label-aware AMST order instead of Kruskal. |
| exact | `bexact`, `jp_t<work>` | Batched exact join: probes sharing a passing set are scored with one GEMM. `jp` plans per passing set, choosing exact below a work threshold and a graph search above it. |
| **novel** | **`gvj`, `gvjL`** | **Graph-Voronoi Join**, below. |

### GVJ: Graph-Voronoi Join (`explore/gvj.h`)

GVJ reuses work *across probes* by sharing an index-free partition instead of
parent windows:

1. **One shared partition of all of Y, built with zero distance computations.**
   A multi-source BFS starts from HNSW upper-layer nodes and runs over the level-0
   links. Each node joins the cell of the first seed that reaches it. Nodes the
   BFS cannot reach are assigned through their out-links (on GloVe that was 40% of
   nodes), and any leftovers are assigned by GEMM to the nearest cell mean.
2. **Per passing set, restrict the partition** by counting sort over that set's
   rows. No distances are computed.
3. **Probe the cells.** A probe-major GEMM against the cell means picks `nprobe`
   cells per probe. Then a cell-major scan gathers each cell once and scores it
   with one GEMM for every probe that chose it.
4. **Plan rule.** Small passing sets (≤ 20,000 rows) use the batched exact join.
   Cells are built only when the large-set work is at least 100 × |Y|, so a few
   probes never pay for the build.

The `gvjL` variant adds one graph-local Lloyd step to tighten the cells.

---

## Key results

The workload is VecBench's equality filter (`y.attr == x.attr`) with k = 100,
single-threaded, best of 3 repetitions in one process. Selectivity ranges from
0.01% to 24% (median 2.8%). The probes are 10,000 base points, each filtered on its
own label; |Y| is 1M for SIFT and GIST and 1.19M for GloVe.

Each cell is recall @ ms per probe.

| method | SIFT | GloVe | GIST |
|---|---|---|---|
| combo, ef = 1024 | 0.927 @ 7.94 | 0.668 @ 6.21 | 0.891 @ 11.6 |
| AMST step-3, ef = 1024 | 0.939 @ 8.13 | 0.786 @ 7.21 | 0.915 @ 12.4 |
| batched exact (`jp_t300000`) | 1.000 @ 0.185 | 1.000 @ 0.311 | 1.000 @ 1.07 |
| **GVJ** | **0.9975 @ 0.122** | 0.984 @ 0.303 | 0.9955 @ 0.77 |
| **GVJ-L** | 0.9956 @ 0.137 | 0.992 @ 0.313 | **0.992 @ 0.57** |

- **GVJ is 20–85× faster than combo and more accurate.** On SIFT and GIST it also
  beats the exact join at ≥ 0.99 recall; on GloVe it only ties. See
  `plots/explore_gvj/fig_GVJ.png`.
- **On VecBench's E2E query sets (~100 probes), the plan rule falls back to exact**,
  which is the right choice there: no graph method or VBASE beats the exact join.
- **Under `y.attr != x.attr`, nothing beats a fresh filtered beam search.** About 91%
  of Y passes, so the passing sets are nearly the whole base. Parent windows contain
  only 0.4–15% of a child's answer. At a fixed ef, the beam costs about ef × degree
  whatever the seeds; even oracle seeds give the same distance count. Our seed rules
  therefore tie with `fresh_beam`, and VBASE leads at mid recall on GIST. See
  `plots/explore_neq2/` (diagnostics in `diag/`) and `plots/explore_treesweep/`.
- **SIFT1M filtered study** (fixed selectivity of 5, 10 and 20%): see
  [`demos/SIMJOIN.md`](demos/SIMJOIN.md) and `plots/filtered_join/`. In brief,
  ACORN-γ beats post-filtering below ~10–20% selectivity, and SimJoin reuse gives
  1.00–1.22× at matched recall, growing with |X|.

---

## Reproducing

### Build

```bash
# FAISS / ACORN (needed only for ACORN-γ and the original ACORN demos)
cmake -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=ON \
      -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -B build
make -C build -j faiss
make -C build simjoin vecbench_join acorn_gamma      # demos/

# explore/ (header-only hnswlib + Intel MKL)
g++ -O3 -march=native -std=c++17 -I. -I/usr/include/mkl -fopenmp \
    -o explore/explore_join9 explore/explore_join.cpp -lmkl_rt
```

`explore_join` calls `mkl_set_threading_layer(MKL_THREADING_GNU)` itself. Without
that call, linking `-lmkl_rt` with `-fopenmp` returned wrong multi-threaded GEMM
results on GIST.

### Run

```bash
# Usage: [EX_FILTER=eq|neq] explore_join <dataset_dir> <k> <tag> [comma,methods]
EX_FILTER=eq EX_REPS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./explore/explore_join9 /path/to/vb_sift/subset 100 s_sift "combo,jp_t300000,gvj,gvjL"
```

| study | runner | output |
|---|---|---|
| GVJ vs combo, exact and VBASE (eq) | `explore/run_gvj.sh` | `plots/explore_gvj/` |
| our seed rules under ≠ | `explore/run_neq_ours.sh` | `plots/explore_neq2/` |
| join-tree sweep (Kruskal, akr, AMST, fak) | `explore/run_treesweep.sh [eq\|neq]` | `plots/explore_treesweep/` |
| seed-rule phases 1–3 | `explore/run_phase{1,2,3}.sh` | `plots/explore_phase{1,2,3}/` |
| VecBench, 8 methods | `run_vb.sh` (`EXP=query\|subset`) | `plots/vb/`, `plots/vb_subset/` |
| SIFT1M filtered study | `demos/run_simjoin_filtered.sh` | `plots/filtered_join/` |

Each run prints machine-readable rows: `PLOT,<tag>,<method>,<ef>,<recall>,<ms/probe>`
and `DIST,…,<distances/probe>`. In GVJ rows the `ef` column holds `nprobe`. To
regenerate a figure:

```bash
python3 -m venv venv && venv/bin/pip install matplotlib numpy
venv/bin/python plots/explore_gvj/plot_study.py GVJ    # writes fig_GVJ.png
```

Ground truth is computed from the filter itself (sgemm, then an exact re-rank) and
cached as `gt_cache/gt100_<filter>_nx<nx>.ivecs`. For `eq` it reproduces
VecBench's shipped ground truth exactly.

### Data

The datasets are not in the repository. The `vb_<dataset>/` directories (base
vectors, per-row attributes, the E2E query set, and a `subset/` of 10,000 probes)
are converted from VecBench's own files by `dataset/make_vb_native.py` and
`dataset/make_vb_subset.py`, which live in the parent workspace. The SIFT1M study
uses `dataset/sift/` with `attr_{5,10,20}` attribute files.

### Timing hygiene

- Compare methods **only within one process** with nothing else running. Separate
  processes on the same machine varied by up to 1.4×.
- Recall is deterministic (fixed hnswlib seed), so it is the cross-check: if recall
  is identical across two runs but timing differs, the difference is machine noise.
- Never time a run while another process is computing ground truth.

### Superseded data kept for provenance

- `plots/explore_neq/` holds the first ≠ runs. Its timings came from separate
  processes and are superseded by `explore_neq2/`. `bad_gist_gt/` was computed
  with a broken GIST ground truth.
- `plots/explore_gvj/v1_no_planrule/` holds the q-set logs from before GVJ's plan
  rule existed.
- `plots/archive/` uses a disjoint 50k X/Y split, a superseded methodology.

---

## Original ACORN README

ACORN is an index for state-of-the-art search over vector embeddings and structured
data (SIGMOD '24): [**ACORN: Performant and Predicate-Agnostic Search Over Vector
Embeddings and Structured Data**](https://dl.acm.org/doi/10.1145/3654923). It is
built on [**The FAISS Library**](https://github.com/facebookresearch/faiss) in C++.

### Installation
```
cmake -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -B build
make -C build -j faiss
```

### Example usage
1) Initialize the index
```
d=128;
M=32;
gamma=12;
M_beta=32;

// ACORN-gamma
faiss::IndexACORNFlat acorn_gamma(d, M, gamma, M_beta);

// ACORN-1
faiss::IndexACORNFlat acorn_1(d, M, 1, M*2);
```
2) Construct the index
```
size_t nb, d2;
std::string filename = // your fvec file
float* xb = fvecs_read(filename.c_str(), &d2, &nb);
assert(d == d2 || !"dataset dimension is not as expected");
acorn_gamma.add(nb, xb);
```
3) Search the index
```
// ... load nq queries, xb
// ... load attribute filters as array aq

std::vector<faiss::idx_t> nns2(k * nq);
std::vector<float> dis2(k * nq);

// create filter_ids_map to specify the passing entities for each predicate
std::vector<char> filter_ids_map(nq * N);
for (int xq = 0; xq < nq; xq++) {
    for (int xb = 0; xb < N; xb++) {
        filter_ids_map[xq * N + xb] = (bool) (metadata[xb] == aq[xq]);
    }
}

// perform efficient hybrid search
acorn_gamma.search(nq, xq, k, dis2.data(), nns2.data(), filter_ids_map.data());
```
