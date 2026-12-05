# SimJoin window reuse on an ACORN-γ graph, swept over selectivity

**Status: set up and ready to run. All 16 configs pending.**

Three performance bugs were found and fixed after the first partial sweep; the
logs it produced are archived in `logs_stale_preopt/` because their *latencies*
were measured with the slow code (their recalls are unaffected and were verified
bit-identical). Start from an empty `logs/`.

Per-point predicates — every probe `x` carries a label and joins against
`{ y ∈ Y : attr[y] == label(x) }`, k=10, SIFT1M. Two cases only: query × SIFT and
SIFT × SIFT.

| parameter | value |
|---|---|
| selectivity | 50 / 20 / 10 / 5 / 1 / 0.5 / 0.2 / 0.1 % (nclass = 2/5/10/20/100/200/500/1000) |
| γ | `min(1/selectivity, 64)` — capped, see below |
| δ | `min(efC, 1/selectivity)` = `min(40, nclass)` |
| M / efC | 32 / 40 |
| probes | query × SIFT: all 10,000 queries. SIFT × SIFT: 20,000 even-stride probes |
| recall sample | 1,000 probes against exact brute-force GT (cached) |

## Six methods

| method | graph | filter | order |
|---|---|---|---|
| `hnsw_post` | plain HNSW | post-filter | — (fresh query per probe) |
| `kruskal_post` | plain HNSW | post-filter | offline Kruskal |
| `mst_post` | plain HNSW | post-filter | incremental label-aware MST |
| `acorn_gamma` | ACORN-γ | two-hop | — (fresh query per probe) |
| `kruskal_acorn_gamma` | ACORN-γ | two-hop | offline Kruskal |
| `mst_acorn_gamma` | ACORN-γ | two-hop | incremental label-aware MST |

## Run it

Everything is built and every prerequisite is cached. From `ACORN/`:

```bash
make -C build simjoin_acorn_mst          # already built; rebuild if you edit
./demos/run_acorn_mst_sweep.sh           # all 16 configs, resumable
```

The script skips any config whose log already ends in `Done`, so Ctrl-C and
restart is safe. Or run them individually — the argument order is
`simjoin_acorn_mst <nq_eval> <M> <k> <self> <nclass> <Xcap> <efC>`:

```bash
export OMP_NUM_THREADS=16     # ground truth only; every timed search is 1 thread
cd /home/zjc/theta/ACORN
mkdir -p plots/acorn_mst/logs
B=./build/demos/simjoin_acorn_mst
L=plots/acorn_mst/logs

# query x SIFT   (X = all 10,000 SIFT queries)          [c2..c200 already done]
$B 1000 32 10 0    2 0 40 > $L/join_c2.log    2>&1
$B 1000 32 10 0    5 0 40 > $L/join_c5.log    2>&1
$B 1000 32 10 0   10 0 40 > $L/join_c10.log   2>&1
$B 1000 32 10 0   20 0 40 > $L/join_c20.log   2>&1
$B 1000 32 10 0  100 0 40 > $L/join_c100.log  2>&1
$B 1000 32 10 0  200 0 40 > $L/join_c200.log  2>&1
$B 1000 32 10 0  500 0 40 > $L/join_c500.log  2>&1
$B 1000 32 10 0 1000 0 40 > $L/join_c1000.log 2>&1

# SIFT x SIFT    (X = 20,000 even-stride probes from the base)
$B 1000 32 10 1    2 20000 40 > $L/self_c2.log    2>&1
$B 1000 32 10 1    5 20000 40 > $L/self_c5.log    2>&1
$B 1000 32 10 1   10 20000 40 > $L/self_c10.log   2>&1
$B 1000 32 10 1   20 20000 40 > $L/self_c20.log   2>&1
$B 1000 32 10 1  100 20000 40 > $L/self_c100.log  2>&1
$B 1000 32 10 1  200 20000 40 > $L/self_c200.log  2>&1
$B 1000 32 10 1  500 20000 40 > $L/self_c500.log  2>&1
$B 1000 32 10 1 1000 20000 40 > $L/self_c1000.log 2>&1

# merge (the sweep script does this for you)
grep -h '^PLOT' $L/*.log | sort > $L/all_plots.csv
grep -h '^MSTQ' $L/*.log | sort > $L/mst_quality.csv
```

Then the figures:

```bash
venv/bin/python plots/acorn_mst/plot.py
```

## Performance notes (three fixes, all verified recall-neutral)

The first partial sweep was much slower than it should have been:

| cause | effect | fix |
|---|---|---|
| ACORN graph cached under a key containing `nclass` | the *same* γ=64 graph rebuilt once per selectivity — **1416 s of 1899 s** in `join_c200` | key the cache on γ alone (valid: ACORN's construction never reads the attributes) |
| HNSW Y index rebuilt every config | 53.5 s × 16 ≈ 14 min | cached via `saveIndex`/`loadIndex` → **0.3 s** |
| hand-rolled scalar distance in `acorn_search.h` | port ran **1.46×** slower than faiss's own search on the identical graph | use `faiss::fvec_L2sqr`; a scalar `s += t*t` cannot auto-vectorise (serial reduction, and float add is not associative without `-ffast-math`) |
| `MinimaxHeap::push` rescanning all n slots for the max | the residual gap | local `Frontier` with an O(1) reject (`v >= max`), mirroring faiss's `v >= dis[0]`; kept in `acorn_search.h` so the published ACORN-1 latencies in `../filtered_join/` are undisturbed |

Result: the port now runs at **1.02–1.08× of faiss-native** (was 1.46–1.56×), and
per-config startup dropped from ~54 s — or up to ~24 min for a low-selectivity
config — to **~0.5 s**. Verified after every change: port-vs-faiss top-10 overlap
still 0.995 (ef=32) / 1.000 (ef=128), and per-config recalls bit-identical.

## Cost warning

Post-filtering's ef grid scales as `k/selectivity` (it cannot return k passers
below that), so **`c500` and `c1000` are by far the most expensive** — at 0.1%
the grid reaches ef = 40,000. The `self_*` runs cost roughly 2× their `join_*`
counterparts (20,000 probes vs 10,000). If you want a cheaper pass, fix the grid:

```bash
SIMJOIN_EFS_POST=512,2048,8192 ./demos/run_acorn_mst_sweep.sh
```
Post-filtering then cannot reach k=10 passers below ~0.2% selectivity, which is
itself an informative result — but it is a floor imposed by the grid, not by the
method, so label it as such.

Run them one at a time. These are single-threaded latency measurements; two
concurrent runs inflate both by ~1.6×.

## The γ cap (a deviation from γ = 1/selectivity)

`GAMMA_CAP = 64` in `../../demos/simjoin_acorn_mst.cpp`. The original ACORN
imposes **no maximum on γ** — it is an unclamped `int`, and the only γ-involving
check is `M_beta > 2*M*gamma`, which bounds M_β, not γ. But γ drives
`efConstruction = M*gamma` and a level-0 construction result cap of `2*M*gamma`,
so build cost grows superlinearly: measured **γ=20 → 268 s, γ=100 → 2105 s**
(~γ^1.28), putting γ=1000 near 11 h for one index and ~17 h for the set.

Because ACORN's construction never reads the attributes (`shrink_neighbor_list`
takes `q_attr` and ignores it — verified in the source), the graph depends only
on (vectors, M, γ, M_β), so **one γ=64 graph serves all four capped
selectivities** and the cache is keyed by γ alone.

**Read the ≤1% points as γ-starved.** From the completed runs, ACORN-γ holds
≥0.988 recall while γ tracks 1/selectivity, then falls to 0.892 at 1% (γ should
be 100) and 0.678 at 0.5% (γ should be 200). Raise `GAMMA_CAP` and rebuild to
lift the cap; γ=100 is already cached, so raising it to 100 costs nothing for the
1% point.

## Prerequisites (all present)

- Attributes for all eight selectivities, base + query, in
  `dataset/sift/attr_{2,5,10,20,100,200,500,1000}/`, regenerable with
  `dataset/make_attrs.py` (fixed seed).
- ACORN graphs cached in `dataset/sift/acorn_cache/`, keyed by γ:
  γ = 1, 2, 5, 10, 20, 64, 100 (~6.4 GB).
- Exact per-point-predicate ground truth cached in `dataset/sift/gt_cache/`
  as it is computed.

## Two things to know about the implementation

1. **The MST is grown during hnswlib's construction, not ACORN-γ's.** faiss's
   ACORN segfaults on incremental `add` (one-shot `add(n,x)` works; `add(1,x)` in
   a loop crashes), so it cannot be interleaved with ACORN-γ construction without
   patching faiss. The rule only reads "approximate nearest neighbours among the
   already-inserted prefix", so the source graph changes the candidate set
   slightly and nothing else; the resulting order is then applied to the ACORN-γ
   search.
2. **Window sliding on ACORN-γ is `../../demos/acorn_search.h`, not faiss.**
   faiss keeps `hybrid_search_from_candidates` private, so the traversal is
   reimplemented over ACORN's public graph members. With an empty seed set it
   reproduces faiss's own search: **top-10 overlap 0.995 at ef=32, 1.000 at
   ef=128**. faiss is unmodified.
