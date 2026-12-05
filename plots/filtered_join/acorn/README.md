# Filtered k-join — strategy (2): ACORN in-search filter

Three curves here: **ACORN-1** (`acorn`) and **SimJoin + ACORN-1**
(`simjoin_acorn`), both on the shared hnswlib graph, and **ACORN-γ**
(`acorn_gamma`) on its own purpose-built faiss graph.

Top-k join of each `x ∈ X` against `{ y ∈ Y : attr[y] == 1 }`, filtering **during**
the graph walk with ACORN's two-hop search (`../../../demos/hybrid_hnsw.h`,
`SearchMode::TWO_HOP`): only filter-passing nodes ever enter the result queue, and
the walk bridges through filtered-out nodes by scanning neighbours-of-neighbours,
so it returns the top-`k` passing directly.

`recall_latency_join.png` — X = all 10,000 SIFT queries, Y = 1M base.
`recall_latency_self.png` — X = 50,000 even-stride probes from the
base, Y = the same 1M base.
Each is 2 (k) × 3 (selectivity) panels. Source: `../../../demos/simjoin.cpp`
(`FilterMode::ACORN`), driven by `../../../demos/run_simjoin_filtered.sh`.
SIFT1M, M=32, single-threaded, `nq_eval=1000`, recall deterministic.

## The two ACORNs, and why both are here

**ACORN-1** (`acorn`) is ACORN's *search* — two-hop expansion, the 2·M
`num_found` cap, faiss's bounded `MinimaxHeap` with the `count_below(d0) ≥ ef`
stop — run over the **same vanilla M=32 HNSW graph** the post-filter baseline
uses. It is a hand port of
`../../../faiss/impl/ACORN.cpp::hybrid_search_from_candidates` with `gamma == 1`,
checked line by line against that file including the `keep_expanding` semantics
(see the note in `hybrid_hnsw.h`). Sharing one graph with post-filtering is what
makes those two a controlled comparison of *search strategies* — and the next
section shows the port is if anything a stronger ACORN-1 than faiss's own.

**ACORN-γ** (`acorn_gamma`) is the real `faiss::IndexACORNFlat` — no port — on
its **own** graph: M·γ neighbours per upper level, a level-0 list of
M_β + 1.5·M built with neighbour-of-neighbour pruning rather than HNSW's RNG
heuristic, `efConstruction = M·γ`. γ follows the paper's rule γ ≈ 1/selectivity
(5 / 10 / 20 here) and M_β = M = 32, the upstream ACORN README's own reference
settings. It cannot share the graph — the graph *is* its contribution — so it is
a baseline only, and its own binary (`../../../demos/acorn_gamma.cpp`).

**Keeping both is the point.** ACORN-1 isolates the search strategy; ACORN-γ
shows what ACORN actually delivers when it also owns the index. The gap between
them turns out to be most of ACORN's value.

## Is ACORN-1's poor showing an artefact of the port? No — measured.

The `acorn` curve is the **hnswlib port**, so ACORN-1 vs ACORN-γ changes two
things at once (implementation *and* graph). That confound was tested directly by
running faiss's own ACORN-1 — `IndexACORNFlat(d, M, 1, metadata, M*2)`, the
upstream README's exact ACORN-1 recipe — through the same harness
(`../logs/verify/serial_faiss_acorn1_join_k10_sel20.log`).

query × base, k=10, 20% selectivity, all uncontended and single-threaded:

| ef | port ACORN-1 recall / ms | faiss-native ACORN-1 recall / ms | ACORN-γ recall / ms |
|----|--------------------------|----------------------------------|---------------------|
| 32 | 0.8453 / 0.251 | 0.7955 / 0.462 | **0.8791 / 0.242** |
| 64 | 0.9252 / 0.470 | 0.8986 / 0.902 | **0.9521 / 0.430** |
| 128 | 0.9674 / 0.928 | 0.9553 / 1.798 | **0.9831 / 0.767** |
| 256 | 0.9861 / 2.016 | 0.9841 / 3.641 | **0.9948 / 1.396** |
| 512 | 0.9937 / 4.323 | 0.9949 / 7.306 | **0.9988 / 2.580** |

**faiss's own ACORN-1 is worse than the port on both axes** — lower recall at four
of five ef, and 1.7–1.9× slower throughout. So the port is a *generous* ACORN-1,
not a handicapped one, and "ACORN-1 loses to post-filtering" is a property of γ=1,
not of the port. It also means the port can keep being used for the shared-graph
comparison in good conscience.

The 1.7–1.9× is real work, not faiss API overhead: fitting ms/pt = a + b·ef gives
per-query intercepts of only −12 µs (faiss ACORN-1) and −97 µs (port), while the
*slopes* differ 14.28 vs 8.54 µs per unit ef. That 1.67× tracks the level-0 degree
almost exactly (112 vs 64 slots).

## Why γ helps: it is the upper levels, not the base layer

From `ACORN::set_default_probas`, the degree budget is
`level == 0 ? M_beta + 1.5*M : M * gamma` — so **γ multiplies only the levels
above 0**:

| graph | level 0 | levels ≥ 1 | pruning |
|---|---|---|---|
| hnswlib HNSW (the port's graph) | 2M = **64** | M = 32 | RNG heuristic |
| faiss ACORN-1 (M_β = 2M) | M_β+1.5M = **112** | M·1 = 32 | neighbour-of-neighbour |
| faiss ACORN-γ (M_β = M) | M_β+1.5M = **80** | M·γ = **160 / 320 / 640** | neighbour-of-neighbour |

ACORN-γ's base layer is *sparser* than ACORN-1's (80 vs 112) and it still wins by
2.2–5.6×. Its whole advantage therefore comes from the dense upper levels, which
is where faiss's filter-aware descent (`hybrid_greedy_update_nearest`, used by
`ACORN::hybrid_search` at every level ≥ 1) does its work: with M·γ neighbours per
level it can steer the descent into the filter-passing region and drop the
base-layer search there, instead of landing at the global nearest point and
having to two-hop its way out. The port uses plain `greedyDescend` — a fourth
difference, and one that only matters if the upper levels are dense enough to
steer through, which on a vanilla HNSW they are not.

So the three-line answer to "why is ACORN-1 poor": at γ=1 the graph is not dense
enough above level 0 for a filter-aware descent to help, two-hop bridging on an
RNG-pruned base layer is scanning ~M× more nodes for little gain, and the denser
level-0 list faiss gives ACORN-1 costs 1.7× per step without buying recall.

## Result: ACORN-γ is 2.2–5.6× faster than ACORN-1 at iso-recall

In every one of the twelve configs. Latency to reach recall 0.99 (ms/pt):

| case | k | 20% | 10% | 5% |
|---|---|---|---|---|
| query×base | 10 | 4.56 → **1.77** | 3.87 → **1.44** | (not reached) → **1.57** |
| query×base | 100 | 7.51 → **3.04** | 6.79 → **2.98** | 18.42 → **3.29** |
| self | 10 | 2.75 → **1.16** | 2.69 → **1.23** | (not reached) → **1.44** |
| self | 100 | 6.20 → **2.54** | 6.07 → **2.39** | 13.96 → **2.77** |

That gap is the cost of running ACORN's search on a graph that was not built for
it, and it is large enough to reverse this study's earlier headline: against
post-filtering, ACORN-1 loses everywhere, while **ACORN-γ wins below ~10–20%
selectivity** (full table in `../README.md`).

## ACORN-1 vs. post-filtering

ACORN-1 is **more `ef`-efficient and less `ef`-sensitive** than post-filtering — its
queue is filled with passers rather than discarded afterwards, so it is already at
recall 0.85–0.92 at the narrowest `ef` on the grid, where post-filtering is still
at 0.26–0.63. It reaches recall 0.99 at a consistently **smaller** `ef`:

| k | sel | ACORN ef for 0.99 | post-filter ef for 0.99 |
|---|-----|-------------------|-------------------------|
| 10 | 20% | ~365 | ~530 |
| 10 | 10% | ~375 | ~770 |
| 100 | 20% | ~580 | ~1500 |
| 100 | 10% | ~640 | ~2000 |
| 100 | 5%  | ~1830 | ~3760 |

**But each unit of `ef` costs far more**, so on wall-clock time post-filtering
beats ACORN-1 in every config tested (2–4× at iso-recall). Two hops scan ~M× more
neighbours per expansion, and the `MinimaxHeap` push/pop/`count_below` are O(ef)
linear scans (faithful to faiss), so ACORN-1's cost grows roughly quadratically in
`ef` — visible as the 6.2 → 17.8 ms/pt jump between ef=1024 and ef=2048 at k=100.
ACORN-γ pays the same per-`ef` price but needs far less `ef`, which is how it
wins.

## SimJoin reuse on top of ACORN-1

Reuse gives ACORN-1 a **recall lift at every single `ef`**, and the lift grows as
selectivity falls. At k=100, 5% selectivity (self-join):

| ef | 128 | 256 | 512 | 1024 | 2048 |
|----|-----|-----|-----|------|------|
| ACORN-1 | 0.8813 | 0.9448 | 0.9747 | 0.9870 | 0.9909 |
| SimJoin + ACORN-1 | **0.9000** | **0.9535** | **0.9791** | **0.9899** | **0.9935** |

The same pattern holds for query × base (0.8766→0.8927, … 0.9907→0.9930). Because
the ACORN curve is very steep near the top, that small recall gain is a large
*iso-recall* saving: 13.96 → 6.80 ms/pt to reach recall 0.99 at k=100 / 5%
self-join, i.e. **~2×**, against a like-for-like matched-`ef` speedup of only 1.04×.

The mechanism is specific and worth keeping: at low selectivity the scarce
resource for a two-hop search is *filter-passing nodes near the query*, and that
is exactly what a parent's window is — `k` already-passing, already-near seeds.
So window reuse helps ACORN-1 most precisely where ACORN-1 is weakest.
Post-filtering gets no such benefit (its beam is predicate-agnostic, so the
parent's passers are just `k` more ordinary candidates).

**Untested, and the obvious next experiment:** ACORN-γ's denser graph supplies
passing neighbours *by construction* — relieving the same scarcity. So SimJoin's
lift and ACORN-γ may be substitutes rather than complements. Testing it needs a
seeded entry point into `faiss::ACORN`, which is `.cpp`-private
(`hybrid_search_from_candidates`); adding one was deliberately skipped to keep
the reference implementation provably unmodified.

Matched-`ef` speedups (geometric mean over the ef grid):

| case | k=10, 20/10/5% | k=100, 20/10/5% |
|------|----------------|-----------------|
| query × base | 1.04× / 1.05× / 1.08× | 1.03× / 1.04× / 1.04× |
| self-join    | 1.08× / 1.09× / 1.12× | 1.06× / 1.05× / 1.04× |

## Fixed since the 20k version of this page

- The old page reported "SimJoin reuse collapses at low ef (ef128 → 0.67)". That
  was the **skip-descent seeding bug** in `filtered_slide`, not a property of
  reuse: the reuse search was seeded with the parent window *only*. It now always
  also seeds a `greedyDescend` entry, and reuse never loses recall at any ef.
- The old page predicted "ACORN's edge widens as selectivity drops (post's
  required ef blows up, ACORN's does not)". Half right: post's required `ef` does
  blow up and ACORN's does not — but post's `ef` is so much cheaper that ACORN
  still loses on time at every selectivity down to 5%.
