# SimJoin and ACORN-1 in this repo — workflow and audit

Written 2026-12-03. Every line number below was checked against the source on that date.
Links are relative to `demos/` and open at the line in VS Code.

---

## Summary

**SimJoin.** The workflow is implemented as described and the pieces are individually correct:
the Kruskal order is within 0.004% of the exact Euclidean MST, and the parent's window really
does warm-start the search. It underperforms the paper for three reasons, one of which is a
code choice you can change:

1. **Every reuse search also runs a fresh top-down descent** ([simjoin_core.h:117-118](simjoin_core.h#L117-L118)).
   Sliding is meant to *replace* the search; here it only adds seeds to one. Removing the
   descent cut distance computations by 32% at ef=16 on the 1M self-join, with no recall loss
   at ef ≥ 64.
2. **The window handed to a child is only the parent's top-k** (k ids), while the beam is ef wide.
   When ef ≫ k, ten seeds barely shorten a 256-wide search.
3. **In every VecBench run the MST parent is farther away than the top-k radius**, so its
   window barely overlaps the child's. Sliding cannot help there no matter how it is coded.

**ACORN-1.** The method labelled `acorn1` in every plot is **my reimplementation, not faiss's
ACORN-1**. Its level-0 two-hop loop follows ACORN-1's line by line, with three minor deviations.
But it runs on an **hnswlib graph** with a **plain, filter-unaware descent**. Real ACORN-1 has its
own graph construction and a filter-aware descent. Those two differences, not the search loop,
are the likely reason it trails the paper.

`acorn_gamma` is different: that one *does* use faiss's own ACORN graph, with a faithful port of
ACORN's search.

---

## Part 1 — SimJoin

### 1.1 Core workflow

```
build HNSW graph over Y                                   (cached by prebuild.cpp)
order, parent = Kruskal MST over X ∪ {y0}, BFS from y0     build_window_order
for x in order:
    seeds  = window[parent(x)]          # the parent's result: k ids
    window[x] = filtered_slide(x, seeds)
         └─ seeds + fresh descent → base-layer search (two-hop or beam+post-filter) → top-k
```

Step by step:

| # | Step | Where |
|---|---|---|
| 0 | HNSW over Y, built once and cached | [prebuild.cpp](prebuild.cpp) |
| 1 | **Candidate edges** = level-0 adjacency of X's own HNSW graph | [simjoin_core.h:233-247](simjoin_core.h#L233-L247) |
| 2 | **Star edges** from every x to the entry point y0, so the graph is always connected | [simjoin_core.h:248-253](simjoin_core.h#L248-L253) |
| 3 | **Kruskal**: sort edges by length, union-find | [simjoin_core.h:255-269](simjoin_core.h#L255-L269) |
| 4 | **BFS from y0** produces `order` (parents first) and `parent[x]` | [simjoin_core.h:271-290](simjoin_core.h#L271-L290) |
| 5 | **Join loop**: walk `order`, take the parent's window as seeds | [vecbench_join.cpp:403-410](vecbench_join.cpp#L403-L410), [simjoin_acorn_mst.cpp:444-450](simjoin_acorn_mst.cpp#L444-L450) |
| 6 | **`filtered_slide`**: append a descent entry to the seeds | [simjoin_core.h:117-118](simjoin_core.h#L117-L118) |
| 6a | — two-hop mode: `searchBaseLayer(TWO_HOP)`, keep top-k | [simjoin_core.h:119-122](simjoin_core.h#L119-L122) |
| 6b | — post-filter mode: unfiltered beam, then keep the k nearest passers | [simjoin_core.h:124-140](simjoin_core.h#L124-L140) |
| 7 | The k ids returned become this probe's window, i.e. its children's seeds | same loop as step 5 |

A probe with no parent calls `filtered_fresh` ([simjoin_core.h:146-157](simjoin_core.h#L146-L157)), which is
`filtered_slide` with empty seeds. That is also exactly the no-reuse baseline.

The original unfiltered join paths in [simjoin.cpp](simjoin.cpp) use the same pattern:
`join_slide` ([:194](simjoin.cpp#L194)), `kjoin_slide` ([:426](simjoin.cpp#L426)), and the ε-window BFS
`expand_window` ([:119](simjoin.cpp#L119)).

### 1.2 Why it underperforms the paper

#### Finding 1 — the forced descent (a code choice)

```cpp
// simjoin_core.h:117-118
std::vector<tableint> s = seeds;
s.push_back(hybrid::greedyDescend(index, query));   // always, even with a good parent window
```

The same line is in [simjoin.cpp:208](simjoin.cpp#L208) and [simjoin.cpp:437](simjoin.cpp#L437). The rule is documented as deliberate
at [simjoin.cpp:42-49](simjoin.cpp#L42-L49): seeding from the parent alone reportedly collapsed recall to 0.44–0.48.

Measured on the unfiltered SIFT 1M × 1M self-join, k=10, same graph, same process per ef:

| ef | variant | recall | ms/probe | dist/probe |
|---|---|---|---|---|
| 16 | no reuse | 0.9737 | 0.0383 | 649.6 |
| 16 | SimJoin, shipped (with descent) | 0.9728 | 0.0267 | 600.5 |
| 16 | **SimJoin, descent skipped** | 0.9723 | **0.0253** | **440.6** |
| 64 | no reuse | 0.9970 | 0.1136 | 1713.5 |
| 64 | SimJoin, shipped | 0.9968 | 0.0891 | 1691.9 |
| 64 | **SimJoin, descent skipped** | **0.9973** | **0.0828** | **1532.3** |
| 256 | no reuse | 0.9992 | 0.3715 | 5074.6 |
| 256 | SimJoin, shipped | 0.9992 | 0.3046 | 5068.1 |
| 256 | **SimJoin, descent skipped** | 0.9992 | **0.2959** | **4908.5** |

The collapse does not reproduce here: only the MST root (1 of 1,000,000 probes) ever needed a
descent. The skipped-descent variant is [../explore/pure_join.cpp:173-197](../explore/pure_join.cpp#L173-L197).
Data: `plots/pure_join/pure_self_k10_full.log`; figure: `plots/pure_join/pure_join_k10_nd.png`.

With the descent skipped, SimJoin beats VBASE at matched recall by **1.72×** latency at ≈0.997
and **1.79×** at ≈0.999.

#### Finding 2 — the window is only k ids

`filtered_slide` returns `heapInternalIds(top, k)` ([simjoin_core.h:122](simjoin_core.h#L122)), and the post-filter
path stops at k ([simjoin_core.h:139](simjoin_core.h#L139)). So a child receives k seeds for a beam of width ef.

The beam only starts pruning once its result heap holds ef entries
([hybrid_hnsw.h:290](hybrid_hnsw.h#L290), [hybrid_hnsw.h:303](hybrid_hnsw.h#L303)). Until then every neighbour is admitted
regardless of the seeds. That is standard HNSW behaviour, not a bug, but it means the benefit
of reuse shrinks as ef/k grows. Distance savings of the skipped-descent variant versus no reuse:

| ef | ef / k | distance saving |
|---|---|---|
| 16 | 1.6 | −32.2% |
| 64 | 6.4 | −10.6% |
| 256 | 25.6 | −3.3% |

Handing over the parent's full ef-wide candidate set, rather than its top-k, is the obvious way
to address this. I have not tested it.

#### Finding 3 — the probe sets are too sparse for sliding

A parent's window only overlaps its child's if the parent sits inside the child's top-k ball.
Mean MST parent distance against mean top-k radius:

| configuration | \|X\| | parent dist / top-k radius |
|---|---|---|
| SIFT self-join, X = Y | 1,000,000 | **0.75** — parent inside the ball |
| SIFT query join | 10,000 | 1.06 |
| vb_sift query | 100 | 1.31 |
| vb_sift subset | 10,000 | 1.05 |
| vb_glove query / subset | 99 / 10,000 | 1.17 / 1.00 |
| vb_gist query / subset | 100 / 10,000 | 1.17 / 1.00 |

Every VecBench run sits at ratio ≥ 1.00. This is probably where the earlier 0.44–0.48 collapse
came from, and it means the filtered VBASE comparisons were all made in a regime where SimJoin's
core mechanism cannot work.

### 1.3 Checked and found correct

- **Kruskal order quality.** On the 10k query set, the shipped order weighs 1.000039× the exact
  Euclidean MST and shares 99.78% of its edges. Kruskal finds 9,978 of the 9,979 exact-MST edges
  that exist in its candidate set; the remaining gap is the HNSW sparsification, not the algorithm.
- **Seeds warm-start the result heap**, not just the frontier: [hybrid_hnsw.h:284-285](hybrid_hnsw.h#L284-L285) (beam),
  [hybrid_hnsw.h:362-363](hybrid_hnsw.h#L362-L363) (two-hop).
- **One minor defect, no measurable effect.** The edge dedup `if (lu >= lv) continue;`
  ([simjoin_core.h:243](simjoin_core.h#L243)) drops edges present only in the high→low direction, 1.64% of
  undirected edges. The comment above it says the opposite. Symmetrising the set produced a
  bit-identical tree.

---

## Part 2 — ACORN-1

### 2.1 Which ACORN each experiment uses

| Method in plots | Graph | Upper-level descent | Level-0 search | Code |
|---|---|---|---|---|
| `acorn1`, `kruskal_acorn1`, `akr_*_acorn1`, `mst_*_acorn1`, `combo`, … | **hnswlib** | **plain** `greedyDescend` | **my** two-hop | [hybrid_hnsw.h:349-423](hybrid_hnsw.h#L349-L423) |
| `acorn_gamma` and its variants | **faiss** `IndexACORNFlat`, M=32, γ=min(1/sel, 64), M_β=32 | port of ACORN's | port of ACORN's | [acorn_search.h](acorn_search.h), built at [prebuild.cpp:130](prebuild.cpp#L130) |
| faiss ACORN-1 itself (γ=1) | — | — | — | **not used by any current experiment** |

So **`acorn1` is my implementation.** A faiss γ=1, M_β=64 graph sits in
`dataset/sift/acorn_cache/` from an earlier session, but no current driver loads it.

### 2.2 How the original ACORN-1 works (faiss)

**Construction** — this is what makes ACORN-1 different from HNSW:

| Property | Original ACORN-1 | Where |
|---|---|---|
| Level-0 degree | **M_β + 1.5·M** (112 for M=32, M_β=64) | [../faiss/impl/ACORN.cpp:167](../faiss/impl/ACORN.cpp#L167) |
| Pruning | keep the M_β nearest **unconditionally**; beyond that, drop a candidate only if it is already a neighbour of a kept neighbour | [../faiss/impl/ACORN.cpp:555](../faiss/impl/ACORN.cpp#L555), [:569](../faiss/impl/ACORN.cpp#L569) (whole function :530-600) |
| efConstruction default | M·γ | [../faiss/impl/ACORN.cpp:129](../faiss/impl/ACORN.cpp#L129) |

**Search** (`ACORN::hybrid_search`, [:1508](../faiss/impl/ACORN.cpp#L1508)):

1. **Filter-aware descent** through the upper levels: `hybrid_greedy_update_nearest`
   ([:1539](../faiss/impl/ACORN.cpp#L1539), function at [:854-966](../faiss/impl/ACORN.cpp#L854)). It moves toward filter-passing nodes
   (`if (dis < d_nearest || !filter_map[nearest])`, [:911](../faiss/impl/ACORN.cpp#L911)) and, for γ=1, also scans
   neighbours-of-neighbours on the upper levels ([:926](../faiss/impl/ACORN.cpp#L926)).
2. Frontier = bounded `MinimaxHeap` of size `ef = max(efSearch, k)` ([:1547](../faiss/impl/ACORN.cpp#L1547), [:1551](../faiss/impl/ACORN.cpp#L1551)).
3. Level-0 loop, `hybrid_search_from_candidates` ([:1194](../faiss/impl/ACORN.cpp#L1194)):
   - pop the nearest; **stop** when `count_below(d0) >= efSearch` ([:1244-1252](../faiss/impl/ACORN.cpp#L1244-L1252))
   - for each neighbour `v1`: count it if it passes, **before** the visited check ([:1290](../faiss/impl/ACORN.cpp#L1290), [:1293](../faiss/impl/ACORN.cpp#L1293))
   - if `v1` passes: mark visited, compute distance, push; at 2M passers found, end the whole expansion ([:1320](../faiss/impl/ACORN.cpp#L1320))
   - **two-hop**: expand `v1`'s neighbours when `(j - begin >= M_β && keep_expanding) || gamma == 1` ([:1327](../faiss/impl/ACORN.cpp#L1327)).
     For ACORN-1 that is every unvisited neighbour, passing or not. Non-passing `v1` is never marked visited.
   - second hop enqueues passers only; at 2M, end **this** second-hop scan ([:1347](../faiss/impl/ACORN.cpp#L1347), [:1354](../faiss/impl/ACORN.cpp#L1354), [:1375](../faiss/impl/ACORN.cpp#L1375))
4. `MinimaxHeap` keeps popped entries' distances so `count_below` counts processed nodes ([:1629-1691](../faiss/impl/ACORN.cpp#L1629)).

### 2.3 My two-hop vs the original, line by line

Mine is [hybrid_hnsw.h:349-423](hybrid_hnsw.h#L349-L423); the original is [ACORN.cpp:1194-1405](../faiss/impl/ACORN.cpp#L1194).

**Matches:**

| Behaviour | Original | Mine |
|---|---|---|
| Bounded frontier, ef = max(efSearch, k) | [:1547](../faiss/impl/ACORN.cpp#L1547), [:1551](../faiss/impl/ACORN.cpp#L1551) | [:355](hybrid_hnsw.h#L355); drivers clamp ef ≥ k |
| Stop at `count_below(d0) >= ef`, counting popped slots | [:1251-1252](../faiss/impl/ACORN.cpp#L1251), [:1682](../faiss/impl/ACORN.cpp#L1682) | [:385](hybrid_hnsw.h#L385), [:124](hybrid_hnsw.h#L124) |
| Cap of 2M passers per expansion | [:1320](../faiss/impl/ACORN.cpp#L1320) `hnsw.M * 2` | [:378](hybrid_hnsw.h#L378) `2 * maxM_` (= 64 for M=32) |
| First hop counts a passer before the visited check | [:1290](../faiss/impl/ACORN.cpp#L1290), [:1293](../faiss/impl/ACORN.cpp#L1293) | [:393](hybrid_hnsw.h#L393), [:396](hybrid_hnsw.h#L396) |
| First-hop passer: visit, push; cap ends the whole expansion | [:1299-1324](../faiss/impl/ACORN.cpp#L1299) | [:399-402](hybrid_hnsw.h#L399) |
| Non-passing `v1` left unvisited and still two-hop expanded (γ=1) | [:1327](../faiss/impl/ACORN.cpp#L1327) | [:404-408](hybrid_hnsw.h#L404) |
| Second hop enqueues passers only | [:1345-1350](../faiss/impl/ACORN.cpp#L1345) | [:411-412](hybrid_hnsw.h#L411) |
| Cap in the second hop ends only that scan | [:1375-1379](../faiss/impl/ACORN.cpp#L1375) | [:418-419](hybrid_hnsw.h#L418) |

**Minor deviations** (each affects at most a node or two per expansion):

| | Original | Mine | Effect |
|---|---|---|---|
| (a) Second-hop cap test | only after an **unvisited** passer is processed ([:1354](../faiss/impl/ACORN.cpp#L1354) `continue` precedes [:1375](../faiss/impl/ACORN.cpp#L1375)) | after **every** passer, visited or not ([:414-419](hybrid_hnsw.h#L414)) | mine may end a second-hop scan one passer earlier |
| (b) Initial candidates into results | all of them, regardless of filter ([:1222-1228](../faiss/impl/ACORN.cpp#L1222), `sel` is null) | passers only ([:362-363](hybrid_hnsw.h#L362)) | mine is stricter; the original's entry is usually a passer anyway |
| (c) `MinimaxHeap::push` when full | decrements `nvalid` even when evicting a popped slot ([:1633-1634](../faiss/impl/ACORN.cpp#L1633)), so it can under-count and stop early | decrements only for a live slot ([:105](hybrid_hnsw.h#L105)) | mine explores slightly more |
| (d) Result heap size | k | ef, trimmed to k at the end | same output |

**Major deviations** — these are what make `acorn1` *not* ACORN-1:

**(e) The upper-level descent is filter-unaware.** `filtered_slide` calls the plain
`greedyDescend` ([simjoin_core.h:118](simjoin_core.h#L118) → [hybrid_hnsw.h:136](hybrid_hnsw.h#L136)). The comment at
[simjoin_core.h:115-116](simjoin_core.h#L115-L116) says this is intentional, so baseline and reuse differ only in seeds.
ACORN-1 instead steers toward passing nodes on the way down. A filter-aware port exists,
`greedyDescendHybrid` ([hybrid_hnsw.h:172](hybrid_hnsw.h#L172)), but **no experiment calls it**. At low selectivity the
plain descent lands at the global nearest point, which is usually not a passer and may be far from
any.

**(f) The graph is hnswlib's, not ACORN's.**

| | hnswlib (what `acorn1` uses) | ACORN-1 |
|---|---|---|
| Level-0 degree | 2M = 64 ([../hnswlib/hnswalg.h:113](../hnswlib/hnswalg.h#L113)) | M_β + 1.5M = 112 (M=32, M_β=64) |
| Pruning | RNG heuristic: drop a candidate closer to a kept neighbour than to the node ([../hnswlib/hnswalg.h:443-471](../hnswlib/hnswalg.h#L443)) | keep the M_β nearest, then drop only neighbours-of-neighbours |

These pull in opposite directions. The RNG heuristic deliberately removes close, "redundant"
neighbours; ACORN keeps them so that a two-hop expansion still covers the neighbourhood after the
filter removes most nodes. Running ACORN's search on an RNG-pruned graph with fewer edges per node
is not what it was designed for.

**Conclusion.** The level-0 loop is a faithful port up to (a)–(c). `acorn1` is nonetheless not
ACORN-1, because of (e) and (f). Those two plausibly explain the gap to the paper and the collapse
on rare labels (recall 0.0085 on classes under 1,000 points). I have not verified that
empirically: the cached faiss γ=1 graph makes a head-to-head straightforward.

### 2.4 The `acorn_gamma` path is a faithful port

[acorn_search.h](acorn_search.h) runs on faiss's own ACORN graph and ports both halves of the search:

| | Original | Port |
|---|---|---|
| Filter-aware descent | `hybrid_greedy_update_nearest`, [:854](../faiss/impl/ACORN.cpp#L854) | `descend`, [acorn_search.h:132](acorn_search.h#L132) |
| Level-0 two-hop | `hybrid_search_from_candidates`, [:1194](../faiss/impl/ACORN.cpp#L1194) | `search`, [acorn_search.h:193](acorn_search.h#L193) |
| 2M cap | [:1320](../faiss/impl/ACORN.cpp#L1320) | [acorn_search.h:235](acorn_search.h#L235) |
| Stop rule | [:1252](../faiss/impl/ACORN.cpp#L1252) | [acorn_search.h:242](acorn_search.h#L242) |
| Two-hop condition, incl. M_β | [:1327](../faiss/impl/ACORN.cpp#L1327) | [acorn_search.h:267-268](acorn_search.h#L267) |

The only addition is `seeds`. An earlier session validated it against faiss's own search with empty
seeds: 0.995 result overlap at ef=32 and 1.000 at ef=128.

---

## Part 3 — Suggested next steps

1. **SimJoin:** make the descent at [simjoin_core.h:117-118](simjoin_core.h#L117-L118) conditional, e.g. only when the
   parent window is empty or the parent is far relative to the top-k radius. Then re-measure the
   query join, where the earlier collapse was reported.
2. **SimJoin:** hand children the parent's ef-wide candidate set instead of its top-k
   ([simjoin_core.h:122](simjoin_core.h#L122)), and measure whether reuse savings stop shrinking with ef.
3. **ACORN-1:** run faiss's real ACORN-1 on the cached γ=1 graph against `acorn1`, same queries, to
   size deviations (e) and (f).
4. **Labelling:** rename `acorn1` in the plots to something like `twohop_hnsw`, so it is not read as
   faiss's ACORN-1.
