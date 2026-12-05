/*
 * simjoin.cpp -- approximate epsilon-similarity join over vectors, replicating
 * "Fast Approximate Similarity Join in Vector Databases" (Xie, Yu, Liu; SIGMOD
 * '25, the SimJoin algorithm) on top of the header-only hnswlib HNSW index.
 *
 * Problem (Section 2): given two d-dimensional datasets X and Y and a threshold
 * eps, compute X |><|_eps Y = { (x_i, y_l) : delta(x_i, y_l) <= eps }. The join
 * window of x_i is J_i = { y in Y : delta(x_i, y) <= eps }.
 *
 * Selection-based baseline (Section 3): treat every x_i as an independent
 * approximate eps-range query in Y -- descend the HNSW upper layers, search the
 * base layer, then collect the eps-ball. It never reuses results across x's.
 *
 * SimJoin (Sections 4-6): the join window of a point is a connected subgraph of
 * the adjacency/proximity graph of Y (Corollary 4.1), so a processed window J_i
 * can be *slid* to a nearby window J_j instead of re-searching from scratch.
 *   - Join window sliding (Section 5, Algorithm 3, JoinSlide): seed the
 * base-layer search of x_j with the already-found window J_i (its parent's
 * result), slide toward x_j to enter J_j, then expand the eps-ball continuously
 * over the graph. We reuse hybrid::searchBaseLayer for the seeded slide and add
 * a tiny graph BFS for the continuous-window expansion (Algorithm 3, lines
 * 13-19).
 *   - Join window order selection (Section 6): pick the processing order that
 *     minimises total sliding cost. The optimum is the MST of an eps-neighbour
 *     graph (epsNG) over X augmented with the index entry point y0; sliding
 * from a parent x_p (cost ~ delta(x_p, x_j)) or, when no cheap parent exists,
 * from y0 (an individual range query). We build the epsNG approximately from
 * X's own proximity graph, take the MST (Kruskal), root it at y0 and process in
 * BFS order so every parent is done before its children (Algorithm 5 /
 * Lemma 6.1).
 *
 * The adjacency graph G of Y is approximated by an HNSW proximity graph
 * (Section 5 / Theorem 5.1: near neighbours are likely adjacent, so one ANN
 * graph serves both ANN search and the join). Shared IO / build / timing
 * helpers come from bench_utils.h; the reusable HNSW search primitives from
 * hybrid_hnsw.h. All distances are squared L2 (hnswlib's L2Space), so the
 * threshold is eps^2.
 *
 * Datasets are NEVER split: Y = the whole SIFT base; X = the whole query set
 * (join), or the whole base itself (self-join). |X| and |Y| may differ.
 *
 * SEEDING RULE (all three reuse paths). A parent window is only ever a *warm
 * start*: every reuse search (kjoin_slide, join_slide, filtered_slide) also seeds
 * a fresh greedyDescend entry. Seeding from the parent window alone (pure
 * skip-descent) strands the base-layer search in the parent's local basin and
 * collapses recall as |Y| grows -- ~0.48 at 1M for the k-join, 0.44 at 100k for
 * the filtered join -- while looking fine at <=100k. With the descent entry in
 * the seed set, reuse can never do worse than an independent query, and passing
 * empty seeds reproduces the selection-based baseline exactly.
 *
 * Usage: simjoin [eps] [Ycap] [efSearch] [nq_eval] [M] [k] [filter_c] [self]
 *                [nclass] [Xcap]
 *   eps      L2 radius for the eps-join (<=0 => auto ~10 results/pt); ignored if k>0
 *   Ycap     cap on |Y| (0 or >= base size => whole base; a prefix, never a split)
 *   efSearch beam width; pass 0 to SWEEP ef and emit PLOT lines
 *            (PLOT,<tag>,<method>,<ef>,<recall>,<ms/point>)
 *   nq_eval  number of x sampled for exact-GT recall (default 1000)
 *   M        HNSW degree for both indices (default 32)
 *   k        if >0, k-similarity (top-k) join, TOTAL (pooled) recall@k. Uses the
 *            provided SIFT top-100 GT for query x base; brute-force GT otherwise.
 *   filter_c if >0 (with k>0), FILTERED k-join on {y: attr[y]==filter_c}. Each ef
 *            runs both filter strategies, each as baseline vs SimJoin reuse:
 *              POST  -> methods "hnsw_post" (HNSW + post-filtering) and
 *                       "simjoin_post"
 *              ACORN -> methods "acorn" (ACORN two-hop in-search filter) and
 *                       "simjoin_acorn"
 *   self     0 => X=query,Y=base ; 1 => X=base,Y=base (self-join)
 *   nclass   attribute cardinality => selectivity 1/nclass: 5 => 20%, 10 => 10%,
 *            20 => 5%. Reads dataset/sift/attr_<nclass>/sift_base_attr_<nclass>.ivecs
 *            (generate the 10/20 files with dataset/make_attrs.py). Default 5.
 *   Xcap     cap on |X| (0 => all of X). An EVEN STRIDE over the whole of X, not
 *            a prefix and never a split: it only caps how many join probes are
 *            run. Y is always the whole base.
 *
 * Environment overrides (so a driver script needs no recompile):
 *   SIMJOIN_EFS   comma-separated ef list, replaces the built-in sweep grid
 *   SIMJOIN_MODES "post", "acorn" or "post,acorn" (default both)
 *   SIMJOIN_GT_ONLY  compute + cache the ground truth, then exit (prepass)
 *
 * e.g.  simjoin 0 0 0 1000 32 100                 # query x base, k=100 sweep
 *       simjoin 0 0 128 1000 32 100 0 1           # self-join, k=100, ef=128
 *       simjoin 0 0 0 1000 32 10 1 0 20 0         # filtered k=10, 5% selectivity
 */

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"
// keep_all, dist2_*, WindowOrder, FilterMode, filtered_slide/filtered_fresh,
// total_recall and exact_topk_filtered now live here, shared verbatim with
// simjoin_mst.cpp so the two drivers cannot drift apart.
#include "simjoin_core.h"

/*****************************************************
 * Continuous-window expansion (Algorithm 3, lines 13-19)
 *****************************************************/

// Given at least one node already known to lie in J_j (within eps of `query`),
// grow the full continuous join window by BFS over Y's proximity graph, keeping
// every neighbour within eps2. Returns internal ids. Uses the index's visited
// list pool for O(1) reset, exactly like hybrid::searchBaseLayer.
//
// Corollary 4.1 (a join window is a connected subgraph) holds for the exact
// adjacency graph; on a pruned ANN graph the eps-ball can split into pieces a
// plain BFS cannot bridge. So, ACORN-style (see hybrid_hnsw.h TWO_HOP), we also
// bridge through a single out-of-eps neighbour: when a neighbour v is outside
// eps we still scan v's neighbours once to reconnect a separated eps-component.
std::vector<tableint> expand_window(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        const std::vector<tableint>& entries,
        float eps2) {
    std::vector<tableint> window;
    if (entries.empty())
        return window;

    hnswlib::VisitedList* vl = index.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type* visited = vl->mass;
    hnswlib::vl_type tag = vl->curV;

    std::queue<tableint> frontier;
    auto offer = [&](tableint v) { // returns true if v is in the window
        if (visited[v] == tag)
            return false;
        visited[v] = tag;
        if (dist2_qnode(index, query, v) <= eps2) {
            window.push_back(v);
            frontier.push(v);
            return true;
        }
        return false;
    };
    // Two passes over the seeds, so the result cannot depend on their order: if
    // seed s were bridged in the same pass, an earlier seed's bridge could mark
    // s visited first and s would then silently never bridge at all.
    std::vector<tableint> boundary; // out-of-eps seeds (parent-window edge)
    for (tableint s : entries) {
        if (visited[s] == tag)
            continue;
        if (!offer(s))
            boundary.push_back(s);
    }
    for (tableint s : boundary) { // bridge one hop through each out-of-eps seed
        unsigned int* d1 = (unsigned int*)index.get_linklist0(s);
        int size1 = index.getListCount((linklistsizeint*)d1);
        tableint* nbr1 = (tableint*)(d1 + 1);
        for (int j = 0; j < size1; j++)
            offer(nbr1[j]);
    }
    while (!frontier.empty()) {
        tableint u = frontier.front();
        frontier.pop();
        unsigned int* d0 = (unsigned int*)index.get_linklist0(u);
        int size0 = index.getListCount((linklistsizeint*)d0);
        tableint* nbr0 = (tableint*)(d0 + 1);
        for (int i = 0; i < size0; i++) {
            tableint v = nbr0[i];
            if (visited[v] == tag)
                continue;
            if (!offer(v)) { // v is outside eps: bridge one hop through it
                unsigned int* d1 = (unsigned int*)index.get_linklist0(v);
                int size1 = index.getListCount((linklistsizeint*)d1);
                tableint* nbr1 = (tableint*)(d1 + 1);
                for (int j = 0; j < size1; j++)
                    offer(nbr1[j]);
            }
        }
    }
    index.visited_list_pool_->releaseVisitedList(vl);
    return window;
}

/*****************************************************
 * Join window sliding (Algorithm 3) and the range-query baseline
 *****************************************************/

// Slide from a seed set toward x_j to enter J_j (reusing
// hybrid::searchBaseLayer as the seeded slide), then expand the continuous
// eps-window. With `seeds` = the parent window J_i this is SimJoin's slide;
// with `seeds` = a fresh descent entry it is an individual approximate
// eps-range query (the "slide from y0" case / the selection-based baseline).
// Returns J_j as internal ids.
std::vector<tableint> join_slide(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        float eps2,
        size_t ef,
        const std::vector<tableint>& seeds) {
    // The parent window is only ever a *warm start*: it is always augmented with
    // a fresh greedy-descent entry. Seeding from the parent alone (pure
    // skip-descent) strands the search in the parent's local basin and collapses
    // recall at scale -- the same bug that hit kjoin_slide at 1M. With the
    // descent entry in the seed set, reuse can never do worse than an
    // independent query. Passing empty `seeds` therefore gives exactly the
    // selection-based baseline (see range_query).
    std::vector<tableint> s = seeds;
    s.push_back(hybrid::greedyDescend(index, query));

    // Algorithm 3, lines 1-2: is the seed set already in J_j (J_i ∩ J_j !=
    // empty)? If so we skip the slide search entirely -- the cheap common case
    // for a near parent -- and expand straight from it: its in-eps points seed
    // J_j and its out-of-eps boundary points bridge into it.
    bool overlap = false;
    for (tableint v : s)
        if (dist2_qnode(index, query, v) <= eps2) {
            overlap = true;
            break;
        }
    if (overlap)
        return expand_window(index, query, s, eps2);

    // Algorithm 3, lines 3-12: J_i ∩ J_j = empty, so slide toward x_j by a
    // base-layer search seeded with J_i and keep the points it lands in J_j.
    auto top = hybrid::searchBaseLayer(
            index, query, ef, keep_all, s, hybrid::SearchMode::BEAM);
    std::vector<tableint> entries;
    while (!top.empty()) {
        if (top.top().first <= eps2)
            entries.push_back(top.top().second);
        top.pop();
    }
    // Algorithm 3, lines 13-19: expand the continuous eps-window from entries.
    return expand_window(index, query, entries, eps2);
}

// Selection-based eps-range query for a single point (Section 3): independent
// descent + base-layer search + eps expansion, no cross-query reuse.
std::vector<tableint> range_query(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        float eps2,
        size_t ef) {
    // Empty seeds => join_slide's own greedyDescend is the only entry: a pure
    // independent range query.
    return join_slide(index, query, eps2, ef, std::vector<tableint>{});
}

/*****************************************************
 * Join window order selection (Section 6): MST of epsNG(X) + y0
 *****************************************************/


// Build the join window order. Nodes are X labels 0..N-1 plus y0 = N. Edges:
//   - epsNG edges among X, approximated by X's proximity graph (each stored
//     out-edge u->v, plus its reverse via the dedup, i.e. in+out neighbours),
//     weight = delta(x_u,x_v)^2. The epsNG's own radius is chosen for

/*****************************************************
 * The join drivers
 *****************************************************/

// SimJoin (Algorithm 2): process X in the chosen order, sliding each window
// from its parent's window (or from a y0 descent when parent == -1). Returns
// the per-x windows (internal ids) and reports the order-selection vs sliding
// time split.
std::vector<std::vector<tableint>> run_simjoin(
        hnswlib::HierarchicalNSW<float>& yindex,
        const WindowOrder& wo,
        const float* xX,
        size_t N,
        size_t d,
        float eps2,
        size_t ef,
        double* slide_time,
        size_t* fresh_count, // # points that did a fresh range query
        std::vector<char>*
                fresh_mask) { // per-point: 1 if it fell back to fresh
    std::vector<std::vector<tableint>> windows(N);
    if (fresh_mask)
        fresh_mask->assign(N, 0);
    size_t fresh = 0;
    double t = bench::elapsed();
    for (int xi : wo.order) {
        const float* q = xX + (size_t)xi * d;
        int p = wo.parent[xi];
        std::vector<tableint> J;
        if (p >= 0 && !windows[p].empty()) {
            J = join_slide(
                    yindex, q, eps2, ef, windows[p]); // slide from J_parent
        }
        if (J.empty()) { // parent == y0, empty parent window, or slide missed
            J = range_query(yindex, q, eps2, ef); // individual query from y0
            fresh++;
            if (fresh_mask)
                (*fresh_mask)[xi] = 1;
        }
        windows[xi] = std::move(J);
    }
    *slide_time = bench::elapsed() - t;
    *fresh_count = fresh;
    return windows;
}

// Selection-based baseline (Section 3): each x_i is an independent range query.
double run_baseline(
        hnswlib::HierarchicalNSW<float>& yindex,
        const float* xX,
        size_t N,
        size_t d,
        float eps2,
        size_t ef,
        const std::vector<int>& sample,
        std::vector<std::vector<int>>* sample_windows) {
    sample_windows->assign(sample.size(), {});
    std::vector<int> pos(N, -1); // X label -> index in `sample`, or -1
    for (size_t s = 0; s < sample.size(); s++)
        pos[sample[s]] = (int)s;

    double t = bench::elapsed();
    for (size_t xi = 0; xi < N; xi++) {
        std::vector<tableint> J = range_query(yindex, xX + xi * d, eps2, ef);
        if (pos[xi] >= 0) { // remember sampled windows (as labels) for recall
            std::vector<int>& dst = (*sample_windows)[pos[xi]];
            dst.reserve(J.size());
            for (tableint v : J)
                dst.push_back((int)yindex.getExternalLabel(v));
        }
    }
    return bench::elapsed() - t;
}

/*****************************************************
 * Ground truth + evaluation
 *****************************************************/

// Exact eps-join window for one x over all of Y (labels), brute force.
std::vector<int> exact_window(
        const float* q,
        const float* xY,
        size_t N,
        size_t d,
        float eps2) {
    std::vector<int> J;
    for (size_t i = 0; i < N; i++) {
        const float* v = xY + i * d;
        float dist = 0.f;
        for (size_t j = 0; j < d; j++) {
            float diff = q[j] - v[j];
            dist += diff * diff;
        }
        if (dist <= eps2)
            J.push_back((int)i);
    }
    return J;
}

// Average recall / precision of approximate windows vs exact ones, over a
// sample (Section 2 metrics). Precision is ~1 by construction (exact distance
// test).
std::pair<double, double> eval_windows(
        const std::vector<std::vector<int>>& exact,
        const std::vector<std::vector<int>>& approx) {
    double recall = 0.0, precision = 0.0;
    size_t counted = 0;
    for (size_t s = 0; s < exact.size(); s++) {
        if (exact[s].empty())
            continue; // undefined recall; skip (paper averages over non-empty)
        std::unordered_set<int> gt(exact[s].begin(), exact[s].end());
        size_t hit = 0;
        for (int v : approx[s])
            if (gt.count(v))
                hit++;
        recall += (double)hit / (double)exact[s].size();
        precision += approx[s].empty() ? 1.0
                                       : (double)hit / (double)approx[s].size();
        counted++;
    }
    if (!counted)
        return {0.0, 0.0};
    return {recall / counted, precision / counted};
}

// Auto-pick eps for a target *average* join selectivity (avg results per
// point). Gather all squared distances from a sample of X to all of Y; the
// (target * sample)-th smallest is exactly the radius whose average window size
// is `target` (sum of per-point counts = target * sample => mean = target).
// Returns eps^2.
float auto_eps2(
        const float* xX,
        size_t nx,
        const float* xY,
        size_t ny,
        size_t d,
        size_t target) {
    size_t sample = std::min<size_t>(nx, ny > 200000 ? 40 : 200);
    std::vector<float> dists;
    dists.reserve(sample * ny);
    for (size_t s = 0; s < sample; s++) {
        const float* q = xX + (s * nx / sample) * d;
        for (size_t i = 0; i < ny; i++) {
            const float* v = xY + i * d;
            float dist = 0.f;
            for (size_t j = 0; j < d; j++) {
                float diff = q[j] - v[j];
                dist += diff * diff;
            }
            dists.push_back(dist);
        }
    }
    size_t rank = std::min(target * sample, dists.size() - 1);
    std::nth_element(dists.begin(), dists.begin() + rank, dists.end());
    return dists[rank];
}

/*****************************************************
 * k-similarity join (Section 7): X |><|_k Y = top-k NN of each x in Y.
 * The window sliding idea carries over (Algorithm 6, kJoinSlide): seed the
 * base-layer search of x_j with the parent's top-k window instead of a fresh
 * descent. Unlike the eps-join, every point's window has exactly k entries, so
 * there are no empty windows and "total recall" is well defined for all points.
 *****************************************************/

// kJoinSlide (reuse): seed the base-layer beam with the parent's top-k window,
// then keep the k nearest. Reuses hybrid::searchBaseLayer + heapInternalIds.
std::vector<tableint> kjoin_slide(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef,
        const std::vector<tableint>& seeds) {
    // Always add a greedy-descent entry to the seed set: the reused parent window
    // is a local warm start, but on its own it can strand the base-layer beam at
    // scale (the parent cluster is a local basin). The descent entry gives the
    // beam a globally-good starting node so it never does worse than a fresh query.
    std::vector<tableint> s = seeds;
    s.push_back(hybrid::greedyDescend(index, query));
    auto top = hybrid::searchBaseLayer(
            index, query, ef, keep_all, s, hybrid::SearchMode::BEAM);
    return hybrid::heapInternalIds(std::move(top), k);
}

// Selection-based top-k query for one point (fresh descent + base-layer search).
std::vector<tableint> knn_query(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        size_t ef) {
    return kjoin_slide(index, query, k, ef, std::vector<tableint>{});
}

// k-similarity SimJoin: process X in MST order, seeding each top-k search from
// the parent's top-k window. Returns per-x windows; sets the sliding time and
// the count of fresh (non-reused) queries.
std::vector<std::vector<tableint>> run_kjoin(
        hnswlib::HierarchicalNSW<float>& yindex,
        const WindowOrder& wo,
        const float* xX,
        size_t N,
        size_t d,
        size_t k,
        size_t ef,
        double* slide_time,
        size_t* fresh_count) {
    std::vector<std::vector<tableint>> windows(N);
    size_t fresh = 0;
    double t = bench::elapsed();
    for (int xi : wo.order) {
        const float* q = xX + (size_t)xi * d;
        int p = wo.parent[xi];
        if (p >= 0 && !windows[p].empty()) {
            windows[xi] = kjoin_slide(yindex, q, k, ef, windows[p]); // reuse
        } else {
            windows[xi] = knn_query(yindex, q, k, ef); // fresh (MST root)
            fresh++;
        }
    }
    *slide_time = bench::elapsed() - t;
    *fresh_count = fresh;
    return windows;
}

// Selection-based baseline: an independent top-k query per point.
double run_kbaseline(
        hnswlib::HierarchicalNSW<float>& yindex,
        const float* xX,
        size_t N,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& sample,
        std::vector<std::vector<int>>* sample_windows) {
    std::vector<int> pos(N, -1);
    for (size_t s = 0; s < sample.size(); s++)
        pos[sample[s]] = (int)s;
    sample_windows->assign(sample.size(), {});
    double t = bench::elapsed();
    for (size_t xi = 0; xi < N; xi++) {
        std::vector<tableint> J = knn_query(yindex, xX + xi * d, k, ef);
        if (pos[xi] >= 0) {
            std::vector<int>& dst = (*sample_windows)[pos[xi]];
            dst.reserve(J.size());
            for (tableint v : J)
                dst.push_back((int)yindex.getExternalLabel(v));
        }
    }
    return bench::elapsed() - t;
}

// Exact top-k NN of q in Y (labels), brute force.
std::vector<int> exact_topk(
        const float* q,
        const float* xY,
        size_t N,
        size_t d,
        size_t k) {
    std::priority_queue<std::pair<float, int>> heap; // max-heap of k smallest
    for (size_t i = 0; i < N; i++) {
        const float* v = xY + i * d;
        float dist = 0.f;
        for (size_t j = 0; j < d; j++) {
            float diff = q[j] - v[j];
            dist += diff * diff;
        }
        if (heap.size() < k)
            heap.emplace(dist, (int)i);
        else if (dist < heap.top().first) {
            heap.pop();
            heap.emplace(dist, (int)i);
        }
    }
    std::vector<int> ids(heap.size());
    for (size_t r = heap.size(); r-- > 0;) {
        ids[r] = heap.top().second;
        heap.pop();
    }
    return ids;
}

/*****************************************************
 * Filtered k-similarity join: for each x, top-k of { y in Y : attr[y] == c }.
 * Two ways to apply the EQUAL predicate, both on the SimJoin skeleton (MST order
 * + slide from the parent's window):
 *   POST  -- run an ordinary (predicate-agnostic) beam of width ef, then filter
 *            the ef candidates and keep the top-k passing (post-filtering).
 *   ACORN -- filter during the search: hybrid::searchBaseLayer TWO_HOP keeps only
 *            passing nodes in the queue and bridges through filtered-out nodes
 *            (neighbours-of-neighbours), returning top-k passing directly.
 *****************************************************/
// PLOT method names: POST -> "hnsw_post" / "simjoin_post";
//                    ACORN -> "acorn"     / "simjoin_acorn".

// One filtered top-k search seeded from `seeds` (parent window, or {entry}).

// SimJoin filtered k-join (reuse): slide each point from its parent's window.
std::vector<std::vector<tableint>> run_kjoin_filtered(
        hnswlib::HierarchicalNSW<float>& yindex,
        const WindowOrder& wo,
        const float* xX,
        size_t N,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& internal_attr,
        int c,
        FilterMode mode,
        double* slide_time,
        size_t* fresh_count) { // # points with no parent window to slide from
    std::vector<std::vector<tableint>> windows(N);
    size_t fresh = 0;
    double t = bench::elapsed();
    for (int xi : wo.order) {
        const float* q = xX + (size_t)xi * d;
        int p = wo.parent[xi];
        if (p >= 0 && !windows[p].empty()) {
            windows[xi] = filtered_slide(yindex, q, k, ef, windows[p],
                                         internal_attr, c, mode);
        } else {
            windows[xi] = filtered_fresh(yindex, q, k, ef, internal_attr, c, mode);
            fresh++;
        }
    }
    *slide_time = bench::elapsed() - t;
    *fresh_count = fresh;
    return windows;
}

// Selection-based baseline: an independent filtered top-k query per point.
double run_kbaseline_filtered(
        hnswlib::HierarchicalNSW<float>& yindex,
        const float* xX,
        size_t N,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& internal_attr,
        int c,
        FilterMode mode,
        const std::vector<int>& sample,
        std::vector<std::vector<int>>* sample_windows) {
    std::vector<int> pos(N, -1);
    for (size_t s = 0; s < sample.size(); s++)
        pos[sample[s]] = (int)s;
    sample_windows->assign(sample.size(), {});
    double t = bench::elapsed();
    for (size_t xi = 0; xi < N; xi++) {
        std::vector<tableint> J =
                filtered_fresh(yindex, xX + xi * d, k, ef, internal_attr, c, mode);
        if (pos[xi] >= 0) {
            std::vector<int>& dst = (*sample_windows)[pos[xi]];
            dst.reserve(J.size());
            for (tableint v : J)
                dst.push_back((int)yindex.getExternalLabel(v));
        }
    }
    return bench::elapsed() - t;
}

/*****************************************************
 * Ground-truth disk cache + driver-script environment overrides
 *****************************************************/

// Exact brute-force GT is the same for every ef and for both filter strategies,
// but at |Y|=1M it costs more than the joins it scores, so it is cached on disk
// (ivecs matrix, one row per sampled x). The key covers everything the GT depends
// on: which X, |X| (= the sample stride), |Y|, the attribute set, the class and k.
std::string gt_cache_path(
        const char* base_dir,
        bool self_join,
        size_t nx,
        size_t ny,
        int nclass,
        int filter_c,
        size_t k,
        size_t nq_eval) {
    char buf[512];
    snprintf(buf, sizeof(buf),
             "%s/gt_cache/filt_%s_nx%zu_ny%zu_C%dc%d_k%zu_nq%zu.ivecs",
             base_dir, self_join ? "self" : "join", nx, ny, nclass, filter_c, k,
             nq_eval);
    return std::string(buf);
}

bool load_gt_cache(const std::string& path, size_t nq,
                   std::vector<std::vector<int>>* gt) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
        return false;
    auto rows = bench::ivecs_read_matrix(path.c_str());
    if (rows.size() != nq)
        return false;
    *gt = std::move(rows);
    return true;
}

void save_gt_cache(const std::string& path,
                   const std::vector<std::vector<int>>& gt) {
    std::string dir = path.substr(0, path.find_last_of('/'));
    mkdir(dir.c_str(), 0755);
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "warning: cannot write GT cache %s\n", path.c_str());
        return;
    }
    for (const std::vector<int>& row : gt) {
        int dim = (int)row.size();
        fwrite(&dim, sizeof(int), 1, f);
        fwrite(row.data(), sizeof(int), row.size(), f);
    }
    fclose(f);
}

// SIMJOIN_EFS="128,256,512" replaces a built-in ef grid; empty => keep default.
// SIMJOIN_EFS_POST / SIMJOIN_EFS_ACORN override it per filter strategy, which is
// what a sweep normally wants: post-filtering needs ~k/selectivity candidates
// before it can return k passers, so its useful ef range sits far above ACORN's.
std::vector<size_t> env_ef_list(const char* var = "SIMJOIN_EFS") {
    std::vector<size_t> efs;
    const char* e = getenv(var);
    if (!e || !*e)
        return efs;
    const char* p = e;
    while (*p) {
        char* end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p)
            break;
        if (v)
            efs.push_back((size_t)v);
        p = (*end == ',') ? end + 1 : end;
    }
    return efs;
}

// SIMJOIN_MODES="post" / "acorn" / "post,acorn" (default: both).
bool env_mode_enabled(const char* name) {
    const char* e = getenv("SIMJOIN_MODES");
    if (!e || !*e)
        return true;
    return strstr(e, name) != nullptr;
}

int main(int argc, char* argv[]) {
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    float eps = -1.0f;  // <=0 => auto
    size_t Ycap = 0;    // cap on |Y| (0 or >=base => whole base); never splits
    size_t M = 32, efConstruction = 40, efSearch = 64, nq_eval = 1000, k = 0;
    if (argc > 1)
        eps = (float)atof(argv[1]);
    if (argc > 2)
        Ycap = strtoul(argv[2], nullptr, 10);
    if (argc > 3)
        efSearch = strtoul(argv[3], nullptr, 10);
    if (argc > 4)
        nq_eval = strtoul(argv[4], nullptr, 10);
    if (argc > 5)
        M = strtoul(argv[5], nullptr, 10);
    if (argc >
        6) // k>0 => run the k-similarity (top-k) join instead of eps-join
        k = strtoul(argv[6], nullptr, 10);
    int filter_c = 0; // >0 (with k>0) => filtered k-join on {y: attr[y]==filter_c}
    if (argc > 7)
        filter_c = atoi(argv[7]);
    int self_join = 0; // 0 => X=query,Y=base ; 1 => X=base,Y=base (self-join)
    if (argc > 8)
        self_join = atoi(argv[8]);
    int nclass = 5; // attribute cardinality => filter selectivity 1/nclass
    if (argc > 9)
        nclass = atoi(argv[9]);
    size_t Xcap = 0; // cap on |X| (0 => all); an even stride, never a prefix
    if (argc > 10)
        Xcap = strtoul(argv[10], nullptr, 10);

    // Datasets (never split): Y = the whole SIFT base; X = the whole query set,
    // or the whole base itself for a self-join.
    std::string base_f = std::string(base_dir) + "/sift_base.fvecs";
    double t0 = bench::elapsed();
    size_t d, nb;
    float* xb = bench::fvecs_read(base_f.c_str(), &d, &nb);
    size_t ny = (Ycap == 0 || Ycap > nb) ? nb : Ycap; // |Y|
    const float* xY = xb;

    float* xq = nullptr;
    const float* xsrc; // the full X before any Xcap subsampling
    size_t nx_full;
    if (self_join) {
        xsrc = xb;
        nx_full = ny; // X = Y = base
    } else {
        std::string q_f = std::string(base_dir) + "/sift_query.fvecs";
        size_t dq, nq_total;
        xq = bench::fvecs_read(q_f.c_str(), &dq, &nq_total);
        xsrc = xq;
        nx_full = nq_total; // X = whole query set
    }

    // Optional |X| cap. This does NOT split or truncate the data: Y is always
    // the whole base, and the probes are taken on an even stride across the
    // whole of X, so the subsample stays representative (a prefix would sample
    // one corner of the insertion order). It only bounds how many join probes
    // are run, which is what makes a 1M-point self-join tractable.
    std::vector<float> xsub;
    const float* xX = xsrc;
    size_t nx = nx_full;
    if (Xcap > 0 && Xcap < nx_full) {
        nx = Xcap;
        xsub.resize(nx * d);
        for (size_t i = 0; i < nx; i++)
            memcpy(&xsub[i * d], xsrc + (i * nx_full / nx) * d,
                   d * sizeof(float));
        xX = xsub.data();
    }
    if (nq_eval > nx)
        nq_eval = nx;
    printf("[%.3f s] X = %s (%zu x %zu%s), Y = base (%zu)%s\n",
           bench::elapsed() - t0, self_join ? "base (self)" : "query", nx, d,
           nx < nx_full ? ", strided subsample" : "", ny,
           self_join ? "  [SELF-JOIN]" : "");

    // Y adjacency graph; X order graph (the same index when X is exactly Y).
    auto hy = bench::build_index(xY, ny, d, M, efConstruction);
    double xbuild_t = bench::elapsed();
    std::unique_ptr<bench::HnswIndex> hx_owned;
    hnswlib::HierarchicalNSW<float>* hxindex = &hy->index;
    bool share_index = self_join && nx == ny;
    if (!share_index) {
        hx_owned = bench::build_index(xX, nx, d, M, efConstruction);
        hxindex = &hx_owned->index;
    }
    xbuild_t = share_index ? 0.0 : bench::elapsed() - xbuild_t;
    printf("[%.3f s] Built HNSW over Y (%zu pts) and X order graph (%zu pts, "
           "%s, build %.3f s)\n",
           bench::elapsed() - t0, ny, nx,
           share_index ? "shared with Y" : "own index", xbuild_t);

    // Sample of X points evaluated for recall (evenly spaced).
    std::vector<int> sample(nq_eval);
    for (size_t s = 0; s < nq_eval; s++)
        sample[s] = (int)(s * nx / nq_eval);

    // The MST join-window order is independent of efSearch (and of eps/k):
    // build it once (offline, one-time) and reuse it across the whole ef sweep.
    const void* y0vec =
            hy->index.getDataByInternalId(hy->index.enterpoint_node_);
    double order_t = bench::elapsed();
    WindowOrder wo = build_window_order(*hxindex, xX, nx, d, y0vec);
    order_t = bench::elapsed() - order_t;
    size_t from_y0 = 0;
    for (int p : wo.parent)
        if (p < 0)
            from_y0++;
    printf("[%.3f s] window order: %zu of %zu points ordered, y0-children=%zu\n",
           bench::elapsed() - t0, wo.order.size(), nx, from_y0);

    // ---- filtered k-similarity join branch (EQUAL predicate attr==filter_c) ----
    if (k > 0 && filter_c > 0) {
        char attr_f[512];
        snprintf(attr_f, sizeof(attr_f),
                 "%s/attr_%d/sift_base_attr_%d.ivecs", base_dir, nclass, nclass);
        std::vector<int> base_attr = bench::read_attributes(attr_f);
        std::vector<int> attrY(base_attr.begin(), base_attr.begin() + ny);
        std::vector<int> internal_attr = bench::to_internal_attr(hy->index, attrY);
        size_t pass = 0;
        for (size_t i = 0; i < ny; i++)
            if (attrY[i] == filter_c)
                pass++;
        double sel_pct = 100.0 * pass / ny;
        printf("[%.3f s] filtered join: %s, attr==%d, selectivity = %.2f%% "
               "(%zu/%zu of Y)\n",
               bench::elapsed() - t0, attr_f, filter_c, sel_pct, pass, ny);

        // Exact filtered top-k GT for the sampled x (disk-cached; the brute
        // force is OpenMP-parallel because it is not part of any measurement --
        // every timed join below stays strictly single-threaded).
        std::vector<std::vector<int>> kgt;
        std::string gtp = gt_cache_path(base_dir, self_join != 0, nx, ny, nclass,
                                        filter_c, k, nq_eval);
        if (load_gt_cache(gtp, nq_eval, &kgt)) {
            printf("[%.3f s] loaded cached filtered top-%zu GT (%s)\n",
                   bench::elapsed() - t0, k, gtp.c_str());
        } else {
            kgt.assign(nq_eval, {});
#pragma omp parallel for schedule(dynamic)
            for (size_t s = 0; s < nq_eval; s++)
                kgt[s] = exact_topk_filtered(xX + (size_t)sample[s] * d, xY,
                                             attrY, ny, d, k, filter_c);
            save_gt_cache(gtp, kgt);
            printf("[%.3f s] exact filtered top-%zu GT for %zu sampled x "
                   "(cached to %s)\n",
                   bench::elapsed() - t0, k, nq_eval, gtp.c_str());
        }

        // SIMJOIN_GT_ONLY=1 stops here, once the ground truth is on disk. The
        // driver script uses it as a prepass: with every config's GT cached, the
        // timed sweep runs with no OpenMP threads at all, so the ef points of a
        // fast config are not measured against the GT phase of a slow one.
        if (getenv("SIMJOIN_GT_ONLY")) {
            printf("[%.3f s] GT-only prepass done\n", bench::elapsed() - t0);
            delete[] xb;
            delete[] xq;
            return 0;
        }

        // Tag every PLOT line with the full configuration so one merged log can
        // be sliced by case / k / selectivity: <mode>_<case>_k<k>_sel<pct>.
        char cfg[96];
        snprintf(cfg, sizeof(cfg), "%s_k%zu_sel%.0f",
                 self_join ? "self" : "join", k, sel_pct);

        // `base_name` is the selection-based (per-point, no reuse) baseline for
        // this filter strategy; `sim_name` is the same strategy driven by the
        // SimJoin skeleton (MST window order + slide from the parent window).
        auto run_fm = [&](size_t ef_in, FilterMode mode, const char* base_name,
                          const char* sim_name) {
            // ACORN sizes its candidate heap max(efSearch, k); a beam narrower
            // than k cannot even hold the answer, so clamp both strategies.
            size_t ef = std::max(ef_in, k);
            char tag[160];
            snprintf(tag, sizeof(tag), "%s_%s",
                     mode == FilterMode::POST ? "post" : "acorn", cfg);

            std::vector<std::vector<int>> bwin;
            double bt = run_kbaseline_filtered(hy->index, xX, nx, d, k, ef,
                                               internal_attr, filter_c, mode,
                                               sample, &bwin);
            double br = total_recall(kgt, bwin);

            double slide_t = 0.0;
            size_t fresh = 0;
            auto swin_int = run_kjoin_filtered(hy->index, wo, xX, nx, d, k, ef,
                                               internal_attr, filter_c, mode,
                                               &slide_t, &fresh);
            std::vector<std::vector<int>> swin(nq_eval);
            for (size_t s = 0; s < nq_eval; s++)
                for (tableint v : swin_int[sample[s]])
                    swin[s].push_back((int)hy->index.getExternalLabel(v));
            double sr = total_recall(kgt, swin);
            double stot = order_t + slide_t;

            printf("\n=== %s  k=%zu ef=%zu  (|X|=%zu, |Y|=%zu, sel=%.2f%%) ===\n",
                   tag, k, ef, nx, ny, sel_pct);
            printf("  %-26s recall = %.4f  join = %.3f s  (%.4f ms/pt)\n",
                   base_name, br, bt, bt / nx * 1000.0);
            printf("  %-26s recall = %.4f  join = %.3f s  (%.4f ms/pt)  "
                   "speedup %.2fx  [order %.3f s, fresh %zu/%zu, "
                   "X-index %.3f s not charged]\n",
                   sim_name, sr, stot, stot / nx * 1000.0, bt / stot, order_t,
                   fresh, nx, xbuild_t);
            printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, base_name, ef, br,
                   bt / nx * 1000.0);
            printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, sim_name, ef, sr,
                   stot / nx * 1000.0);
            fflush(stdout);
        };

        // ef grid: SIMJOIN_EFS overrides; otherwise scale with k (post-filtering
        // needs ~k/selectivity candidates before it can even return k passers,
        // so its grid runs much wider than ACORN's).
        std::vector<size_t> efs = env_ef_list();
        std::vector<size_t> efs_post = env_ef_list("SIMJOIN_EFS_POST");
        std::vector<size_t> efs_acorn = env_ef_list("SIMJOIN_EFS_ACORN");
        bool do_post = env_mode_enabled("post");
        bool do_acorn = env_mode_enabled("acorn");
        if (efs_post.empty())
            efs_post = efs;
        if (efs_acorn.empty())
            efs_acorn = efs;
        if (!efs_post.empty() || !efs_acorn.empty()) {
            // Interleave the two strategies (and, inside run_fm, the baseline
            // and the reuse run) so that every pair being compared sees the same
            // machine conditions even when several configs run concurrently.
            for (size_t i = 0; i < std::max(efs_post.size(), efs_acorn.size());
                 i++) {
                if (do_post && i < efs_post.size())
                    run_fm(efs_post[i], FilterMode::POST, "hnsw_post",
                           "simjoin_post");
                if (do_acorn && i < efs_acorn.size())
                    run_fm(efs_acorn[i], FilterMode::ACORN, "acorn",
                           "simjoin_acorn");
            }
        } else if (efSearch == 0) {
            if (do_post)
                for (size_t m : {2, 4, 8, 16, 32})
                    run_fm(m * k, FilterMode::POST, "hnsw_post", "simjoin_post");
            if (do_acorn)
                for (size_t m : {1, 2, 4, 8})
                    run_fm(m * k, FilterMode::ACORN, "acorn", "simjoin_acorn");
        } else {
            if (do_post)
                run_fm(efSearch, FilterMode::POST, "hnsw_post", "simjoin_post");
            if (do_acorn)
                run_fm(efSearch, FilterMode::ACORN, "acorn", "simjoin_acorn");
        }
        printf("\n[%.3f s] Done (filtered k-join)\n", bench::elapsed() - t0);
        delete[] xb;
        delete[] xq;
        return 0;
    }

    // ---- k-similarity (top-k) join branch (Section 7) ----
    if (k > 0) {
        std::vector<std::vector<int>> kgt(nq_eval); // exact top-k Y-labels per x
        if (!self_join && k <= 100 && ny == nb) {
            // query x base over the whole base: use the provided top-100 GT.
            std::string gt_f = std::string(base_dir) + "/sift_groundtruth.ivecs";
            auto gtm = bench::ivecs_read_matrix(gt_f.c_str());
            // gtm is indexed by the ORIGINAL query row, but sample[s] indexes
            // xX, which is an even-stride subsample when Xcap > 0 (xX[i] ==
            // xsrc[i * nx_full / nx], the same rule used to build xsub above).
            // Indexing gtm with sample[s] directly mismatches every GT row to
            // the wrong probe and makes the reported recall meaningless.
            auto src_of = [&](size_t i) { return i * nx_full / nx; };
            for (size_t s = 0; s < nq_eval; s++) {
                const auto& row = gtm[src_of(sample[s])];
                kgt[s].assign(row.begin(), row.begin() + k);
            }
            printf("[%.3f s] provided top-%zu GT for %zu sampled queries\n",
                   bench::elapsed() - t0, k, nq_eval);
        } else {
            for (size_t s = 0; s < nq_eval; s++)
                kgt[s] = exact_topk(xX + (size_t)sample[s] * d, xY, ny, d, k);
            printf("[%.3f s] brute-force top-%zu GT for %zu sampled x\n",
                   bench::elapsed() - t0, k, nq_eval);
        }

        char ktag[64];
        snprintf(ktag, sizeof(ktag), "sift_%s_k%zu",
                 self_join ? "self" : "join", k);
        auto run_k = [&](size_t ef) {
            if (ef < k)
                ef = k; // top-k needs a beam at least as wide as k
            std::vector<std::vector<int>> bwin;
            double bt =
                    run_kbaseline(hy->index, xX, nx, d, k, ef, sample, &bwin);
            double br = total_recall(kgt, bwin);

            double slide_t = 0.0;
            size_t fresh = 0;
            auto swin_int =
                    run_kjoin(hy->index, wo, xX, nx, d, k, ef, &slide_t, &fresh);
            std::vector<std::vector<int>> swin(nq_eval);
            for (size_t s = 0; s < nq_eval; s++)
                for (tableint v : swin_int[sample[s]])
                    swin[s].push_back((int)hy->index.getExternalLabel(v));
            double sr = total_recall(kgt, swin);
            double stot = order_t + slide_t;

            printf("\n=== k=%zu, ef=%zu (|X|=%zu, |Y|=%zu) ===\n", k, ef, nx, ny);
            printf("  %-30s total recall = %.4f  join = %.3f s  (%.4f ms/pt)\n",
                   "HNSW (selection-based kNN)", br, bt, bt / nx * 1000.0);
            printf("  %-30s total recall = %.4f  join = %.3f s  (%.4f ms/pt)  "
                   "order = %.4f s, fresh queries = %zu/%zu\n",
                   "SimJoin (k-join slide)", sr, stot, stot / nx * 1000.0,
                   order_t, fresh, nx);
            printf("  speedup (HNSW / SimJoin) = %.2fx\n", bt / stot);
            printf("PLOT,%s,hnsw,%zu,%.4f,%.5f\n", ktag, ef, br, bt / nx * 1000.0);
            printf("PLOT,%s,simjoin,%zu,%.4f,%.5f\n", ktag, ef, sr,
                   stot / nx * 1000.0);
        };
        if (efSearch == 0) // sweep ef (spans the ef<~2.5k collapse and beyond)
            for (size_t ef : {128, 200, 256, 384, 512, 768})
                run_k(ef);
        else
            run_k(efSearch);

        printf("\n[%.3f s] Done (k-similarity join)\n", bench::elapsed() - t0);
        delete[] xb;
        delete[] xq;
        return 0;
    }

    float eps2 = eps > 0 ? eps * eps : auto_eps2(xX, nx, xY, ny, d, 10);
    eps = std::sqrt(eps2);
    printf("[%.3f s] eps = %.3f (eps^2 = %.1f)\n",
           bench::elapsed() - t0,
           eps,
           eps2);

    // Sampled exact ground truth + nSelectivity over X.
    std::vector<std::vector<int>> gt(nq_eval);
    double sel = 0.0;
    for (size_t s = 0; s < nq_eval; s++) {
        gt[s] = exact_window(xX + (size_t)sample[s] * d, xY, ny, d, eps2);
        sel += gt[s].size();
    }
    printf("[%.3f s] exact GT for %zu sampled x, nSelectivity = %.2f results/point\n",
           bench::elapsed() - t0,
           nq_eval,
           sel / nq_eval);

    // Run both HNSW (selection-based baseline) and SimJoin at one efSearch,
    // print a report, and emit two machine-readable PLOT lines (recall vs
    // ms/query) in the repo's convention:
    // PLOT,<tag>,<method>,<ef>,<recall>,<latency_ms>.
    char tag[64];
    snprintf(tag, sizeof(tag), "sift_%s_sel%.0f", self_join ? "self" : "join",
             sel / nq_eval);
    auto run_at = [&](size_t ef) {
        std::vector<std::vector<int>> base_win;
        double base_t =
                run_baseline(hy->index, xX, nx, d, eps2, ef, sample, &base_win);
        auto base_rp = eval_windows(gt, base_win);

        double slide_t = 0.0;
        size_t fresh = 0;
        std::vector<char> fresh_mask;
        auto sim_win_int = run_simjoin(
                hy->index,
                wo,
                xX,
                nx,
                d,
                eps2,
                ef,
                &slide_t,
                &fresh,
                &fresh_mask);
        std::vector<std::vector<int>> sim_win(
                nq_eval); // sampled windows->labels
        for (size_t s = 0; s < nq_eval; s++)
            for (tableint v : sim_win_int[sample[s]])
                sim_win[s].push_back((int)hy->index.getExternalLabel(v));
        auto sim_rp = eval_windows(gt, sim_win);
        double sim_total = order_t + slide_t;

        // Reuse breakdown over the sampled points: how the join window was got.
        size_t s_empty = 0, s_reuse = 0, s_fresh = 0;
        for (size_t s = 0; s < nq_eval; s++) {
            if (gt[s].empty())
                s_empty++; // no join partners at this eps -> nothing to reuse
            else if (fresh_mask[sample[s]])
                s_fresh++; // has results but did a fresh query
            else
                s_reuse++; // slid from a parent window
        }

        printf("\n=== ef=%zu (|X|=%zu, |Y|=%zu, eps=%.3f) ===\n", ef, nx, ny, eps);
        printf("  %-30s recall = %.4f  precision = %.4f  join = %.3f s  (%.4f ms/pt)\n",
               "HNSW (selection-based)",
               base_rp.first,
               base_rp.second,
               base_t,
               base_t / nx * 1000.0);
        printf("  %-30s recall = %.4f  precision = %.4f  join = %.3f s  (%.4f ms/pt)  "
               "order = %.4f s, y0-children = %zu, fresh queries = %zu/%zu\n",
               "SimJoin (slide + MST order)",
               sim_rp.first,
               sim_rp.second,
               sim_total,
               sim_total / nx * 1000.0,
               order_t,
               from_y0,
               fresh,
               nx);
        printf("  sample breakdown: empty-window %zu, reused %zu, fresh %zu "
               "(of %zu; reuse share of non-empty = %.1f%%)\n",
               s_empty,
               s_reuse,
               s_fresh,
               nq_eval,
               (s_reuse + s_fresh) ? 100.0 * s_reuse / (s_reuse + s_fresh)
                                   : 0.0);
        printf("  speedup (HNSW / SimJoin) = %.2fx\n", base_t / sim_total);
        printf("PLOT,%s,hnsw,%zu,%.4f,%.5f\n",
               tag,
               ef,
               base_rp.first,
               base_t / nx * 1000.0);
        printf("PLOT,%s,simjoin,%zu,%.4f,%.5f\n",
               tag,
               ef,
               sim_rp.first,
               sim_total / nx * 1000.0);
    };

    if (efSearch == 0) { // sweep mode: trace the recall/latency curve
        for (size_t ef : {8, 16, 32, 64, 128, 256, 512, 1024})
            run_at(ef);
    } else {
        run_at(efSearch);
    }

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb;
    delete[] xq;
    return 0;
}
