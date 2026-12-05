/*
 * acorn_search.h -- a SEEDED two-hop search over a faiss ACORN graph, written
 * here so that faiss itself stays byte-for-byte unmodified.
 *
 * Why this exists. SimJoin's window reuse needs to start a search from an
 * arbitrary seed set (the parent point's window). faiss exposes no such entry
 * point -- `hybrid_search_from_candidates` is private to ACORN.cpp and only
 * ever seeded with a single descent result. Rather than patch faiss, this walks
 * the ACORN graph through its public members (`neighbors`, `offsets`,
 * `neighbor_range`, `levels`, `entry_point`, `M`, `M_beta`, `gamma`) and
 * reimplements the traversal, exactly as hybrid_hnsw.h does for hnswlib.
 *
 * It is a line-by-line port of two functions in faiss/impl/ACORN.cpp:
 *   descend()  <- hybrid_greedy_update_nearest  (filter-aware upper-level walk;
 *                 for gamma > 1 non-passing neighbours are skipped outright,
 *                 for gamma == 1 it expands neighbours-of-neighbours)
 *   search()   <- hybrid_search_from_candidates (level-0 two-hop walk: the 2*M
 *                 num_found cap, the `j - begin >= M_beta || gamma == 1`
 *                 expansion rule, the bounded MinimaxHeap and its
 *                 count_below(d0) >= ef stop, results bounded at k)
 * with ONE addition: `seeds`. Passing an empty seed set reproduces faiss's own
 * search path, which is how the port is validated against the real thing --
 * do that before trusting any reuse number it produces.
 *
 * Distances are computed against the caller's own copy of the base vectors:
 * IndexACORNFlat::add() inserts in order, so ACORN's internal ids are row
 * indices, and no faiss storage accessor is needed.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include <faiss/impl/ACORN.h>
#include <faiss/utils/distances.h>

#include "dist_counter.h"
#include "hybrid_hnsw.h"

namespace acornsearch {

typedef faiss::ACORN::storage_idx_t sidx_t;

// faiss's SIMD kernel, not a hand-rolled loop. A scalar
//     for (i) { t = a[i] - b[i]; s += t * t; }
// does not auto-vectorise: the running sum is a serial dependency and float
// addition is not associative, so without -ffast-math the compiler has to keep
// it in order. That alone made this port ~1.5x slower than faiss's own search
// on the identical graph (ef=64: 0.333 vs 0.228 ms/q; ef=128: 0.652 vs 0.419).
inline float l2sq(const float* a, const float* b, size_t d) {
    distc::tick();
    return faiss::fvec_L2sqr(a, b, d);
}

// Bounded frontier: identical semantics to faiss's MinimaxHeap (keep the n
// smallest; pop_min tombstones the closest valid slot but leaves its distance
// behind; count_below counts every slot including tombstones), with one
// difference that is pure speed. hybrid::MinimaxHeap rescans all n slots for the
// max on EVERY push; faiss keeps a real heap and rejects in O(1) with
// `v >= dis[0]`. Once the frontier is full most pushes are rejects, so caching
// the max index makes rejects O(1) and costs a rescan only on an accept. This
// lives here rather than in hybrid_hnsw.h so the already-published ACORN-1
// latencies in ../plots/filtered_join/ are not disturbed.
struct Frontier {
    std::vector<float> dis;
    std::vector<hybrid::tableint> ids;
    int n, nvalid = 0, mx = -1; // mx = index of the current max slot, -1 unknown
    explicit Frontier(int cap) : n(cap) {}
    int size() const { return nvalid; }
    void rescan_max() {
        mx = 0;
        for (int i = 1; i < (int)dis.size(); i++)
            if (dis[i] > dis[mx]) mx = i;
    }
    void push(hybrid::tableint id, float v) {
        if ((int)dis.size() < n) { // room: append
            dis.push_back(v);
            ids.push_back(id);
            nvalid++;
            mx = -1; // unknown again
            return;
        }
        if (mx < 0) rescan_max();
        if (v >= dis[mx]) return; // O(1) reject -- the common case when full
        if (ids[mx] != hybrid::kTomb) nvalid--;
        dis[mx] = v;
        ids[mx] = id;
        nvalid++;
        rescan_max();
    }
    hybrid::tableint pop_min(float* vmin) {
        int mn = -1;
        for (int i = 0; i < (int)dis.size(); i++)
            if (ids[i] != hybrid::kTomb && (mn < 0 || dis[i] < dis[mn])) mn = i;
        if (mn < 0) return hybrid::kTomb;
        *vmin = dis[mn];
        hybrid::tableint r = ids[mn];
        ids[mn] = hybrid::kTomb; // distance kept, for count_below
        nvalid--;
        return r;
    }
    int count_below(float thresh) const {
        int c = 0;
        for (int i = 0; i < (int)dis.size(); i++)
            if (dis[i] < thresh) c++;
        return c;
    }
};

// Visited marks reused across queries: allocating a 1M array per query would
// dominate the measurement.
struct Workspace {
    std::vector<uint32_t> visited;
    uint32_t tag = 0;
    void reset(size_t n) {
        if (visited.size() < n)
            visited.assign(n, 0u);
        if (++tag == 0u) { // wrapped
            std::fill(visited.begin(), visited.end(), 0u);
            tag = 1u;
        }
    }
    bool seen(sidx_t v) const { return visited[(size_t)v] == tag; }
    void mark(sidx_t v) { visited[(size_t)v] = tag; }
};

// Port of hybrid_greedy_update_nearest, run over every level above 0.
inline sidx_t descend(
        const faiss::ACORN& g,
        const float* xb,
        size_t d,
        const float* q,
        const std::vector<char>& filt) {
    sidx_t nearest = g.entry_point;
    float d_nearest = l2sq(q, xb + (size_t)nearest * d, d);
    for (int level = g.max_level; level >= 1; level--) {
        for (;;) {
            int num_found = 0;
            sidx_t prev = nearest;
            size_t begin, end;
            g.neighbor_range(nearest, level, &begin, &end);
            for (size_t i = begin; i < end; i++) {
                sidx_t v = g.neighbors[i];
                if (v < 0)
                    break;
                if (filt[v]) {
                    num_found++;
                } else if (g.gamma > 1) {
                    continue; // gamma > 1: never step through a non-passer here
                }
                if (filt[v]) {
                    float dis = l2sq(q, xb + (size_t)v * d, d);
                    if (dis < d_nearest || !filt[nearest]) {
                        nearest = v;
                        d_nearest = dis;
                    }
                    if (num_found >= g.M)
                        break;
                }
                if (g.gamma == 1) { // ACORN-1 also expands one more hop up here
                    size_t b2, e2;
                    g.neighbor_range(v, level, &b2, &e2);
                    for (size_t j = b2; j < e2; j++) {
                        sidx_t v2 = g.neighbors[j];
                        if (v2 < 0)
                            break;
                        if (!filt[v2])
                            continue;
                        num_found++;
                        float d2 = l2sq(q, xb + (size_t)v2 * d, d);
                        if (d2 < d_nearest || !filt[nearest]) {
                            nearest = v2;
                            d_nearest = d2;
                        }
                        if (num_found >= g.M)
                            break;
                    }
                }
            }
            if (nearest == prev)
                break;
        }
    }
    return nearest;
}

// Port of hybrid_search_from_candidates, with `seeds` added. Returns up to k
// filter-passing internal ids, nearest first.
inline std::vector<sidx_t> search(
        const faiss::ACORN& g,
        const float* xb,
        size_t d,
        size_t n,
        const float* q,
        const std::vector<char>& filt,
        size_t k,
        size_t ef_in,
        const std::vector<sidx_t>& seeds,
        Workspace& ws) {
    size_t ef = std::max(ef_in, k); // ACORN uses max(efSearch, k)
    ws.reset(n);

    // results: max-heap bounded at k, so top() is the current worst kept
    std::priority_queue<std::pair<float, sidx_t>> res;
    auto offer = [&](sidx_t id, float dist) {
        if (res.size() < k)
            res.emplace(dist, id);
        else if (dist < res.top().first) {
            res.pop();
            res.emplace(dist, id);
        }
    };

    Frontier cands((int)ef);
    // The seed set: the parent window plus a fresh descent entry. The descent
    // is always included, exactly as in simjoin_core.h's filtered_slide -- a
    // parent window is a warm start, never a replacement for the descent.
    auto add_seed = [&](sidx_t v) {
        if (v < 0 || ws.seen(v))
            return;
        ws.mark(v);
        float dist = l2sq(q, xb + (size_t)v * d, d);
        cands.push((hybrid::tableint)v, dist);
        if (filt[v])
            offer(v, dist);
    };
    for (sidx_t s : seeds)
        add_seed(s);
    add_seed(descend(g, xb, d, q, filt));

    const int found_cap = 2 * g.M;
    while (cands.size() > 0) {
        float d0;
        hybrid::tableint popped = cands.pop_min(&d0);
        if (popped == hybrid::kTomb)
            break;
        sidx_t v0 = (sidx_t)popped;
        if (cands.count_below(d0) >= (int)ef)
            break; // ACORN's stop: ef processed nodes are closer than this one

        size_t begin, end;
        g.neighbor_range(v0, 0, &begin, &end);
        int num_found = 0;
        bool keep_expanding = true;
        for (size_t j = begin; j < end; j++) {
            sidx_t v1 = g.neighbors[j];
            if (v1 < 0)
                break;
            if (filt[v1])
                num_found++;
            if (!ws.seen(v1)) {
                if (filt[v1]) {
                    ws.mark(v1);
                    float d1 = l2sq(q, xb + (size_t)v1 * d, d);
                    offer(v1, d1);
                    cands.push((hybrid::tableint)v1, d1);
                    if (num_found >= found_cap) {
                        keep_expanding = false;
                        break;
                    }
                }
                // A non-passing v1 stays unvisited so it can keep bridging.
                if (((j - begin >= (size_t)g.M_beta) && keep_expanding) ||
                    g.gamma == 1) {
                    size_t b2, e2;
                    g.neighbor_range(v1, 0, &b2, &e2);
                    for (size_t j2 = b2; j2 < e2; j2++) {
                        sidx_t v2 = g.neighbors[j2];
                        if (v2 < 0)
                            break;
                        if (!filt[v2])
                            continue; // 2nd-hop bridges are not enqueued
                        num_found++;
                        if (!ws.seen(v2)) {
                            ws.mark(v2);
                            float d2 = l2sq(q, xb + (size_t)v2 * d, d);
                            offer(v2, d2);
                            cands.push((hybrid::tableint)v2, d2);
                        }
                        if (num_found >= found_cap) {
                            keep_expanding = false;
                            break; // ends this 2nd-hop scan only
                        }
                    }
                }
            }
        }
    }

    std::vector<sidx_t> out(res.size());
    for (size_t i = res.size(); i-- > 0;) { // nearest first
        out[i] = res.top().second;
        res.pop();
    }
    return out;
}

} // namespace acornsearch
