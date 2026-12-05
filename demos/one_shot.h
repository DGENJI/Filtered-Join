/*
 * one_shot.h -- the "one-shot" filtered join step.
 *
 * SimJoin + two-hop + AMST, with one change: when a probe's AMST parent carries
 * the SAME attribute, skip the beam search entirely. The parent's result set is
 * already k points that pass this probe's filter, so instead of walking, take
 * that set, expand it two hops in the HNSW graph, keep whatever passes the
 * filter, and return the k nearest. One pass, no frontier, no iteration.
 *
 * When the parent's attribute differs (or there is no parent, or its window is
 * empty) there is no such shortcut, and the probe falls back to the ordinary
 * filtered_slide two-hop search -- so `ef` still matters, but only for that
 * fallback half of the workload.
 *
 * The candidate set is exactly
 *     seeds  u  N(seeds)  u  N(N(seeds))
 * deduplicated by a visited stamp. Non-passing nodes are still traversed (they
 * are the bridges that make the second hop worth anything), but a distance is
 * computed only for nodes that pass, which is what keeps the cost bounded at
 * low selectivity.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "dist_counter.h"
#include "hnswlib/hnswlib.h"

namespace oneshot {

using hnswlib::labeltype;
using hnswlib::linklistsizeint;
using hnswlib::tableint;

// Reused across probes: a visited stamp over Y plus the discovery pool, so a
// probe costs no allocation.
struct Workspace {
    std::vector<uint32_t> visited;
    std::vector<tableint> pool;
    uint32_t tag = 0;
    void reset(size_t n) {
        if (visited.size() < n)
            visited.assign(n, 0u);
        if (++tag == 0u) {
            std::fill(visited.begin(), visited.end(), 0u);
            tag = 1u;
        }
        pool.clear();
    }
    bool seen(tableint v) const { return visited[v] == tag; }
    bool mark(tableint v) {
        if (visited[v] == tag)
            return false;
        visited[v] = tag;
        return true;
    }
};

/*
 * One-shot answer for a probe whose parent shares its attribute.
 * `seeds` are the parent's results (internal ids). Returns up to k internal
 * ids, nearest first.
 */
template <typename KeepFn>
inline std::vector<tableint> answer(
        hnswlib::HierarchicalNSW<float>& index,
        const void* query,
        size_t k,
        const std::vector<tableint>& seeds,
        KeepFn keep,
        Workspace& ws) {
    ws.reset(index.cur_element_count);
    for (tableint s : seeds)
        if (ws.mark(s))
            ws.pool.push_back(s);

    auto expand = [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            unsigned int* ll = (unsigned int*)index.get_linklist0(ws.pool[i]);
            int sz = index.getListCount((linklistsizeint*)ll);
            tableint* nbr = (tableint*)(ll + 1);
            for (int j = 0; j < sz; j++)
                if (ws.mark(nbr[j]))
                    ws.pool.push_back(nbr[j]);
        }
    };
    const size_t h0 = ws.pool.size();
    expand(0, h0);                    // hop 1
    const size_t h1 = ws.pool.size();
    expand(h0, h1);                   // hop 2 (bridges through non-passers)

    // distance only for filter-passing candidates
    std::priority_queue<std::pair<float, tableint>> heap;   // max-heap, keep k
    for (tableint id : ws.pool) {
        if (!keep(id))
            continue;
        distc::tick();
        float dist = index.fstdistfunc_(query, index.getDataByInternalId(id),
                                        index.dist_func_param_);
        if (heap.size() < k) {
            heap.emplace(dist, id);
        } else if (dist < heap.top().first) {
            heap.pop();
            heap.emplace(dist, id);
        }
    }
    std::vector<tableint> out(heap.size());
    for (size_t r = heap.size(); r-- > 0;) {   // nearest first
        out[r] = heap.top().second;
        heap.pop();
    }
    return out;
}

} // namespace oneshot
