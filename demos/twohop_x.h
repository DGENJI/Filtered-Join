/*
 * twohop_x.h -- a configurable fork of the two-hop base-layer search, for the
 * phase-2 exploration. hybrid_hnsw.h is NOT modified: every finished
 * experiment depends on it, so variants live here instead.
 *
 * With default Opts, twohop() is a line-for-line copy of the TWO_HOP branch of
 * hybrid::searchBaseLayer (hybrid_hnsw.h:349-423), and slide() is
 * filtered_slide's two-hop path (simjoin_core.h:117-122). The driver checks that
 * equivalence bit-for-bit (method "thx_combo" == "combo").
 *
 * Options:
 *   cap_new_only  ACORN counts every filter-passer it SEES toward the 2M cap,
 *                 before the visited check (ACORN.cpp:1290, :1347). With reuse
 *                 seeds that is a problem: hundreds of seeds are pre-marked
 *                 visited, so any expansion near them burns its cap on nodes it
 *                 cannot add and stops. With this flag only NEWLY visited
 *                 passers count.
 *   add_descent   append a fresh greedyDescend entry to the seeds, as the
 *                 shipped filtered_slide always does (simjoin_core.h:118).
 *
 * Also: exact_class(), an exact filtered top-k over one label's inverted list.
 */
#pragma once

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "dist_counter.h"
#include "hnswlib/hnswlib.h"
#include "hybrid_hnsw.h"

namespace thx {

using hybrid::tableint;
using hnswlib::linklistsizeint;

struct Opts {
    bool cap_new_only = false;   // false = ACORN-faithful
    bool add_descent = true;     // true  = shipped filtered_slide
};

template <typename FilterFn>
hybrid::ResultHeap<float> twohop(hnswlib::HierarchicalNSW<float>& index,
                                 const void* query, size_t ef,
                                 const FilterFn& keep,
                                 const std::vector<tableint>& seeds,
                                 const Opts& o) {
    using dist_t = float;
    hybrid::ResultHeap<dist_t> top_candidates;
    if (index.cur_element_count == 0 || seeds.empty())
        return top_candidates;
    auto dist_to = [&](tableint id) -> dist_t {
        distc::tick();
        return index.fstdistfunc_(query, index.getDataByInternalId(id),
                                  index.dist_func_param_);
    };
    hnswlib::VisitedList* vl = index.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type* visited = vl->mass;
    hnswlib::vl_type tag = vl->curV;
    auto pushResult = [&](tableint id, dist_t d) {
        top_candidates.emplace(d, id);
        if (top_candidates.size() > ef)
            top_candidates.pop();
    };

    hybrid::MinimaxHeap<dist_t> frontier((int)ef);
    for (tableint s : seeds) {
        if (visited[s] == tag)
            continue;
        visited[s] = tag;
        dist_t ds = dist_to(s);
        frontier.push(s, ds);
        if (keep(s))
            pushResult(s, ds);
    }
    auto offer = [&](tableint id, dist_t d) {
        frontier.push(id, d);
        pushResult(id, d);
    };
    const int found_cap = 2 * (int)index.maxM_;
    while (frontier.size() > 0) {
        dist_t d0;
        tableint v0 = frontier.pop_min(&d0);
        if (v0 == hybrid::kTomb)
            break;
        if (frontier.count_below(d0) >= (int)ef)
            break;
        unsigned int* d0p = (unsigned int*)index.get_linklist0(v0);
        int size0 = index.getListCount((linklistsizeint*)d0p);
        tableint* nbr0 = (tableint*)(d0p + 1);
        int num_found = 0;
        for (int i = 0; i < size0; i++) {
            tableint v1 = nbr0[i];
            bool p1 = keep(v1);
            if (p1 && !o.cap_new_only)
                num_found++;                  // ACORN: count before the visited check
            if (visited[v1] == tag)
                continue;
            if (p1) {
                visited[v1] = tag;
                offer(v1, dist_to(v1));
                if (o.cap_new_only)
                    num_found++;              // only a NEW passer counts
                if (num_found >= found_cap)
                    break;
            }
            unsigned int* d1 = (unsigned int*)index.get_linklist0(v1);
            int size1 = index.getListCount((linklistsizeint*)d1);
            tableint* nbr1 = (tableint*)(d1 + 1);
            for (int j = 0; j < size1; j++) {
                tableint v2 = nbr1[j];
                if (!keep(v2))
                    continue;
                if (o.cap_new_only) {
                    if (visited[v2] == tag)
                        continue;
                    visited[v2] = tag;
                    offer(v2, dist_to(v2));
                    if (++num_found >= found_cap)
                        break;
                } else {
                    num_found++;
                    if (visited[v2] != tag) {
                        visited[v2] = tag;
                        offer(v2, dist_to(v2));
                    }
                    if (num_found >= found_cap)
                        break;
                }
            }
        }
    }
    index.visited_list_pool_->releaseVisitedList(vl);
    return top_candidates;
}

// filtered_slide's two-hop path, with the options exposed.
template <typename FilterFn>
std::vector<tableint> slide(hnswlib::HierarchicalNSW<float>& index,
                            const void* query, size_t k, size_t ef,
                            const FilterFn& keep,
                            const std::vector<tableint>& seeds, const Opts& o) {
    std::vector<tableint> s = seeds;
    if (o.add_descent || s.empty())
        s.push_back(hybrid::greedyDescend(index, query));
    auto top = twohop(index, query, ef, keep, s, o);
    return hybrid::heapInternalIds(std::move(top), k);
}

// Exact filtered top-k over one label's inverted list. `rows` are external ids
// (rows of xb), ascending for locality. Returned as internal ids, FARTHEST FIRST
// -- the same order heapInternalIds produces, so a window filled here behaves
// exactly like one filled by a search when a child pre-expands from it.
inline std::vector<tableint> exact_class(
        const float* xb, size_t d, const std::vector<int>& rows,
        const float* q, size_t k, hnswlib::DISTFUNC<float> fn, void* prm,
        const std::vector<tableint>& ext2int,
        std::vector<std::pair<float, int>>& scratch) {
    scratch.clear();
    scratch.reserve(rows.size());
    for (int r : rows) {
        distc::tick();
        scratch.emplace_back(fn(q, xb + (size_t)r * d, prm), r);
    }
    size_t kk = std::min(k, scratch.size());
    std::partial_sort(scratch.begin(), scratch.begin() + kk, scratch.end());
    std::vector<tableint> out(kk);
    for (size_t i = 0; i < kk; i++)
        out[kk - 1 - i] = ext2int[scratch[i].second];   // farthest first
    return out;
}

} // namespace thx
