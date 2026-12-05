/*
 * foundation_amst.h -- "foundation AMST" window order.
 *
 * The plain AMST is approximate from its very first edge: node 2 picks its
 * parent from a candidate list of one, node 3 from a list of two, and so on, so
 * the top of the tree -- the part every later probe inherits -- is built from
 * almost no information. This variant fixes that top.
 *
 *   1. Insert the first F points into the HNSW index and record NOTHING.
 *   2. Once those F are in, build a proper MST over them with attribute-aware
 *      Kruskal (demos/akruskal.h): every pairwise candidate edge the HNSW graph
 *      over those F points offers, sorted by the penalised length
 *      (1+theta)*len for cross-label edges. That is the "foundation".
 *   3. Every later point reverts to the AMST rule: take its efC approximate
 *      nearest already-inserted neighbours, attach to the nearest one sharing
 *      its label within the first `delta`, else to the nearest overall.
 *
 * F >= nx degenerates to pure attribute-aware Kruskal over all of X (step 3
 * never runs), which is a useful end of the sweep rather than a bug -- but it
 * also makes `delta` meaningless, so callers should not sweep delta there.
 *
 * The foundation's candidate edges come from an HNSW graph over just those F
 * points, which can be disconnected; any components Kruskal leaves separate are
 * stitched to component 0 afterwards so the result is always a spanning tree.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_set>
#include <vector>

#include "akruskal.h"
#include "bench_utils.h"
#include "hybrid_hnsw.h"
#include "mst_construct.h"
#include "simjoin_core.h"

namespace famst {

struct Stats {
    size_t nx = 0;
    size_t f_used = 0;        // min(F, nx)
    size_t foundation_edges = 0;
    size_t stitched = 0;      // extra edges added to span a disconnected graph
    size_t later_same_label = 0;
    size_t later_fallback = 0;
    double build_s = 0;
    double same_frac = 0;
};

// Attribute-aware Kruskal over the first `nf` points only. Fills parent[0..nf)
// with a rooted tree (exactly one -1).
inline void foundation_tree(
        const float* xX,
        size_t nf,
        size_t d,
        const std::vector<int>& labels,
        double theta,
        size_t M,
        size_t efC,
        std::vector<int>* parent,
        Stats* st) {
    auto h = bench::build_index(xX, nf, d, M, efC);
    std::vector<akr::AkEdge> edges = akr::harvest_edges(h->index, xX, nf, d);

    std::vector<std::pair<float, uint32_t>> keyed(edges.size());
    for (size_t i = 0; i < edges.size(); i++) {
        const akr::AkEdge& e = edges[i];
        float k = (labels[e.a] == labels[e.b])
                          ? e.len
                          : (float)((1.0 + theta) * e.len);
        keyed[i] = {k, (uint32_t)i};
    }
    std::sort(keyed.begin(), keyed.end(),
              [](const std::pair<float, uint32_t>& a,
                 const std::pair<float, uint32_t>& b) {
                  return a.first != b.first ? a.first < b.first
                                            : a.second < b.second;
              });

    DSU dsu((int)nf);
    std::vector<std::vector<int>> adj(nf);
    size_t added = 0;
    for (const auto& kv : keyed) {
        const akr::AkEdge& e = edges[kv.second];
        if (!dsu.unite(e.a, e.b))
            continue;
        adj[e.a].push_back(e.b);
        adj[e.b].push_back(e.a);
        if (++added == nf - 1)
            break;
    }
    st->foundation_edges = added;
    // The HNSW graph over F points need not be connected; stitch what is left.
    for (size_t i = 1; i < nf; i++) {
        if (dsu.find((int)i) != dsu.find(0)) {
            dsu.unite((int)i, 0);
            adj[i].push_back(0);
            adj[0].push_back((int)i);
            st->stitched++;
        }
    }
    // root at 0, BFS so every node has a parent
    std::vector<char> seen(nf, 0);
    std::vector<int> q{0};
    seen[0] = 1;
    (*parent)[0] = -1;
    for (size_t h2 = 0; h2 < q.size(); h2++) {
        int u = q[h2];
        for (int v : adj[u])
            if (!seen[v]) {
                seen[v] = 1;
                (*parent)[v] = u;
                q.push_back(v);
            }
    }
}

/*
 * Build X's HNSW index and the foundation-AMST parent array in one pass.
 * Returns the index (needed later by attach_entry_point).
 */
inline std::unique_ptr<bench::HnswIndex> build(
        const float* xX,
        size_t nx,
        size_t d,
        const std::vector<int>& labels,
        size_t F,
        size_t delta,
        double theta,
        size_t M,
        size_t efC,
        std::vector<int>* parent_out,
        Stats* st) {
    const size_t nf = std::min(F, nx);
    *st = Stats();
    st->nx = nx;
    st->f_used = nf;
    parent_out->assign(nx, -1);
    double t0 = bench::elapsed();

    foundation_tree(xX, nf, d, labels, theta, M, efC, parent_out, st);

    auto h = std::unique_ptr<bench::HnswIndex>(
            new bench::HnswIndex(d, nx, M, efC));
    hnswlib::HierarchicalNSW<float>& index = h->index;
    std::vector<std::pair<float, tableint>> cands;
    std::vector<int> clab;
    for (size_t i = 0; i < nx; i++) {
        const float* q = xX + i * d;
        if (i >= nf && index.cur_element_count > 0) {
            // same candidate retrieval the plain AMST uses
            tableint ep = hybrid::greedyDescend(index, q);
            auto top = hybrid::searchBaseLayer(index, q, efC, keep_all,
                                               std::vector<tableint>{ep},
                                               hybrid::SearchMode::BEAM);
            cands.clear();
            cands.reserve(top.size());
            while (!top.empty()) {
                cands.push_back(top.top());
                top.pop();
            }
            std::sort(cands.begin(), cands.end(),
                      [](const std::pair<float, tableint>& a,
                         const std::pair<float, tableint>& b) {
                          return a.first < b.first;
                      });
            clab.clear();
            clab.reserve(cands.size());
            for (const auto& c : cands)
                clab.push_back((int)index.getExternalLabel(c.second));

            size_t lim = std::min(delta, cands.size());
            int chosen = -1;
            for (size_t c = 0; c < lim; c++)
                if (labels[clab[c]] == labels[i]) {
                    chosen = clab[c];
                    st->later_same_label++;
                    break;
                }
            if (chosen < 0 && !cands.empty()) {
                chosen = clab[0];
                st->later_fallback++;
            }
            (*parent_out)[i] = chosen;
        }
        index.addPoint(q, i);
    }
    size_t link = 0, same = 0;
    for (size_t i = 0; i < nx; i++)
        if ((*parent_out)[i] >= 0) {
            link++;
            same += (labels[(*parent_out)[i]] == labels[i]);
        }
    st->same_frac = link ? (double)same / link : 0.0;
    st->build_s = bench::elapsed() - t0;
    return h;
}

} // namespace famst
