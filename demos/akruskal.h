/*
 * akruskal.h -- attribute-aware Kruskal window order.
 *
 * Plain Kruskal (simjoin_core.h::build_window_order) sorts the candidate edges
 * by geometric length alone, so the window order it produces is completely
 * blind to the join predicate. The approximate MST in mst_construct.h goes to
 * the other extreme: it picks a same-label parent whenever one appears in the
 * first delta candidates, whatever that costs in length.
 *
 * This is the middle ground. Keep Kruskal exactly as it is -- same candidate
 * edge set, same union-find, same "cheapest edge that joins two components"
 * rule -- but sort by a PENALISED length:
 *
 *     key(u,v) = len(u,v)             if label[u] == label[v]
 *              = (1 + theta)*len(u,v) if label[u] != label[v]
 *
 * with theta > 0. A cross-label edge has to be 1/(1+theta) shorter than a
 * same-label rival to still be preferred, so the tree drifts toward same-label
 * parents as theta grows, and theta = 0 reproduces plain Kruskal exactly.
 *
 * `len` is the true L2 distance, not the squared one the rest of the code sorts
 * by: (1+theta) scales a LENGTH, and scaling d^2 by (1+theta) would instead be
 * scaling the length by sqrt(1+theta) -- a different (weaker) penalty. The
 * squared form is fine for plain Kruskal only because squaring is monotone and
 * the ordering is all that matters there; once the keys are rescaled per edge
 * that no longer holds.
 *
 * Nothing here modifies hnswlib, faiss, or the existing SimJoin path. The
 * output is an ordinary WindowOrder the unmodified driver consumes as-is.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <queue>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bench_utils.h"
#include "simjoin_core.h"

namespace akr {

using hnswlib::linklistsizeint;
using hnswlib::tableint;

struct AkStats {
    double theta = 0.0;
    size_t n_edges = 0;      // tree edges (always N: |X| + y0 spans X u {y0})
    size_t same_label = 0;   // tree edges whose endpoints share a label
    size_t cross_label = 0;
    size_t changed = 0;      // tree edges absent from the theta = 0 tree
    double weight_true = 0;  // sum of TRUE L2 lengths (comparable across theta)
    double weight_key = 0;   // sum of penalised keys (what Kruskal minimised)
    double build_s = 0;      // Kruskal only; the shared harvest is reported once

    double same_frac() const {
        return n_edges ? (double)same_label / (double)n_edges : 0.0;
    }
    double changed_frac() const {
        return n_edges ? (double)changed / (double)n_edges : 0.0;
    }
};

// One undirected candidate edge, in EXTERNAL label space. Endpoint N is y0.
struct AkEdge {
    float len;  // true L2 distance
    int a, b;   // a < b
};

// 64-bit key for an undirected edge, so the theta = 0 tree can be looked up in
// a flat hash set instead of a std::set of pairs (N is up to 1e6 here).
static inline uint64_t ekey(int a, int b) {
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

/*
 * Harvest the candidate edge set: X's HNSW base-layer adjacency plus the y0
 * star. This is deliberately byte-for-byte the same set build_window_order
 * uses (including its lu >= lv dedup, which drops the ~1.6% of undirected
 * edges present only in the high->low direction) so that theta is the ONLY
 * difference between the trees being compared. Fixing the dedup here would
 * make "edges changed" mix two unrelated effects.
 */
inline std::vector<AkEdge> harvest_edges(
        hnswlib::HierarchicalNSW<float>& xindex,
        const float* xX,
        size_t N,
        size_t d) {
    std::vector<AkEdge> edges;
    for (tableint u = 0; u < (tableint)N; u++) {
        int lu = (int)xindex.getExternalLabel(u);
        unsigned int* d0 = (unsigned int*)xindex.get_linklist0(u);
        int size0 = xindex.getListCount((linklistsizeint*)d0);
        tableint* nbr0 = (tableint*)(d0 + 1);
        for (int i = 0; i < size0; i++) {
            tableint v = nbr0[i];
            int lv = (int)xindex.getExternalLabel(v);
            if (lu >= lv)
                continue;
            edges.push_back({std::sqrt(dist2_nodes(xindex, u, v)), lu, lv});
        }
    }
    return edges;
}

inline void harvest_y0_edges(
        hnswlib::HierarchicalNSW<float>& xindex,
        const float* xX,
        size_t N,
        size_t d,
        const void* y0vec,
        std::vector<AkEdge>* edges) {
    for (int i = 0; i < (int)N; i++) {
        float w = xindex.fstdistfunc_(
                xX + (size_t)i * d, y0vec, xindex.dist_func_param_);
        edges->push_back({std::sqrt(w), i, (int)N});
    }
}

// Kruskal over `edges` with the attribute-aware key, then root at y0 (= N) and
// BFS so parents precede children -- the same rooting build_window_order does.
// `ref` (may be null) is the theta = 0 tree; tree edges missing from it are
// counted as changed.
inline WindowOrder kruskal_aware(
        const std::vector<AkEdge>& edges,
        size_t N,
        const std::vector<int>& labels,
        int y0label,
        double theta,
        const std::unordered_set<uint64_t>* ref,
        AkStats* st,
        std::unordered_set<uint64_t>* tree_out) {
    double tb = bench::elapsed();
    auto lab = [&](int x) { return x == (int)N ? y0label : labels[x]; };

    std::vector<std::pair<float, uint32_t>> keyed(edges.size());
    for (size_t i = 0; i < edges.size(); i++) {
        const AkEdge& e = edges[i];
        float k = (lab(e.a) == lab(e.b)) ? e.len
                                         : (float)((1.0 + theta) * e.len);
        keyed[i] = {k, (uint32_t)i};
    }
    // Deterministic order: ties broken by edge index, so theta = 0 is
    // reproducible and "changed" never counts a tie that std::sort happened to
    // resolve differently between two runs.
    std::sort(keyed.begin(), keyed.end(),
              [](const std::pair<float, uint32_t>& a,
                 const std::pair<float, uint32_t>& b) {
                  return a.first != b.first ? a.first < b.first
                                            : a.second < b.second;
              });

    DSU dsu((int)N + 1);
    std::vector<std::vector<int>> adj(N + 1);
    if (st) {
        *st = AkStats();
        st->theta = theta;
    }
    if (tree_out)
        tree_out->clear();
    size_t added = 0;
    for (const auto& kv : keyed) {
        const AkEdge& e = edges[kv.second];
        if (!dsu.unite(e.a, e.b))
            continue;
        adj[e.a].push_back(e.b);
        adj[e.b].push_back(e.a);
        if (tree_out)
            tree_out->insert(ekey(e.a, e.b));
        if (st) {
            st->n_edges++;
            if (lab(e.a) == lab(e.b))
                st->same_label++;
            else
                st->cross_label++;
            st->weight_true += e.len;
            st->weight_key += kv.first;
            if (ref && !ref->count(ekey(e.a, e.b)))
                st->changed++;
        }
        if (++added == N)
            break;
    }

    WindowOrder wo;
    wo.parent.assign(N, -1);
    wo.order.reserve(N);
    std::vector<char> seen(N + 1, 0);
    std::queue<int> bfs;
    bfs.push((int)N);
    seen[N] = 1;
    while (!bfs.empty()) {
        int u = bfs.front();
        bfs.pop();
        for (int v : adj[u]) {
            if (seen[v])
                continue;
            seen[v] = 1;
            wo.parent[v] = (u == (int)N) ? -1 : u;
            wo.order.push_back(v);
            bfs.push(v);
        }
    }
    if (st)
        st->build_s = bench::elapsed() - tb;
    return wo;
}

/*
 * Build one order per theta from a single shared harvest. The harvest is the
 * expensive half (it computes a distance per candidate edge); each extra theta
 * is just a re-sort plus a union-find pass, so a whole sweep costs barely more
 * than one order.
 *
 * `thetas` is used as given. Index 0 of the returned vectors is always the
 * theta = 0 reference tree (prepended if the caller did not ask for it), which
 * is what `changed` is measured against.
 */
inline void build_orders_for_thetas(
        hnswlib::HierarchicalNSW<float>& xindex,
        const float* xX,
        size_t N,
        size_t d,
        const void* y0vec,
        const std::vector<int>& labels,
        int y0label,
        const std::vector<double>& thetas,
        std::vector<WindowOrder>* orders_out,
        std::vector<AkStats>* stats_out,
        double* harvest_s = nullptr) {
    double th0 = bench::elapsed();
    std::vector<AkEdge> edges = harvest_edges(xindex, xX, N, d);
    harvest_y0_edges(xindex, xX, N, d, y0vec, &edges);
    if (harvest_s)
        *harvest_s = bench::elapsed() - th0;

    std::vector<double> ts;
    ts.push_back(0.0); // the reference, always first
    for (double t : thetas)
        if (t > 0.0)
            ts.push_back(t);

    orders_out->clear();
    stats_out->clear();
    std::unordered_set<uint64_t> ref;
    for (size_t i = 0; i < ts.size(); i++) {
        AkStats st;
        std::unordered_set<uint64_t> tree;
        WindowOrder wo = kruskal_aware(edges, N, labels, y0label, ts[i],
                                       i == 0 ? nullptr : &ref, &st,
                                       i == 0 ? &tree : nullptr);
        if (i == 0)
            ref.swap(tree);
        orders_out->push_back(std::move(wo));
        stats_out->push_back(st);
    }
}

} // namespace akr
