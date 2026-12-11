/*
 * fkruskal.h -- FILTER-aware Kruskal window order.
 *
 * demos/akruskal.h penalises an edge whose endpoints carry different labels:
 *     key = len * (1 + theta)          if label[u] != label[v]
 * That encodes "a parent is compatible iff it has my label", which is exactly
 * right for an equality filter and wrong for any other: under y.attr != x.attr
 * two probes with different labels still share ~99% of their passing sets.
 *
 * Here the penalty is the dissimilarity of the two endpoints' PASSING SETS,
 * computed from the filter alone (F::pass, explore/filters.h):
 *     P(a)   = { y in Y : F::pass(a, y.attr) }
 *     w(u,v) = 1 - |P(a_u) n P(a_v)| / |P(a_u) u P(a_v)|      (Jaccard distance)
 *     key    = len * (1 + theta * w(u,v))
 * Under "eq" w is 0 for equal labels and 1 otherwise, so this IS akruskal with
 * the same theta. Under "neq" w ~ 0.01, so the tree stays ~plain Kruskal.
 *
 * Same candidate edges (akr::harvest_edges + the y0 star), same union-find,
 * same deterministic tie-break and y0-rooted BFS as akr::kruskal_aware; only
 * the key differs. Nothing in demos/ is modified.
 */
#pragma once

#include <algorithm>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "demos/akruskal.h"

namespace fkr {

// Jaccard distance between passing sets of every pair of attributes in `xs`
// (probe attributes, plus y0's), from the base attribute histogram.
template <typename F>
struct PassDissim {
    std::unordered_map<int, int> idx;   // attribute -> row/col
    std::vector<float> w;               // n x n
    size_t n = 0;
    PassDissim(const std::vector<int>& xs, const std::vector<int>& attrY) {
        std::unordered_map<int, size_t> h;
        for (int a : attrY) h[a]++;
        std::vector<std::pair<int, size_t>> hv(h.begin(), h.end());
        for (int a : xs) if (!idx.count(a)) idx[a] = (int)n++;
        std::vector<int> attr(n);
        for (auto& kv : idx) attr[kv.second] = kv.first;
        // pass bitmap over distinct base attributes, then pairwise |A n B|
        std::vector<std::vector<char>> pb(n, std::vector<char>(hv.size()));
        std::vector<double> sz(n, 0);
        for (size_t i = 0; i < n; i++)
            for (size_t t = 0; t < hv.size(); t++)
                if ((pb[i][t] = F::pass(attr[i], hv[t].first))) sz[i] += hv[t].second;
        w.assign(n * n, 0.f);
        for (size_t i = 0; i < n; i++)
            for (size_t j = i + 1; j < n; j++) {
                double inter = 0;
                for (size_t t = 0; t < hv.size(); t++)
                    if (pb[i][t] && pb[j][t]) inter += hv[t].second;
                double uni = sz[i] + sz[j] - inter;
                float d = uni > 0 ? (float)(1.0 - inter / uni) : 0.f;
                w[i * n + j] = w[j * n + i] = d;
            }
    }
    float operator()(int a, int b) const { return w[idx.at(a) * n + idx.at(b)]; }
};

struct Stats { double mean_w = 0, same_attr = 0, weight_true = 0; };

// Kruskal over `edges` (endpoint N = y0) with key = len * (1 + theta * w).
template <typename WFn>
inline WindowOrder kruskal_weighted(const std::vector<akr::AkEdge>& edges, size_t N,
                                    const std::vector<int>& attrs, int y0attr,
                                    double theta, const WFn& wfn, Stats* st) {
    auto at = [&](int x) { return x == (int)N ? y0attr : attrs[x]; };
    std::vector<std::pair<float, uint32_t>> keyed(edges.size());
    for (size_t i = 0; i < edges.size(); i++) {
        const akr::AkEdge& e = edges[i];
        keyed[i] = {(float)(e.len * (1.0 + theta * wfn(at(e.a), at(e.b)))), (uint32_t)i};
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
    });
    DSU dsu((int)N + 1);
    std::vector<std::vector<int>> adj(N + 1);
    size_t added = 0;
    Stats s;
    for (const auto& kv : keyed) {
        const akr::AkEdge& e = edges[kv.second];
        if (!dsu.unite(e.a, e.b)) continue;
        adj[e.a].push_back(e.b);
        adj[e.b].push_back(e.a);
        s.mean_w += wfn(at(e.a), at(e.b));
        s.same_attr += (at(e.a) == at(e.b));
        s.weight_true += e.len;
        if (++added == N) break;
    }
    if (added) { s.mean_w /= added; s.same_attr /= added; }
    if (st) *st = s;
    WindowOrder wo;
    wo.parent.assign(N, -1);
    wo.order.reserve(N);
    std::vector<char> seen(N + 1, 0);
    std::queue<int> bfs;
    bfs.push((int)N);
    seen[N] = 1;
    while (!bfs.empty()) {
        int u = bfs.front(); bfs.pop();
        for (int v : adj[u]) {
            if (seen[v]) continue;
            seen[v] = 1;
            wo.parent[v] = (u == (int)N) ? -1 : u;
            wo.order.push_back(v);
            bfs.push(v);
        }
    }
    return wo;
}

} // namespace fkr
