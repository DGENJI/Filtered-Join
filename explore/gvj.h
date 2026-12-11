/*
 * gvj.h -- Graph-Voronoi Join (GVJ): a join-time, filter-restricted partition
 * induced by the existing HNSW graph, probed cell-major with GEMM.
 *
 * Setting. A filtered join X ⋈_F Y: every probe x needs its top-k among its
 * passing set P(x.attr) = { y : F::pass(x.attr, y.attr) }. Probes with equal
 * attributes share one passing set, so the join splits into groups (P, X_P).
 * For a small P, batched exact (blockjoin.h) is unbeatable. For a LARGE P every
 * probe of the group re-scans all of P -- that is where the time goes.
 *
 * GVJ, per large passing set P (built inside the timed join, once per group):
 *   1. Seeds. The HNSW hierarchy is already a uniform sample of Y: the members
 *      of P that live on upper layers. Take ~alpha*sqrt(|P|) of them.
 *   2. Cells. Multi-source BFS over the level-0 graph, walking only through
 *      members of P: each member joins the cell of the seed that reaches it
 *      first. ZERO distance computations. Members the walk cannot reach (P's
 *      subgraph is not connected) are assigned to the nearest cell mean.
 *   3. Centroids. Cell means (one pass over P).
 *   4. Probe-major selection. One GEMM scores every probe of the group against
 *      every centroid; probe x keeps its nprobe nearest cells.
 *   5. Cell-major scan. Invert the selection: for each cell, the probes that
 *      chose it. Gather the cell's rows ONCE, score them against all those
 *      probes with ONE GEMM, update their top-k heaps. A per-query system reads
 *      a cell once per query; the join reads it once per batch.
 * Exact distances throughout (GEMM, then the heaps hold exact scores), so the
 * only approximation is which cells a probe visits (nprobe).
 *
 * A permissive passing set (e.g. x.attr != y.attr, ~90% of Y) is not given its
 * own partition: one partition of ALL of Y is shared by every such group and
 * rows failing F are skipped in the heap update.
 *
 * Nothing here touches hnswlib, faiss or any index construction: GVJ only READS
 * the graph (levels, level-0 links).
 */
#pragma once

#include <mkl/mkl_cblas.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

#include "demos/dist_counter.h"
#include "hnswlib/hnswlib.h"

namespace gvj {

using hnswlib::tableint;

struct Partition {
    size_t d = 0, ncell = 0;
    std::vector<int> rows;      // external ids of the members, grouped by cell
    std::vector<size_t> start;  // cell c = rows[start[c] .. start[c+1])
    std::vector<float> cent;    // ncell x d, cell means
    std::vector<float> cn;      // |cent|^2
    std::vector<int> cellof;    // per INTERNAL id: its cell, -1 = not a member
    size_t unreached = 0;       // members the BFS could not reach
};

struct Workspace {
    std::vector<int> stamp, cellof;   // per internal id
    int epoch = 0;
    std::vector<tableint> q;
    std::vector<float> X, Y, yn, G;
    std::vector<int> vis;             // per internal id, refinement visited
    int vepoch = 0;
};

// Build the partition of `members` (external row ids).
inline void build(hnswlib::HierarchicalNSW<float>& index, const float* xb, size_t d,
                  const std::vector<int>& members, const std::vector<tableint>& ext2int,
                  double alpha, Partition& P, Workspace& w, bool lloyd = false) {
    const size_t n = members.size(), N = index.cur_element_count;
    if (w.stamp.size() < N) { w.stamp.assign(N, 0); w.cellof.assign(N, -1); }
    const int ep = ++w.epoch;                // stamp == ep  <=> member
    for (int r : members) { tableint u = ext2int[r]; w.stamp[u] = ep; w.cellof[u] = -1; }

    // 1. seeds: highest-level members first, deterministic, ~alpha*sqrt(n)
    size_t target = std::max<size_t>(1, (size_t)llround(alpha * std::sqrt((double)n)));
    target = std::min(target, n);
    std::vector<std::pair<int, int>> lv;     // (-level, row) for level >= 1
    for (int r : members) {
        int l = index.element_levels_[ext2int[r]];
        if (l >= 1) lv.emplace_back(-l, r);
    }
    std::sort(lv.begin(), lv.end());
    std::vector<int> seeds;
    if (lv.size() >= target) {               // even stride over level>=1 members,
        const double step = (double)lv.size() / target;   // top levels included
        for (size_t i = 0; i < target; i++) seeds.push_back(lv[(size_t)(i * step)].second);
    } else {
        for (auto& p : lv) seeds.push_back(p.second);
        const double step = (double)n / (target - seeds.size());
        for (size_t i = 0; seeds.size() < target && i * step < n; i++) {
            int r = members[(size_t)(i * step)];
            if (index.element_levels_[ext2int[r]] == 0) seeds.push_back(r);
        }
    }
    const size_t C = seeds.size();

    // 2. multi-source BFS through members only
    w.q.clear();
    for (size_t c = 0; c < C; c++) {
        tableint u = ext2int[seeds[c]];
        if (w.cellof[u] < 0) { w.cellof[u] = (int)c; w.q.push_back(u); }
    }
    for (size_t h = 0; h < w.q.size(); h++) {
        tableint u = w.q[h];
        const int cu = w.cellof[u];
        unsigned int* ll = (unsigned int*)index.get_linklist0(u);
        int sz = index.getListCount((hnswlib::linklistsizeint*)ll);
        tableint* nb = (tableint*)(ll + 1);
        for (int j = 0; j < sz; j++) {
            tableint v = nb[j];
            if (w.stamp[v] == ep && w.cellof[v] < 0) { w.cellof[v] = cu; w.q.push_back(v); }
        }
    }

    // 2b. members no walk reaches (nothing links TO them -- common on GloVe's
    //     directed graph) take the cell of a reached member they link to.
    //     Repeated until stable; still zero distances.
    for (int pass = 0; pass < 8; pass++) {
        size_t fixed = 0;
        for (int r : members) {
            tableint u = ext2int[r];
            if (w.cellof[u] >= 0) continue;
            unsigned int* ll = (unsigned int*)index.get_linklist0(u);
            int sz = index.getListCount((hnswlib::linklistsizeint*)ll);
            tableint* nb = (tableint*)(ll + 1);
            for (int j = 0; j < sz; j++)
                if (w.stamp[nb[j]] == ep && w.cellof[nb[j]] >= 0) {
                    w.cellof[u] = w.cellof[nb[j]]; fixed++; break;
                }
        }
        if (!fixed) break;
    }

    // 3. cell means over reached members
    P.d = d; P.ncell = C;
    P.cent.assign(C * d, 0.f);
    std::vector<size_t> cnt(C, 0);
    std::vector<int> orphan;
    for (int r : members) {
        int c = w.cellof[ext2int[r]];
        if (c < 0) { orphan.push_back(r); continue; }
        cnt[c]++;
        const float* v = xb + (size_t)r * d;
        float* m = P.cent.data() + (size_t)c * d;
        for (size_t t = 0; t < d; t++) m[t] += v[t];
    }
    for (size_t c = 0; c < C; c++) {
        float inv = cnt[c] ? 1.f / cnt[c] : 0.f;
        float* m = P.cent.data() + (size_t)c * d;
        if (!cnt[c]) { const float* v = xb + (size_t)seeds[c] * d; std::copy(v, v + d, m); }
        else for (size_t t = 0; t < d; t++) m[t] *= inv;
    }
    P.cn.assign(C, 0.f);
    for (size_t c = 0; c < C; c++) {
        const float* m = P.cent.data() + (size_t)c * d;
        float a = 0; for (size_t t = 0; t < d; t++) a += m[t] * m[t];
        P.cn[c] = a;
    }
    // unreached members -> nearest centroid, one GEMM per block of orphans
    P.unreached = orphan.size();
    const size_t OB = 1024;
    for (size_t o0 = 0; o0 < orphan.size(); o0 += OB) {
        const size_t mo = std::min(OB, orphan.size() - o0);
        w.X.resize(mo * d);
        for (size_t i = 0; i < mo; i++)
            std::copy(xb + (size_t)orphan[o0 + i] * d, xb + (size_t)orphan[o0 + i] * d + d,
                      w.X.begin() + i * d);
        w.G.resize(mo * C);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (MKL_INT)mo, (MKL_INT)C,
                    (MKL_INT)d, 1.f, w.X.data(), (MKL_INT)d, P.cent.data(), (MKL_INT)d, 0.f,
                    w.G.data(), (MKL_INT)C);
        for (size_t i = 0; i < mo; i++) {
            const float* g = w.G.data() + i * C;
            float best = 1e30f; int bc = 0;
            for (size_t c = 0; c < C; c++) {
                float sc = P.cn[c] - 2.f * g[c];
                if (sc < best) { best = sc; bc = (int)c; }
            }
            w.cellof[ext2int[orphan[o0 + i]]] = bc;
        }
    }
    distc::counter() += orphan.size() * C;
    // 3b. optional graph-local Lloyd step: each member moves to the nearest
    //     centroid among its own cell and its member neighbours' cells, then
    //     the means are recomputed. ~(distinct neighbour cells) distances each.
    if (lloyd) {
        auto fn = index.fstdistfunc_; void* prm = index.dist_func_param_;
        std::vector<int> nc(n);
        std::vector<int> cand;
        size_t nd = 0;
        for (size_t i = 0; i < n; i++) {
            const int r = members[i];
            tableint u = ext2int[r];
            cand.clear(); cand.push_back(w.cellof[u]);
            unsigned int* ll = (unsigned int*)index.get_linklist0(u);
            int sz = index.getListCount((hnswlib::linklistsizeint*)ll);
            tableint* nb = (tableint*)(ll + 1);
            for (int j = 0; j < sz; j++)
                if (w.stamp[nb[j]] == ep) {
                    int c = w.cellof[nb[j]];
                    if (c >= 0 && std::find(cand.begin(), cand.end(), c) == cand.end())
                        cand.push_back(c);
                }
            int best = cand[0];
            if (cand.size() > 1) {
                const float* v = xb + (size_t)r * d;
                float bd = 1e30f;
                for (int c : cand) {
                    float dd = fn(v, P.cent.data() + (size_t)c * d, prm);
                    nd++;
                    if (dd < bd) { bd = dd; best = c; }
                }
            }
            nc[i] = best;
        }
        distc::counter() += nd;
        for (size_t i = 0; i < n; i++) w.cellof[ext2int[members[i]]] = nc[i];
        std::fill(P.cent.begin(), P.cent.end(), 0.f);
        std::vector<size_t> cc(C, 0);
        for (int r : members) {
            int c = w.cellof[ext2int[r]]; cc[c]++;
            const float* v = xb + (size_t)r * d;
            float* m = P.cent.data() + (size_t)c * d;
            for (size_t t = 0; t < d; t++) m[t] += v[t];
        }
        for (size_t c = 0; c < C; c++) {
            float* m = P.cent.data() + (size_t)c * d;
            if (!cc[c]) { const float* v = xb + (size_t)seeds[c] * d; std::copy(v, v + d, m); continue; }
            float inv = 1.f / cc[c];
            for (size_t t = 0; t < d; t++) m[t] *= inv;
        }
        for (size_t c = 0; c < C; c++) {
            const float* m = P.cent.data() + (size_t)c * d;
            float a = 0; for (size_t t = 0; t < d; t++) a += m[t] * m[t];
            P.cn[c] = a;
        }
    }
    // 4. group rows by cell (counting sort)
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int r : members) cnt[w.cellof[ext2int[r]]]++;
    P.start.assign(C + 1, 0);
    for (size_t c = 0; c < C; c++) P.start[c + 1] = P.start[c] + cnt[c];
    P.rows.assign(n, 0);
    std::vector<size_t> pos(P.start.begin(), P.start.end() - 1);
    for (int r : members) P.rows[pos[w.cellof[ext2int[r]]]++] = r;
    P.cellof.assign(N, -1);
    for (int r : members) P.cellof[ext2int[r]] = w.cellof[ext2int[r]];
}

// Restrict a partition G (normally of ALL of Y) to `members`: their rows grouped
// by G's cells, keeping only non-empty cells and their centroids. O(|members|),
// zero distance computations -- every passing set gets its cells for free from
// one shared graph-Voronoi partition of the whole base.
inline void restrict_to(const Partition& G, const std::vector<int>& members,
                        const std::vector<tableint>& ext2int, Partition& P, bool keep_cellof,
                        const float* xb = nullptr) {   // xb != null: class-member means
    const size_t d = G.d;
    std::vector<size_t> cnt(G.ncell, 0);
    for (int r : members) cnt[G.cellof[ext2int[r]]]++;
    std::vector<int> remap(G.ncell, -1);
    size_t C = 0;
    for (size_t c = 0; c < G.ncell; c++) if (cnt[c]) remap[c] = (int)C++;
    P.d = d; P.ncell = C; P.unreached = 0;
    P.cent.resize(C * d); P.cn.resize(C);
    P.start.assign(C + 1, 0);
    for (size_t c = 0; c < G.ncell; c++) {
        if (remap[c] < 0) continue;
        const size_t nc = (size_t)remap[c];
        std::copy(G.cent.begin() + c * d, G.cent.begin() + c * d + d, P.cent.begin() + nc * d);
        P.cn[nc] = G.cn[c];
        P.start[nc + 1] = cnt[c];
    }
    for (size_t c = 0; c < C; c++) P.start[c + 1] += P.start[c];
    P.rows.assign(members.size(), 0);
    std::vector<size_t> pos(P.start.begin(), P.start.end() - 1);
    for (int r : members) P.rows[pos[remap[G.cellof[ext2int[r]]]]++] = r;
    if (xb) {   // centroid of the passing set's own members in each cell
        for (size_t c = 0; c < C; c++) {
            float* m = P.cent.data() + c * d;
            std::fill(m, m + d, 0.f);
            const size_t b = P.start[c], e = P.start[c + 1];
            for (size_t i = b; i < e; i++) {
                const float* v = xb + (size_t)P.rows[i] * d;
                for (size_t t = 0; t < d; t++) m[t] += v[t];
            }
            const float inv = 1.f / (float)(e - b);
            float a = 0;
            for (size_t t = 0; t < d; t++) { m[t] *= inv; a += m[t] * m[t]; }
            P.cn[c] = a;
        }
    }
    if (keep_cellof) {
        P.cellof.assign(G.cellof.size(), -1);
        for (int r : members) P.cellof[ext2int[r]] = remap[G.cellof[ext2int[r]]];
    } else {
        P.cellof.clear();
    }
}

// Top-k of every probe in `probes` against partition P, visiting each probe's
// nprobe nearest cells, cell-major. skip(probe, row) drops rows failing F.
// out[j]: internal ids of probe j's top-k, FARTHEST FIRST (window layout).
//
// refine > 0: boundary repair. A true neighbour just across a cell boundary is
// usually a graph neighbour of a neighbour already found, so after the cell
// scan each probe checks the level-0 neighbours of its current top-k that are
// members of P but lie in cells it did NOT scan, and repeats from whatever
// entered its top-k, `refine` rounds. Exact distances, per probe.
template <typename Skip>
inline void search(hnswlib::HierarchicalNSW<float>& index, const Partition& P,
                   const float* xX, const std::vector<int>& probes,
                   const float* xb, size_t k, size_t nprobe, int refine, const Skip& skip,
                   const std::vector<tableint>& ext2int,
                   std::vector<std::vector<tableint>>& out, Workspace& w) {
    const size_t m = probes.size(), d = P.d, C = P.ncell;
    out.assign(m, {});
    if (!m) return;
    nprobe = std::max<size_t>(1, std::min(nprobe, C));
    w.X.resize(m * d);
    for (size_t j = 0; j < m; j++)
        std::copy(xX + (size_t)probes[j] * d, xX + (size_t)probes[j] * d + d,
                  w.X.begin() + j * d);
    // probe-major cell selection: one GEMM
    w.G.resize(m * C);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (MKL_INT)m, (MKL_INT)C, (MKL_INT)d,
                1.f, w.X.data(), (MKL_INT)d, P.cent.data(), (MKL_INT)d, 0.f, w.G.data(),
                (MKL_INT)C);
    distc::counter() += m * C;
    std::vector<std::vector<int>> by(C);     // cell -> probes (positions j)
    std::vector<int> sel(m * nprobe);        // probe -> its cells
    std::vector<std::pair<float, int>> sc(C);
    for (size_t j = 0; j < m; j++) {
        const float* g = w.G.data() + j * C;
        for (size_t c = 0; c < C; c++) sc[c] = {P.cn[c] - 2.f * g[c], (int)c};
        std::nth_element(sc.begin(), sc.begin() + (nprobe - 1), sc.end());
        for (size_t i = 0; i < nprobe; i++) {
            by[sc[i].second].push_back((int)j);
            sel[j * nprobe + i] = sc[i].second;
        }
    }
    // cell-major scan
    std::vector<std::vector<std::pair<float, int>>> heaps(m);
    for (auto& h : heaps) h.reserve(k + 1);
    std::vector<float> Xs;
    for (size_t c = 0; c < C; c++) {
        const auto& L = by[c];
        const size_t b0 = P.start[c], nb = P.start[c + 1] - b0;
        if (L.empty() || !nb) continue;
        w.Y.resize(nb * d); w.yn.resize(nb);
        for (size_t i = 0; i < nb; i++) {
            const float* src = xb + (size_t)P.rows[b0 + i] * d;
            float* dst = w.Y.data() + i * d;
            float a = 0; for (size_t t = 0; t < d; t++) { dst[t] = src[t]; a += src[t] * src[t]; }
            w.yn[i] = a;
        }
        const size_t ml = L.size();
        Xs.resize(ml * d);
        for (size_t a = 0; a < ml; a++)
            std::copy(w.X.begin() + (size_t)L[a] * d, w.X.begin() + (size_t)L[a] * d + d,
                      Xs.begin() + a * d);
        std::vector<float> G2(ml * nb);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (MKL_INT)ml, (MKL_INT)nb,
                    (MKL_INT)d, 1.f, Xs.data(), (MKL_INT)d, w.Y.data(), (MKL_INT)d, 0.f,
                    G2.data(), (MKL_INT)nb);
        distc::counter() += ml * nb;
        for (size_t a = 0; a < ml; a++) {
            const size_t j = (size_t)L[a];
            auto& h = heaps[j];
            const float* g = G2.data() + a * nb;
            for (size_t i = 0; i < nb; i++) {
                const int row = P.rows[b0 + i];
                if (skip(j, row)) continue;
                const float dist = w.yn[i] - 2.f * g[i];
                if (h.size() < k) { h.emplace_back(dist, row); std::push_heap(h.begin(), h.end()); }
                else if (dist < h.front().first) {
                    std::pop_heap(h.begin(), h.end());
                    h.back() = {dist, row};
                    std::push_heap(h.begin(), h.end());
                }
            }
        }
    }
    if (refine > 0) {
        const size_t N = index.cur_element_count;
        if (w.vis.size() < N) { w.vis.assign(N, 0); w.vepoch = 0; }
        auto fn = index.fstdistfunc_; void* prm = index.dist_func_param_;
        std::vector<int> cstamp(C, -1);
        std::vector<int> frontier, nxt;
        size_t nd = 0;
        for (size_t j = 0; j < m; j++) {
            for (size_t i = 0; i < nprobe; i++) cstamp[sel[j * nprobe + i]] = (int)j;
            const int ep = ++w.vepoch;
            const float* x = w.X.data() + j * d;
            float xn = 0; for (size_t t = 0; t < d; t++) xn += x[t] * x[t];
            auto& h = heaps[j];
            frontier.clear();
            for (auto& e : h) { frontier.push_back(e.second); w.vis[ext2int[e.second]] = ep; }
            for (int round = 0; round < refine && !frontier.empty(); round++) {
                nxt.clear();
                for (int r : frontier) {
                    unsigned int* ll = (unsigned int*)index.get_linklist0(ext2int[r]);
                    int sz = index.getListCount((hnswlib::linklistsizeint*)ll);
                    tableint* nb = (tableint*)(ll + 1);
                    for (int t = 0; t < sz; t++) {
                        tableint v = nb[t];
                        if (w.vis[v] == ep) continue;
                        w.vis[v] = ep;
                        const int cv = P.cellof[v];
                        if (cv < 0 || cstamp[cv] == (int)j) continue;   // not in P / scanned
                        const int row = (int)index.getExternalLabel(v);
                        if (skip(j, row)) continue;
                        nd++;
                        const float dist = fn(x, xb + (size_t)row * d, prm) - xn;
                        if (h.size() < k) {
                            h.emplace_back(dist, row); std::push_heap(h.begin(), h.end());
                            nxt.push_back(row);
                        } else if (dist < h.front().first) {
                            std::pop_heap(h.begin(), h.end());
                            h.back() = {dist, row};
                            std::push_heap(h.begin(), h.end());
                            nxt.push_back(row);
                        }
                    }
                }
                frontier.swap(nxt);
            }
        }
        distc::counter() += nd;
    }
    for (size_t j = 0; j < m; j++) {
        auto& h = heaps[j];
        std::sort(h.begin(), h.end());
        out[j].resize(h.size());
        for (size_t i = 0; i < h.size(); i++) out[j][h.size() - 1 - i] = ext2int[h[i].second];
    }
}

} // namespace gvj
