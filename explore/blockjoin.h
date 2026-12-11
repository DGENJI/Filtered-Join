/*
 * blockjoin.h -- exact top-k for a GROUP of probes against a set of base rows.
 *
 * An equality-filtered join decomposes into one unfiltered sub-join per label:
 *     X ⋈_f Y  =  ⋃_c  X_c ⋈ Y_c .
 * When a class is small enough to scan, all |X_c| probes that carry label c can
 * share ONE pass over Y_c: gather a block of Y_c rows once, then score it
 * against every probe of the class with a single sgemm (||y||^2 - 2 x.y; the
 * ||x||^2 term is constant per probe and does not change the ranking). A
 * per-query system cannot do this -- it sees one probe at a time -- so the
 * per-distance cost here falls with |X_c|, which moves the exact-vs-graph
 * break-even point upward. That is the join-specific part.
 *
 * topk_join() is the general kernel: any probe set, any row set, and a
 * skip(j, row) predicate for filters that do NOT decompose by label (e.g.
 * x.attr != y.attr, where every probe needs almost the whole base). With
 * par = true the per-probe heap updates run under OpenMP and sgemm uses
 * whatever MKL thread count is set -- used only for ground truth, never timed.
 *
 * block_join() output: for probe j (position in `probes`), the internal ids of
 * its top-k, FARTHEST FIRST -- the same window layout thx::exact_class and the
 * graph searches produce, so an exact window can seed tree children unchanged.
 */
#pragma once

#include <mkl/mkl_cblas.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "demos/dist_counter.h"
#include "hnswlib/hnswlib.h"

namespace bj {

using hnswlib::tableint;

struct Scratch {
    std::vector<float> X, Y, yn, G;
    std::vector<std::vector<std::pair<float, int>>> heaps;
};

struct NoSkip { bool operator()(size_t, int) const { return false; } };

// heaps[j] ends up holding probe j's best `kk` (score, row), NEAREST FIRST.
// score = ||y||^2 - 2 x.y  (rank-equivalent to squared L2 for a fixed x)
template <typename Skip>
inline void topk_join(const float* xX, const int* probes, size_t m,
                      const float* xb, size_t d, const int* rows, size_t n,
                      size_t kk, const Skip& skip, Scratch& s, bool par = false) {
    s.heaps.resize(m);
    for (size_t j = 0; j < m; j++) { s.heaps[j].clear(); s.heaps[j].reserve(kk + 1); }
    if (m == 0 || n == 0 || kk == 0) return;
    // block of Y rows: ~1 MiB of floats so it stays in L2 while every probe
    // is scored against it
    const size_t B = std::max<size_t>(64, (size_t)262144 / d);
    s.X.resize(m * d);
    for (size_t j = 0; j < m; j++)
        std::copy(xX + (size_t)probes[j] * d, xX + (size_t)probes[j] * d + d,
                  s.X.begin() + j * d);
    s.Y.resize(B * d); s.yn.resize(B); s.G.resize(m * B);

    for (size_t b0 = 0; b0 < n; b0 += B) {
        const size_t nb = std::min(B, n - b0);
#pragma omp parallel for if (par) schedule(static)
        for (long i = 0; i < (long)nb; i++) {
            const float* src = xb + (size_t)rows[b0 + i] * d;
            float* dst = s.Y.data() + (size_t)i * d;
            float acc = 0.f;
            for (size_t t = 0; t < d; t++) { dst[t] = src[t]; acc += src[t] * src[t]; }
            s.yn[i] = acc;
        }
        // G (m x nb) = X (m x d) * Y_blk^T (d x nb)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (MKL_INT)m, (MKL_INT)nb,
                    (MKL_INT)d, 1.0f, s.X.data(), (MKL_INT)d, s.Y.data(), (MKL_INT)d,
                    0.0f, s.G.data(), (MKL_INT)nb);
#pragma omp parallel for if (par) schedule(dynamic, 16)
        for (long j = 0; j < (long)m; j++) {
            auto& h = s.heaps[j];
            const float* g = s.G.data() + (size_t)j * nb;
            for (size_t i = 0; i < nb; i++) {
                const int row = rows[b0 + i];
                if (skip((size_t)j, row)) continue;
                const float dist = s.yn[i] - 2.f * g[i];
                if (h.size() < kk) {
                    h.emplace_back(dist, row);
                    std::push_heap(h.begin(), h.end());
                } else if (dist < h.front().first) {
                    std::pop_heap(h.begin(), h.end());
                    h.back() = {dist, row};
                    std::push_heap(h.begin(), h.end());
                }
            }
        }
    }
    if (!par) distc::counter() += m * n;
    for (size_t j = 0; j < m; j++) std::sort(s.heaps[j].begin(), s.heaps[j].end());
}

// heaps -> windows of internal ids, farthest first
inline void heaps_to_windows(const Scratch& s, size_t m,
                             const std::vector<tableint>& ext2int,
                             std::vector<std::vector<tableint>>& out) {
    out.assign(m, {});
    for (size_t j = 0; j < m; j++) {
        const auto& h = s.heaps[j];
        out[j].resize(h.size());
        for (size_t i = 0; i < h.size(); i++)
            out[j][h.size() - 1 - i] = ext2int[h[i].second];
    }
}

inline void block_join(const float* xX, const std::vector<int>& probes,
                       const float* xb, size_t d, const std::vector<int>& rows,
                       size_t k, const std::vector<tableint>& ext2int,
                       std::vector<std::vector<tableint>>& out, Scratch& s) {
    topk_join(xX, probes.data(), probes.size(), xb, d, rows.data(), rows.size(),
              std::min(k, rows.size()), NoSkip(), s);
    heaps_to_windows(s, probes.size(), ext2int, out);
}

} // namespace bj
