/*
 * test_faiss.cpp -- definitive comparison of faiss's *real* ACORN-1 against
 * faiss's HNSW for attribute-filtered search, single-threaded.
 *
 * Unlike the hnswlib port in two-hop.cpp, this uses faiss's own ACORN, which
 * (a) builds the denser ACORN graph (level-0 has M_beta + 1.5*M neighbors,
 * vs hnswlib's 2*M) and (b) runs the filter-aware two-hop search. That denser
 * construction is the part the hnswlib port could not reproduce, so this is the
 * fair test of whether ACORN-1 actually beats plain HNSW under a filter.
 *
 *   - ACORN-1 : IndexACORNFlat(d, M, gamma=1, metadata, M_beta=2*M),
 *               filtered via the per-query filter_ids_map.
 *   - HNSW    : IndexHNSWFlat(d, M), filtered during search via an IDSelector
 *               (the standard faiss filtered-HNSW baseline).
 *
 * Both are built once (ACORN's gamma=1 graph is metadata-independent, so the
 * same index serves any filter) and evaluated on (1) the given attr_5 attributes
 * (~20% selectivity) and (2) a synthetic low selectivity, against exact
 * brute-force ground truth, sweeping efSearch.
 *
 * Usage: test_faiss [N] [nq] [low_selectivity_percent]
 */

#include <faiss/IndexACORN.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/HNSW.h>        // SearchParametersHNSW
#include <faiss/impl/IDSelector.h>  // IDSelector

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "utils.cpp"  // reuse fvecs_read() and elapsed()

// EQUAL-attribute filter for faiss HNSW: keep id iff metadata[id] == wanted.
struct EqualAttrSelector : faiss::IDSelector {
    const int* meta;
    int wanted;
    EqualAttrSelector(const int* m, int w) : meta(m), wanted(w) {}
    bool is_member(faiss::idx_t id) const override { return meta[id] == wanted; }
};

// "single ivec" attribute file: int header (= count) then `count` int values.
static std::vector<int> read_attributes(const char* fname) {
    FILE* f = fopen(fname, "r");
    if (!f) {
        fprintf(stderr, "could not open %s\n", fname);
        perror("");
        abort();
    }
    int n;
    size_t hr = fread(&n, sizeof(int), 1, f);
    assert(hr == 1 && n > 0);
    std::vector<int> a(n);
    size_t nr = fread(a.data(), sizeof(int), n, f);
    assert(nr == (size_t)n);
    fclose(f);
    return a;
}

// Exact top-k among EQUAL-filter-passing base points, per query (parallel).
static std::vector<std::vector<faiss::idx_t>> brute_gt(
        const float* xb, size_t N, const float* xq, size_t d, size_t nq, int k,
        const std::vector<int>& meta, const std::vector<int>& aq) {
    std::vector<std::vector<faiss::idx_t>> gt(nq);
#pragma omp parallel for schedule(dynamic, 8)
    for (size_t q = 0; q < nq; q++) {
        int w = aq[q];
        const float* qv = xq + q * d;
        std::priority_queue<std::pair<float, faiss::idx_t>> heap;
        for (size_t i = 0; i < N; i++) {
            if (meta[i] != w)
                continue;
            const float* v = xb + i * d;
            float dist = 0.f;
            for (size_t j = 0; j < d; j++) {
                float df = qv[j] - v[j];
                dist += df * df;
            }
            if (heap.size() < (size_t)k)
                heap.emplace(dist, (faiss::idx_t)i);
            else if (dist < heap.top().first) {
                heap.pop();
                heap.emplace(dist, (faiss::idx_t)i);
            }
        }
        std::vector<faiss::idx_t> ids(heap.size());
        for (size_t r = heap.size(); r-- > 0;) {
            ids[r] = heap.top().second;
            heap.pop();
        }
        gt[q] = std::move(ids);
    }
    return gt;
}

static double recall_one(
        const faiss::idx_t* I, int k, const std::vector<faiss::idx_t>& gt) {
    std::unordered_set<faiss::idx_t> g(gt.begin(), gt.end());
    int hit = 0, lim = std::min((int)gt.size(), k);
    for (int j = 0; j < k; j++)
        if (I[j] >= 0 && g.count(I[j]))
            hit++;
    return lim ? (double)hit / lim : 0.0;
}

// Sweep efSearch and print recall@k + QPS for HNSW (IDSelector) and ACORN-1
// (filter_ids_map). Single-threaded; only the search call is timed.
static void run_comparison(
        const char* label,
        faiss::IndexHNSWFlat& hnsw,
        faiss::IndexACORNFlat& acorn,
        const float* xq, size_t d, size_t nq, int k, size_t N,
        const std::vector<int>& meta,
        const std::vector<int>& aq,
        const std::vector<std::vector<faiss::idx_t>>& gt,
        const std::vector<int>& ef_list) {
    printf("\n=== %s (k=%d, %zu queries, single-thread) ===\n", label, k, nq);
    std::vector<char> fmap(N);
    std::vector<faiss::idx_t> I(k);
    std::vector<float> D(k);
    for (int ef : ef_list) {
        // --- faiss HNSW, filtered during search via IDSelector ---
        // NB: HNSW::search sizes the candidate heap from the *member* efSearch
        // (params->efSearch only drives the stop condition), so set both.
        hnsw.hnsw.efSearch = ef;
        double th = 0, rh = 0;
        for (size_t q = 0; q < nq; q++) {
            EqualAttrSelector sel(meta.data(), aq[q]);
            faiss::SearchParametersHNSW p;
            p.efSearch = ef;
            p.sel = &sel;
            double t0 = elapsed();
            hnsw.search(1, xq + q * d, k, D.data(), I.data(), &p);
            th += elapsed() - t0;
            rh += recall_one(I.data(), k, gt[q]);
        }
        // --- faiss ACORN-1, filtered two-hop via filter_ids_map ---
        acorn.acorn.efSearch = ef;
        double ta = 0, ra = 0;
        for (size_t q = 0; q < nq; q++) {
            int w = aq[q];
            for (size_t b = 0; b < N; b++)  // per-query filter map (untimed)
                fmap[b] = (char)(meta[b] == w);
            double t0 = elapsed();
            acorn.search(1, xq + q * d, k, D.data(), I.data(), fmap.data());
            ta += elapsed() - t0;
            ra += recall_one(I.data(), k, gt[q]);
        }
        printf("  ef=%-4d  HNSW: recall=%.4f QPS=%7.1f    "
               "ACORN-1: recall=%.4f QPS=%7.1f\n",
               ef, rh / nq, nq / th, ra / nq, nq / ta);
    }
}

int main(int argc, char* argv[]) {
    size_t N = 1000000, nq = 500;
    double low_sel_pct = 1.0;
    int M = 32, efc = 40, k = 10;
    if (argc > 1)
        N = strtoul(argv[1], nullptr, 10);
    if (argc > 2)
        nq = strtoul(argv[2], nullptr, 10);
    if (argc > 3)
        low_sel_pct = atof(argv[3]);

    const char* dir = "/home/zjc/theta/dataset/sift";
    double t0 = elapsed();

    size_t d, nb, dq, nqt;
    float* xb = fvecs_read((std::string(dir) + "/sift_base.fvecs").c_str(), &d, &nb);
    float* xq = fvecs_read((std::string(dir) + "/sift_query.fvecs").c_str(), &dq, &nqt);
    if (N > nb)
        N = nb;
    if (nq > nqt)
        nq = nqt;
    std::vector<int> base_attr =
            read_attributes((std::string(dir) + "/attr_5/sift_base_attr_5.ivecs").c_str());
    std::vector<int> query_attr =
            read_attributes((std::string(dir) + "/attr_5/sift_query_attr_5.ivecs").c_str());
    base_attr.resize(N);  // metadata for the index (size N)
    printf("[%.3f s] N=%zu d=%zu nq=%zu, M=%d, efc=%d\n",
           elapsed() - t0, N, d, nq, M, efc);

    // Build both indexes (multi-threaded build; search is timed single-threaded).
    faiss::IndexHNSWFlat hnsw(d, M, 1);
    hnsw.hnsw.efConstruction = efc;
    hnsw.add(N, xb);
    printf("[%.3f s] HNSW built\n", elapsed() - t0);

    faiss::IndexACORNFlat acorn(d, M, 1, base_attr, 2 * M);  // ACORN-1: gamma=1
    acorn.acorn.efConstruction = efc;
    acorn.add(N, xb);
    printf("[%.3f s] ACORN-1 built (level-0 neighbors = M_beta+1.5M = %d)\n",
           elapsed() - t0, 2 * M + (int)(1.5 * M));

    // Ground truth (multi-threaded). Scenario A: given attr_5 (~20%).
    std::vector<int> aq_given(query_attr.begin(), query_attr.begin() + nq);
    auto gtA = brute_gt(xb, N, xq, d, nq, k, base_attr, aq_given);

    // Scenario B: synthetic low selectivity.
    int groups = std::max(1, (int)std::lround(100.0 / low_sel_pct));
    std::mt19937 rng(12345);  // same seed as two-hop.cpp -> identical synthetic data
    std::uniform_int_distribution<int> di(0, groups - 1);
    std::vector<int> meta_synth(N);
    for (size_t i = 0; i < N; i++)
        meta_synth[i] = di(rng);
    std::vector<int> aq_synth(nq);
    for (size_t i = 0; i < nq; i++)
        aq_synth[i] = di(rng);
    auto gtB = brute_gt(xb, N, xq, d, nq, k, meta_synth, aq_synth);
    printf("[%.3f s] Ground truth ready\n", elapsed() - t0);

    delete[] xb;
    omp_set_num_threads(1);  // single-threaded search timing

    std::vector<int> ef_list = {16, 32, 64, 128};
    run_comparison("given attr_5 EQUAL filter (~20% selectivity)", hnsw, acorn,
                   xq, d, nq, k, N, base_attr, aq_given, gtA, ef_list);
    char label[128];
    snprintf(label, sizeof(label),
             "synthetic EQUAL filter (~%.1f%% selectivity)", 100.0 / groups);
    run_comparison(label, hnsw, acorn, xq, d, nq, k, N, meta_synth, aq_synth,
                   gtB, ef_list);

    printf("\n[%.3f s] Done\n", elapsed() - t0);
    delete[] xq;
    return 0;
}
