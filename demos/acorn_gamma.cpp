/*
 * acorn_gamma.cpp -- ACORN-gamma baseline for the filtered k-similarity join
 * study, using the REAL faiss ACORN index (faiss::IndexACORNFlat), not a port.
 *
 * Why this is a separate binary. The other four methods in the study
 * (hnsw_post / simjoin_post / acorn / simjoin_acorn, see simjoin.cpp) all search
 * ONE shared vanilla hnswlib HNSW graph, which is what makes them a controlled
 * comparison of search strategies. ACORN-gamma cannot join that comparison,
 * because its whole thesis is a DIFFERENT graph: denser upper levels (M*gamma
 * neighbours per level instead of M) and a level-0 list of M_beta + 1.5*M built
 * with neighbour-of-neighbour pruning instead of HNSW's RNG heuristic, so that a
 * predicate-filtered subgraph still has enough edges to navigate. So it gets its
 * own index and its own binary, and links faiss rather than hnswlib.
 *
 * gamma is set by the paper's rule gamma ~ 1/selectivity (5 at 20%, 10 at 10%,
 * 20 at 5%); M_beta = M = 32 and ACORN-1 = (gamma=1, M_beta=2M) are the upstream
 * reference settings from ACORN's own README.
 *
 * EVERYTHING ELSE MATCHES simjoin.cpp EXACTLY, so the numbers are comparable:
 * the same X (whole query set, or the same even-stride probe subsample of the
 * base), the same evenly-spaced nq_eval sample of X, the same disk-cached exact
 * brute-force ground truth (it is index-independent, so it is literally the same
 * file), the same total (pooled) recall@k, the same single-threaded per-point
 * timing, and the same PLOT line format. Only the index and the search differ.
 *
 * Usage: acorn_gamma [efSearch] [nq_eval] [M] [k] [filter_c] [self] [nclass]
 *                    [Xcap] [gamma] [M_beta]
 *   efSearch  0 => sweep the ef grid (same grid simjoin.cpp uses for ACORN)
 *   nq_eval   number of x sampled for recall (default 1000)
 *   M         ACORN M (default 32, matching the HNSW baselines)
 *   k         top-k (required, >0)
 *   filter_c  attribute value to keep (default 1)
 *   self      0 => X = query set ; 1 => X drawn from the base (self-join)
 *   nclass    attribute cardinality => selectivity 1/nclass (5/10/20)
 *   Xcap      cap |X| by an even stride (0 => all); use 50000 for the self-join
 *   gamma     ACORN gamma (default = nclass, i.e. the paper's 1/selectivity rule)
 *   M_beta    ACORN compression parameter (default 32 = M, upstream reference)
 *
 * Environment: SIMJOIN_EFS="128,256,..." overrides the ef grid.
 *
 * e.g.  acorn_gamma 0 1000 32 10  1 0 5  0     # query x base, k=10, 20% sel
 *       acorn_gamma 0 1000 32 100 1 1 20 50000 # self-join,    k=100, 5% sel
 */

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <faiss/IndexACORN.h>
#include <faiss/index_io.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bench_utils.h"

// Total (pooled/micro) recall: hits over all sampled points divided by the total
// number of true neighbours. Identical to simjoin.cpp's total_recall.
static double total_recall(
        const std::vector<std::vector<int>>& exact,
        const std::vector<std::vector<int>>& approx) {
    size_t hits = 0, total = 0;
    for (size_t s = 0; s < exact.size(); s++) {
        std::unordered_set<int> gt(exact[s].begin(), exact[s].end());
        for (int v : approx[s])
            if (gt.count(v))
                hits++;
        total += exact[s].size();
    }
    return total ? (double)hits / (double)total : 0.0;
}

// Same cache key as simjoin.cpp -- the ground truth is exact and therefore
// index-independent, so ACORN-gamma is scored against the very same file.
static std::string gt_cache_path(
        const char* base_dir, bool self_join, size_t nx, size_t ny,
        int nclass, int filter_c, size_t k, size_t nq_eval) {
    char buf[512];
    snprintf(buf, sizeof(buf),
             "%s/gt_cache/filt_%s_nx%zu_ny%zu_C%dc%d_k%zu_nq%zu.ivecs",
             base_dir, self_join ? "self" : "join", nx, ny, nclass, filter_c, k,
             nq_eval);
    return std::string(buf);
}

static std::vector<size_t> env_ef_list() {
    std::vector<size_t> efs;
    const char* e = getenv("SIMJOIN_EFS");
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

int main(int argc, char* argv[]) {
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    size_t efSearch = 0, nq_eval = 1000, M = 32, k = 10, Xcap = 0;
    int filter_c = 1, self_join = 0, nclass = 5, gamma = -1, M_beta = 32;
    if (argc > 1) efSearch = strtoul(argv[1], nullptr, 10);
    if (argc > 2) nq_eval = strtoul(argv[2], nullptr, 10);
    if (argc > 3) M = strtoul(argv[3], nullptr, 10);
    if (argc > 4) k = strtoul(argv[4], nullptr, 10);
    if (argc > 5) filter_c = atoi(argv[5]);
    if (argc > 6) self_join = atoi(argv[6]);
    if (argc > 7) nclass = atoi(argv[7]);
    if (argc > 8) Xcap = strtoul(argv[8], nullptr, 10);
    if (argc > 9) gamma = atoi(argv[9]);
    if (argc > 10) M_beta = atoi(argv[10]);
    if (gamma <= 0)
        gamma = nclass; // the paper's rule: gamma ~ 1/selectivity

    double t0 = bench::elapsed();
    size_t d, nb;
    float* xb = bench::fvecs_read(
            (std::string(base_dir) + "/sift_base.fvecs").c_str(), &d, &nb);
    size_t ny = nb; // Y is always the whole base

    // --- X, built exactly as simjoin.cpp builds it (even stride, never a prefix)
    float* xq = nullptr;
    const float* xsrc;
    size_t nx_full;
    if (self_join) {
        xsrc = xb;
        nx_full = ny;
    } else {
        size_t dq, nq_total;
        xq = bench::fvecs_read(
                (std::string(base_dir) + "/sift_query.fvecs").c_str(), &dq,
                &nq_total);
        xsrc = xq;
        nx_full = nq_total;
    }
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
    std::vector<int> sample(nq_eval);
    for (size_t s = 0; s < nq_eval; s++)
        sample[s] = (int)(s * nx / nq_eval);
    printf("[%.3f s] X = %s (%zu x %zu%s), Y = base (%zu)\n",
           bench::elapsed() - t0, self_join ? "base (self)" : "query", nx, d,
           nx < nx_full ? ", strided subsample" : "", ny);

    // --- attributes + the filter bitmap (one predicate for the whole join, so a
    // single ntotal-byte map is reused by every query)
    char attr_f[512];
    snprintf(attr_f, sizeof(attr_f), "%s/attr_%d/sift_base_attr_%d.ivecs",
             base_dir, nclass, nclass);
    std::vector<int> attrY = bench::read_attributes(attr_f);
    attrY.resize(ny);
    std::vector<char> filter_map(ny);
    size_t pass = 0;
    for (size_t i = 0; i < ny; i++) {
        filter_map[i] = (char)(attrY[i] == filter_c);
        pass += filter_map[i];
    }
    double sel_pct = 100.0 * pass / ny;
    printf("[%.3f s] filter attr==%d, selectivity = %.2f%% (%zu/%zu), "
           "gamma = %d (1/sel rule), M = %zu, M_beta = %d\n",
           bench::elapsed() - t0, filter_c, sel_pct, pass, ny, gamma, M, M_beta);

    // --- the ACORN-gamma index (its own graph; this is the whole point).
    // Cached on disk: the index depends only on (d, M, gamma, M_beta, attrs),
    // NOT on k, on which X is joined, or on efSearch -- so the 12 configs share
    // just three graphs. Building takes 88 s (gamma=5) to 269 s (gamma=20) even
    // on 32 threads, and a build must never overlap a timed search, so it is
    // done once up front and every timed run just loads.
    char idxp[512];
    snprintf(idxp, sizeof(idxp),
             "%s/acorn_cache/acorn_ny%zu_M%zu_g%d_Mb%d_C%d.faissindex",
             base_dir, ny, M, gamma, M_beta, nclass);
    double tb = bench::elapsed();
    std::unique_ptr<faiss::Index> loaded;
    faiss::IndexACORNFlat* idxp_acorn = nullptr;
    struct stat ist;
    if (stat(idxp, &ist) == 0) {
        loaded.reset(faiss::read_index(idxp));
        idxp_acorn = dynamic_cast<faiss::IndexACORNFlat*>(loaded.get());
        FAISS_THROW_IF_NOT_MSG(idxp_acorn, "cached index is not IndexACORNFlat");
        printf("[%.3f s] loaded cached ACORN-gamma index (%s) in %.1f s\n",
               bench::elapsed() - t0, idxp, bench::elapsed() - tb);
    } else {
        loaded.reset(new faiss::IndexACORNFlat((int)d, (int)M, gamma, attrY,
                                               M_beta));
        idxp_acorn = static_cast<faiss::IndexACORNFlat*>(loaded.get());
        idxp_acorn->add((faiss::idx_t)ny, xb);
        std::string dir(idxp);
        dir = dir.substr(0, dir.find_last_of('/'));
        mkdir(dir.c_str(), 0755);
        faiss::write_index(idxp_acorn, idxp);
        printf("[%.3f s] built ACORN-gamma index over %zu pts in %.1f s, "
               "cached to %s\n",
               bench::elapsed() - t0, ny, bench::elapsed() - tb, idxp);
    }
    faiss::IndexACORNFlat& index = *idxp_acorn;
    printf("[%.3f s] ACORN-gamma ready (efConstruction = M*gamma = %d)\n",
           bench::elapsed() - t0, index.acorn.efConstruction);

    // The index build is allowed all the threads it wants (it is not measured),
    // but the SEARCH must be single-threaded to match the other four methods --
    // and faiss opens an OpenMP region per search() call, so leaving the thread
    // count high adds a parallel-region setup to every single query.
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif

    // --- ground truth: the SAME cached exact file the other methods are scored
    // against (exact GT does not depend on the index)
    std::string gtp = gt_cache_path(base_dir, self_join != 0, nx, ny, nclass,
                                    filter_c, k, nq_eval);
    struct stat st;
    if (stat(gtp.c_str(), &st) != 0) {
        fprintf(stderr,
                "missing ground truth %s\n"
                "run the simjoin GT prepass first:\n"
                "  SIMJOIN_GT_ONLY=1 ./build/demos/simjoin 0 0 128 %zu %zu %zu "
                "%d %d %d %zu\n",
                gtp.c_str(), nq_eval, M, k, filter_c, self_join, nclass, Xcap);
        return 1;
    }
    std::vector<std::vector<int>> kgt = bench::ivecs_read_matrix(gtp.c_str());
    if (kgt.size() != nq_eval) {
        fprintf(stderr, "GT row count %zu != nq_eval %zu\n", kgt.size(), nq_eval);
        return 1;
    }
    printf("[%.3f s] loaded cached exact GT (%s)\n", bench::elapsed() - t0,
           gtp.c_str());

    char tag[96];
    snprintf(tag, sizeof(tag), "acorn_%s_k%zu_sel%.0f",
             self_join ? "self" : "join", k, sel_pct);

    auto run_at = [&](size_t ef_in) {
        size_t ef = ef_in < k ? k : ef_in; // ACORN itself uses max(efSearch, k)
        index.acorn.efSearch = (int)ef;
        std::vector<int> pos(nx, -1);
        for (size_t s = 0; s < nq_eval; s++)
            pos[sample[s]] = (int)s;
        std::vector<std::vector<int>> win(nq_eval);
        std::vector<float> D(k);
        std::vector<faiss::idx_t> I(k);

        // One query at a time: single-threaded per-point cost, exactly like the
        // selection-based baselines in simjoin.cpp.
        double t = bench::elapsed();
        for (size_t xi = 0; xi < nx; xi++) {
            index.search(1, xX + xi * d, (faiss::idx_t)k, D.data(), I.data(),
                         filter_map.data());
            if (pos[xi] >= 0) {
                std::vector<int>& dst = win[pos[xi]];
                dst.reserve(k);
                for (size_t j = 0; j < k; j++)
                    if (I[j] >= 0)
                        dst.push_back((int)I[j]);
            }
        }
        double dur = bench::elapsed() - t;
        double rec = total_recall(kgt, win);
        printf("\n=== %s  k=%zu ef=%zu  (|X|=%zu, |Y|=%zu, sel=%.2f%%, "
               "gamma=%d) ===\n",
               tag, k, ef, nx, ny, sel_pct, gamma);
        printf("  %-26s recall = %.4f  join = %.3f s  (%.4f ms/pt)\n",
               "acorn_gamma", rec, dur, dur / nx * 1000.0);
        printf("PLOT,%s,acorn_gamma,%zu,%.4f,%.5f\n", tag, ef, rec,
               dur / nx * 1000.0);
        fflush(stdout);
    };

    std::vector<size_t> efs = env_ef_list();
    if (efs.empty()) {
        if (efSearch)
            efs.push_back(efSearch);
        else // the same grid simjoin.cpp sweeps for ACORN, so curves overlay
            efs = (k == 10) ? std::vector<size_t>{32, 64, 128, 256, 512}
                            : std::vector<size_t>{128, 256, 512, 1024, 2048};
    }
    for (size_t ef : efs)
        run_at(ef);

    printf("\n[%.3f s] Done (ACORN-gamma)\n", bench::elapsed() - t0);
    delete[] xb;
    delete[] xq;
    return 0;
}
