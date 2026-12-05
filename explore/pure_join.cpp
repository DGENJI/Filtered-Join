/*
 * pure_join.cpp -- SimJoin vs VBASE on an UNFILTERED similarity self-join.
 *
 * No predicate at all: X = Y = the whole SIFT 1M base, every probe's top-k over
 * all of Y. This strips away the filter, which is where the two methods differed
 * most, and asks the narrower question: as a pure join, does SimJoin's window
 * reuse beat VBASE's relaxed-monotonicity stop?
 *
 * Three methods, all on the one cached HNSW graph, all single-threaded:
 *   noreuse   plain HNSW beam of width ef, one fresh query per probe
 *   simjoin   the same beam, seeded from the Kruskal parent's window (SimJoin)
 *   vbase     the unbounded best-first stream + term_cond (demos/vbase_search.h)
 *
 * Unfiltered, keep_all means every popped node passes, so VBASE's heap fills on
 * the first ef pops and the drop counter starts immediately -- it degenerates to
 * a beam whose width is ef but whose STOP is "term_cond consecutive pops failed
 * to improve the top-ef" instead of HNSW's "frontier head is worse than the
 * heap's tail". That is the comparison.
 *
 * Latency is measured over ALL nx probes. Recall is measured on an even-stride
 * sample of NQ probes against exact brute-force top-k (cached), because exact
 * ground truth for all 10^6 probes is 10^12 distances.
 *
 * Self-join convention: X is Y, so each probe's nearest neighbour is itself at
 * distance 0. It counts in both the ground truth and the search, as in the
 * filtered self-join -- consistent, not inflated.
 */
#include <sys/stat.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "demos/bench_utils.h"
#include "demos/dist_counter.h"
#include "demos/hybrid_hnsw.h"
#include "demos/mst_construct.h"
#include "demos/simjoin_core.h"
#include "demos/vbase_search.h"

using hnswlib::tableint;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    const size_t k   = argc > 1 ? strtoul(argv[1], nullptr, 10) : 10;
    const size_t NQ  = argc > 2 ? strtoul(argv[2], nullptr, 10) : 1000;
    const size_t NX  = argc > 3 ? strtoul(argv[3], nullptr, 10) : 0;  // 0 = all
    const size_t M = 32, efC = 200;
    std::vector<size_t> efs = {16, 64, 256};
    if (argc > 4) {
        efs.clear();
        const char* q = argv[4];
        while (*q) { char* e; unsigned long v = strtoul(q, &e, 10);
                     if (e == q) break; efs.push_back(v); q = (*e == ',') ? e+1 : e; }
    }
    double t0 = bench::elapsed();

    size_t d, ny;
    char p[512];
    snprintf(p, sizeof(p), "%s/sift_base.fvecs", base_dir);
    float* xb = bench::fvecs_read(p, &d, &ny);
    const size_t nx = NX ? std::min(NX, ny) : ny;
    printf("[%.1f s] X = Y = SIFT base, nx=%zu ny=%zu d=%zu k=%zu\n",
           bench::elapsed()-t0, nx, ny, d, k);

    hnswlib::L2Space space(d);
    snprintf(p, sizeof(p), "%s/acorn_cache/hnsw_ny%zu_M%zu_efc%zu.bin", base_dir, ny, M, efC);
    hnswlib::HierarchicalNSW<float> idx(&space, p, false, ny);
    printf("[%.1f s] HNSW graph loaded (cached)\n", bench::elapsed()-t0);

    // Kruskal window order over X. For nx == ny this is the cached label-agnostic
    // self order the filtered study already built; it is the same tree.
    // build_window_order indexes its adjacency by EXTERNAL label, so it is only
    // correct when the label space equals the X row space -- i.e. X is all of Y.
    // A subset of a 1M index has labels up to 10^6 and would write out of bounds,
    // which is a silent heap corruption, so refuse it instead.
    if (nx != ny) {
        fprintf(stderr, "pure_join: nx (%zu) must equal ny (%zu); a subset X needs "
                        "its own index for the Kruskal order (see demos/prebuild.cpp)\n",
                nx, ny);
        return 1;
    }

    WindowOrder wo;
    snprintf(p, sizeof(p), "%s/order_cache/kruskal_self_nx%zu_M%zu_efc%zu.order",
             base_dir, nx, M, efC);
    struct stat st;
    if (stat(p, &st) == 0 && mstc::load_order(p, &wo)) {
        printf("[%.1f s] Kruskal order: cached\n", bench::elapsed()-t0);
    } else {
        double tb = bench::elapsed();
        const void* y0v = idx.getDataByInternalId(idx.enterpoint_node_);
        wo = build_window_order(idx, xb, nx, d, y0v);
        printf("[%.1f s] Kruskal order: BUILT in %.1f s\n", bench::elapsed()-t0,
               bench::elapsed()-tb);
    }

    // recall sample + exact ground truth (cached)
    std::vector<int> sample(NQ);
    for (size_t s = 0; s < NQ; s++) sample[s] = (int)(s * nx / NQ);
    std::vector<std::vector<int>> gt(NQ);
    snprintf(p, sizeof(p), "%s/gt_cache/pure_self_nx%zu_k%zu_nq%zu.ivecs", base_dir, nx, k, NQ);
    if (stat(p, &st) == 0) {
        gt = bench::ivecs_read_matrix(p);
        printf("[%.1f s] exact GT: cached\n", bench::elapsed()-t0);
    } else {
        double tb = bench::elapsed();
        auto dfn = space.get_dist_func(); auto dpm = space.get_dist_func_param();
#pragma omp parallel for schedule(dynamic)
        for (size_t s = 0; s < NQ; s++) {
            std::vector<std::pair<float,int>> all(ny);
            const float* q2 = xb + (size_t)sample[s] * d;
            for (size_t i = 0; i < ny; i++) all[i] = {dfn(q2, xb + i*d, dpm), (int)i};
            std::partial_sort(all.begin(), all.begin()+k, all.end());
            gt[s].resize(k);
            for (size_t i = 0; i < k; i++) gt[s][i] = all[i].second;
        }
        FILE* f = fopen(p, "wb");
        if (f) { int kk = (int)k;
                 for (size_t s = 0; s < NQ; s++) {
                     fwrite(&kk, sizeof(int), 1, f);
                     fwrite(gt[s].data(), sizeof(int), k, f); }
                 fclose(f); }
        printf("[%.1f s] exact GT: BUILT in %.1f s\n", bench::elapsed()-t0, bench::elapsed()-tb);
    }

    // filtered_slide/_fresh evaluate internal_attr[id] == c even in POST mode,
    // so an empty vector would be an out-of-bounds read. An all-zero attribute
    // array with c = 0 makes the predicate universally true, i.e. no filter.
    const std::vector<int> noattr(ny, 0);

    printf("\n=== unfiltered self-join, SIFT 1M, k=%zu  (recall on %zu sampled probes,"
           " latency over all %zu) ===\n", k, NQ, nx);
    vbase::Workspace vws;
    auto report = [&](const char* meth, size_t ef,
                      const std::vector<std::vector<tableint>>& iw, double dur) {
        std::vector<std::vector<int>> got(NQ);
        for (size_t s = 0; s < NQ; s++)
            for (tableint v : iw[sample[s]])
                got[s].push_back((int)idx.getExternalLabel(v));
        double rec = total_recall(gt, got);
        double dpp = (double)distc::count()/(double)nx;
        printf("PLOT,pure_self_k%zu,%s,%zu,%.4f,%.5f\n", k, meth, ef, rec, dur/nx*1000.0);
        printf("DIST,pure_self_k%zu,%s,%zu,%.4f,%.1f\n", k, meth, ef, rec, dpp);
        printf("  %-10s ef=%-5zu recall %.4f  %8.4f ms/probe  %9.1f dist/probe  (%.0f s total)\n",
               meth, ef, rec, dur/nx*1000.0, dpp, dur);
    };

    for (size_t ef : efs) {
        {   // plain HNSW beam, no reuse
            std::vector<std::vector<tableint>> iw(nx);
            distc::reset(); double t = bench::elapsed();
            for (size_t i = 0; i < nx; i++)
                iw[i] = filtered_fresh(idx, xb + i*d, k, ef, noattr, 0,
                                       FilterMode::POST);
            report("noreuse", ef, iw, bench::elapsed()-t);
        }
        {   // SimJoin: same beam, seeded from the Kruskal parent's window
            std::vector<std::vector<tableint>> iw(nx);
            const std::vector<tableint> none;
            distc::reset(); double t = bench::elapsed();
            for (int xi : wo.order) {
                int par = wo.parent[xi];
                const std::vector<tableint>& seeds =
                        (par >= 0 && !iw[par].empty()) ? iw[par] : none;
                iw[xi] = filtered_slide(idx, xb + (size_t)xi*d, k, ef, seeds,
                                        noattr, 0, FilterMode::POST);
            }
            report("simjoin", ef, iw, bench::elapsed()-t);
        }
        {   // SimJoin with the descent SKIPPED: seeds are the parent window
            // ALONE, which is what Algorithm 3 actually prescribes. The shipped
            // filtered_slide always appends a greedyDescend entry ("warm start"
            // rule, demos/simjoin.cpp:42-49), which is why reuse saves ~0
            // distances. This measures what skipping it really costs.
            std::vector<std::vector<tableint>> iw(nx);
            distc::reset(); double t = bench::elapsed();
            size_t descents = 0;
            for (int xi : wo.order) {
                int par = wo.parent[xi];
                std::vector<tableint> seeds;
                if (par >= 0 && !iw[par].empty()) {
                    seeds = iw[par];
                } else {                      // root only: no parent to slide from
                    seeds.push_back(hybrid::greedyDescend(idx, xb + (size_t)xi*d));
                    descents++;
                }
                auto top = hybrid::searchBaseLayer(idx, xb + (size_t)xi*d, ef,
                                                   keep_all, seeds,
                                                   hybrid::SearchMode::BEAM);
                iw[xi] = hybrid::heapInternalIds(std::move(top), k);
            }
            double dur = bench::elapsed()-t;
            printf("    (simjoin_nd used %zu descents out of %zu probes)\n", descents, nx);
            report("simjoin_nd", ef, iw, dur);
        }
        {   // VBASE
            std::vector<std::vector<tableint>> iw(nx);
            auto keep = [](unsigned int){ return true; };
            distc::reset(); double t = bench::elapsed();
            for (size_t i = 0; i < nx; i++)
                iw[i] = vbase::search(idx, xb + i*d, k, ef, 50, keep, vws);
            report("vbase", ef, iw, bench::elapsed()-t);
        }
    }
    printf("\n[%.1f s] Done\n", bench::elapsed()-t0);
    return 0;
}
