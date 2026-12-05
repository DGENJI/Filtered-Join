/*
 * prebuild.cpp -- build every reusable artefact ONCE, before any timed run.
 *
 * Nothing here is measured; the point is that none of it should ever be built
 * inside a timed experiment, and none of it should ever be built twice.
 *
 *   1. the plain HNSW graph over Y          -- M and efC are fixed for every
 *                                              case, so there is exactly one
 *   2. the ACORN-gamma graphs               -- ACORN's construction never reads
 *                                              the attributes, so a graph
 *                                              depends only on gamma; gamma=64
 *                                              alone serves 1%, 0.5%, 0.2%, 0.1%
 *   3. the Kruskal window order over X      -- label-agnostic, so ONE per case
 *                                              covers every selectivity and k
 *   4. the label-aware AMST orders over X   -- the candidate list an incoming
 *                                              point sees does not depend on the
 *                                              labels, so ONE construction pass
 *                                              emits all eight selectivities
 *
 * (3) and (4) share that single pass: for the self-join X == Y, so the Kruskal
 * order is taken straight off the already-built Y graph and no second 1M index
 * is constructed at all.
 *
 * Usage: prebuild <self> [M] [efC] [Xcap]
 *          self  0 = query x SIFT (X = the 10k query set)
 *                1 = SIFT x SIFT  (X = the base itself)
 * Artefacts land in dataset/sift/acorn_cache/ and dataset/sift/order_cache/.
 */

#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <faiss/IndexACORN.h>
#include <faiss/index_io.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bench_utils.h"
#include "xsubset.h"
#include "hybrid_hnsw.h"
#include "mst_construct.h"
#include "simjoin_core.h"

static const int NCLASS[] = {2, 5, 10, 20, 100, 200, 500, 1000};
static const int NSEL = 8;
static const int GAMMA_CAP = 64;

static void write_meta(const std::string& p, double s) {
    std::string m = p + ".meta";
    FILE* f = fopen(bench::tmp_path(m).c_str(), "w");
    if (f) { fprintf(f, "%.3f\n", s); fclose(f); bench::commit_file(m); }
}
static bool exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

int main(int argc, char* argv[]) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    if (const char* e = getenv("SIMJOIN_DATA_DIR")) base_dir = e;
    const char* pfx = getenv("SIMJOIN_PREFIX");
    if (!pfx || !*pfx) pfx = "sift";
    char pf_[1024];
    int self_join = argc > 1 ? atoi(argv[1]) : 0;
    size_t M = argc > 2 ? strtoul(argv[2], nullptr, 10) : 32;
    size_t efC = argc > 3 ? strtoul(argv[3], nullptr, 10) : 200;
    size_t Xcap = argc > 4 ? strtoul(argv[4], nullptr, 10) : 0;

    std::string acdir = std::string(base_dir) + "/acorn_cache";
    std::string oddir = std::string(base_dir) + "/order_cache";
    mkdir(acdir.c_str(), 0755);
    mkdir(oddir.c_str(), 0755);

    double t0 = bench::elapsed();
    size_t d, nb;
    float* xb = bench::fvecs_read(
            (snprintf(pf_, sizeof(pf_), "%s/%s_base.fvecs", base_dir, pfx), pf_), &d, &nb);
    size_t ny = nb;
    printf("[%.3f s] base loaded (%zu x %zu)\n", bench::elapsed() - t0, ny, d);

    // ---- 1. the one HNSW graph over Y ----
    char hidx[512];
    snprintf(hidx, sizeof(hidx), "%s/hnsw_ny%zu_M%zu_efc%zu.bin", acdir.c_str(),
             ny, M, efC);
    std::unique_ptr<bench::HnswIndex> hy;
    if (exists(hidx)) {
        hy.reset(new bench::HnswIndex(d, ny, M, efC));
        hy->index.loadIndex(hidx, &hy->space, ny);
        printf("[%.3f s] HNSW Y graph: cached\n", bench::elapsed() - t0);
    } else {
        double tb = bench::elapsed();
        hy = bench::build_index(xb, ny, d, M, efC);
        double el = bench::elapsed() - tb;
        hy->index.saveIndex(bench::tmp_path(hidx));   // atomic
        bench::commit_file(hidx);
        write_meta(hidx, el);
        printf("[%.3f s] HNSW Y graph: BUILT in %.1f s\n", bench::elapsed() - t0,
               el);
    }

    // ---- 2. the ACORN-gamma graphs (one per distinct gamma) ----
    std::vector<int> gammas;
    for (int i = 0; i < NSEL; i++) {
        int g = std::min(NCLASS[i], GAMMA_CAP);
        if (std::find(gammas.begin(), gammas.end(), g) == gammas.end())
            gammas.push_back(g);
    }
    // metadata is required by the constructor but never read during
    // construction, so any attribute vector produces the same graph
    std::vector<int> dummy_attr(ny, 1);
    for (int g : gammas) {
        char ip[512];
        snprintf(ip, sizeof(ip), "%s/acorn_ny%zu_M%zu_g%d_Mb%d.faissindex",
                 acdir.c_str(), ny, M, g, 32);
        if (exists(ip)) {
            printf("[%.3f s] ACORN-gamma g=%d: cached\n", bench::elapsed() - t0, g);
            continue;
        }
        double tb = bench::elapsed();
        faiss::IndexACORNFlat ai((int)d, (int)M, g, dummy_attr, 32);
        ai.add((faiss::idx_t)ny, xb);
        double el = bench::elapsed() - tb;
        faiss::write_index(&ai, bench::tmp_path(ip).c_str());   // atomic
        bench::commit_file(ip);
        write_meta(ip, el);
        printf("[%.3f s] ACORN-gamma g=%d: BUILT in %.1f s\n",
               bench::elapsed() - t0, g, el);
    }

    // ---- X and its per-selectivity labels ----
    float* xq = nullptr;
    const float* xsrc;
    size_t nx_full;
    if (self_join) {
        xsrc = xb; nx_full = ny;
    } else {
        size_t dq, nqt;
        xq = bench::fvecs_read(
                (snprintf(pf_, sizeof(pf_), "%s/%s_query.fvecs", base_dir, pfx), pf_), &dq, &nqt);
        xsrc = xq; nx_full = nqt;
    }
    std::vector<float> xsub;
    const float* xX = xsrc;
    size_t nx = nx_full;
    std::vector<size_t> src_row(nx_full);
    for (size_t i = 0; i < nx_full; i++) src_row[i] = i;
    if (Xcap > 0 && Xcap < nx_full) {
        nx = Xcap; xsub.resize(nx * d); src_row.resize(nx);
        // shared with every other binary -- see demos/xsubset.h
        src_row = xsub::rows(nx_full, nx);
        for (size_t i = 0; i < nx; i++)
            memcpy(&xsub[i * d], xsrc + src_row[i] * d, d * sizeof(float));
        xX = xsub.data();
    }
    const char* cs = self_join ? "self" : "join";
    printf("[%.3f s] X = %s (%zu points)\n", bench::elapsed() - t0, cs, nx);

    std::vector<std::vector<int>> label_sets(NSEL);
    std::vector<size_t> deltas(NSEL);
    for (int i = 0; i < NSEL; i++) {
        char af[512];
        snprintf(af, sizeof(af), "%s/attr_%d/%s_%s_attr_%d.ivecs", base_dir,
                 NCLASS[i], pfx, self_join ? "base" : "query", NCLASS[i]);
        std::vector<int> full = bench::read_attributes(af);
        label_sets[i].resize(nx);
        for (size_t j = 0; j < nx; j++) label_sets[i][j] = full[src_row[j]];
        deltas[i] = std::min(efC, (size_t)NCLASS[i]);
    }

    // ---- 3. the Kruskal order (label-agnostic: one per case) ----
    const void* y0v = hy->index.getDataByInternalId(hy->index.enterpoint_node_);
    char krp[512];
    snprintf(krp, sizeof(krp), "%s/kruskal_%s_nx%zu_M%zu_efc%zu.order",
             oddir.c_str(), cs, nx, M, efC);
    if (exists(krp)) {
        printf("[%.3f s] Kruskal order: cached\n", bench::elapsed() - t0);
    } else {
        double tb = bench::elapsed();
        WindowOrder wo;
        if (self_join && nx == ny) {
            // X *is* Y: reuse the Y graph rather than build a second 1M index
            wo = build_window_order(hy->index, xX, nx, d, y0v);
            printf("[%.3f s] Kruskal order: BUILT in %.1f s (reused the Y graph)\n",
                   bench::elapsed() - t0, bench::elapsed() - tb);
        } else {
            auto hx = bench::build_index(xX, nx, d, M, efC);
            wo = build_window_order(hx->index, xX, nx, d, y0v);
            printf("[%.3f s] Kruskal order: BUILT in %.1f s (own X graph)\n",
                   bench::elapsed() - t0, bench::elapsed() - tb);
        }
        mstc::save_order(krp, wo);
        write_meta(krp, bench::elapsed() - tb);
    }

    // ---- 4. all eight AMST orders from ONE construction pass ----
    bool need = false;
    std::vector<std::string> mp(NSEL);
    for (int i = 0; i < NSEL; i++) {
        char b[512];
        snprintf(b, sizeof(b), "%s/amst_%s_nx%zu_M%zu_efc%zu_C%d.order",
                 oddir.c_str(), cs, nx, M, efC, NCLASS[i]);
        mp[i] = b;
        if (!exists(mp[i])) need = true;
    }
    if (!need) {
        printf("[%.3f s] AMST orders: all %d cached\n", bench::elapsed() - t0,
               NSEL);
    } else {
        double tb = bench::elapsed();
        std::vector<std::vector<int>> parents;
        std::vector<mstc::MstStats> stats;
        auto hx = mstc::build_index_with_msts(xX, nx, d, label_sets, deltas, M,
                                              efC, &parents, &stats);
        double pass_s = bench::elapsed() - tb;
        int y0lab = 1; // entry-point label, per attribute set, filled below
        for (int i = 0; i < NSEL; i++) {
            char af[512];
            snprintf(af, sizeof(af), "%s/attr_%d/%s_base_attr_%d.ivecs",
                     base_dir, NCLASS[i], pfx, NCLASS[i]);
            std::vector<int> battr = bench::read_attributes(af);
            y0lab = battr[hy->index.getExternalLabel(hy->index.enterpoint_node_)];
            WindowOrder wo = mstc::attach_entry_point(
                    hx->index, parents[i], label_sets[i], y0v, y0lab, nx, efC,
                    deltas[i]);
            mstc::save_order(mp[i], wo);
            write_meta(mp[i], pass_s / NSEL); // the pass is shared, so is its cost
            printf("    nclass=%-5d delta=%-4zu same-label parents %5.1f%%  "
                   "mean parent dist %.1f\n",
                   NCLASS[i], deltas[i], 100.0 * stats[i].same_label_frac(),
                   stats[i].mean_parent_dist);
        }
        printf("[%.3f s] AMST orders: BUILT all %d in ONE pass, %.1f s total "
               "(%.1f s amortised each)\n",
               bench::elapsed() - t0, NSEL, pass_s, pass_s / NSEL);
    }

    printf("\n[%.3f s] prebuild done for case '%s'\n", bench::elapsed() - t0, cs);
    delete[] xb;
    delete[] xq;
    return 0;
}
