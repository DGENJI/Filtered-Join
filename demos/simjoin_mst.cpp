/*
 * simjoin_mst.cpp -- filtered SimJoin driven by an approximate MST that is built
 * DURING HNSW construction (mst_construct.h), evaluated against the offline
 * Kruskal window order it replaces and against the selection-based baselines.
 *
 * WORKLOAD: PER-POINT PREDICATES. Every x carries a label a(x) and joins against
 * { y in Y : attr[y] == a(x) }. This is a different workload from simjoin.cpp's
 * (which filters Y by one fixed class for the whole join), and it is the one
 * where a label-aware window order can mean anything at all: a parent that
 * shares x's label has a cached window that is entirely filter-passing for x.
 * Ground truth is the per-query filtered GT that ships with the dataset
 * (attr_5/sift_groundtruth_attr_5_k{10,100}.ivecs for query x base,
 * attr_5/sift_groundtruth_self_attr_5_k101.ivecs for the self-join), verified to
 * contain only ids matching each probe's own attribute.
 *
 * NOTHING IN THE SIMJOIN ALGORITHM CHANGES. filtered_slide / filtered_fresh come
 * verbatim from simjoin_core.h, shared with simjoin.cpp. The only new things are
 * where the window order comes from, and the one online step that inserts the
 * entry point into that order.
 *
 * Six methods per configuration:
 *   hnsw_post / acorn                    selection-based baselines, no reuse
 *   kruskal_post / kruskal_acorn         SimJoin, offline Kruskal order over X
 *                                        (label-agnostic; the existing method)
 *   mst_post / mst_acorn                 SimJoin, incremental label-aware MST
 *                                        (the new construction, parameter delta)
 * delta = 1 makes the new order label-agnostic, which isolates "incremental vs
 * Kruskal" from "label-aware vs not".
 *
 * Usage: simjoin_mst [efSearch] [nq_eval] [M] [k] [self] [nclass] [Xcap]
 *                    [delta] [efC]
 *   efSearch 0 => sweep the ef grid   nq_eval  probes scored for recall
 *   k        10 or 100 (the shipped GT covers these)
 *   self     0 => X = the 10k query set ; 1 => X drawn from the base
 *   nclass   attribute cardinality (5 => the shipped GT; else brute-forced)
 *   Xcap     cap |X| by an even stride (0 => all)
 *   delta    label-search depth in the candidate list (default 8)
 *   efC      construction beam = candidate-set size (default 40, hnswlib default)
 *
 * Environment: SIMJOIN_EFS / SIMJOIN_EFS_POST / SIMJOIN_EFS_ACORN override the
 * ef grid; SIMJOIN_DELTAS="1,2,4,8" sweeps delta (order build only, no join).
 */

#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"
#include "mst_construct.h"
#include "simjoin_core.h"

// ---- per-point-predicate variants of the two SimJoin drivers ---------------
// Identical to simjoin.cpp's run_kjoin_filtered / run_kbaseline_filtered except
// that the predicate class comes from the probe's own label instead of being a
// single constant. filtered_slide / filtered_fresh themselves are untouched.

std::vector<std::vector<tableint>> run_join_perpoint(
        hnswlib::HierarchicalNSW<float>& yindex,
        const WindowOrder& wo,
        const float* xX,
        size_t nx,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& internal_attr,
        const std::vector<int>& xlabels,
        FilterMode mode,
        double* slide_time,
        size_t* fresh_count,
        size_t* same_label_slides) {
    std::vector<std::vector<tableint>> windows(nx);
    size_t fresh = 0, same = 0;
    double t = bench::elapsed();
    for (int xi : wo.order) {
        const float* q = xX + (size_t)xi * d;
        int c = xlabels[xi];
        int p = wo.parent[xi];
        if (p >= 0 && !windows[p].empty()) {
            // The parent's window is used exactly as SimJoin always uses it. A
            // different-label parent still contributes geometric proximity; a
            // same-label parent additionally contributes k passing seeds.
            if (xlabels[p] == c)
                same++;
            windows[xi] = filtered_slide(yindex, q, k, ef, windows[p],
                                         internal_attr, c, mode);
        } else {
            windows[xi] = filtered_fresh(yindex, q, k, ef, internal_attr, c,
                                         mode);
            fresh++;
        }
    }
    *slide_time = bench::elapsed() - t;
    *fresh_count = fresh;
    *same_label_slides = same;
    return windows;
}

double run_baseline_perpoint(
        hnswlib::HierarchicalNSW<float>& yindex,
        const float* xX,
        size_t nx,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& internal_attr,
        const std::vector<int>& xlabels,
        FilterMode mode,
        const std::vector<int>& sample,
        std::vector<std::vector<int>>* sample_windows) {
    std::vector<int> pos(nx, -1);
    for (size_t s = 0; s < sample.size(); s++)
        pos[sample[s]] = (int)s;
    sample_windows->assign(sample.size(), {});
    double t = bench::elapsed();
    for (size_t xi = 0; xi < nx; xi++) {
        std::vector<tableint> J = filtered_fresh(
                yindex, xX + xi * d, k, ef, internal_attr, xlabels[xi], mode);
        if (pos[xi] >= 0) {
            std::vector<int>& dst = (*sample_windows)[pos[xi]];
            dst.reserve(J.size());
            for (tableint v : J)
                dst.push_back((int)yindex.getExternalLabel(v));
        }
    }
    return bench::elapsed() - t;
}

// ---- ground truth ---------------------------------------------------------

// Read row `row` of a fixed-width ivecs matrix without loading the whole file
// (the self-join GT is 408 MB).
static std::vector<int> ivecs_row(FILE* f, size_t row, int dim, size_t k) {
    fseek(f, (long)(row * (size_t)(dim + 1) * 4), SEEK_SET);
    int d0 = 0;
    size_t rd = fread(&d0, sizeof(int), 1, f);
    (void)rd;
    std::vector<int> all(d0);
    rd = fread(all.data(), sizeof(int), d0, f);
    (void)rd;
    if (all.size() > k)
        all.resize(k);
    return all;
}

int main(int argc, char* argv[]) {
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    size_t efSearch = 0, nq_eval = 1000, M = 32, k = 10, Xcap = 0, delta = 8,
           efC = 40;
    int self_join = 0, nclass = 5;
    if (argc > 1) efSearch = strtoul(argv[1], nullptr, 10);
    if (argc > 2) nq_eval = strtoul(argv[2], nullptr, 10);
    if (argc > 3) M = strtoul(argv[3], nullptr, 10);
    if (argc > 4) k = strtoul(argv[4], nullptr, 10);
    if (argc > 5) self_join = atoi(argv[5]);
    if (argc > 6) nclass = atoi(argv[6]);
    if (argc > 7) Xcap = strtoul(argv[7], nullptr, 10);
    if (argc > 8) delta = strtoul(argv[8], nullptr, 10);
    if (argc > 9) efC = strtoul(argv[9], nullptr, 10);

    double t0 = bench::elapsed();
    size_t d, nb;
    float* xb = bench::fvecs_read(
            (std::string(base_dir) + "/sift_base.fvecs").c_str(), &d, &nb);
    size_t ny = nb;

    // ---- X and its labels (the per-point predicates) ----
    char ba_f[512], qa_f[512];
    snprintf(ba_f, sizeof(ba_f), "%s/attr_%d/sift_base_attr_%d.ivecs", base_dir,
             nclass, nclass);
    snprintf(qa_f, sizeof(qa_f), "%s/attr_%d/sift_query_attr_%d.ivecs", base_dir,
             nclass, nclass);
    std::vector<int> attrY = bench::read_attributes(ba_f);
    attrY.resize(ny);

    float* xq = nullptr;
    const float* xsrc;
    size_t nx_full;
    std::vector<int> lab_full;
    if (self_join) {
        xsrc = xb;
        nx_full = ny;
        lab_full = attrY; // a probe's predicate is its own attribute
    } else {
        size_t dq, nq_total;
        xq = bench::fvecs_read(
                (std::string(base_dir) + "/sift_query.fvecs").c_str(), &dq,
                &nq_total);
        xsrc = xq;
        nx_full = nq_total;
        lab_full = bench::read_attributes(qa_f);
        lab_full.resize(nx_full);
    }

    std::vector<float> xsub;
    std::vector<int> xlabels;
    const float* xX = xsrc;
    size_t nx = nx_full;
    std::vector<size_t> src_row(nx_full); // X index -> row in the source set
    for (size_t i = 0; i < nx_full; i++)
        src_row[i] = i;
    if (Xcap > 0 && Xcap < nx_full) {
        nx = Xcap;
        xsub.resize(nx * d);
        src_row.resize(nx);
        for (size_t i = 0; i < nx; i++) {
            size_t r = i * nx_full / nx; // even stride, never a prefix
            memcpy(&xsub[i * d], xsrc + r * d, d * sizeof(float));
            src_row[i] = r;
        }
        xX = xsub.data();
    }
    xlabels.resize(nx);
    for (size_t i = 0; i < nx; i++)
        xlabels[i] = lab_full[src_row[i]];
    if (nq_eval > nx)
        nq_eval = nx;
    std::vector<int> sample(nq_eval);
    for (size_t s = 0; s < nq_eval; s++)
        sample[s] = (int)(s * nx / nq_eval);

    printf("[%.3f s] X = %s (%zu x %zu%s), Y = base (%zu), PER-POINT predicate "
           "attr==label(x), %d classes (~%.1f%% each)\n",
           bench::elapsed() - t0, self_join ? "base (self)" : "query", nx, d,
           nx < nx_full ? ", strided subsample" : "", ny, nclass,
           100.0 / nclass);

    // ---- Y index (shared by every method) ----
    auto hy = bench::build_index(xb, ny, d, M, 40);
    std::vector<int> internal_attr = bench::to_internal_attr(hy->index, attrY);
    printf("[%.3f s] built Y index (%zu pts)\n", bench::elapsed() - t0, ny);

    const void* y0vec =
            hy->index.getDataByInternalId(hy->index.enterpoint_node_);
    int y0label = attrY[hy->index.getExternalLabel(hy->index.enterpoint_node_)];

    // ---- order (a): the NEW incremental label-aware MST, built with the index.
    // Wrapped so a delta sweep can rebuild just this, reusing the 1M Y index.
    WindowOrder wo_mst;
    double mst_order_cost = 0.0;
    mstc::MstStats st;
    auto build_mst_order = [&](size_t dl) {
        std::vector<int> mst_parent;
        auto hx = mstc::build_index_with_mst(xX, nx, d, xlabels, M, efC, dl,
                                             &mst_parent, &st);
        int mst_root = 0;
        double t_attach = bench::elapsed();
        wo_mst = mstc::attach_entry_point(hx->index, mst_parent, xlabels, y0vec,
                                          y0label, nx, efC, dl, &mst_root);
        t_attach = bench::elapsed() - t_attach;
        mst_order_cost = st.build_s + t_attach;
        printf("[%.3f s] incremental MST: delta=%zu efC=%zu -> same-label "
               "parents %.1f%% (%zu by label, %zu fallback), mean parent dist "
               "%.1f, build %.2f s (of which MST %.2f s), entry-point attach "
               "%.4f s (root x%d, y0 label %d)\n",
               bench::elapsed() - t0, dl, efC, 100.0 * st.same_label_frac(),
               st.same_label, st.fallback, st.mean_parent_dist, st.build_s,
               st.mst_s, t_attach, mst_root, y0label);
        printf("MSTQ,%s,%zu,%.4f,%.2f,%.3f\n",
               self_join ? "self" : "join", dl, st.same_label_frac(),
               st.mean_parent_dist, mst_order_cost);
    };

    // ---- order (b): the EXISTING offline Kruskal order, for comparison ----
    double t_kr = bench::elapsed();
    auto hx_kr = bench::build_index(xX, nx, d, M, 40);
    double kr_build = bench::elapsed() - t_kr;
    double t_kr2 = bench::elapsed();
    WindowOrder wo_kr =
            build_window_order(hx_kr->index, xX, nx, d, y0vec);
    double kr_order = bench::elapsed() - t_kr2;
    size_t kr_same = 0, kr_linked = 0;
    for (size_t i = 0; i < nx; i++)
        if (wo_kr.parent[i] >= 0) {
            kr_linked++;
            if (xlabels[wo_kr.parent[i]] == xlabels[i])
                kr_same++;
        }
    printf("[%.3f s] Kruskal order: same-label parents %.1f%%, index build "
           "%.2f s + order %.2f s = %.2f s\n",
           bench::elapsed() - t0, kr_linked ? 100.0 * kr_same / kr_linked : 0.0,
           kr_build, kr_order, kr_build + kr_order);

    // Order-build cost is charged to the SimJoin runs below, as in simjoin.cpp.
    double kr_order_cost = kr_build + kr_order;      // index + Kruskal

    // ---- ground truth ----
    std::vector<std::vector<int>> kgt(nq_eval);
    char gt_f[512];
    if (self_join)
        snprintf(gt_f, sizeof(gt_f),
                 "%s/attr_%d/sift_groundtruth_self_attr_%d_k101.ivecs",
                 base_dir, nclass, nclass);
    else
        snprintf(gt_f, sizeof(gt_f),
                 "%s/attr_%d/sift_groundtruth_attr_%d_k%zu.ivecs", base_dir,
                 nclass, nclass, k);
    struct stat gst;
    if (stat(gt_f, &gst) == 0) {
        FILE* gf = fopen(gt_f, "rb");
        int dim = 0;
        size_t rd = fread(&dim, sizeof(int), 1, gf);
        (void)rd;
        for (size_t s = 0; s < nq_eval; s++)
            kgt[s] = ivecs_row(gf, src_row[sample[s]], dim, k);
        fclose(gf);
        printf("[%.3f s] loaded shipped per-probe filtered GT (%s, dim=%d)\n",
               bench::elapsed() - t0, gt_f, dim);
    } else {
#pragma omp parallel for schedule(dynamic)
        for (size_t s = 0; s < nq_eval; s++)
            kgt[s] = exact_topk_filtered(xX + (size_t)sample[s] * d, xb, attrY,
                                         ny, d, k, xlabels[sample[s]]);
        printf("[%.3f s] brute-forced per-probe filtered GT for %zu probes\n",
               bench::elapsed() - t0, nq_eval);
    }

    char tag[128];
    size_t cur_delta = delta;
    auto set_tag = [&](size_t dl) {
        cur_delta = dl;
        snprintf(tag, sizeof(tag), "%s_k%zu_sel%d_d%zu",
                 self_join ? "self" : "join", k,
                 (int)(100.0 / nclass + 0.5), dl);
    };
    set_tag(delta);

    auto to_labels = [&](const std::vector<std::vector<tableint>>& win) {
        std::vector<std::vector<int>> out(nq_eval);
        for (size_t s = 0; s < nq_eval; s++)
            for (tableint v : win[sample[s]])
                out[s].push_back((int)hy->index.getExternalLabel(v));
        return out;
    };

    auto run_at = [&](size_t ef_in, FilterMode mode) {
        size_t ef = std::max(ef_in, k);
        const char* mn = (mode == FilterMode::POST) ? "post" : "acorn";
        char m_base[64], m_kr[64], m_mst[64];
        snprintf(m_base, sizeof(m_base), "%s",
                 mode == FilterMode::POST ? "hnsw_post" : "acorn");
        snprintf(m_kr, sizeof(m_kr), "kruskal_%s", mn);
        snprintf(m_mst, sizeof(m_mst), "mst_%s", mn);

        std::vector<std::vector<int>> bwin;
        double bt = run_baseline_perpoint(hy->index, xX, nx, d, k, ef,
                                          internal_attr, xlabels, mode, sample,
                                          &bwin);
        double br = total_recall(kgt, bwin);

        double kt = 0.0;
        size_t kfresh = 0, ksame = 0;
        auto kwin = run_join_perpoint(hy->index, wo_kr, xX, nx, d, k, ef,
                                      internal_attr, xlabels, mode, &kt,
                                      &kfresh, &ksame);
        double kr_total = kt + kr_order_cost;
        double krr = total_recall(kgt, to_labels(kwin));

        double mt = 0.0;
        size_t mfresh = 0, msame = 0;
        auto mwin = run_join_perpoint(hy->index, wo_mst, xX, nx, d, k, ef,
                                      internal_attr, xlabels, mode, &mt,
                                      &mfresh, &msame);
        double mst_total = mt + mst_order_cost;
        double mr = total_recall(kgt, to_labels(mwin));

        printf("\n=== %s  %s  k=%zu ef=%zu (|X|=%zu, |Y|=%zu) ===\n", tag, mn, k,
               ef, nx, ny);
        printf("  %-16s recall %.4f  %.3f s (%.4f ms/pt)\n", m_base, br, bt,
               bt / nx * 1000.0);
        printf("  %-16s recall %.4f  %.3f s (%.4f ms/pt)  speedup %.2fx  "
               "[join %.3f + order %.3f, same-label slides %.1f%%]\n",
               m_kr, krr, kr_total, kr_total / nx * 1000.0, bt / kr_total, kt,
               kr_order_cost, 100.0 * ksame / (nx - kfresh + 1e-9));
        printf("  %-16s recall %.4f  %.3f s (%.4f ms/pt)  speedup %.2fx  "
               "[join %.3f + order %.3f, same-label slides %.1f%%]\n",
               m_mst, mr, mst_total, mst_total / nx * 1000.0, bt / mst_total, mt,
               mst_order_cost, 100.0 * msame / (nx - mfresh + 1e-9));
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, m_base, ef, br,
               bt / nx * 1000.0);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, m_kr, ef, krr,
               kr_total / nx * 1000.0);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, m_mst, ef, mr,
               mst_total / nx * 1000.0);
        // join-only timings, excluding the one-time order build
        printf("PLOTJ,%s,%s,%zu,%.4f,%.5f\n", tag, m_kr, ef, krr,
               kt / nx * 1000.0);
        printf("PLOTJ,%s,%s,%zu,%.4f,%.5f\n", tag, m_mst, ef, mr,
               mt / nx * 1000.0);
        fflush(stdout);
    };

    std::vector<size_t> efs_post, efs_acorn;
    auto parse_env = [](const char* v, std::vector<size_t>* out) {
        const char* e = getenv(v);
        if (!e || !*e)
            return;
        const char* p = e;
        while (*p) {
            char* end = nullptr;
            unsigned long x = strtoul(p, &end, 10);
            if (end == p)
                break;
            if (x)
                out->push_back((size_t)x);
            p = (*end == ',') ? end + 1 : end;
        }
    };
    parse_env("SIMJOIN_EFS", &efs_post);
    efs_acorn = efs_post;
    parse_env("SIMJOIN_EFS_POST", &efs_post);
    parse_env("SIMJOIN_EFS_ACORN", &efs_acorn);
    if (efs_post.empty())
        efs_post = efSearch ? std::vector<size_t>{efSearch}
                            : (k == 10 ? std::vector<size_t>{128, 256, 512, 1024}
                                       : std::vector<size_t>{512, 1024, 2048, 4096});
    if (efs_acorn.empty())
        efs_acorn = efSearch ? std::vector<size_t>{efSearch}
                             : (k == 10 ? std::vector<size_t>{32, 64, 128, 256}
                                        : std::vector<size_t>{128, 256, 512, 1024});
    std::vector<size_t> deltas;
    parse_env("SIMJOIN_DELTAS", &deltas);
    if (deltas.empty())
        deltas.push_back(delta);
    for (size_t dl : deltas) {
        set_tag(dl);
        build_mst_order(dl);
        for (size_t i = 0; i < std::max(efs_post.size(), efs_acorn.size());
             i++) {
            if (i < efs_post.size())
                run_at(efs_post[i], FilterMode::POST);
            if (i < efs_acorn.size())
                run_at(efs_acorn[i], FilterMode::ACORN);
        }
    }

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb;
    delete[] xq;
    return 0;
}
