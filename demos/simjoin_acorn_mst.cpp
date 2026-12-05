/*
 * simjoin_acorn_mst.cpp -- the approximate MST window order applied to an
 * ACORN-gamma graph, swept over selectivity.
 *
 * Workload: PER-POINT predicates -- each probe x joins against
 * { y in Y : attr[y] == label(x) }, k nearest. Two cases only: query x SIFT and
 * SIFT x SIFT. Selectivity 1/nclass over {50,20,10,5,1,0.5,0.2,0.1}%.
 *
 * Six methods:
 *   hnsw_post            plain HNSW graph, post-filter, one fresh query per probe
 *   acorn_gamma          ACORN-gamma graph, two-hop, one fresh query per probe
 *   kruskal_post         post-filter + SimJoin reuse, offline Kruskal order
 *   mst_post             post-filter + SimJoin reuse, incremental label-aware MST
 *   kruskal_acorn_gamma  ACORN-gamma + SimJoin reuse, Kruskal order
 *   mst_acorn_gamma      ACORN-gamma + SimJoin reuse, incremental MST   <-- new
 *
 * PARAMETERS, as specified:
 *   gamma = 1/selectivity, capped (see GAMMA_CAP): gamma=1000 needs ~3.7 h and
 *          4.6 GB to build, ~6.8 h across the eight selectivities. Raise the cap
 *          to follow 1/selectivity exactly.
 *   delta = min(efC, 1/selectivity)  -- the label-search depth in the candidate
 *          list. It costs O(delta) integer comparisons per insertion and no
 *          extra memory (the tree is one parent[] array, V-1 edges); measured
 *          order-build time is flat in delta.
 *
 * TWO DEVIATIONS, both forced and both stated plainly:
 *  1. The MST is grown during the *hnswlib* construction of X, not ACORN-gamma's.
 *     faiss's ACORN segfaults on incremental add() (verified: one-shot add works,
 *     add(1,x) in a loop crashes), so the MST cannot be interleaved with its
 *     construction without patching faiss, which is off-limits. The rule only
 *     ever reads "approximate nearest neighbours among the already-inserted
 *     prefix", so the source graph changes the candidate set slightly and
 *     nothing else -- the order is then applied to the ACORN-gamma search.
 *  2. Window sliding on the ACORN-gamma graph is acorn_search.h, written here
 *     rather than by exposing faiss's private hybrid_search_from_candidates.
 *     With an empty seed set it reproduces faiss's own search (top-10 overlap
 *     0.995 at ef=32, 1.000 at ef=128), which is what licenses using it.
 *
 * Usage: simjoin_acorn_mst [nq_eval] [M] [k] [self] [nclass] [Xcap] [efC]
 */

#include <sys/stat.h>

#include <algorithm>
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

#include "acorn_search.h"
#include "dist_counter.h"
#include "bench_utils.h"
#include "xsubset.h"
#include "hybrid_hnsw.h"
#include "akruskal.h"
#include "mst_construct.h"
#include "simjoin_core.h"

static const int GAMMA_CAP = 64; // see the note above

// ---- index footprint ------------------------------------------------------
// Reported two ways. "graph" is the navigation structure alone (adjacency lists
// + per-node bookkeeping) -- the part a method actually pays for over and above
// storing the vectors. "total" adds the vectors, which every method needs and
// which the two graph types share, so `graph` is the number to compare.
struct Footprint {
    double build_s = 0.0;
    size_t graph = 0;
    size_t total = 0;
};

static Footprint hnsw_footprint(hnswlib::HierarchicalNSW<float>& ix) {
    Footprint f;
    size_t n = ix.cur_element_count;
    // level 0 is one flat block of [links | vector | label] per slot
    size_t lvl0 = ix.max_elements_ * ix.size_data_per_element_;
    size_t upper = 0;
    for (size_t i = 0; i < n; i++)
        if (ix.element_levels_[i] > 0)
            upper += (size_t)ix.element_levels_[i] * ix.size_links_per_element_;
    size_t vectors = n * ix.data_size_;
    size_t labels = n * sizeof(hnswlib::labeltype);
    f.total = lvl0 + upper;
    f.graph = f.total - vectors - labels;
    return f;
}

static Footprint acorn_footprint(const faiss::ACORN& g, size_t ntotal, size_t d) {
    Footprint f;
    f.graph = g.neighbors.size() * sizeof(faiss::ACORN::storage_idx_t) +
              g.offsets.size() * sizeof(size_t) +
              g.levels.size() * sizeof(int);
    f.total = f.graph + ntotal * d * sizeof(float);
    return f;
}

// A cached index would otherwise report a build time of ~0. Stash the measured
// build seconds beside it so every run reports the real cost of the index it is
// using, however it was obtained.
static void write_meta(const char* idx_path, double build_s) {
    std::string m = std::string(idx_path) + ".meta";
    FILE* f = fopen(m.c_str(), "w");
    if (f) { fprintf(f, "%.3f\n", build_s); fclose(f); }
}
static double read_meta(const char* idx_path) {
    std::string m = std::string(idx_path) + ".meta";
    FILE* f = fopen(m.c_str(), "r");
    if (!f) return -1.0;
    double v = -1.0;
    if (fscanf(f, "%lf", &v) != 1) v = -1.0;
    fclose(f);
    return v;
}

int main(int argc, char* argv[]) {
    // Line-buffer stdout: when this is piped to a log (which the sweep script
    // does), the default block buffering hides all progress until a 4 KB buffer
    // fills, which makes a perfectly healthy run look hung.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    if (const char* e = getenv("SIMJOIN_DATA_DIR")) base_dir = e;
    const char* pfx = getenv("SIMJOIN_PREFIX");
    if (!pfx || !*pfx) pfx = "sift";
    char pf_[1024];
    size_t nq_eval = 1000, M = 32, k = 10, Xcap = 0, efC = 200;
    int self_join = 0, nclass = 5;
    if (argc > 1) nq_eval = strtoul(argv[1], nullptr, 10);
    if (argc > 2) M = strtoul(argv[2], nullptr, 10);
    if (argc > 3) k = strtoul(argv[3], nullptr, 10);
    if (argc > 4) self_join = atoi(argv[4]);
    if (argc > 5) nclass = atoi(argv[5]);
    if (argc > 6) Xcap = strtoul(argv[6], nullptr, 10);
    if (argc > 7) efC = strtoul(argv[7], nullptr, 10);

    const int gamma = std::min(nclass, GAMMA_CAP);
    const size_t delta = std::min(efC, (size_t)nclass);
    const double sel = 1.0 / nclass;

    double t0 = bench::elapsed();
    size_t d, nb;
    float* xb = bench::fvecs_read(
            (snprintf(pf_, sizeof(pf_), "%s/%s_base.fvecs", base_dir, pfx), pf_), &d, &nb);
    size_t ny = nb;

    char ba_f[512], qa_f[512];
    snprintf(ba_f, sizeof(ba_f), "%s/attr_%d/%s_base_attr_%d.ivecs", base_dir,
             nclass, pfx, nclass);
    snprintf(qa_f, sizeof(qa_f), "%s/attr_%d/%s_query_attr_%d.ivecs", base_dir,
             nclass, pfx, nclass);
    std::vector<int> attrY = bench::read_attributes(ba_f);
    attrY.resize(ny);

    float* xq = nullptr;
    const float* xsrc;
    size_t nx_full;
    std::vector<int> lab_full;
    if (self_join) {
        xsrc = xb; nx_full = ny; lab_full = attrY;
    } else {
        size_t dq, nqt;
        xq = bench::fvecs_read(
                (snprintf(pf_, sizeof(pf_), "%s/%s_query.fvecs", base_dir, pfx), pf_), &dq, &nqt);
        xsrc = xq; nx_full = nqt;
        lab_full = bench::read_attributes(qa_f);
        lab_full.resize(nx_full);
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
    std::vector<int> xlabels(nx);
    for (size_t i = 0; i < nx; i++) xlabels[i] = lab_full[src_row[i]];
    if (nq_eval > nx) nq_eval = nx;
    std::vector<int> sample(nq_eval);
    for (size_t s = 0; s < nq_eval; s++) sample[s] = (int)(s * nx / nq_eval);

    printf("[%.3f s] X=%s(%zu) Y=base(%zu) k=%zu  sel=%.3f%% (nclass=%d)  "
           "gamma=%d%s  delta=%zu  efC=%zu\n",
           bench::elapsed() - t0, self_join ? "base" : "query", nx, ny, k,
           100.0 * sel, nclass, gamma, gamma < nclass ? " (CAPPED)" : "", delta,
           efC);

    // ---- Y graphs: one plain HNSW (predicate-agnostic) + one ACORN-gamma ----
    // The HNSW graph is identical for every selectivity -- it never sees the
    // attributes, and hnswlib's construction is deterministic (fixed seed) --
    // so it is cached too. Rebuilding it per config cost ~50 s x 16 configs.
    char hidx[512];
    snprintf(hidx, sizeof(hidx), "%s/acorn_cache/hnsw_ny%zu_M%zu_efc%zu.bin",
             base_dir, ny, M, efC);
    double th = bench::elapsed();
    std::unique_ptr<bench::HnswIndex> hy;
    struct stat hst;
    double hnsw_build_s;
    if (stat(hidx, &hst) == 0) {
        hy.reset(new bench::HnswIndex(d, ny, M, efC));
        hy->index.loadIndex(hidx, &hy->space, ny);
        hnsw_build_s = read_meta(hidx);
        printf("[%.3f s] HNSW Y index loaded in %.1f s (built in %.1f s)\n",
               bench::elapsed() - t0, bench::elapsed() - th, hnsw_build_s);
    } else {
        hy = bench::build_index(xb, ny, d, M, efC);
        hnsw_build_s = bench::elapsed() - th;
        hy->index.saveIndex(hidx);
        write_meta(hidx, hnsw_build_s);
        printf("[%.3f s] HNSW Y index built + cached (%.1f s)\n",
               bench::elapsed() - t0, hnsw_build_s);
    }
    Footprint fp_hnsw = hnsw_footprint(hy->index);
    fp_hnsw.build_s = hnsw_build_s;
    std::vector<int> internal_attr = bench::to_internal_attr(hy->index, attrY);

    char idxp[512];
    // Keyed by gamma only: ACORN's construction never reads the attributes
    // (shrink_neighbor_list takes q_attr and ignores it), so the graph depends
    // on (vectors, M, gamma, M_beta) alone and one gamma=64 graph serves all
    // four selectivities that cap at 64. The filter is applied at search time.
    snprintf(idxp, sizeof(idxp),
             "%s/acorn_cache/acorn_ny%zu_M%zu_g%d_Mb%d.faissindex", base_dir,
             ny, M, gamma, 32);
    std::unique_ptr<faiss::Index> owned;
    faiss::IndexACORNFlat* ai = nullptr;
    struct stat ist;
    double tb = bench::elapsed();
    double acorn_build_s;
    if (stat(idxp, &ist) == 0) {
        owned.reset(faiss::read_index(idxp));
        ai = dynamic_cast<faiss::IndexACORNFlat*>(owned.get());
        acorn_build_s = read_meta(idxp);
        printf("[%.3f s] ACORN-gamma index loaded in %.1f s (built in %.1f s)\n",
               bench::elapsed() - t0, bench::elapsed() - tb, acorn_build_s);
    } else {
        owned.reset(new faiss::IndexACORNFlat((int)d, (int)M, gamma, attrY, 32));
        ai = static_cast<faiss::IndexACORNFlat*>(owned.get());
        ai->add((faiss::idx_t)ny, xb);
        acorn_build_s = bench::elapsed() - tb;
        std::string dir(idxp); dir = dir.substr(0, dir.find_last_of('/'));
        mkdir(dir.c_str(), 0755);
        faiss::write_index(ai, idxp);
        write_meta(idxp, acorn_build_s);
        printf("[%.3f s] ACORN-gamma index built + cached (%.1f s)\n",
               bench::elapsed() - t0, acorn_build_s);
    }
#ifdef _OPENMP
    omp_set_num_threads(1); // every timed search is single-threaded
#endif
    const faiss::ACORN& ag = ai->acorn;
    Footprint fp_acorn = acorn_footprint(ag, ny, d);
    fp_acorn.build_s = acorn_build_s;

    // ---- window orders: produced once by demos/prebuild.cpp and loaded here.
    // Neither depends on k or on efSearch, and the Kruskal one does not depend
    // on the attributes either, so an entire sweep reuses the same files.
    const void* y0v = hy->index.getDataByInternalId(hy->index.enterpoint_node_);
    const char* cs = self_join ? "self" : "join";
    char mstp[512], krp[512];
    snprintf(mstp, sizeof(mstp),
             "%s/order_cache/amst_%s_nx%zu_M%zu_efc%zu_C%d.order", base_dir, cs,
             nx, M, efC, nclass);
    snprintf(krp, sizeof(krp),
             "%s/order_cache/kruskal_%s_nx%zu_M%zu_efc%zu.order", base_dir, cs,
             nx, M, efC);
    WindowOrder wo_mst, wo_kr;
    if (!mstc::load_order(mstp, &wo_mst) || !mstc::load_order(krp, &wo_kr)) {
        fprintf(stderr,
                "missing window order:\n  %s\n  %s\nrun the prebuild first:\n"
                "  ./build/demos/prebuild %d %zu %zu %zu\n",
                mstp, krp, self_join, M, efC, Xcap);
        return 1;
    }
    double mst_cost = read_meta(mstp);
    double kr_cost = read_meta(krp);
    if (mst_cost < 0) mst_cost = 0;
    if (kr_cost < 0) kr_cost = 0;

    // ---- attribute-aware Kruskal orders (demos/akruskal.h), one per theta.
    // Built and cached by demos/akruskal_prebuild.cpp; SIMJOIN_THETAS selects
    // which ones this run sweeps. Unset => none, so every existing method and
    // every existing number is untouched.
    std::vector<double> thetas;
    if (const char* te = getenv("SIMJOIN_THETAS")) {
        const char* q2 = te;
        while (*q2) {
            char* end = nullptr;
            double v = strtod(q2, &end);
            if (end == q2) break;
            if (v > 0.0) thetas.push_back(v);
            q2 = (*end == ',') ? end + 1 : end;
        }
    }
    std::vector<WindowOrder> wo_akr(thetas.size());
    std::vector<double> akr_cost(thetas.size(), 0.0);
    std::vector<size_t> akr_same(thetas.size(), 0);
    for (size_t ti = 0; ti < thetas.size(); ti++) {
        char ap[512];
        snprintf(ap, sizeof(ap),
                 "%s/order_cache/akruskal_%s_nx%zu_M%zu_efc%zu_C%d_t%d.order",
                 base_dir, cs, nx, M, efC, nclass,
                 (int)llround(thetas[ti] * 1000.0));
        if (!mstc::load_order(ap, &wo_akr[ti])) {
            fprintf(stderr, "missing attribute-aware order:\n  %s\n"
                    "run: ./build/demos/akruskal_prebuild %d %zu %zu\n",
                    ap, self_join, M, efC);
            return 1;
        }
        akr_cost[ti] = read_meta(ap);
        if (akr_cost[ti] < 0) akr_cost[ti] = 0;
    }
    size_t mst_same = 0, kr_same = 0, linked = 0;
    for (size_t i = 0; i < nx; i++) {
        if (wo_mst.parent[i] >= 0) {
            linked++;
            if (xlabels[wo_mst.parent[i]] == xlabels[i]) mst_same++;
        }
        if (wo_kr.parent[i] >= 0 && xlabels[wo_kr.parent[i]] == xlabels[i])
            kr_same++;
        for (size_t ti = 0; ti < thetas.size(); ti++)
            if (wo_akr[ti].parent[i] >= 0 &&
                xlabels[wo_akr[ti].parent[i]] == xlabels[i])
                akr_same[ti]++;
    }
    // An order's stored footprint is the tree: order[] + parent[]. The X
    // proximity graph it was derived from is a prebuild artefact, not something
    // a run carries.
    Footprint fp_mst, fp_kr;
    fp_mst.build_s = mst_cost;
    fp_mst.graph = fp_mst.total = 2 * nx * sizeof(int);
    fp_kr.build_s = kr_cost;
    fp_kr.graph = fp_kr.total = 2 * nx * sizeof(int);
    printf("[%.3f s] orders loaded: AMST same-label %.1f%% (built %.1f s) | "
           "Kruskal same-label %.1f%% (built %.1f s)\n",
           bench::elapsed() - t0, linked ? 100.0 * mst_same / linked : 0.0,
           mst_cost, linked ? 100.0 * kr_same / linked : 0.0, kr_cost);
    printf("MSTQ,%s,%d,%zu,%.4f,%.3f\n", cs, nclass, delta,
           linked ? (double)mst_same / linked : 0.0, mst_cost);
    // ---- ground truth (per-point predicate, cached) ----
    char gtp[512];
    snprintf(gtp, sizeof(gtp), "%s/gt_cache/pp_%s_nx%zu_ny%zu_C%d_k%zu_nq%zu.ivecs",
             base_dir, self_join ? "self" : "join", nx, ny, nclass, k, nq_eval);
    std::vector<std::vector<int>> kgt;
    if (stat(gtp, &ist) == 0) {
        kgt = bench::ivecs_read_matrix(gtp);
    } else {
        kgt.assign(nq_eval, {});
#pragma omp parallel for schedule(dynamic) num_threads(16)
        for (size_t s = 0; s < nq_eval; s++)
            kgt[s] = exact_topk_filtered(xX + (size_t)sample[s] * d, xb, attrY,
                                         ny, d, k, xlabels[sample[s]]);
        std::string dir(gtp); dir = dir.substr(0, dir.find_last_of('/'));
        mkdir(dir.c_str(), 0755);
        FILE* f = fopen(bench::tmp_path(gtp).c_str(), "wb");   // atomic
        for (auto& r : kgt) { int dm = (int)r.size();
            fwrite(&dm, 4, 1, f); fwrite(r.data(), 4, r.size(), f); }
        fclose(f);
        bench::commit_file(gtp);
    }
    printf("[%.3f s] GT ready\n", bench::elapsed() - t0);

    // per-probe filter masks are identical for probes sharing a label, so keep
    // one mask per class rather than one per probe
    // Labels are 1-based (1..nclass), the convention every attribute file in
    // dataset/ uses. Verify it rather than trust it: a 0-based file used to
    // leave mask[0] empty, and the ACORN-gamma search then read through an
    // unallocated buffer -- a segfault a hundred rows into the sweep, with the
    // hnswlib methods having already produced plausible-looking output.
    int lo_y = attrY.empty() ? 1 : *std::min_element(attrY.begin(), attrY.end());
    int hi_y = attrY.empty() ? 1 : *std::max_element(attrY.begin(), attrY.end());
    int lo_x = xlabels.empty() ? 1 : *std::min_element(xlabels.begin(), xlabels.end());
    int hi_x = xlabels.empty() ? 1 : *std::max_element(xlabels.begin(), xlabels.end());
    if (lo_y < 1 || hi_y > nclass || lo_x < 1 || hi_x > nclass) {
        fprintf(stderr,
                "attribute labels out of range: Y in [%d,%d], X in [%d,%d], "
                "expected 1..%d\n  %s\n  %s\nregenerate with "
                "dataset/make_vecbench.py (labels must be 1-based)\n",
                lo_y, hi_y, lo_x, hi_x, nclass, ba_f, qa_f);
        return 1;
    }
    std::vector<std::vector<char>> mask(nclass + 1);
    for (int c = 1; c <= nclass; c++) {
        mask[c].assign(ny, 0);
        for (size_t i = 0; i < ny; i++) mask[c][i] = (attrY[i] == c);
    }

    char tag[128];
    snprintf(tag, sizeof(tag), "%s_k%zu_c%d", self_join ? "self" : "join", k, nclass);
    acornsearch::Workspace ws;

    // ms_total charges the one-time window-order build to every probe;
    // ms_join is the search alone. At |X|=10,000 an MST order costs 1.3 s, i.e.
    // 0.13 ms/probe -- more than an entire ef=16 search -- so the two numbers
    // answer different questions and both are recorded.
    auto emit = [&](const char* meth, size_t ef, double rec, double ms_join,
                    double order_s, double ndis_per_pt) {
        double ms_total = ms_join + order_s / (double)nx * 1000.0;
        printf("  %-22s ef=%-6zu recall %.4f  %8.4f ms/pt  %9.0f dist/pt  "
               "(search %.4f + order %.4f)\n", meth, ef, rec, ms_total,
               ndis_per_pt, ms_join, order_s / (double)nx * 1000.0);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, meth, ef, rec, ms_total);
        printf("PLOTJ,%s,%s,%zu,%.4f,%.5f\n", tag, meth, ef, rec, ms_join);
        printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tag, meth, ef, rec, ndis_per_pt);
        fflush(stdout);
    };
    auto recall_of = [&](const std::vector<std::vector<int>>& w) {
        std::vector<std::vector<int>> s(nq_eval);
        for (size_t i = 0; i < nq_eval; i++) s[i] = w[sample[i]];
        return total_recall(kgt, s);
    };

    // ---------------- HNSW-graph methods (post-filter) ----------------
    std::vector<std::vector<tableint>> iw_h; // reused across run_hnsw calls
    auto run_hnsw = [&](size_t ef, const WindowOrder* wo, const char* meth,
                        double order_cost, FilterMode fmode) {
        std::vector<std::vector<int>> win(nx);
        distc::reset();
        double t = bench::elapsed();
        if (!wo) {
            for (size_t xi = 0; xi < nx; xi++) {
                auto J = filtered_fresh(hy->index, xX + xi * d, k, ef,
                                        internal_attr, xlabels[xi], fmode);
                win[xi].reserve(J.size());
                for (tableint v : J) win[xi].push_back((int)hy->index.getExternalLabel(v));
            }
        } else {
            iw_h.assign(nx, {});
            std::vector<std::vector<tableint>>& iw = iw_h;
            for (int xi : wo->order) {
                int p = wo->parent[xi];
                iw[xi] = (p >= 0 && !iw[p].empty())
                        ? filtered_slide(hy->index, xX + (size_t)xi * d, k, ef,
                                         iw[p], internal_attr, xlabels[xi], fmode)
                        : filtered_fresh(hy->index, xX + (size_t)xi * d, k, ef,
                                         internal_attr, xlabels[xi], fmode);
            }
        }
        double dur = bench::elapsed() - t; // stop the clock BEFORE bookkeeping
        if (wo)
            for (size_t xi = 0; xi < nx; xi++) {
                win[xi].reserve(iw_h[xi].size());
                for (tableint v : iw_h[xi])
                    win[xi].push_back((int)hy->index.getExternalLabel(v));
            }
        emit(meth, ef, recall_of(win), dur / nx * 1000.0, order_cost,
             (double)distc::count() / (double)nx);
    };

    // ---------------- ACORN-gamma methods ----------------
    auto run_acorn = [&](size_t ef, const WindowOrder* wo, const char* meth,
                         double order_cost) {
        std::vector<std::vector<int>> win(nx);
        std::vector<std::vector<acornsearch::sidx_t>> iw(nx);
        distc::reset();
        double t = bench::elapsed();
        if (!wo) {
            for (size_t xi = 0; xi < nx; xi++) {
                auto r = acornsearch::search(ag, xb, d, ny, xX + xi * d,
                                             mask[xlabels[xi]], k, ef, {}, ws);
                win[xi].assign(r.begin(), r.end());
            }
        } else {
            const std::vector<acornsearch::sidx_t> no_seeds;
            for (int xi : wo->order) {
                int p = wo->parent[xi];
                const std::vector<acornsearch::sidx_t>& seeds =
                        (p >= 0 && !iw[p].empty()) ? iw[p] : no_seeds;
                iw[xi] = acornsearch::search(ag, xb, d, ny, xX + (size_t)xi * d,
                                             mask[xlabels[xi]], k, ef, seeds, ws);
            }
        }
        double dur = bench::elapsed() - t; // stop the clock BEFORE bookkeeping
        if (wo)
            for (size_t xi = 0; xi < nx; xi++)
                win[xi].assign(iw[xi].begin(), iw[xi].end());
        emit(meth, ef, recall_of(win), dur / nx * 1000.0, order_cost,
             (double)distc::count() / (double)nx);
    };

    // ef grids: post-filtering needs ~k/selectivity candidates before it can
    // return k passers at all, so its grid scales with 1/sel; ACORN's does not.
    // Post-filtering needs ~k/selectivity candidates before it can return k
    // passers at all, so by default its grid SCALES with selectivity while
    // ACORN's does not. Override either with SIMJOIN_EFS_POST / SIMJOIN_EFS_ACORN
    // (comma-separated) -- e.g. a fixed cheap grid for a quick pass.
    // Post-filtering: 8 log-spaced points from k up to a k-dependent ceiling.
    // It needs ~k/selectivity candidates before it can return k passers, so at
    // low selectivity the ceiling binds and post simply cannot reach recall 1 --
    // that is a property of post-filtering, but the ceiling is ours, so read the
    // low-selectivity post points as "capped", not as "converged".
    size_t ef_post_max = (k <= 10) ? 1000 : 2000;
    std::vector<size_t> ef_post;
    {
        double lo = (double)std::max<size_t>(k, 16), hi = (double)ef_post_max;
        for (int i = 0; i < 8; i++) {
            double v = lo * std::pow(hi / lo, i / 7.0);
            size_t e = (size_t)(v + 0.5);
            if (ef_post.empty() || e > ef_post.back()) ef_post.push_back(e);
        }
    }
    // The two in-walk-filter families keep their own (selectivity-independent)
    // grids: they have no k/selectivity candidate requirement. They are separate
    // knobs because the two cost very differently per unit ef. Every value must
    // be >= k: a beam narrower than k cannot hold k results, so such a point
    // measures the beam width, not the method.
    std::vector<size_t> ef_ac =
            (k <= 10) ? std::vector<size_t>{32, 64, 128, 256}
                      : std::vector<size_t>{128, 256, 512, 1024};
    std::vector<size_t> ef_ac1, ef_acg;
    auto env_list = [](const char* v, std::vector<size_t>* out) {
        const char* e = getenv(v);
        if (!e || !*e) return;
        out->clear();
        const char* q2 = e;
        while (*q2) {
            char* end = nullptr;
            unsigned long x = strtoul(q2, &end, 10);
            if (end == q2) break;
            if (x) out->push_back((size_t)x);
            q2 = (*end == ',') ? end + 1 : end;
        }
    };
    env_list("SIMJOIN_EFS_POST", &ef_post);
    env_list("SIMJOIN_EFS_ACORN", &ef_ac);   // sets both two-hop families
    ef_ac1 = ef_acg = ef_ac;
    env_list("SIMJOIN_EFS_ACORN1", &ef_ac1); // ...unless overridden per family
    env_list("SIMJOIN_EFS_ACORNG", &ef_acg);
    // clamp every grid to ef >= k and drop the duplicates that creates, so a
    // reported ef is always the ef that actually ran
    auto clamp_dedupe = [&](std::vector<size_t>* v) {
        for (auto& e : *v) e = std::max(e, k);
        std::sort(v->begin(), v->end());
        v->erase(std::unique(v->begin(), v->end()), v->end());
    };
    // The theta sweep multiplies the run by |thetas|, so it gets its own grid:
    // SIMJOIN_EFS_AKR replaces the ef points for ALL THREE backends of the
    // attribute-aware family. Unset => each backend keeps its own grid, i.e. a
    // full curve per theta.
    std::vector<size_t> ef_akr_post = ef_post, ef_akr_ac1 = ef_ac1,
                        ef_akr_acg = ef_acg;
    {
        std::vector<size_t> shared;
        env_list("SIMJOIN_EFS_AKR", &shared);
        if (!shared.empty())
            ef_akr_post = ef_akr_ac1 = ef_akr_acg = shared;
    }
    clamp_dedupe(&ef_post);
    clamp_dedupe(&ef_ac1);
    clamp_dedupe(&ef_acg);
    clamp_dedupe(&ef_akr_post);
    clamp_dedupe(&ef_akr_ac1);
    clamp_dedupe(&ef_akr_acg);
    printf("[%.3f s] ef grids: post=%zu pts, acorn1=%zu pts, acorn_gamma=%zu pts\n",
           bench::elapsed() - t0, ef_post.size(), ef_ac1.size(), ef_acg.size());

    // ---- index cost, machine-readable ----
    // INDEX rows are the structures; METHOD rows roll them up per method, since
    // a reuse method pays for the Y graph AND its window order.
    auto mb = [](size_t b) { return (double)b / (1024.0 * 1024.0); };
    auto idx_row = [&](const char* name, const Footprint& f) {
        printf("INDEX,%s,%d,%s,%.3f,%zu,%zu\n", tag, nclass, name, f.build_s,
               f.graph, f.total);
    };
    idx_row("hnsw_Y", fp_hnsw);
    idx_row("acorn_gamma_Y", fp_acorn);
    idx_row("order_mst_X", fp_mst);
    idx_row("order_kruskal_X", fp_kr);
    // NOTE: theta is formatted with THREE decimals everywhere. With %.2f,
    // theta = 0.005 and theta = 0.01 both render as "akr_t0.01", so two
    // different orders would report under one method name and be silently
    // merged. The cached order files were always distinct (they key on
    // llround(theta*1000)), so only the emitted name was wrong.
    std::vector<Footprint> fp_akr(thetas.size());
    for (size_t ti = 0; ti < thetas.size(); ti++) {
        fp_akr[ti].build_s = akr_cost[ti];
        fp_akr[ti].graph = fp_akr[ti].total = 2 * nx * sizeof(int);
        char nm[64];
        snprintf(nm, sizeof(nm), "order_akr_t%.3f_X", thetas[ti]);
        idx_row(nm, fp_akr[ti]);
    }

    auto meth_row = [&](const char* meth, const Footprint& base,
                        const Footprint* order) {
        double bs = base.build_s + (order ? order->build_s : 0.0);
        size_t g = base.graph + (order ? order->graph : 0);
        size_t t = base.total + (order ? order->total : 0);
        printf("METHOD,%s,%d,%s,%.3f,%zu,%zu\n", tag, nclass, meth, bs, g, t);
    };
    meth_row("hnsw_post", fp_hnsw, nullptr);
    meth_row("kruskal_post", fp_hnsw, &fp_kr);
    meth_row("mst_post", fp_hnsw, &fp_mst);
    meth_row("acorn1", fp_hnsw, nullptr);
    meth_row("kruskal_acorn1", fp_hnsw, &fp_kr);
    meth_row("mst_acorn1", fp_hnsw, &fp_mst);
    meth_row("acorn_gamma", fp_acorn, nullptr);
    meth_row("kruskal_acorn_gamma", fp_acorn, &fp_kr);
    meth_row("mst_acorn_gamma", fp_acorn, &fp_mst);
    for (size_t ti = 0; ti < thetas.size(); ti++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "akr_t%.3f_post", thetas[ti]);
        meth_row(nm, fp_hnsw, &fp_akr[ti]);
        snprintf(nm, sizeof(nm), "akr_t%.3f_acorn1", thetas[ti]);
        meth_row(nm, fp_hnsw, &fp_akr[ti]);
        snprintf(nm, sizeof(nm), "akr_t%.3f_acorn_gamma", thetas[ti]);
        meth_row(nm, fp_acorn, &fp_akr[ti]);
    }

    auto bs_str = [](double v, char* buf, size_t n) {
        if (v < 0) snprintf(buf, n, "%8s", "unknown");
        else snprintf(buf, n, "%8.1f", v);
        return buf;
    };
    char b1[32], b2[32];
    printf("\n--- index cost (graph = adjacency only; total adds the shared "
           "vectors; build times measured with OMP_NUM_THREADS=32) ---\n");
    printf("  %-18s build %s s   graph %8.1f MB   total %8.1f MB\n",
           "HNSW over Y", bs_str(fp_hnsw.build_s, b1, sizeof(b1)),
           mb(fp_hnsw.graph), mb(fp_hnsw.total));
    printf("  %-18s build %s s   graph %8.1f MB   total %8.1f MB\n",
           "ACORN-g over Y", bs_str(fp_acorn.build_s, b2, sizeof(b2)),
           mb(fp_acorn.graph), mb(fp_acorn.total));
    printf("  %-18s build %8.2f s   graph %8.1f MB   total %8.1f MB\n",
           "MST order over X", fp_mst.build_s, mb(fp_mst.graph),
           mb(fp_mst.total));
    printf("  %-18s build %8.2f s   graph %8.1f MB   total %8.1f MB\n",
           "Kruskal order / X", fp_kr.build_s, mb(fp_kr.graph),
           mb(fp_kr.total));

    printf("\n=== %s  sel=%.3f%%  gamma=%d  delta=%zu ===\n", tag, 100.0 * sel,
           gamma, delta);
    for (size_t ef : ef_post) {
        run_hnsw(ef, nullptr, "hnsw_post", 0.0, FilterMode::POST);
        run_hnsw(ef, &wo_kr, "kruskal_post", kr_cost, FilterMode::POST);
        run_hnsw(ef, &wo_mst, "mst_post", mst_cost, FilterMode::POST);
    }
    for (size_t ef : ef_ac1) { // ACORN-1 style: plain HNSW graph, two-hop in-walk
        run_hnsw(ef, nullptr, "acorn1", 0.0, FilterMode::ACORN);
        run_hnsw(ef, &wo_kr, "kruskal_acorn1", kr_cost, FilterMode::ACORN);
        run_hnsw(ef, &wo_mst, "mst_acorn1", mst_cost, FilterMode::ACORN);
    }
    for (size_t ef : ef_acg) { // ACORN-gamma: its own denser graph
        run_acorn(ef, nullptr, "acorn_gamma", 0.0);
        run_acorn(ef, &wo_kr, "kruskal_acorn_gamma", kr_cost);
        run_acorn(ef, &wo_mst, "mst_acorn_gamma", mst_cost);
    }
    // Attribute-aware Kruskal: same three backends, one curve per theta. Each
    // theta only changes the window order, so any difference here is the order.
    for (size_t ti = 0; ti < thetas.size(); ti++) {
        char nm[64];
        printf("\n--- attribute-aware Kruskal, theta = %.2f "
               "(same-label parents %.1f%%, built %.2f s) ---\n",
               thetas[ti], linked ? 100.0 * akr_same[ti] / linked : 0.0,
               akr_cost[ti]);
        printf("AKRQ,%s,%d,%.3f,%.4f,%.3f\n", cs, nclass, thetas[ti],
               linked ? (double)akr_same[ti] / linked : 0.0, akr_cost[ti]);
        for (size_t ef : ef_akr_post) {
            snprintf(nm, sizeof(nm), "akr_t%.3f_post", thetas[ti]);
            run_hnsw(ef, &wo_akr[ti], nm, akr_cost[ti], FilterMode::POST);
        }
        for (size_t ef : ef_akr_ac1) {
            snprintf(nm, sizeof(nm), "akr_t%.3f_acorn1", thetas[ti]);
            run_hnsw(ef, &wo_akr[ti], nm, akr_cost[ti], FilterMode::ACORN);
        }
        for (size_t ef : ef_akr_acg) {
            snprintf(nm, sizeof(nm), "akr_t%.3f_acorn_gamma", thetas[ti]);
            run_acorn(ef, &wo_akr[ti], nm, akr_cost[ti]);
        }
    }
    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb; delete[] xq;
    return 0;
}
