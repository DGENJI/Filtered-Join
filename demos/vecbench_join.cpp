/*
 * vecbench_join.cpp -- the filtered similarity join on VecBench's OWN
 * equal-filter workload.
 *
 * Everything about the workload comes from VecBench unchanged: its scalar
 * attributes, its E2E query set, and its ground truth. dataset/make_vb_native.py
 * converts those into the plain formats read here; the conventions it records
 * (1-based ids, raw-L2 metric) were verified by reproducing all 299 ground-truth
 * lists exactly.
 *
 * WHAT IS DIFFERENT FROM THE SIFT STUDY
 *   - Selectivity is a property of each query, not of the run: every probe
 *     carries its own equal-filter value, and they span 0.013% .. 24.1%. There
 *     is therefore no single gamma to pick, so NO ACORN-gamma graph is built --
 *     only the plain HNSW graph over Y, shared by all six methods.
 *   - Range predicates are not covered: our methods only implement EQUAL, so
 *     only the equal-filter queries are run.
 *
 * SIX METHODS (all on the one HNSW graph)
 *   1 hnsw_post        post-filter, one fresh query per probe
 *   2 kruskal_post     SimJoin reuse (Kruskal window order) + post-filter
 *   3 acorn1           two-hop in-walk filtering, one fresh query per probe
 *   4 kruskal_acorn1   SimJoin reuse (Kruskal order) + two-hop
 *   5 akr_t<theta>_…   method 4 with the attribute-aware Kruskal order
 *   6 mst_d<delta>_…   method 4 with the label-aware approximate MST order
 *   7 vbase            VBASE (OSDI'23) relaxed-monotonicity filtered top-k,
 *                      one fresh query per probe -- see demos/vbase_search.h.
 *                      Its swept knob is term_cond, NOT ef; ef is held at
 *                      MSVBASE's own default max(64, k).
 *   8 kruskal_vbase    the same, seeded from the Kruskal parent window
 *
 * X is small here (~100 probes), so every window order is built in-process --
 * there is no order cache and nothing to keep in sync.
 */

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "akruskal.h"
#include "bench_utils.h"
#include "dist_counter.h"
#include "hybrid_hnsw.h"
#include "mst_construct.h"
#include "foundation_amst.h"
#include "one_shot.h"
#include "simjoin_core.h"
#include "vbase_search.h"

static std::vector<double> parse_list(const char* env, std::vector<double> def) {
    const char* e = getenv(env);
    if (!e || !*e) return def;
    std::vector<double> out;
    const char* q = e;
    while (*q) {
        char* end = nullptr;
        double v = strtod(q, &end);
        if (end == q) break;
        out.push_back(v);
        q = (*end == ',') ? end + 1 : end;
    }
    return out.empty() ? def : out;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string dir = argc > 1 ? argv[1] : "/home/zjc/theta/dataset/vb_sift";
    size_t k = argc > 2 ? strtoul(argv[2], nullptr, 10) : 100;
    size_t M = argc > 3 ? strtoul(argv[3], nullptr, 10) : 32;
    size_t efC = argc > 4 ? strtoul(argv[4], nullptr, 10) : 200;
    const char* tagpfx = argc > 5 ? argv[5] : "vb";
    double t0 = bench::elapsed();

    // ---- workload (all of it VecBench's) ----
    size_t d, ny, dq, nx;
    float* xb = bench::fvecs_read((dir + "/base.fvecs").c_str(), &d, &ny);
    float* xX = bench::fvecs_read((dir + "/query.fvecs").c_str(), &dq, &nx);
    if (d != dq) { fprintf(stderr, "dim mismatch %zu vs %zu\n", d, dq); return 1; }
    std::vector<int> attrY = bench::read_attributes((dir + "/base_attr.ivecs").c_str());
    std::vector<int> xlabels = bench::read_attributes((dir + "/query_labels.ivecs").c_str());
    auto gt_full = bench::ivecs_read_matrix((dir + "/gt100.ivecs").c_str());
    if (attrY.size() != ny || xlabels.size() != nx || gt_full.size() != nx) {
        fprintf(stderr, "workload size mismatch\n"); return 1;
    }
    // k <= 100: VecBench's ground truth is ordered by distance, so the first k
    // of each list is the exact top-k for that query.
    std::vector<std::vector<int>> kgt(nx);
    for (size_t i = 0; i < nx; i++)
        kgt[i].assign(gt_full[i].begin(),
                      gt_full[i].begin() + std::min(k, gt_full[i].size()));
    printf("[%.3f s] %s: Y=%zu x %zu, X=%zu probes, k=%zu\n",
           bench::elapsed() - t0, dir.c_str(), ny, d, nx, k);

    // per-probe selectivity, purely for reporting
    {
        // one histogram pass, not nx*ny comparisons (1e10 at 10k probes)
        std::unordered_map<int, size_t> cnt;
        for (size_t j = 0; j < ny; j++) cnt[attrY[j]]++;
        double lo = 1, hi = 0, sum = 0;
        for (size_t i = 0; i < nx; i++) {
            double s = (double)cnt[xlabels[i]] / ny;
            lo = std::min(lo, s); hi = std::max(hi, s); sum += s;
        }
        printf("[%.3f s] per-query selectivity: min %.4f%%  mean %.2f%%  max %.1f%%\n",
               bench::elapsed() - t0, lo * 100, sum / nx * 100, hi * 100);
    }

    // ---- the one graph: HNSW over Y ----
    char hp[1024];
    snprintf(hp, sizeof(hp), "%s/hnsw_cache/hnsw_ny%zu_M%zu_efc%zu.bin",
             dir.c_str(), ny, M, efC);
    struct stat st;
    std::unique_ptr<bench::HnswIndex> hy(new bench::HnswIndex(d, ny, M, efC));
    double hnsw_build_s = -1;
    if (stat(hp, &st) == 0) {
        hy->index.loadIndex(hp, &hy->space, ny);
        FILE* mf = fopen((std::string(hp) + ".meta").c_str(), "r");
        if (mf) { if (fscanf(mf, "%lf", &hnsw_build_s) != 1) hnsw_build_s = -1; fclose(mf); }
        printf("[%.3f s] HNSW Y graph: cached (built in %.1f s)\n",
               bench::elapsed() - t0, hnsw_build_s);
    } else {
        double tb = bench::elapsed();
        for (size_t i = 0; i < ny; i++) hy->index.addPoint(xb + i * d, i);
        hnsw_build_s = bench::elapsed() - tb;
        hy->index.saveIndex(bench::tmp_path(hp));
        bench::commit_file(hp);
        FILE* mf = fopen(bench::tmp_path(std::string(hp) + ".meta").c_str(), "w");
        if (mf) { fprintf(mf, "%.3f\n", hnsw_build_s); fclose(mf);
                  bench::commit_file(std::string(hp) + ".meta"); }
        printf("[%.3f s] HNSW Y graph: BUILT in %.1f s\n",
               bench::elapsed() - t0, hnsw_build_s);
    }
    std::vector<int> internal_attr = bench::to_internal_attr(hy->index, attrY);
    const void* y0v = hy->index.getDataByInternalId(hy->index.enterpoint_node_);
    int y0lab = attrY[hy->index.getExternalLabel(hy->index.enterpoint_node_)];

    const char* only = getenv("VB_ONLY");
    const bool post_orders_only = only && !strcmp(only, "postorders");
    const bool twohop_only      = only && !strcmp(only, "twohop");
    const bool oneshot_only     = only && !strcmp(only, "oneshot");
    const bool famst_only       = only && !strcmp(only, "famst");
    const bool vbase_only       = only && !strcmp(only, "vbase");
    const bool partial          = post_orders_only || twohop_only || oneshot_only
                                  || famst_only || vbase_only;
    const char* oq = partial ? "ORDERCHK" : "ORDERQ";

    // ---- window orders over X (X is tiny: all built here, none cached) ----
    std::vector<double> thetas =
            parse_list("VB_THETAS", {0.005, 0.01, 0.02, 0.03, 0.05, 0.1});
    std::vector<double> deltas_d =
            parse_list("VB_DELTAS", {1, 2, 5, 10, 20, 50, 100, 200});

    double tb = bench::elapsed();
    auto hx = bench::build_index(xX, nx, d, M, efC);
    WindowOrder wo_kr = build_window_order(hx->index, xX, nx, d, y0v);
    double kr_s = bench::elapsed() - tb;

    tb = bench::elapsed();
    std::vector<WindowOrder> wo_akr;
    std::vector<akr::AkStats> ak_st;
    double harvest_s = 0;
    akr::build_orders_for_thetas(hx->index, xX, nx, d, y0v, xlabels, y0lab,
                                 thetas, &wo_akr, &ak_st, &harvest_s);
    double akr_s = bench::elapsed() - tb;

    tb = bench::elapsed();
    std::vector<std::vector<int>> lab_sets(deltas_d.size(), xlabels);
    std::vector<size_t> deltas;
    for (double v : deltas_d) deltas.push_back((size_t)llround(v));
    std::vector<std::vector<int>> parents;
    std::vector<mstc::MstStats> mst_st;
    auto hx2 = mstc::build_index_with_msts(xX, nx, d, lab_sets, deltas, M, efC,
                                           &parents, &mst_st);
    std::vector<WindowOrder> wo_mst(deltas.size());
    for (size_t i = 0; i < deltas.size(); i++)
        wo_mst[i] = mstc::attach_entry_point(hx2->index, parents[i], xlabels,
                                             y0v, y0lab, nx, efC, deltas[i]);
    double mst_s = bench::elapsed() - tb;

    // ---- method 10: foundation AMST -------------------------------------
    // F is capped at nx. Once F >= nx the whole tree is the attribute-aware
    // Kruskal foundation and `delta` never applies, so those variants are run
    // ONCE rather than once per delta (they would be identical trees).
    // theta is held at VB_FAMST_THETA: the theta sweep moved recall by <0.1
    // points in every earlier experiment, so sweeping it here would multiply
    // the run for no information.
    std::vector<double> fvals = parse_list("VB_FVALUES", {1000, 10000, 100000});
    double fa_theta = parse_list("VB_FAMST_THETA", {0.05})[0];
    std::vector<WindowOrder> wo_fa;
    std::vector<std::string> fa_name;
    std::vector<double> fa_cost;
    {
        std::vector<size_t> seen_f;
        for (double fd : fvals) {
            size_t F = (size_t)llround(fd), nf = std::min(F, nx);
            if (std::find(seen_f.begin(), seen_f.end(), nf) != seen_f.end())
                continue;           // min(F,nx) collapsed onto an earlier F
            seen_f.push_back(nf);
            const bool all_foundation = (nf >= nx);
            std::vector<size_t> dl = all_foundation
                                             ? std::vector<size_t>{efC}
                                             : deltas;
            for (size_t dv : dl) {
                double t1 = bench::elapsed();
                std::vector<int> par;
                famst::Stats fst;
                auto hf = famst::build(xX, nx, d, xlabels, nf, dv, fa_theta,
                                       M, efC, &par, &fst);
                wo_fa.push_back(mstc::attach_entry_point(
                        hf->index, par, xlabels, y0v, y0lab, nx, efC, dv));
                char b[96];
                if (all_foundation)
                    snprintf(b, sizeof(b), "famst_F%zu_dna", nf);
                else
                    snprintf(b, sizeof(b), "famst_F%zu_d%zu", nf, dv);
                fa_name.push_back(b);
                fa_cost.push_back(bench::elapsed() - t1);
                printf("%s,%s,famst,F%zu_d%s,%.4f\n", oq, tagpfx, nf,
                       all_foundation ? "na" : std::to_string(dv).c_str(),
                       fst.same_frac);
            }
        }
        printf("[%.3f s] foundation-AMST: %zu orders (theta=%.3f)\n",
               bench::elapsed() - t0, wo_fa.size(), fa_theta);
    }
    printf("[%.3f s] orders: Kruskal %.2f s | %zu attr-aware (theta) %.2f s | "
           "%zu AMST (delta) %.2f s\n", bench::elapsed() - t0, kr_s,
           wo_akr.size(), akr_s, wo_mst.size(), mst_s);

    auto same_frac = [&](const WindowOrder& w) {
        size_t link = 0, same = 0;
        for (size_t i = 0; i < nx; i++)
            if (w.parent[i] >= 0) { link++; same += (xlabels[w.parent[i]] == xlabels[i]); }
        return link ? (double)same / link : 0.0;
    };
    printf("%s,%s,kruskal,0,%.4f\n", oq, tagpfx, same_frac(wo_kr));
    for (size_t i = 0; i < wo_akr.size(); i++)
        printf("%s,%s,akr,%.3f,%.4f\n", oq, tagpfx, ak_st[i].theta,
               same_frac(wo_akr[i]));
    for (size_t i = 0; i < wo_mst.size(); i++)
        printf("%s,%s,mst,%zu,%.4f\n", oq, tagpfx, deltas[i], same_frac(wo_mst[i]));

    // ---- the sweep ----
    std::vector<double> efs_post = parse_list("VB_EFS_POST",
            {100, 200, 400, 800, 1600, 3200, 6400, 12800});
    std::vector<double> efs_two = parse_list("VB_EFS_TWOHOP",
            {16, 32, 64, 128, 256, 512, 1024, 2048});
    // A beam narrower than k cannot hold k results, so ef is raised to k -- and
    // then DEDUPED. Without the dedupe, k=100 turns 16/32/64 into three
    // identical ef=100 runs, reported as three separate points: wasted work, and
    // that ef triple-counted in any average over the grid.
    auto clamp_dedupe = [&](const std::vector<double>& v) {
        std::vector<size_t> out;
        for (double x : v) out.push_back(std::max((size_t)llround(x), k));
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    };
    const std::vector<size_t> ef_post_v = clamp_dedupe(efs_post);
    const std::vector<size_t> ef_two_v = clamp_dedupe(efs_two);
    // VBASE is swept on ef and holds term_cond at MSVBASE's own default (50,
    // src/topk.cpp:600). ef is the right axis to sweep because it means the
    // same thing here as in the two-hop family: the size of the heap of
    // PASSING candidates. It is also a hard cost floor -- while that heap is
    // not yet full every passer resets the drop counter, so the stream cannot
    // terminate before it has collected ef passers, i.e. ~ef/selectivity nodes.
    const size_t vb_tc = (size_t)std::max(1.0, parse_list("VB_TERMCOND", {50})[0]);
    const std::vector<size_t> ef_vb_v = clamp_dedupe(
            parse_list("VB_EFS", efs_two));
    printf("[%.3f s] ef grids after clamp to k=%zu: post=%zu pts, two-hop=%zu pts\n",
           bench::elapsed() - t0, k, ef_post_v.size(), ef_two_v.size());
    size_t reps = (size_t)strtoul(getenv("VB_REPS") ? getenv("VB_REPS") : "3",
                                  nullptr, 10);

    // Method 9: one-shot. Same workflow as simjoin + two-hop + AMST, except a
    // probe whose parent shares its attribute is answered from one two-hop
    // expansion of the parent's results instead of a beam search. Probes
    // without a same-attribute parent fall back to the ordinary search, so ef
    // still governs that half.
    oneshot::Workspace osw;
    auto run_one_shot = [&](size_t ef, const WindowOrder& wo, const char* meth,
                            double order_s) {
        std::vector<std::vector<int>> win(nx);
        double best = 1e30, dists = 0;
        size_t shortcut = 0;
        for (size_t r = 0; r < reps; r++) {
            std::vector<std::vector<tableint>> iw(nx);
            distc::reset();
            shortcut = 0;
            double t = bench::elapsed();
            for (int xi : wo.order) {
                int p = wo.parent[xi];
                const int c = xlabels[xi];
                auto keep = [&](unsigned int id) { return internal_attr[id] == c; };
                if (p >= 0 && xlabels[p] == c && !iw[p].empty()) {
                    iw[xi] = oneshot::answer(hy->index, xX + (size_t)xi * d, k,
                                             iw[p], keep, osw);
                    shortcut++;
                } else {
                    const std::vector<tableint> none;
                    const std::vector<tableint>& seeds =
                            (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                    iw[xi] = filtered_slide(hy->index, xX + (size_t)xi * d, k, ef,
                                            seeds, internal_attr, c,
                                            FilterMode::ACORN);
                }
            }
            double dur = bench::elapsed() - t;
            if (dur < best) best = dur;
            dists = (double)distc::count() / (double)nx;
            if (r == 0)
                for (size_t i = 0; i < nx; i++) {
                    win[i].clear();
                    for (tableint v : iw[i])
                        win[i].push_back((int)hy->index.getExternalLabel(v));
                }
        }
        double rec = total_recall(kgt, win);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tagpfx, meth, ef, rec,
               best / nx * 1000.0);
        printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tagpfx, meth, ef, rec, dists);
        printf("  %-26s ef=%-6zu recall %.4f  %8.4f ms/probe  %9.1f dist/probe"
               "  (one-shot on %.1f%% of probes)\n", meth, ef, rec,
               best / nx * 1000.0, dists, 100.0 * shortcut / nx);
    };

    // VBASE: the unbounded best-first stream plus the relaxed-monotonicity
    // stop. `ef` is the swept parameter (the passing-candidate heap, same
    // meaning as the two-hop family's ef); term_cond is held at vb_tc.
    vbase::Workspace vws;
    auto run_vbase = [&](size_t ef, const WindowOrder* wo, const char* meth,
                         double order_s) {
        std::vector<std::vector<int>> win(nx);
        double best = 1e30, dists = 0;
        for (size_t r = 0; r < reps; r++) {
            std::vector<std::vector<tableint>> iw(nx);
            distc::reset();
            double t = bench::elapsed();
            if (!wo) {
                for (size_t i = 0; i < nx; i++) {
                    const int c = xlabels[i];
                    auto keep = [&](unsigned int id) {
                        return internal_attr[id] == c;
                    };
                    iw[i] = vbase::search(hy->index, xX + i * d, k, ef, vb_tc,
                                          keep, vws);
                }
            } else {
                for (int xi : wo->order) {
                    int p = wo->parent[xi];
                    const int c = xlabels[xi];
                    auto keep = [&](unsigned int id) {
                        return internal_attr[id] == c;
                    };
                    const std::vector<tableint> none;
                    const std::vector<tableint>& seeds =
                            (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                    iw[xi] = vbase::search(hy->index, xX + (size_t)xi * d, k,
                                           ef, vb_tc, keep, vws, seeds);
                }
            }
            double dur = bench::elapsed() - t;
            if (dur < best) best = dur;
            dists = (double)distc::count() / (double)nx;
            if (r == 0)
                for (size_t i = 0; i < nx; i++) {
                    win[i].clear();
                    for (tableint v : iw[i])
                        win[i].push_back((int)hy->index.getExternalLabel(v));
                }
        }
        double rec = total_recall(kgt, win);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tagpfx, meth, ef, rec,
               best / nx * 1000.0);
        printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tagpfx, meth, ef, rec, dists);
        printf("  %-26s ef=%-6zu recall %.4f  %8.4f ms/probe  %9.1f dist/probe"
               "  (term_cond=%zu, order %.2f s)\n", meth, ef, rec,
               best / nx * 1000.0, dists, vb_tc, order_s);
    };

    auto run = [&](size_t ef, const WindowOrder* wo, FilterMode mode,
                   const char* meth, double order_s) {
        std::vector<std::vector<int>> win(nx);
        double best = 1e30;
        double dists = 0;
        for (size_t r = 0; r < reps; r++) {   // X is tiny: repeat, keep the best
            std::vector<std::vector<tableint>> iw(nx);
            distc::reset();
            double t = bench::elapsed();
            if (!wo) {
                for (size_t i = 0; i < nx; i++)
                    iw[i] = filtered_fresh(hy->index, xX + i * d, k, ef,
                                           internal_attr, xlabels[i], mode);
            } else {
                for (int xi : wo->order) {
                    int p = wo->parent[xi];
                    const std::vector<tableint> none;
                    const std::vector<tableint>& seeds =
                            (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                    iw[xi] = filtered_slide(hy->index, xX + (size_t)xi * d, k, ef,
                                            seeds, internal_attr, xlabels[xi], mode);
                }
            }
            double dur = bench::elapsed() - t;
            if (dur < best) best = dur;
            dists = (double)distc::count() / (double)nx;
            if (r == 0)
                for (size_t i = 0; i < nx; i++) {
                    win[i].clear();
                    for (tableint v : iw[i])
                        win[i].push_back((int)hy->index.getExternalLabel(v));
                }
        }
        double rec = total_recall(kgt, win);
        printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tagpfx, meth, ef, rec,
               best / nx * 1000.0);
        printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tagpfx, meth, ef, rec, dists);
        printf("  %-26s ef=%-6zu recall %.4f  %8.4f ms/probe  %9.1f dist/probe"
               "  (order %.2f s)\n", meth, ef, rec, best / nx * 1000.0, dists,
               order_s);
    };

    printf("\n=== %s  k=%zu  (%s on one HNSW graph) ===\n", tagpfx, k,
           post_orders_only ? "post-filter order variants only"
                            : twohop_only ? "two-hop methods only"
                            : vbase_only ? "VBASE only" : "all methods");
    char nm[96];
    if (!twohop_only && !oneshot_only && !famst_only && !vbase_only)
    for (size_t ef : ef_post_v) {
        if (!post_orders_only) {
            run(ef, nullptr, FilterMode::POST, "hnsw_post", 0.0);
            run(ef, &wo_kr, FilterMode::POST, "kruskal_post", kr_s);
        }
        // 7 simjoin + post-filter + attribute-aware Kruskal
        // 8 simjoin + post-filter + AMST
        // theta = 0 is skipped: it is the Kruskal tree, i.e. kruskal_post (the
        // two-hop sweep already shows akr_t0 == kruskal bit-for-bit).
        for (size_t i = 0; i < wo_akr.size(); i++) {
            if (ak_st[i].theta == 0.0) continue;
            snprintf(nm, sizeof(nm), "akr_t%.3f_post", ak_st[i].theta);
            run(ef, &wo_akr[i], FilterMode::POST, nm, akr_s / wo_akr.size());
        }
        for (size_t i = 0; i < wo_mst.size(); i++) {
            snprintf(nm, sizeof(nm), "mst_d%zu_post", deltas[i]);
            run(ef, &wo_mst[i], FilterMode::POST, nm, mst_s / wo_mst.size());
        }
    }
    if (!post_orders_only && !vbase_only)
    for (size_t ef : ef_two_v) {
        if (!oneshot_only && !famst_only) {
        run(ef, nullptr, FilterMode::ACORN, "acorn1", 0.0);
        run(ef, &wo_kr, FilterMode::ACORN, "kruskal_acorn1", kr_s);
        for (size_t i = 0; i < wo_akr.size(); i++) {
            snprintf(nm, sizeof(nm), "akr_t%.3f_acorn1", ak_st[i].theta);
            run(ef, &wo_akr[i], FilterMode::ACORN, nm, akr_s / wo_akr.size());
        }
        for (size_t i = 0; i < wo_mst.size(); i++) {
            snprintf(nm, sizeof(nm), "mst_d%zu_acorn1", deltas[i]);
            run(ef, &wo_mst[i], FilterMode::ACORN, nm, mst_s / wo_mst.size());
        }
        }
        if (!famst_only)
        for (size_t i = 0; i < wo_mst.size(); i++) {
            snprintf(nm, sizeof(nm), "oneshot_d%zu", deltas[i]);
            run_one_shot(ef, wo_mst[i], nm, mst_s / wo_mst.size());
        }
        for (size_t i = 0; i < wo_fa.size(); i++)
            run(ef, &wo_fa[i], FilterMode::ACORN, fa_name[i].c_str(),
                fa_cost[i]);
    }
    // VBASE has its own parameter, so it gets its own loop rather than riding
    // the two-hop ef grid.
    if (!post_orders_only && !oneshot_only && !famst_only && !twohop_only)
        for (size_t ef : ef_vb_v) {
            run_vbase(ef, nullptr, "vbase", 0.0);
            run_vbase(ef, &wo_kr, "kruskal_vbase", kr_s);
        }
    if (!partial)
        printf("INDEX,%s,hnsw_Y,%.3f\n", tagpfx, hnsw_build_s);
    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb; delete[] xX;
    return 0;
}
