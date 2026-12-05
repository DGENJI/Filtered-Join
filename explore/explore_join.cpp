/*
 * explore_join.cpp -- scratchpad for new filtered-join ideas.
 *
 * Isolated from demos/: it includes those headers read-only and writes to
 * plots/explore/. The Kruskal SimJoin baseline is re-run in the same process as
 * every idea, so the comparison carries no cross-run machine noise.
 *
 * Usage: explore_join <dataset_dir> <k> <tag> [methods]
 *   methods: comma list; default "kruskal,<all ideas>"
 */
#include <sys/stat.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "demos/akruskal.h"
#include "demos/bench_utils.h"
#include "demos/dist_counter.h"
#include "demos/hybrid_hnsw.h"
#include "demos/foundation_amst.h"
#include "demos/mst_construct.h"
#include "demos/simjoin_core.h"
#include "demos/vbase_search.h"

using hnswlib::tableint;

// ---------------------------------------------------------------- utilities
static std::vector<double> envlist(const char* k, std::vector<double> def) {
    const char* e = getenv(k);
    if (!e || !*e) return def;
    std::vector<double> v; const char* q = e;
    while (*q) { char* end=nullptr; double x=strtod(q,&end); if(end==q) break;
                 v.push_back(x); q = (*end==',') ? end+1 : end; }
    return v.empty() ? def : v;
}

struct Case {
    size_t d, ny, nx, k;
    const float* xb; const float* xX;
    std::vector<int> attrY, xlabels, internal;
    std::vector<std::vector<int>> gt;
    bench::HnswIndex* hy;
};

// One timed sweep of a join that is fully described by:
//   order  : the sequence probes are processed in
//   seedsf : what to seed probe xi with, given results so far
template <typename SeedFn>
static void sweep(const Case& C, const char* tag, const char* meth, size_t ef,
                  const std::vector<int>& order, SeedFn seedsf, size_t reps,
                  FilterMode mode = FilterMode::ACORN) {
    std::vector<std::vector<int>> win(C.nx);
    double best = 1e30, dists = 0;
    for (size_t r = 0; r < reps; r++) {
        std::vector<std::vector<tableint>> iw(C.nx);
        distc::reset();
        double t = bench::elapsed();
        for (int xi : order) {
            std::vector<tableint> seeds = seedsf(xi, iw);
            iw[xi] = filtered_slide(C.hy->index, C.xX + (size_t)xi * C.d, C.k, ef,
                                    seeds, C.internal, C.xlabels[xi], mode);
        }
        double dur = bench::elapsed() - t;
        if (dur < best) best = dur;
        dists = (double)distc::count() / (double)C.nx;
        if (r == 0)
            for (size_t i = 0; i < C.nx; i++) {
                win[i].clear();
                for (tableint v : iw[i])
                    win[i].push_back((int)C.hy->index.getExternalLabel(v));
            }
    }
    double rec = total_recall(C.gt, win);
    printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, meth, ef, rec, best / C.nx * 1000.0);
    printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tag, meth, ef, rec, dists);
    printf("  %-24s ef=%-6zu recall %.4f  %8.4f ms  %9.1f dist\n",
           meth, ef, rec, best / C.nx * 1000.0, dists);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string dir = argv[1];
    size_t k = argc > 2 ? strtoul(argv[2], nullptr, 10) : 100;
    const char* tag = argc > 3 ? argv[3] : "explore";
    std::string methods = argc > 4 ? argv[4] : "";
    size_t M = 32, efC = 200;
    size_t reps = (size_t)envlist("EX_REPS", {3})[0];
    double t0 = bench::elapsed();

    Case C; C.k = k;
    size_t dq;
    C.xb = bench::fvecs_read((dir + "/base.fvecs").c_str(), &C.d, &C.ny);
    C.xX = bench::fvecs_read((dir + "/query.fvecs").c_str(), &dq, &C.nx);
    C.attrY = bench::read_attributes((dir + "/base_attr.ivecs").c_str());
    C.xlabels = bench::read_attributes((dir + "/query_labels.ivecs").c_str());
    auto gtf = bench::ivecs_read_matrix((dir + "/gt100.ivecs").c_str());
    C.gt.resize(C.nx);
    for (size_t i = 0; i < C.nx; i++)
        C.gt[i].assign(gtf[i].begin(), gtf[i].begin() + std::min(k, gtf[i].size()));

    char hp[1024];
    snprintf(hp, sizeof(hp), "%s/hnsw_cache/hnsw_ny%zu_M%zu_efc%zu.bin",
             dir.c_str(), C.ny, M, efC);
    bench::HnswIndex hy(C.d, C.ny, M, efC);
    hy.index.loadIndex(hp, &hy.space, C.ny);
    C.hy = &hy;
    C.internal = bench::to_internal_attr(hy.index, C.attrY);
    const void* y0v = hy.index.getDataByInternalId(hy.index.enterpoint_node_);
    int y0lab = C.attrY[hy.index.getExternalLabel(hy.index.enterpoint_node_)];
    printf("[%.3f s] %s  Y=%zu  X=%zu  k=%zu\n", bench::elapsed() - t0, tag,
           C.ny, C.nx, k);

    // ---- the reference order: plain Kruskal over X ----
    auto hx = bench::build_index(C.xX, C.nx, C.d, M, efC);
    WindowOrder kr = build_window_order(hx->index, C.xX, C.nx, C.d, y0v);

    std::vector<double> efs = envlist("EX_EFS", {100, 128, 256, 512, 1024, 2048});
    std::vector<size_t> efv;
    for (double e : efs) efv.push_back(std::max((size_t)llround(e), k));
    std::sort(efv.begin(), efv.end());
    efv.erase(std::unique(efv.begin(), efv.end()), efv.end());

    auto want = [&](const char* m) {
        return methods.empty() || methods.find(m) != std::string::npos;
    };
    const std::vector<tableint> none;

    // ================= BASELINE: SimJoin + two-hop, Kruskal order =========
    if (want("kruskal"))
        for (size_t ef : efv)
            sweep(C, tag, "kruskal", ef, kr.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      int p = kr.parent[xi];
                      return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                  }, reps);

    // ================= IDEA 1: dual seeding ==============================
    // Keep the Kruskal order (geometrically the best chain) but ALSO seed with
    // the most recent results of a probe carrying the same label. The parent
    // gives proximity; the label cache gives points that actually pass the
    // filter. Neither alone provides both.
    if (want("dualseed")) {
        for (size_t ef : efv) {
            std::unordered_map<int, const std::vector<tableint>*> last;
            std::vector<tableint> buf;
            sweep(C, tag, "dualseed", ef, kr.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      buf.clear();
                      int p = kr.parent[xi];
                      if (p >= 0 && !iw[p].empty())
                          buf.insert(buf.end(), iw[p].begin(), iw[p].end());
                      auto it = last.find(C.xlabels[xi]);
                      if (it != last.end())
                          buf.insert(buf.end(), it->second->begin(), it->second->end());
                      last[C.xlabels[xi]] = &iw[xi];   // filled after the call
                      return buf;
                  }, reps);
        }
    }

    // ================= IDEA 2: label-grouped order =======================
    // Process all probes of one label consecutively, chained by a Kruskal MST
    // over just that label's probes. Every parent then shares the probe's
    // label by construction -- the limit the AMST's delta-scan only approaches.
    if (want("labelgroup")) {
        std::unordered_map<int, std::vector<int>> by;
        for (size_t i = 0; i < C.nx; i++) by[C.xlabels[i]].push_back((int)i);
        std::vector<int> order; std::vector<int> parent(C.nx, -1);
        for (auto& kv : by) {
            auto& g = kv.second;
            if (g.size() == 1) { order.push_back(g[0]); continue; }
            // Kruskal MST over this group's probes (dense: groups are small)
            std::vector<std::tuple<float,int,int>> e;
            for (size_t a = 0; a < g.size(); a++)
                for (size_t b = a + 1; b < g.size(); b++)
                    e.emplace_back(hy.index.fstdistfunc_(
                            C.xX + (size_t)g[a]*C.d, C.xX + (size_t)g[b]*C.d,
                            hy.index.dist_func_param_), g[a], g[b]);
            std::sort(e.begin(), e.end());
            DSU dsu((int)C.nx);
            std::unordered_map<int,std::vector<int>> adj;
            for (auto& t : e)
                if (dsu.unite(std::get<1>(t), std::get<2>(t))) {
                    adj[std::get<1>(t)].push_back(std::get<2>(t));
                    adj[std::get<2>(t)].push_back(std::get<1>(t));
                }
            std::vector<char> seen(C.nx, 0);
            std::vector<int> q{g[0]}; seen[g[0]] = 1; order.push_back(g[0]);
            for (size_t h = 0; h < q.size(); h++)
                for (int v : adj[q[h]])
                    if (!seen[v]) { seen[v]=1; parent[v]=q[h]; order.push_back(v); q.push_back(v); }
        }
        for (size_t ef : efv)
            sweep(C, tag, "labelgroup", ef, order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      int p = parent[xi];
                      return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                  }, reps);
    }

    // ================= IDEA 3: ancestor seeding ==========================
    // The parent's window covers one basin. Walking A levels up the Kruskal
    // chain adds windows centred on progressively different points, so the
    // frontier starts spread across several basins instead of one. Costs
    // nothing to compute -- the windows already exist.
    if (want("ancestors")) {
        size_t A = (size_t)envlist("EX_ANCESTORS", {3})[0];
        for (size_t ef : efv) {
            std::vector<tableint> buf;
            sweep(C, tag, "ancestors", ef, kr.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      buf.clear();
                      int p = kr.parent[xi];
                      for (size_t a = 0; a < A && p >= 0; a++) {
                          if (!iw[p].empty())
                              buf.insert(buf.end(), iw[p].begin(), iw[p].end());
                          p = kr.parent[p];
                      }
                      return buf;
                  }, reps);
        }
    }

    // ================= IDEA 4: pre-expanded seeds ========================
    // The two-hop walk is reachability-limited: widening ef does not help once
    // it saturates. Pre-expanding the T nearest parent results by one graph hop
    // injects candidates the walk might never reach, and the frontier's own
    // bound keeps only the closest ef of them. T is small so the extra
    // distance cost stays bounded.
    if (want("preexpand")) {
        size_t T = (size_t)envlist("EX_PREEXP_T", {10})[0];
        for (size_t ef : efv) {
            std::vector<tableint> buf;
            sweep(C, tag, "preexpand", ef, kr.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      buf.clear();
                      int p = kr.parent[xi];
                      if (p < 0 || iw[p].empty()) return buf;
                      const auto& w = iw[p];
                      buf.insert(buf.end(), w.begin(), w.end());
                      size_t lim = std::min(T, w.size());
                      for (size_t i = 0; i < lim; i++) {
                          unsigned int* ll =
                                  (unsigned int*)hy.index.get_linklist0(w[i]);
                          int sz = hy.index.getListCount((hnswlib::linklistsizeint*)ll);
                          tableint* nb = (tableint*)(ll + 1);
                          for (int j = 0; j < sz; j++) buf.push_back(nb[j]);
                      }
                      std::sort(buf.begin(), buf.end());
                      buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
                      return buf;
                  }, reps);
        }
    }

    // ================= IDEA 5: ancestors + pre-expansion =================
    // The two winners address different failures: ancestors spread the frontier
    // across basins, pre-expansion reaches nodes the walk cannot. Combine them.
    if (want("combo")) {
        size_t A = (size_t)envlist("EX_ANCESTORS", {3})[0];
        size_t T = (size_t)envlist("EX_PREEXP_T", {10})[0];
        for (size_t ef : efv) {
            std::vector<tableint> buf;
            sweep(C, tag, "combo", ef, kr.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      buf.clear();
                      int p = kr.parent[xi], first = p;
                      for (size_t a = 0; a < A && p >= 0; a++) {
                          if (!iw[p].empty())
                              buf.insert(buf.end(), iw[p].begin(), iw[p].end());
                          p = kr.parent[p];
                      }
                      if (first >= 0 && !iw[first].empty()) {
                          const auto& w = iw[first];
                          size_t lim = std::min(T, w.size());
                          for (size_t i = 0; i < lim; i++) {
                              unsigned int* ll =
                                      (unsigned int*)hy.index.get_linklist0(w[i]);
                              int sz = hy.index.getListCount((hnswlib::linklistsizeint*)ll);
                              tableint* nb = (tableint*)(ll + 1);
                              for (int j = 0; j < sz; j++) buf.push_back(nb[j]);
                          }
                      }
                      std::sort(buf.begin(), buf.end());
                      buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
                      return buf;
                  }, reps);
        }
    }

    // ============ the previously published methods, same process ==========
    // Re-run here so combo is compared against them without cross-run machine
    // noise (the earlier runs were separate processes on different days).
    if (want("noreuse"))
        for (size_t ef : efv)
            sweep(C, tag, "noreuse", ef, kr.order,
                  [&](int, const std::vector<std::vector<tableint>>&) { return none; },
                  reps);

    if (want("amst")) {                      // AMST, delta = 20
        std::vector<std::vector<int>> ls(1, C.xlabels);
        std::vector<size_t> dl{20};
        std::vector<std::vector<int>> par; std::vector<mstc::MstStats> mst;
        auto h2 = mstc::build_index_with_msts(C.xX, C.nx, C.d, ls, dl, M, efC,
                                              &par, &mst);
        WindowOrder wo = mstc::attach_entry_point(h2->index, par[0], C.xlabels,
                                                  y0v, y0lab, C.nx, efC, 20);
        for (size_t ef : efv)
            sweep(C, tag, "amst_d20", ef, wo.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      int p = wo.parent[xi];
                      return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                  }, reps);
    }

    if (want("famst")) {                     // foundation AMST, F=1000 d=20
        std::vector<int> par; famst::Stats fs;
        auto hf = famst::build(C.xX, C.nx, C.d, C.xlabels, 1000, 20, 0.05,
                               M, efC, &par, &fs);
        WindowOrder wo = mstc::attach_entry_point(hf->index, par, C.xlabels,
                                                  y0v, y0lab, C.nx, efC, 20);
        for (size_t ef : efv)
            sweep(C, tag, "famst_F1000", ef, wo.order,
                  [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                      int p = wo.parent[xi];
                      return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                  }, reps);
    }

    // ============ VBASE (OSDI'23), the external baseline ==================
    // Ported in demos/vbase_search.h from MSVBASE @1a548db. It runs in THIS
    // process for the same reason everything else here does: so combo is
    // compared against it without cross-run machine noise.
    //
    // ef is swept on the same grid as the reuse methods because it means the
    // same thing in both -- the heap of filter-PASSING candidates. term_cond
    // stays at MSVBASE's own default of 50. There is no reuse variant: the
    // stream is unpruned, so a parent window adds seeds the traversal reaches
    // anyway, and kruskal_vbase measured identical to vbase on all three
    // VecBench datasets (distance counts within 4 of 444,000).
    if (want("vbase")) {
        const size_t tc = (size_t)envlist("EX_VBASE_TC", {50})[0];
        vbase::Workspace vws;
        for (size_t ef : efv) {
            std::vector<std::vector<int>> win(C.nx);
            double best = 1e30, dists = 0;
            for (size_t r = 0; r < reps; r++) {
                std::vector<std::vector<tableint>> iw(C.nx);
                distc::reset();
                double t = bench::elapsed();
                for (size_t i = 0; i < C.nx; i++) {
                    const int c = C.xlabels[i];
                    auto keep = [&](unsigned int id) {
                        return C.internal[id] == c;
                    };
                    iw[i] = vbase::search(C.hy->index, C.xX + i * C.d, C.k, ef,
                                          tc, keep, vws);
                }
                double dur = bench::elapsed() - t;
                if (dur < best) best = dur;
                dists = (double)distc::count() / (double)C.nx;
                if (r == 0)
                    for (size_t i = 0; i < C.nx; i++) {
                        win[i].clear();
                        for (tableint v : iw[i])
                            win[i].push_back((int)C.hy->index.getExternalLabel(v));
                    }
            }
            double rec = total_recall(C.gt, win);
            printf("PLOT,%s,vbase,%zu,%.4f,%.5f\n", tag, ef, rec,
                   best / C.nx * 1000.0);
            printf("DIST,%s,vbase,%zu,%.4f,%.1f\n", tag, ef, rec, dists);
            printf("  %-24s ef=%-6zu recall %.4f  %8.4f ms  %9.1f dist"
                   "  (term_cond=%zu)\n", "vbase", ef, rec,
                   best / C.nx * 1000.0, dists, tc);
        }
    }

    // ============ post-filtering family, for the cross-family comparison ===
    // Post-filtering needs ~k/selectivity candidates before it can return k
    // passers, so it gets its own, much wider ef grid. Plotted against cost
    // (distances / ms) the two families are directly comparable even though
    // their ef values are not.
    {
        std::vector<double> ep = envlist("EX_EFS_POST",
                {100, 200, 400, 800, 1600, 3200, 6400, 12800});
        std::vector<size_t> epv;
        for (double e : ep) epv.push_back(std::max((size_t)llround(e), k));
        std::sort(epv.begin(), epv.end());
        epv.erase(std::unique(epv.begin(), epv.end()), epv.end());

        if (want("post"))
            for (size_t ef : epv) {
                std::vector<std::vector<int>> win(C.nx);
                double best = 1e30, dists = 0;
                for (size_t r = 0; r < reps; r++) {
                    std::vector<std::vector<tableint>> iw(C.nx);
                    distc::reset();
                    double t = bench::elapsed();
                    for (size_t i = 0; i < C.nx; i++)
                        iw[i] = filtered_fresh(hy.index, C.xX + i * C.d, k, ef,
                                               C.internal, C.xlabels[i],
                                               FilterMode::POST);
                    double dur = bench::elapsed() - t;
                    if (dur < best) best = dur;
                    dists = (double)distc::count() / (double)C.nx;
                    if (r == 0)
                        for (size_t i = 0; i < C.nx; i++) {
                            win[i].clear();
                            for (tableint v : iw[i])
                                win[i].push_back((int)hy.index.getExternalLabel(v));
                        }
                }
                double rec = total_recall(C.gt, win);
                printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, "post", ef, rec,
                       best / C.nx * 1000.0);
                printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tag, "post", ef, rec, dists);
                printf("  %-24s ef=%-6zu recall %.4f  %8.4f ms  %9.1f dist\n",
                       "post", ef, rec, best / C.nx * 1000.0, dists);
            }

        if (want("post_kruskal"))
            for (size_t ef : epv)
                sweep(C, tag, "post_kruskal", ef, kr.order,
                      [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                          int p = kr.parent[xi];
                          return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                      }, reps, FilterMode::POST);
    }

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] C.xb; delete[] C.xX;
    return 0;
}
