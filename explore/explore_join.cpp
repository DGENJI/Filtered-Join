/*
 * explore_join.cpp -- scratchpad for new filtered-join ideas.
 *
 * Isolated from demos/: it includes those headers read-only and writes to
 * plots/explore/. The Kruskal SimJoin baseline is re-run in the same process as
 * every idea, so the comparison carries no cross-run machine noise.
 *
 * Usage: [EX_FILTER=<name>] explore_join <dataset_dir> <k> <tag> [methods]
 *   methods: comma list; default "kruskal,<all ideas>"
 *
 * The join predicate is defined once, in explore/filters.h (EX_FILTER picks
 * it; default "eq"). Nothing below compares attributes directly: every
 * search predicate, the ground truth, the exact scans and the plans go
 * through F::pass(x.attr, y.attr).
 */
#include <sys/stat.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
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
#include "demos/twohop_x.h"
#include "explore/blockjoin.h"
#include "explore/filters.h"
#include "explore/fkruskal.h"
#include "explore/gvj.h"
#include <mkl/mkl.h>
#include <omp.h>
#include <fstream>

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
template <typename F, typename SeedFn>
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
            const int c = C.xlabels[xi];
            auto keep = [&C, c](unsigned int id) { return F::pass(c, C.internal[id]); };
            iw[xi] = filtered_slide_if(C.hy->index, C.xX + (size_t)xi * C.d, C.k, ef,
                                       seeds, keep, mode);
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

// Same timing/recall protocol as sweep(), but each probe is answered by an
// arbitrary solve(xi, iw) -- used when a method is not "seeds + filtered_slide"
// (a different search, or an exact scan for some probes).
template <typename SolveFn>
static void sweep_solve(const Case& C, const char* tag, const char* meth, size_t ef,
                        const std::vector<int>& order, SolveFn solve, size_t reps) {
    std::vector<std::vector<int>> win(C.nx);
    double best = 1e30, dists = 0;
    for (size_t r = 0; r < reps; r++) {
        std::vector<std::vector<tableint>> iw(C.nx);
        distc::reset();
        double t = bench::elapsed();
        for (int xi : order) iw[xi] = solve(xi, iw);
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

template <typename F>
static int run(int argc, char** argv) {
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
    C.gt.resize(C.nx);

    char hp[1024];
    snprintf(hp, sizeof(hp), "%s/hnsw_cache/hnsw_ny%zu_M%zu_efc%zu.bin",
             dir.c_str(), C.ny, M, efC);
    bench::HnswIndex hy(C.d, C.ny, M, efC);
    hy.index.loadIndex(hp, &hy.space, C.ny);
    C.hy = &hy;
    C.internal = bench::to_internal_attr(hy.index, C.attrY);

    // ext -> internal id map (windows hold internal ids, GT external rows)
    std::vector<tableint> ext2int(C.ny, 0);
    for (tableint i = 0; i < (tableint)C.ny; i++)
        ext2int[hy.index.getExternalLabel(i)] = i;

    // ---- ground truth for filter F: exact top-k over { y : F::pass(x, y) } --
    // sgemm top-(k+32) per probe, then exact re-rank with the index's own L2 --
    // multithreaded, self-checked, cached per filter, never timed.
    {
        char gd[1024], gp[1200];
        snprintf(gd, sizeof(gd), "%s/gt_cache", dir.c_str());
        mkdir(gd, 0755);
        snprintf(gp, sizeof(gp), "%s/gt%zu_%s_nx%zu.ivecs", gd, k, F::name, C.nx);
        struct stat sb;
        if (stat(gp, &sb) == 0 && sb.st_size > 0) {
            auto g = bench::ivecs_read_matrix(gp);
            for (size_t i = 0; i < C.nx; i++) C.gt[i].assign(g[i].begin(), g[i].end());
            printf("[%.3f s] %s ground truth loaded from %s\n", bench::elapsed() - t0,
                   F::name, gp);
        } else {
            const int nth = omp_get_num_procs();
            mkl_set_num_threads(nth); omp_set_num_threads(nth);
            std::vector<int> rows(C.ny); for (size_t r = 0; r < C.ny; r++) rows[r] = (int)r;
            const size_t kk = k + 32, CH = 2048;
            auto fn = hy.space.get_dist_func(); void* prm = hy.space.get_dist_func_param();
            bj::Scratch gs;
            for (size_t p0 = 0; p0 < C.nx; p0 += CH) {
                const size_t m = std::min(CH, C.nx - p0);
                std::vector<int> pr(m); for (size_t j = 0; j < m; j++) pr[j] = (int)(p0 + j);
                auto skip = [&](size_t j, int row) {
                    return !F::pass(C.xlabels[p0 + j], C.attrY[row]);
                };
                bj::topk_join(C.xX, pr.data(), m, C.xb, C.d, rows.data(), C.ny, kk, skip, gs, true);
#pragma omp parallel for schedule(dynamic, 8)
                for (long j = 0; j < (long)m; j++) {
                    std::vector<std::pair<float, int>> rr;
                    for (auto& e : gs.heaps[j])
                        rr.emplace_back(fn(C.xX + (p0 + j) * C.d, C.xb + (size_t)e.second * C.d, prm), e.second);
                    std::sort(rr.begin(), rr.end());
                    C.gt[p0 + j].clear();
                    for (size_t t = 0; t < std::min(k, rr.size()); t++) C.gt[p0 + j].push_back(rr[t].second);
                }
                printf("  %s GT %zu / %zu\n", F::name, p0 + m, C.nx);
            }
            mkl_set_num_threads(1); omp_set_num_threads(1);
            // self-check before caching: a direct scan must reproduce the top-10
            // of a few probes exactly
            for (size_t i : {(size_t)0, C.nx / 2, C.nx - 1}) {
                std::vector<std::pair<float, int>> sc;
                for (size_t r = 0; r < C.ny; r++)
                    if (F::pass(C.xlabels[i], C.attrY[r]))
                        sc.emplace_back(fn(C.xX + i * C.d, C.xb + r * C.d, prm), (int)r);
                const size_t tt = std::min<size_t>(10, std::min(sc.size(), C.gt[i].size()));
                std::partial_sort(sc.begin(), sc.begin() + tt, sc.end());
                size_t hit = 0;
                for (size_t t = 0; t < tt; t++)
                    hit += std::count(C.gt[i].begin(), C.gt[i].begin() + tt, sc[t].second);
                printf("  %s GT check probe %zu: %zu/%zu\n", F::name, i, hit, tt);
                if (hit + 1 < tt) { fprintf(stderr, "GT self-check FAILED\n"); return 1; }
            }
            std::ofstream fo(gp, std::ios::binary);
            for (size_t i = 0; i < C.nx; i++) {
                int dd = (int)C.gt[i].size();
                fo.write((const char*)&dd, 4); fo.write((const char*)C.gt[i].data(), 4 * dd);
            }
            printf("[%.3f s] %s ground truth computed -> %s\n", bench::elapsed() - t0,
                   F::name, gp);
        }
    }

    // ---- each probe's passing set, derived from F only ----------------------
    // F depends on attributes alone, so probes with equal attributes share one
    // passing set. Its size comes from the base attribute histogram; the row
    // list itself is materialised only when a plan asks for it (exact scans).
    std::unordered_map<int, size_t> yhist;
    for (int a : C.attrY) yhist[a]++;
    std::unordered_map<int, size_t> passcnt;
    auto passcount = [&](int xa) -> size_t {
        auto it = passcnt.find(xa);
        if (it != passcnt.end()) return it->second;
        size_t n = 0;
        for (const auto& kv : yhist) if (F::pass(xa, kv.first)) n += kv.second;
        return passcnt[xa] = n;
    };
    std::unordered_map<int, std::vector<int>> passrows_cache;
    auto passrows = [&](int xa) -> const std::vector<int>& {
        auto it = passrows_cache.find(xa);
        if (it != passrows_cache.end()) return it->second;
        std::vector<int>& r = passrows_cache[xa];
        for (size_t y = 0; y < C.ny; y++) if (F::pass(xa, C.attrY[y])) r.push_back((int)y);
        return r;
    };
    std::unordered_map<int, std::vector<int>> xlists;   // probes per attribute
    for (size_t i = 0; i < C.nx; i++) xlists[C.xlabels[i]].push_back((int)i);
    {
        double sel = 0, mn = 1, mx = 0;
        for (size_t i = 0; i < C.nx; i++) {
            double f = (double)passcount(C.xlabels[i]) / C.ny;
            sel += f; mn = std::min(mn, f); mx = std::max(mx, f);
        }
        printf("FILTER,%s,%s,mean_pass=%.4f,min_pass=%.6f,max_pass=%.4f\n", tag, F::name,
               sel / C.nx, mn, mx);
    }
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

    // Exact comma-separated tokens. This used to be a substring test, so asking
    // for "famst" also ran "amst", and any "combo_*" method re-ran "combo".
    auto want = [&](const char* m) {
        if (methods.empty()) return true;
        const size_t L = strlen(m);
        for (size_t i = 0; i <= methods.size();) {
            size_t j = methods.find(',', i);
            if (j == std::string::npos) j = methods.size();
            if (j - i == L && methods.compare(i, L, m) == 0) return true;
            i = j + 1;
        }
        return false;
    };
    const std::vector<tableint> none;

    // ================= BASELINE: SimJoin + two-hop, Kruskal order =========
    if (want("kruskal"))
        for (size_t ef : efv)
            sweep<F>(C, tag, "kruskal", ef, kr.order,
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
            sweep<F>(C, tag, "dualseed", ef, kr.order,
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
            sweep<F>(C, tag, "labelgroup", ef, order,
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
            sweep<F>(C, tag, "ancestors", ef, kr.order,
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
            sweep<F>(C, tag, "preexpand", ef, kr.order,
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
            sweep<F>(C, tag, "combo", ef, kr.order,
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

    // =====================================================================
    // PHASE-1 STUDY: three questions about how combo picks its seeds.
    //   A  nearest-T vs farthest-T pre-expansion. Windows come out of
    //      heapInternalIds FARTHEST FIRST (a max-heap drained top-down), so the
    //      shipped "first T" are the T farthest of the parent's results, despite
    //      the comment on idea 4. "*_near" takes the T nearest instead.
    //   B  filter-bridged seeds ("combo_fb", user idea 1). A seed that fails
    //      THIS probe's filter is never scored; its passing neighbours are seeded
    //      in its place (at most 2M per node, ACORN's cap). The two-hop loop
    //      itself already bridges like this -- the seed set was the one place
    //      combo paid a distance for every non-passer.
    //   C  step-ball windows ("*_step<s>", user idea 2). Instead of the ancestor
    //      chain, seed with the windows of every PROCESSED tree node within s
    //      hops of the probe, never moving to a layer below the probe's own:
    //        s=1  parent
    //        s=2  + grandparent, earlier siblings
    //        s=3  + great-grandparent, uncles      (never nephews: layer below)
    //      Capped at EX_BALL_CAP nodes (default 32), in hop order. Run on the
    //      Kruskal tree (what combo uses) and on the AMST (delta = 20).
    // Everything not named above is held at the shipped combo: A=3, T=10,
    // pre-expansion from the direct parent, two-hop (ACORN) mode.
    // =====================================================================
    struct Tree {
        const WindowOrder* wo;
        std::vector<int> parent, depth, pos;
        std::vector<std::vector<int>> kids;
        size_t not_bfs = 0;   // children seen before their parent
        Tree(const WindowOrder& w, size_t n)
            : wo(&w), parent(w.parent), depth(n, 0), pos(n, -1), kids(n) {
            for (size_t i = 0; i < w.order.size(); i++) pos[w.order[i]] = (int)i;
            for (int v : w.order) {
                int p = parent[v];
                if (p < 0) continue;
                if (pos[p] > pos[v]) not_bfs++;
                depth[v] = depth[p] + 1;
                kids[p].push_back(v);
            }
        }
    };
    // processed tree nodes within `steps` hops of x, never deeper than x.
    // Returns true if the cap cut the ball short.
    auto step_ball = [](const Tree& t, int x, int steps, size_t cap,
                        std::vector<int>& out, std::vector<int>& seen,
                        std::vector<int>& cur, std::vector<int>& nxt) {
        out.clear(); seen.assign(1, x); cur.assign(1, x);
        bool capped = false;
        const int dx = t.depth[x], px = t.pos[x];
        for (int s = 0; s < steps && !cur.empty(); s++) {
            nxt.clear();
            for (int u : cur) {
                auto visit = [&](int v) {
                    if (v < 0 || t.depth[v] > dx) return;        // never below x's layer
                    for (int w : seen) if (w == v) return;
                    seen.push_back(v);
                    nxt.push_back(v);
                    if (t.pos[v] < px) {                          // processed => has a window
                        if (out.size() < cap) out.push_back(v);
                        else capped = true;
                    }
                };
                visit(t.parent[u]);
                for (int v : t.kids[u]) visit(v);
            }
            cur.swap(nxt);
        }
        return capped;
    };
    auto nbrs0 = [&](tableint u, int* sz) -> tableint* {
        unsigned int* ll = (unsigned int*)hy.index.get_linklist0(u);
        *sz = hy.index.getListCount((hnswlib::linklistsizeint*)ll);
        return (tableint*)(ll + 1);
    };
    size_t A_ANC = (size_t)envlist("EX_ANCESTORS", {3})[0];   // mutable: combo_anc* controls
    const size_t T_PRE = (size_t)envlist("EX_PREEXP_T", {10})[0];
    const size_t BALL_CAP = (size_t)envlist("EX_BALL_CAP", {32})[0];
    const int BRIDGE_CAP = 2 * (int)M;

    // steps <= 0: ancestor chain of length A_ANC (the shipped combo rule)
    struct SeedStats { double ball_sum = 0, seed_sum = 0; size_t calls = 0, capped = 0; };
    auto seedgen = [&](const Tree& tree, int steps, bool near, bool bridge,
                       SeedStats* st) {
        return [&, tp = &tree, steps, near, bridge, st,
                raw = std::vector<tableint>(), buf = std::vector<tableint>(),
                nodes = std::vector<int>(), seen = std::vector<int>(),
                cur = std::vector<int>(), nxt = std::vector<int>()](
                       int xi, const std::vector<std::vector<tableint>>& iw) mutable
               -> std::vector<tableint> {
            const Tree& t = *tp;
            st->calls++;
            raw.clear(); nodes.clear();
            if (steps <= 0) {
                int p = t.parent[xi];
                for (size_t a = 0; a < A_ANC && p >= 0; a++) {
                    nodes.push_back(p); p = t.parent[p];
                }
            } else {
                if (step_ball(t, xi, steps, BALL_CAP, nodes, seen, cur, nxt))
                    st->capped++;
            }
            st->ball_sum += nodes.size();
            for (int u : nodes)
                if (!iw[u].empty()) raw.insert(raw.end(), iw[u].begin(), iw[u].end());
            int p = t.parent[xi];
            if (p >= 0 && !iw[p].empty()) {
                const auto& w = iw[p];
                size_t lim = std::min(T_PRE, w.size());
                for (size_t i = 0; i < lim; i++) {
                    tableint src = near ? w[w.size() - 1 - i] : w[i];
                    int sz; tableint* nb = nbrs0(src, &sz);
                    raw.insert(raw.end(), nb, nb + sz);
                }
            }
            std::sort(raw.begin(), raw.end());
            raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
            if (!bridge) { st->seed_sum += raw.size(); return raw; }
            const int c = C.xlabels[xi];
            buf.clear();
            for (tableint u : raw) {
                if (F::pass(c, C.internal[u])) { buf.push_back(u); continue; }
                int sz; tableint* nb = nbrs0(u, &sz); int found = 0;
                for (int j = 0; j < sz; j++)
                    if (F::pass(c, C.internal[nb[j]])) {
                        buf.push_back(nb[j]);
                        if (++found >= BRIDGE_CAP) break;
                    }
            }
            std::sort(buf.begin(), buf.end());
            buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
            st->seed_sum += buf.size();
            return buf;
        };
    };
    auto seedstat = [&](const char* name, size_t ef, const SeedStats& st) {
        printf("SEEDSTAT,%s,%s,%zu,nodes=%.2f,seeds=%.1f,capped=%.4f\n", tag, name,
               ef, st.ball_sum / st.calls, st.seed_sum / st.calls,
               (double)st.capped / st.calls);
    };
    auto run_combo = [&](const char* name, const Tree& t, int steps,
                         bool near, bool bridge) {
        for (size_t ef : efv) {
            SeedStats st;
            sweep<F>(C, tag, name, ef, t.wo->order, seedgen(t, steps, near, bridge, &st), reps);
            seedstat(name, ef, st);
        }
    };

    Tree tk(kr, C.nx);
    if (tk.not_bfs) printf("WARN: Kruskal order has %zu child-before-parent\n", tk.not_bfs);
    if (want("combo_near"))  run_combo("combo_near",  tk, 0, true,  false);
    if (want("preexp_near")) run_combo("preexp_near", tk, 1, true,  false);
    if (want("combo_fb"))    run_combo("combo_fb",    tk, 0, false, true);
    if (want("combo_step1")) run_combo("combo_step1", tk, 1, false, false);
    if (want("combo_step2")) run_combo("combo_step2", tk, 2, false, false);
    if (want("combo_step3")) run_combo("combo_step3", tk, 3, false, false);
    // seed-count control for the step ball: the same ancestor-chain rule as
    // combo, only longer, so it reaches as many tree nodes as step-3 does
    for (size_t a : {(size_t)6, (size_t)8}) {
        char nm[32]; snprintf(nm, sizeof(nm), "combo_anc%zu", a);
        if (!want(nm)) continue;
        const size_t keep_a = A_ANC; A_ANC = a;
        run_combo(nm, tk, 0, false, false);
        A_ANC = keep_a;
    }
    // AMST (delta = 20) tree, built once on first use
    std::unique_ptr<WindowOrder> amWO; std::unique_ptr<Tree> taP;
    auto get_ta = [&]() -> const Tree& {
        if (!taP) {
            std::vector<std::vector<int>> ls(1, C.xlabels);
            std::vector<size_t> dl{20};
            std::vector<std::vector<int>> par; std::vector<mstc::MstStats> mst;
            auto h2 = mstc::build_index_with_msts(C.xX, C.nx, C.d, ls, dl, M, efC,
                                                  &par, &mst);
            amWO.reset(new WindowOrder(mstc::attach_entry_point(
                    h2->index, par[0], C.xlabels, y0v, y0lab, C.nx, efC, 20)));
            taP.reset(new Tree(*amWO, C.nx));
            if (taP->not_bfs)
                printf("WARN: AMST order has %zu child-before-parent\n", taP->not_bfs);
        }
        return *taP;
    };
    if (want("combo_amst") || want("combo_amst_step1") || want("combo_amst_step2") ||
        want("combo_amst_step3")) {
        const Tree& ta = get_ta();
        if (want("combo_amst"))       run_combo("combo_amst",       ta, 0, false, false);
        if (want("combo_amst_step1")) run_combo("combo_amst_step1", ta, 1, false, false);
        if (want("combo_amst_step2")) run_combo("combo_amst_step2", ta, 2, false, false);
        if (want("combo_amst_step3")) run_combo("combo_amst_step3", ta, 3, false, false);
    }

    // =====================================================================
    // PHASE-2 EXPLORATION (wave 1).
    //   thx_combo        combo through twohop_x.h with default Opts. Must equal
    //                    combo bit-for-bit -- the fork's correctness check.
    //   combo_newcap     combo, but the 2M cap counts only NEWLY visited passers.
    //   combo_fb_newcap  idea 1 (filter-bridged seeds) with the same cap fix --
    //                    tests whether cap poisoning is what sank combo_fb.
    //   combo_nodesc     combo without the forced fresh descent (audit finding 1)
    //   hyb_t<tau>       combo, except a probe whose label class has <= tau
    //                    members is answered by an exact scan of that class.
    //                    Its exact window then seeds its children like any other.
    // =====================================================================
    auto run_thx = [&](const char* name, int steps, bool bridge, thx::Opts o) {
        for (size_t ef : efv) {
            SeedStats st;
            auto sg = seedgen(tk, steps, false, bridge, &st);
            sweep_solve(C, tag, name, ef, kr.order,
                [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                    std::vector<tableint> seeds = sg(xi, iw);
                    const int c = C.xlabels[xi];
                    auto keep = [&](unsigned int id) { return F::pass(c, C.internal[id]); };
                    return thx::slide(hy.index, C.xX + (size_t)xi * C.d, C.k, ef,
                                      keep, seeds, o);
                }, reps);
            seedstat(name, ef, st);
        }
    };
    if (want("thx_combo")) run_thx("thx_combo", 0, false, thx::Opts{});
    if (want("combo_newcap")) {
        thx::Opts o; o.cap_new_only = true;
        run_thx("combo_newcap", 0, false, o);
    }
    if (want("combo_fb_newcap")) {
        thx::Opts o; o.cap_new_only = true;
        run_thx("combo_fb_newcap", 0, true, o);
    }
    // audit finding 1 under a filter: skip the fresh descent whenever the
    // probe has seeds (it still descends when it has none, e.g. the root)
    if (want("combo_nodesc")) {
        thx::Opts o; o.add_descent = false;
        run_thx("combo_nodesc", 0, false, o);
    }

    // hyb*  : per-probe exact scan of the passing set if it has <= tau rows,
    //         else graph. (Under "eq" the passing set is the label class.)
    // jp*   : JOIN PLAN. Same split, but every exact class is answered for ALL
    //         its probes at once by bj::block_join (one shared pass over Y_c,
    //         sgemm) the first time any probe of that class comes up in the
    //         tree order. Graph probes keep SimJoin reuse; an exact window
    //         still seeds its tree children.
    //   suffix A3 = graph path seeds from the AMST step-3 ball instead of combo.
    struct Plan { const char* name; bool batch; size_t tau; bool amst3; };
    const Plan plans[] = {
        {"hyb_t2000", false, 2000, false},   {"hyb_t10000", false, 10000, false},
        {"hyb_t50000", false, 50000, false}, {"hyb_t100000", false, 100000, false},
        {"hyb_t300000", false, 300000, false},
        {"hybA3_t50000", false, 50000, true}, {"hybA3_t100000", false, 100000, true},
        {"jp_t50000", true, 50000, false},   {"jp_t100000", true, 100000, false},
        {"jp_t300000", true, 300000, false},
        {"jpA3_t50000", true, 50000, true},  {"jpA3_t100000", true, 100000, true},
    };
    for (const Plan& pl : plans) {
        if (!want(pl.name)) continue;
        const Tree& tr = pl.amst3 ? get_ta() : tk;
        const int steps = pl.amst3 ? 3 : 0;
        auto fn = hy.space.get_dist_func(); void* prm = hy.space.get_dist_func_param();
        for (size_t ef : efv) {
            SeedStats st; size_t nex = 0, ncall = 0;
            std::vector<std::pair<float, int>> scratch;
            bj::Scratch bs;
            std::unordered_map<int, char> done;
            std::vector<std::vector<tableint>> cache(C.nx), tmp;
            auto sg = seedgen(tr, steps, false, false, &st);
            thx::Opts o;
            const int first = tr.wo->order.empty() ? -1 : tr.wo->order[0];
            sweep_solve(C, tag, pl.name, ef, tr.wo->order,
                [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                    if (xi == first) done.clear();                            // new rep
                    ncall++;
                    const int c = C.xlabels[xi];
                    const float* q = C.xX + (size_t)xi * C.d;
                    if (passcount(c) <= pl.tau) {
                        nex++;
                        if (!pl.batch)
                            return thx::exact_class(C.xb, C.d, passrows(c), q, C.k, fn,
                                                    prm, ext2int, scratch);
                        if (!done[c]) {
                            bj::block_join(C.xX, xlists[c], C.xb, C.d, passrows(c), C.k,
                                           ext2int, tmp, bs);
                            for (size_t j = 0; j < xlists[c].size(); j++)
                                cache[xlists[c][j]].swap(tmp[j]);
                            done[c] = 1;
                        }
                        return cache[xi];
                    }
                    std::vector<tableint> seeds = sg(xi, iw);
                    auto keep = [&](unsigned int id) { return F::pass(c, C.internal[id]); };
                    return thx::slide(hy.index, q, C.k, ef, keep, seeds, o);
                }, reps);
            printf("HYBSTAT,%s,%s,%zu,exact_frac=%.4f\n", tag, pl.name, ef,
                   (double)nex / std::max<size_t>(1, ncall));
        }
    }

    // ============ GVJ: Graph-Voronoi Join (explore/gvj.h) ====================
    // Per probe group (equal attribute => equal passing set P):
    //   |P| <= tau or fewer than m_min probes  -> batched exact (blockjoin.h)
    //   |P| >  share*|Y|                         -> shared partition of all of Y,
    //                                              rows failing F skipped
    //   otherwise                                -> P's own graph-Voronoi partition
    // Partitions are built INSIDE the timed join, once per group per rep.
    // The sweep variable is nprobe (cells visited per probe), printed as "ef".
    // Variants: "gvj" (graph-Voronoi cells as BFS leaves them) and "gvjL" (plus
    // one graph-local Lloyd step on the shared partition).
    for (const char* gname : {"gvj", "gvjL"}) {
        if (!want(gname)) continue;
        const size_t tau = (size_t)envlist("EX_GVJ_TAU", {20000})[0];   // exact if |P| <= tau
        const size_t mmin = (size_t)envlist("EX_GVJ_MMIN", {8})[0];
        // Plan rule: a partition costs tens of passes over Y to build (the BFS
        // is memory-latency bound), so it pays only when the exact join of the
        // large groups costs far more. W = sum over large groups of
        // |probes| x |P|, in units of |Y|; below EX_GVJ_MINWORK -> all exact.
        const double minwork = envlist("EX_GVJ_MINWORK", {100})[0];
        double W = 0;
        for (const auto& kv : xlists) {
            const size_t pc = passcount(kv.first);
            if (pc > tau && kv.second.size() >= mmin) W += (double)kv.second.size() * pc;
        }
        W /= (double)C.ny;
        const bool use_cells = W >= minwork;
        printf("GVJPLAN,%s,%s,large_group_work=%.1f_x_|Y|,use_cells=%d\n", tag, gname, W,
               (int)use_cells);
        const double alpha = envlist("EX_GVJ_ALPHA", {1})[0];
        const double share = envlist("EX_GVJ_SHARE", {0.5})[0];
        const int refine = (int)envlist("EX_GVJ_REFINE", {0})[0];
        // 1 = every large passing set restricts ONE shared partition of all of Y
        //     (built once per rep); 0 = each builds its own (BFS through members)
        const bool shared_cells = envlist("EX_GVJ_GLOBAL", {1})[0] != 0;
        const bool lloyd = !strcmp(gname, "gvjL");                   // graph-local Lloyd step
        const bool cmeans = envlist("EX_GVJ_CMEANS", {0})[0] != 0;    // class-member centroids
        std::vector<double> npl = envlist("EX_GVJ_NPROBE", {32, 64, 128, 256, 512});
        std::vector<int> allrows(C.ny);
        std::iota(allrows.begin(), allrows.end(), 0);
        const int first = kr.order[0];
        for (double npd : npl) {
            const size_t np = (size_t)npd;
            std::unordered_map<int, char> done;
            std::vector<std::vector<tableint>> cache(C.nx), tmp;
            bj::Scratch bs;
            gvj::Workspace gw;
            std::unique_ptr<gvj::Partition> global;
            size_t n_exact = 0, n_own = 0, n_shared = 0, cells = 0, unreached = 0, members = 0;
            double t_exact = 0, t_build = 0, t_search = 0;
            sweep_solve(C, tag, gname, np, kr.order,
                [&](int xi, const std::vector<std::vector<tableint>>&) {
                    if (xi == first) {
                        done.clear(); global.reset();
                        n_exact = n_own = n_shared = cells = unreached = members = 0;
                        t_exact = t_build = t_search = 0;
                    }
                    double tq = bench::elapsed();
                    const int a = C.xlabels[xi];
                    if (done[a]) return cache[xi];
                    done[a] = 1;
                    const std::vector<int>& xs = xlists[a];
                    const size_t pc = passcount(a);
                    if (!use_cells || pc <= tau || xs.size() < mmin) {
                        n_exact += xs.size();
                        const std::vector<int>& rows = (pc * 2 > C.ny) ? allrows : passrows(a);
                        bj::topk_join(C.xX, xs.data(), xs.size(), C.xb, C.d, rows.data(),
                                      rows.size(), std::min(C.k, pc), 
                                      [&](size_t, int row) { return !F::pass(a, C.attrY[row]); },
                                      bs);
                        bj::heaps_to_windows(bs, xs.size(), ext2int, tmp);
                        t_exact += bench::elapsed() - tq;
                    } else if ((double)pc > share * C.ny) {
                        n_shared += xs.size();
                        if (!global) {
                            global.reset(new gvj::Partition());
                            gvj::build(hy.index, C.xb, C.d, allrows, ext2int, alpha, *global, gw,
                                       lloyd);
                            cells += global->ncell; unreached += global->unreached;
                            members += C.ny;
                        }
                        gvj::search(hy.index, *global, C.xX, xs, C.xb, C.k, np, refine,
                                    [&](size_t, int row) { return !F::pass(a, C.attrY[row]); },
                                    ext2int, tmp, gw);
                    } else {
                        n_own += xs.size();
                        gvj::Partition P;
                        const std::vector<int>& rows = passrows(a);
                        double tb = bench::elapsed();
                        if (shared_cells) {
                            if (!global) {
                                global.reset(new gvj::Partition());
                                gvj::build(hy.index, C.xb, C.d, allrows, ext2int, alpha,
                                           *global, gw, lloyd);
                                unreached += global->unreached; members += C.ny;
                            }
                            gvj::restrict_to(*global, rows, ext2int, P, refine > 0,
                                             cmeans ? C.xb : nullptr);
                        } else {
                            gvj::build(hy.index, C.xb, C.d, rows, ext2int, alpha, P, gw, lloyd);
                        }
                        double ts = bench::elapsed();
                        t_build += ts - tb;
                        cells += P.ncell;
                        if (!shared_cells) { unreached += P.unreached; members += rows.size(); }
                        gvj::search(hy.index, P, C.xX, xs, C.xb, C.k, np, refine,
                                    [](size_t, int) { return false; }, ext2int, tmp, gw);
                        t_search += bench::elapsed() - ts;
                    }
                    for (size_t j = 0; j < xs.size(); j++) cache[xs[j]].swap(tmp[j]);
                    return cache[xi];
                }, reps);
            printf("GVJSTAT,%s,%s,refine=%d,nprobe=%zu,exact_frac=%.4f,own_frac=%.4f,shared_frac=%.4f,"
                   "cells=%zu,unreached_frac=%.5f,ms_exact=%.1f,ms_build=%.1f,ms_search=%.1f\n",
                   tag, gname, refine, np, (double)n_exact / C.nx,
                   (double)n_own / C.nx, (double)n_shared / C.nx, cells,
                   members ? (double)unreached / members : 0.0, t_exact * 1e3, t_build * 1e3,
                   t_search * 1e3);
        }
    }

    // Tree-quality diagnostic, timing-free, for any tree and filter: share of
    // x's exact top-k already inside the parent's exact top-k / inside the seed
    // set, how often the parent has x's attribute (=> same passing set), how
    // much of the parent's answer fails x's filter, and parent distance over
    // x's k-th-NN distance. Printed for the standard trees with EX_DIAG=1 and
    // for every tree of the "treesweep" study.
    std::vector<std::vector<tableint>> giw(C.nx);   // exact windows
    for (size_t i = 0; i < C.nx; i++)
        for (int e : C.gt[i]) giw[i].push_back(ext2int[e]);
    auto overlap = [&](const char* nm, const Tree& tr, int steps) {
        SeedStats st;
        auto sg = seedgen(tr, steps, false, false, &st);
        double ov = 0, ovp = 0, same = 0, inval = 0, pdist = 0, kdist = 0;
        size_t n = 0, np = 0;
        auto L2 = [&](const float* a, const float* b) {
            float acc = 0;
            for (size_t t = 0; t < C.d; t++) { float z = a[t] - b[t]; acc += z * z; }
            return std::sqrt(acc);
        };
        for (int xi : tr.wo->order) {
            std::vector<tableint> s = sg(xi, giw);
            std::sort(s.begin(), s.end());
            size_t h = 0, hp = 0;
            for (int e : C.gt[xi])
                if (std::binary_search(s.begin(), s.end(), ext2int[e])) h++;
            int p = tr.parent[xi];
            if (p >= 0) {
                for (int e : C.gt[xi])
                    hp += std::count(C.gt[p].begin(), C.gt[p].end(), e);
                np++;
                same += (C.xlabels[p] == C.xlabels[xi]);   // => same passing set
                size_t bad = 0;      // parent's exact answers that fail x's filter
                for (int e : C.gt[p])
                    bad += !F::pass(C.xlabels[xi], C.attrY[e]);
                inval += (double)bad / C.gt[p].size();
                const float* qx = C.xX + (size_t)xi * C.d;
                float kd = 0;        // distance to x's k-th exact neighbour
                for (int e : C.gt[xi]) kd = std::max(kd, L2(qx, C.xb + (size_t)e * C.d));
                pdist += L2(qx, C.xX + (size_t)p * C.d);
                kdist += kd;
            }
            ov += (double)h / C.gt[xi].size();
            ovp += (double)hp / C.gt[xi].size();
            n++;
        }
        printf("OVERLAP,%s,%s,parent_window=%.4f,seedset=%.4f,seeds=%.1f,"
               "same_label_parent=%.4f,parent_ans_fail_filter=%.4f,"
               "dist_parent_over_dist_kth=%.3f\n",
               tag, nm, ovp / n, ov / n, st.seed_sum / st.calls, same / np,
               inval / np, pdist / kdist);
    };
    if (getenv("EX_DIAG")) {
        overlap("kruskal_combo", tk, 0);
        overlap("kruskal_step3", tk, 3);
        overlap("amst_combo", get_ta(), 0);
        overlap("amst_step3", get_ta(), 3);
    }
    // ============ search-rule x seed-rule grid, for any filter F =============
    //   fresh_beam     no reuse; standard HNSW best-first search, traverses every
    //                  node, only passers become results (hnswlib-style filter)
    //   fresh_2hop     no reuse; ACORN two-hop
    //   sj_*           SimJoin: Kruskal order, parent window + fresh descent
    //   combo_*        combo seeds (3 ancestors + pre-expand 10) + fresh descent
    //   step3_beam / amst_combo_beam / amst3_beam   our seed rules, BEAM search
    //   exact          per-probe exact scan of the whole base   (ef-independent)
    //   bexact         batched exact join: all probes x whole base via sgemm,
    //                  skipping rows that fail F                 (ef-independent)
    //   oracle_beam    (EX_DIAG) the probe's own exact top-k as seeds
    {
        using hybrid::SearchMode;
        auto gslide = [&](int xi, size_t ef, const std::vector<tableint>& seeds,
                          SearchMode mode) {
            const float* q = C.xX + (size_t)xi * C.d;
            const int c = C.xlabels[xi];
            std::vector<tableint> s = seeds;
            s.push_back(hybrid::greedyDescend(hy.index, (const void*)q));
            auto keep = [&](unsigned int id) { return F::pass(c, C.internal[id]); };
            auto top = hybrid::searchBaseLayer(hy.index, (const void*)q, ef, keep, s, mode);
            return hybrid::heapInternalIds(std::move(top), C.k);
        };
        struct NM { const char* name; int seed; SearchMode mode; };
        const NM nms[] = {
            {"fresh_beam", 0, SearchMode::BEAM}, {"fresh_2hop", 0, SearchMode::TWO_HOP},
            {"sj_beam", 1, SearchMode::BEAM},    {"sj_2hop", 1, SearchMode::TWO_HOP},
            {"combo_beam", 2, SearchMode::BEAM}, {"combo_2hop", 2, SearchMode::TWO_HOP},
        };
        for (const NM& nm : nms) {
            if (!want(nm.name)) continue;
            for (size_t ef : efv) {
                SeedStats st;
                auto sg = seedgen(tk, 0, false, false, &st);
                sweep_solve(C, tag, nm.name, ef, kr.order,
                    [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                        if (nm.seed == 0) return gslide(xi, ef, none, nm.mode);
                        if (nm.seed == 1) {
                            int p = kr.parent[xi];
                            return gslide(xi, ef, (p >= 0) ? iw[p] : none, nm.mode);
                        }
                        return gslide(xi, ef, sg(xi, iw), nm.mode);
                    }, reps);
            }
        }
        // our seed rules with BEAM search
        //   step3_beam       Kruskal tree, step-3 ball seeds
        //   amst_combo_beam  AMST tree, combo seeds (3 ancestors + pre-expand)
        //   amst3_beam       AMST tree, step-3 ball seeds
        struct OM { const char* name; bool amst; int steps; };
        const OM oms[] = {{"step3_beam", false, 3}, {"amst_combo_beam", true, 0},
                          {"amst3_beam", true, 3}};
        for (const OM& om : oms) {
            if (!want(om.name)) continue;
            const Tree& tr = om.amst ? get_ta() : tk;
            for (size_t ef : efv) {
                SeedStats st;
                auto sg = seedgen(tr, om.steps, false, false, &st);
                sweep_solve(C, tag, om.name, ef, tr.wo->order,
                    [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                        return gslide(xi, ef, sg(xi, iw), SearchMode::BEAM);
                    }, reps);
                seedstat(om.name, ef, st);
            }
        }

        // ---- treesweep: which window tree, for this filter? -------------------
        //   kr            plain Kruskal (theta = 0)
        //   akr_t<theta>  attribute-aware Kruskal (demos/akruskal.h): cross-label
        //                 edge length x (1 + theta)
        //   amst_d<delta> AMST: same-label parent if within the delta nearest
        //                 candidates (delta = 1: nearest overall)
        //   fak_t<theta>  filter-aware Kruskal (explore/fkruskal.h): edge length
        //                 x (1 + theta * Jaccard distance of the passing sets)
        // Every tree gets the SimJoin parent window (<tree>_sj_beam) and step-3
        // ball seeds (<tree>_step3_beam), BEAM search, plus an OVERLAP line.
        if (want("treesweep")) {
            struct NT { std::string name; std::unique_ptr<WindowOrder> wo;
                        std::unique_ptr<Tree> t; std::string info; };
            std::vector<NT> trees;
            auto add = [&](std::string nm, WindowOrder w, std::string info) {
                NT n; n.name = nm; n.wo.reset(new WindowOrder(std::move(w)));
                n.t.reset(new Tree(*n.wo, C.nx)); n.info = info;
                trees.push_back(std::move(n));
            };
            add("kr", kr, "");
            {
                std::vector<double> th = envlist("EX_AKR_THETAS", {0.1, 0.3, 1.0});
                std::vector<WindowOrder> os; std::vector<akr::AkStats> ss;
                akr::build_orders_for_thetas(hx->index, C.xX, C.nx, C.d, y0v,
                                             C.xlabels, y0lab, th, &os, &ss);
                for (size_t i = 1; i < os.size(); i++) {
                    char nm[64], inf[128];
                    snprintf(nm, sizeof(nm), "akr_t%g", ss[i].theta);
                    snprintf(inf, sizeof(inf), "same_label_edges=%.4f", ss[i].same_frac());
                    add(nm, std::move(os[i]), inf);
                }
            }
            {
                std::vector<double> dv = envlist("EX_AMST_DELTAS", {1, 5, 20, 100});
                std::vector<std::vector<int>> ls(dv.size(), C.xlabels);
                std::vector<size_t> dl; for (double v : dv) dl.push_back((size_t)v);
                std::vector<std::vector<int>> par; std::vector<mstc::MstStats> mst;
                auto h2 = mstc::build_index_with_msts(C.xX, C.nx, C.d, ls, dl, M, efC,
                                                      &par, &mst);
                for (size_t j = 0; j < dl.size(); j++) {
                    char nm[64]; snprintf(nm, sizeof(nm), "amst_d%zu", dl[j]);
                    add(nm, mstc::attach_entry_point(h2->index, par[j], C.xlabels, y0v,
                                                     y0lab, C.nx, efC, dl[j]), "");
                }
            }
            {
                std::vector<int> xs = C.xlabels; xs.push_back(y0lab);
                fkr::PassDissim<F> pd(xs, C.attrY);
                std::vector<akr::AkEdge> edges = akr::harvest_edges(hx->index, C.xX, C.nx, C.d);
                akr::harvest_y0_edges(hx->index, C.xX, C.nx, C.d, y0v, &edges);
                for (double th : envlist("EX_FAK_THETAS", {0.3, 1.0})) {
                    fkr::Stats fs;
                    WindowOrder w = fkr::kruskal_weighted(edges, C.nx, C.xlabels, y0lab, th,
                                                          pd, &fs);
                    char nm[64], inf[160];
                    snprintf(nm, sizeof(nm), "fak_t%g", th);
                    snprintf(inf, sizeof(inf), "mean_edge_passset_jdist=%.4f,same_attr_edges=%.4f",
                             fs.mean_w, fs.same_attr);
                    add(nm, std::move(w), inf);
                }
            }
            for (auto& nt : trees) {
                if (!nt.info.empty()) printf("TREEINFO,%s,%s,%s\n", tag, nt.name.c_str(),
                                             nt.info.c_str());
                overlap(nt.name.c_str(), *nt.t, 1);
            }
            for (auto& nt : trees)
                for (int steps : {1, 3}) {
                    std::string nm = nt.name + (steps == 1 ? "_sj_beam" : "_step3_beam");
                    for (size_t ef : efv) {
                        SeedStats st;   // _sj_beam: bare parent window, as sj_beam
                        auto sg = seedgen(*nt.t, steps, false, false, &st);
                        const Tree& tr = *nt.t;
                        sweep_solve(C, tag, nm.c_str(), ef, tr.wo->order,
                            [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                                if (steps == 1) {
                                    int p = tr.parent[xi];
                                    return gslide(xi, ef, (p >= 0) ? iw[p] : none,
                                                  SearchMode::BEAM);
                                }
                                return gslide(xi, ef, sg(xi, iw), SearchMode::BEAM);
                            }, reps);
                    }
                }
        }
        // ---- diagnostics (EX_DIAG=1) -------------------------------------
        // (a) oracle seeds: the probe's own exact top-k as seeds (+ descent).
        //     If seeding works, recall must be ~1 and distances low.
        // (b) GT overlap: how much of x's exact top-k is already inside the
        //     seed sets each reuse rule hands it (using EXACT parent answers,
        //     i.e. the best case for reuse).
        if (getenv("EX_DIAG")) {
            for (size_t ef : efv) {
                sweep_solve(C, tag, "oracle_beam", ef, kr.order,
                    [&](int xi, const std::vector<std::vector<tableint>>&) {
                        std::vector<tableint> s;
                        for (int e : C.gt[xi]) s.push_back(ext2int[e]);
                        return gslide(xi, ef, s, SearchMode::BEAM);
                    }, 1);
            }
        }
        auto fn = hy.space.get_dist_func(); void* prm = hy.space.get_dist_func_param();
        if (want("exact")) {
            std::vector<std::pair<float, int>> sc;
            sweep_solve(C, tag, "exact", efv[0], kr.order,
                [&](int xi, const std::vector<std::vector<tableint>>&) {
                    const float* q = C.xX + (size_t)xi * C.d;
                    const int c = C.xlabels[xi];
                    sc.clear();
                    for (size_t r = 0; r < C.ny; r++) {
                        if (!F::pass(c, C.attrY[r])) continue;
                        distc::tick();
                        sc.emplace_back(fn(q, C.xb + r * C.d, prm), (int)r);
                    }
                    size_t kk = std::min(C.k, sc.size());
                    std::partial_sort(sc.begin(), sc.begin() + kk, sc.end());
                    std::vector<tableint> out(kk);
                    for (size_t i = 0; i < kk; i++) out[kk - 1 - i] = ext2int[sc[i].second];
                    return out;
                }, reps);
        }
        if (want("bexact")) {
            std::vector<int> rows(C.ny); for (size_t r = 0; r < C.ny; r++) rows[r] = (int)r;
            std::vector<std::vector<tableint>> cache(C.nx), tmp;
            bj::Scratch bs;
            const int first = kr.order[0];
            const size_t CH = 1024;
            sweep_solve(C, tag, "bexact", efv[0], kr.order,
                [&](int xi, const std::vector<std::vector<tableint>>&) {
                    if (xi == first)
                        for (size_t p0 = 0; p0 < C.nx; p0 += CH) {
                            const size_t m = std::min(CH, C.nx - p0);
                            std::vector<int> pr(m);
                            for (size_t j = 0; j < m; j++) pr[j] = (int)(p0 + j);
                            auto skip = [&](size_t j, int row) {
                                return !F::pass(C.xlabels[p0 + j], C.attrY[row]);
                            };
                            bj::topk_join(C.xX, pr.data(), m, C.xb, C.d, rows.data(),
                                          C.ny, C.k, skip, bs);
                            bj::heaps_to_windows(bs, m, ext2int, tmp);
                            for (size_t j = 0; j < m; j++) cache[p0 + j].swap(tmp[j]);
                        }
                    return cache[xi];
                }, reps);
        }
    }

    // ============ the previously published methods, same process ==========
    // Re-run here so combo is compared against them without cross-run machine
    // noise (the earlier runs were separate processes on different days).
    if (want("noreuse"))
        for (size_t ef : efv)
            sweep<F>(C, tag, "noreuse", ef, kr.order,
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
            sweep<F>(C, tag, "amst_d20", ef, wo.order,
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
            sweep<F>(C, tag, "famst_F1000", ef, wo.order,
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
        const char* vname = "vbase";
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
                    auto keep = [&](unsigned int id) { return F::pass(c, C.internal[id]); };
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
            printf("PLOT,%s,%s,%zu,%.4f,%.5f\n", tag, vname, ef, rec,
                   best / C.nx * 1000.0);
            printf("DIST,%s,%s,%zu,%.4f,%.1f\n", tag, vname, ef, rec, dists);
            printf("  %-24s ef=%-6zu recall %.4f  %8.4f ms  %9.1f dist"
                   "  (term_cond=%zu)\n", vname, ef, rec,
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
                    for (size_t i = 0; i < C.nx; i++) {
                        const int c = C.xlabels[i];
                        auto keep = [&](unsigned int id) { return F::pass(c, C.internal[id]); };
                        iw[i] = filtered_slide_if(hy.index, C.xX + i * C.d, k, ef, none,
                                                  keep, FilterMode::POST);
                    }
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
                sweep<F>(C, tag, "post_kruskal", ef, kr.order,
                      [&](int xi, const std::vector<std::vector<tableint>>& iw) {
                          int p = kr.parent[xi];
                          return (p >= 0 && !iw[p].empty()) ? iw[p] : none;
                      }, reps, FilterMode::POST);
    }

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] C.xb; delete[] C.xX;
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // libmkl_rt defaults to Intel's OpenMP runtime; mixed with this binary's
    // libgomp, MULTI-threaded sgemm returned wrong products (seen on GIST,
    // d=960). Force MKL onto GNU OpenMP. Single-threaded calls were unaffected.
    mkl_set_threading_layer(MKL_THREADING_GNU);
    const char* e = getenv("EX_FILTER");
    const std::string want_f = (e && *e) ? e : "eq";
#define EX_DISPATCH(T) if (want_f == T::name) return run<T>(argc, argv);
    EX_FILTER_LIST(EX_DISPATCH)
#undef EX_DISPATCH
    fprintf(stderr, "unknown EX_FILTER=%s (see explore/filters.h)\n", want_f.c_str());
    return 2;
}
