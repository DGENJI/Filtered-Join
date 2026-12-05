/*
 * akruskal_prebuild.cpp -- build, cache and characterise the attribute-aware
 * Kruskal window orders (see demos/akruskal.h) for a whole theta sweep.
 *
 * All thetas share ONE candidate-edge harvest (and, for the query join, one
 * 10k X index), so a sweep of ten thetas costs barely more than a single order.
 *
 * Usage: akruskal_prebuild <self> [M] [efC] [Xcap]
 *   env SIMJOIN_THETAS  comma-separated theta list (default 0.1 .. 1.0 by 0.1)
 *
 * Orders land in dataset/sift/order_cache/ as
 *   akruskal_<case>_nx<N>_M<M>_efc<efC>_C<nclass>_t<round(theta*1000)>.order
 * and the theta = 0 tree is written too, as _t0, so the driver can use the
 * identical code path for the reference.
 *
 * Emits AKR rows (machine-readable) :
 *   AKR,<case>,<nclass>,<theta>,<same_frac>,<changed>,<changed_frac>,
 *       <weight_true>,<weight_key>,<build_s>
 */

#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "akruskal.h"
#include "bench_utils.h"
#include "xsubset.h"
#include "simjoin_core.h"
#include "mst_construct.h"

static const int NCLASS[] = {2, 5, 10, 20, 100, 200, 500, 1000};
static const int NSEL = 8;

static void write_meta(const std::string& p, double s) {
    std::string m = p + ".meta";
    FILE* f = fopen(bench::tmp_path(m).c_str(), "w");
    if (f) { fprintf(f, "%.3f\n", s); fclose(f); bench::commit_file(m); }
}
static bool exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}
static int tkey(double t) { return (int)llround(t * 1000.0); }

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

    std::vector<double> thetas;
    if (const char* e = getenv("SIMJOIN_THETAS")) {
        const char* q = e;
        while (*q) {
            char* end = nullptr;
            double v = strtod(q, &end);
            if (end == q) break;
            thetas.push_back(v);
            q = (*end == ',') ? end + 1 : end;
        }
    }
    if (thetas.empty())
        for (int i = 1; i <= 10; i++) thetas.push_back(i / 10.0);

    std::string oddir = std::string(base_dir) + "/order_cache";
    mkdir(oddir.c_str(), 0755);
    double t0 = bench::elapsed();

    size_t d, nb, nq;
    char p[512];
    snprintf(p, sizeof(p), "%s/%s_base.fvecs", base_dir, pfx);
    float* xb = bench::fvecs_read(p, &d, &nb);
    snprintf(p, sizeof(p), "%s/%s_query.fvecs", base_dir, pfx);
    float* xq = bench::fvecs_read(p, &d, &nq);
    size_t ny = nb;

    // y0 = the entry point of the SAME cached Y graph every run uses, so the
    // orders here are rooted exactly where the driver's search starts.
    snprintf(p, sizeof(p), "%s/acorn_cache/hnsw_ny%zu_M%zu_efc%zu.bin",
             base_dir, ny, M, efC);
    if (!exists(p)) {
        fprintf(stderr, "missing Y graph %s -- run prebuild first\n", p);
        return 1;
    }
    hnswlib::L2Space yspace(d);
    hnswlib::HierarchicalNSW<float> yidx(&yspace, std::string(p), false, ny);
    const void* y0v = yidx.getDataByInternalId(yidx.enterpoint_node_);
    size_t y0row = yidx.getExternalLabel(yidx.enterpoint_node_);
    printf("[%.3f s] Y graph loaded, y0 = base row %zu\n",
           bench::elapsed() - t0, y0row);

    // ---- X ----
    const float* xsrc = self_join ? xb : xq;
    size_t nx_full = self_join ? nb : nq;
    size_t nx = nx_full;
    std::vector<float> xsub;
    std::vector<size_t> src_row(nx_full);
    for (size_t i = 0; i < nx_full; i++) src_row[i] = i;
    const float* xX = xsrc;
    if (Xcap && Xcap < nx_full) {
        nx = Xcap;
        xsub.resize(nx * d);
        // shared with every other binary -- see demos/xsubset.h
        src_row = xsub::rows(nx_full, nx);
        for (size_t i = 0; i < nx; i++)
            memcpy(&xsub[i * d], xsrc + src_row[i] * d, d * sizeof(float));
        xX = xsub.data();
    }
    const char* cs = self_join ? "self" : "join";
    printf("[%.3f s] X = %s (%zu points)\n", bench::elapsed() - t0, cs, nx);

    // The X proximity graph the harvest reads. For the self join X IS Y, so
    // reuse the Y graph rather than build a second 1M index -- exactly what
    // prebuild.cpp does for plain Kruskal.
    std::unique_ptr<bench::HnswIndex> hx;
    hnswlib::HierarchicalNSW<float>* xg = nullptr;
    double xbuild_s = 0;
    if (self_join && nx == ny) {
        xg = &yidx;
        printf("[%.3f s] X graph: reusing the Y graph\n", bench::elapsed() - t0);
    } else {
        double tb = bench::elapsed();
        hx = bench::build_index(xX, nx, d, M, efC);
        xg = &hx->index;
        xbuild_s = bench::elapsed() - tb;
        printf("[%.3f s] X graph: built in %.2f s\n", bench::elapsed() - t0,
               xbuild_s);
    }

    printf("\nAKR,case,nclass,theta,same_frac,changed,changed_frac,"
           "weight_true,weight_key,build_s\n");
    for (int si = 0; si < NSEL; si++) {
        int c = NCLASS[si];
        char af[512];
        snprintf(af, sizeof(af), "%s/attr_%d/%s_%s_attr_%d.ivecs", base_dir,
                 c, pfx, self_join ? "base" : "query", c);
        std::vector<int> full = bench::read_attributes(af);
        std::vector<int> labels(nx);
        for (size_t j = 0; j < nx; j++) labels[j] = full[src_row[j]];

        snprintf(af, sizeof(af), "%s/attr_%d/%s_base_attr_%d.ivecs", base_dir,
                 c, pfx, c);
        std::vector<int> battr = bench::read_attributes(af);
        int y0lab = battr[y0row];

        std::vector<WindowOrder> orders;
        std::vector<akr::AkStats> stats;
        double harvest_s = 0;
        akr::build_orders_for_thetas(*xg, xX, nx, d, y0v, labels, y0lab, thetas,
                                     &orders, &stats, &harvest_s);

        for (size_t i = 0; i < orders.size(); i++) {
            char op[512];
            snprintf(op, sizeof(op),
                     "%s/akruskal_%s_nx%zu_M%zu_efc%zu_C%d_t%d.order",
                     oddir.c_str(), cs, nx, M, efC, c, tkey(stats[i].theta));
            mstc::save_order(op, orders[i]);
            // Charged cost of ONE order: its own Kruskal pass plus its share of
            // the harvest and of the X graph build, both of which are shared by
            // the whole sweep.
            write_meta(op, stats[i].build_s +
                               (harvest_s + xbuild_s) / (double)orders.size());
            printf("AKR,%s,%d,%.3f,%.4f,%zu,%.4f,%.1f,%.1f,%.3f\n", cs, c,
                   stats[i].theta, stats[i].same_frac(), stats[i].changed,
                   stats[i].changed_frac(), stats[i].weight_true,
                   stats[i].weight_key, stats[i].build_s);
        }
        printf("[%.3f s] C=%-5d done (harvest %.2f s, %zu thetas)\n",
               bench::elapsed() - t0, c, harvest_s, orders.size());
    }
    printf("\n[%.3f s] akruskal prebuild done for case '%s'\n",
           bench::elapsed() - t0, cs);
    delete[] xb;
    delete[] xq;
    return 0;
}
