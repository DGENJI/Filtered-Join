/*
 * reuse.cpp -- "candidate-set reuse" search on a hnswlib HNSW index
 * (single-threaded).
 *
 * The search starts directly on the base layer (no upper-layer descent) with an
 * initial candidate set taken from the result of *another* query -- the idea
 * being that in a stream of related queries the previous answer is an excellent
 * warm start. The base-layer traversal is hybrid::searchBaseLayer (hybrid_hnsw.h)
 * and a single `mode` argument selects BEAM or TWO_HOP expansion.
 *
 * The core logic is factored into make_followup_queries() / precompute_seeds() /
 * run_reuse_experiment() so it can be reused from other files; main() is a thin
 * driver. Shared IO / build / evaluation helpers come from bench_utils.h.
 *
 * Demo: take each SIFT query q as a "previous" query and form a "current" query
 * q' = q + Gaussian noise (same EQUAL attribute filter, ~20% selectivity). For
 * q' we compare full search, reuse with q's results as seeds, and reuse with an
 * unrelated query's results, all against exact brute-force filtered GT for q'.
 *
 * Usage: reuse [mode=beam|twohop] [efSearch] [nq] [noise_sigma]
 */

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"

// q'_i = q_i + N(0, sigma) per dimension: a "current" query near a "previous" one.
std::vector<float> make_followup_queries(
        const float* xq, size_t nq, size_t d, float sigma, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, sigma);
    std::vector<float> xq2((size_t)nq * d);
    for (size_t qi = 0; qi < nq; qi++)
        for (size_t j = 0; j < d; j++)
            xq2[qi * d + j] = xq[qi * d + j] + noise(rng);
    return xq2;
}

// Each previous query's filtered result set (internal ids), to seed reuse search.
std::vector<std::vector<hybrid::tableint>> precompute_seeds(
        hnswlib::HierarchicalNSW<float>& index,
        const float* xq,
        size_t nq,
        size_t d,
        size_t ef,
        const std::vector<int>& attr_by_internal,
        const std::vector<int>& query_attr,
        hybrid::SearchMode mode) {
    std::vector<std::vector<hybrid::tableint>> seeds(nq);
    for (size_t qi = 0; qi < nq; qi++) {
        int wanted = query_attr[qi];
        auto keep = [&attr_by_internal, wanted](unsigned int internal) {
            return attr_by_internal[internal] == wanted;
        };
        hybrid::tableint entry = hybrid::greedyDescend(index, xq + qi * d);
        auto top = hybrid::searchBaseLayer(
                index, xq + qi * d, ef, keep,
                std::vector<hybrid::tableint>{entry}, mode);
        seeds[qi] = hybrid::heapInternalIds(std::move(top), ef);
    }
    return seeds;
}

// Compare, on the follow-up queries q': a normal full search (descent + base),
// reuse seeded with the related previous query's results, and reuse seeded with
// an unrelated query's results (to show seed quality is what matters).
void run_reuse_experiment(
        hnswlib::HierarchicalNSW<float>& index,
        const float* xq2,
        size_t nq,
        size_t d,
        size_t k,
        size_t ef,
        const std::vector<int>& attr_by_internal,
        const std::vector<int>& query_attr,
        const std::vector<std::vector<int>>& gt,
        const std::vector<std::vector<hybrid::tableint>>& seeds,
        hybrid::SearchMode mode) {
    auto keep_for = [&](size_t qi) {
        int wanted = query_attr[qi];
        return [&attr_by_internal, wanted](unsigned int internal) {
            return attr_by_internal[internal] == wanted;
        };
    };

    printf("\n=== Reuse search on q' (mode=%s, k=%zu, efSearch=%zu, %zu queries) ===\n",
           hybrid::mode_name(mode), k, ef, nq);

    auto full = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        return hybrid::searchKnnHybrid(
                index, xq2 + qi * d, k, ef, keep_for(qi), mode);
    });
    printf("  %-34s recall@%zu = %.4f   QPS = %.1f\n",
           "full search (descent+base)", k, full.first, full.second);

    auto rel = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        return hybrid::searchKnnReuse(
                index, xq2 + qi * d, k, ef, keep_for(qi), seeds[qi], mode);
    });
    printf("  %-34s recall@%zu = %.4f   QPS = %.1f\n",
           "reuse (related-query seeds)", k, rel.first, rel.second);

    size_t off = nq / 2;
    auto unrel = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        return hybrid::searchKnnReuse(
                index, xq2 + qi * d, k, ef, keep_for(qi),
                seeds[(qi + off) % nq], mode);
    });
    printf("  %-34s recall@%zu = %.4f   QPS = %.1f\n",
           "reuse (unrelated-query seeds)", k, unrel.first, unrel.second);
}

int main(int argc, char* argv[]) {
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    size_t M = 32, efConstruction = 40, k = 10, efSearch = 64, nq = 1000;
    float noise_sigma = 12.0f;
    hybrid::SearchMode mode = hybrid::SearchMode::TWO_HOP;
    if (argc > 1)
        mode = hybrid::parse_mode(argv[1]);
    if (argc > 2)
        efSearch = strtoul(argv[2], nullptr, 10);
    if (argc > 3)
        nq = strtoul(argv[3], nullptr, 10);
    if (argc > 4)
        noise_sigma = (float)atof(argv[4]);

    std::string base_f = std::string(base_dir) + "/sift_base.fvecs";
    std::string query_f = std::string(base_dir) + "/sift_query.fvecs";
    std::string battr_f = std::string(base_dir) + "/attr_5/sift_base_attr_5.ivecs";
    std::string qattr_f = std::string(base_dir) + "/attr_5/sift_query_attr_5.ivecs";

    double t0 = bench::elapsed();
    size_t d, nb, dq, nq_total;
    float* xb = bench::fvecs_read(base_f.c_str(), &d, &nb);
    float* xq = bench::fvecs_read(query_f.c_str(), &dq, &nq_total);
    std::vector<int> base_attr = bench::read_attributes(battr_f.c_str());
    std::vector<int> query_attr = bench::read_attributes(qattr_f.c_str());
    if (nq > nq_total)
        nq = nq_total;
    printf("[%.3f s] base: %zu x %zu, queries: %zu (using %zu), mode=%s, ef=%zu\n",
           bench::elapsed() - t0, nb, d, nq_total, nq, hybrid::mode_name(mode),
           efSearch);

    auto h = bench::build_index(xb, nb, d, M, efConstruction);
    printf("[%.3f s] Index built (single-threaded)\n", bench::elapsed() - t0);

    std::vector<int> attr_by_internal = bench::to_internal_attr(h->index, base_attr);
    std::vector<float> xq2 = make_followup_queries(xq, nq, d, noise_sigma, 7);
    std::vector<std::vector<int>> gt = bench::brute_force_filtered_gt(
            xb, nb, xq2.data(), d, nq, k, base_attr, query_attr);
    std::vector<std::vector<hybrid::tableint>> seeds = precompute_seeds(
            h->index, xq, nq, d, efSearch, attr_by_internal, query_attr, mode);
    printf("[%.3f s] GT + seeds ready (noise sigma=%.1f)\n",
           bench::elapsed() - t0, noise_sigma);

    run_reuse_experiment(h->index, xq2.data(), nq, d, k, efSearch,
                         attr_by_internal, query_attr, gt, seeds, mode);

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb;
    delete[] xq;
    return 0;
}
