/*
 * two-hop.cpp -- driver comparing hnswlib's built-in one-hop filtered search
 * against the ACORN-style two-hop filtered search (single-threaded).
 *
 * The search methods live in hybrid_hnsw.h (hybrid::searchBaseLayer's TWO_HOP
 * mode); the shared IO / index-build / evaluation helpers live in bench_utils.h.
 * The core experiment logic is in run_scenario() / evaluate_attr5() so it can be
 * reused from other files; main() just loads data, builds the index, and calls.
 *
 * Evaluation uses the dataset's *given* attributes: attr_5 (one attribute value
 * in {1..5} per base/query vector, ~20% selectivity for the EQUAL predicate)
 * together with the provided exact ground truth. attr_5 only offers ~20%
 * selectivity, so to probe a different selectivity we also run a synthetic EQUAL
 * predicate (equiprobable classes; selectivity = 1/#classes) with exact
 * brute-force ground truth. efSearch is swept to trace each method's recall/QPS.
 *
 * Background: when a predicate filters out most of the dataset, plain HNSW
 * base-layer search stalls because the surviving points are not directly
 * connected. Two-hop search (faiss::IndexACORNFlat,
 * hybrid_search_from_candidates) also scans neighbors-of-neighbors, bridging
 * through filtered-out nodes while only keeping filter-passing ones.
 *
 * Usage: two-hop [efSearch] [nq] [synthetic_selectivity_percent]
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "bench_utils.h"
#include "hybrid_hnsw.h"

// hnswlib filter for the built-in one-hop search. Operates on external labels.
class EqualAttrFilter : public hnswlib::BaseFilterFunctor {
 public:
    EqualAttrFilter(const std::vector<int>& label_attr, int wanted)
            : label_attr_(label_attr), wanted_(wanted) {}
    bool operator()(hnswlib::labeltype label) override {
        return label_attr_[label] == wanted_;
    }

 private:
    const std::vector<int>& label_attr_;
    int wanted_;
};

// Run both methods (built-in one-hop vs two-hop) on one filtered workload and
// print recall@k and QPS for each.
void run_scenario(
        const char* name,
        const char* tag,  // short scenario id for machine-readable PLOT lines
        hnswlib::HierarchicalNSW<float>& index,
        const float* xq,
        size_t d,
        size_t nq,
        size_t k,
        size_t ef,
        const std::vector<int>& label_attr,     // attribute by external label
        const std::vector<int>& internal_attr,  // attribute by internal id
        const std::vector<int>& q_wanted,        // wanted attribute by query
        const std::vector<std::vector<int>>& gt) {
    auto make_keep = [&](size_t qi) {
        int wanted = q_wanted[qi];
        return [&internal_attr, wanted](unsigned int internal) {
            return internal_attr[internal] == wanted;
        };
    };
    // Reference: hnswlib's built-in filtered search. It is UNBOUNDED -- it keeps
    // expanding until it has ef *passing results*, so at low selectivity it goes
    // nearly exhaustive (high recall, high latency). Not a fair peer of two-hop.
    index.setEf(ef);
    auto a_unb = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        EqualAttrFilter filt(label_attr, q_wanted[qi]);
        return index.searchKnn(xq + qi * d, k, &filt);
    });
    // Fair one-hop: same MinimaxHeap + count_below budget as two-hop, one hop.
    auto a_fair = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        return hybrid::searchKnnHybrid(index, xq + qi * d, k, ef, make_keep(qi),
                                       hybrid::SearchMode::ONE_HOP);
    });
    auto b = bench::evaluate_search(nq, k, gt, [&](size_t qi) {
        return hybrid::searchKnnHybrid(index, xq + qi * d, k, ef, make_keep(qi),
                                       hybrid::SearchMode::TWO_HOP);
    });

    printf("\n=== %s (k=%zu, efSearch=%zu, %zu queries) ===\n", name, k, ef, nq);
    printf("  %-34s recall = %.4f   QPS = %.1f\n",
           "one-hop UNBOUNDED (hnswlib builtin)", a_unb.first, a_unb.second);
    printf("  %-34s recall = %.4f   QPS = %.1f\n",
           "one-hop bounded (fair peer)", a_fair.first, a_fair.second);
    printf("  %-34s recall = %.4f   QPS = %.1f\n",
           "two-hop (ACORN)", b.first, b.second);
    // PLOT the *fair* comparison (both bounded by the same ef budget).
    printf("PLOT,%s,one-hop,%zu,%.4f,%.5f\n", tag, ef, a_fair.first,
           1000.0 / a_fair.second);
    printf("PLOT,%s,two-hop,%zu,%.4f,%.5f\n", tag, ef, b.first, 1000.0 / b.second);
}

// Evaluate both methods on the given attr_5 EQUAL predicate (~20% selectivity)
// using the provided ground-truth file, sweeping efSearch (kept >= k).
void evaluate_attr5(
        hnswlib::HierarchicalNSW<float>& index,
        const float* xq,
        size_t d,
        size_t nq,
        size_t k,
        size_t ef_base,
        const std::vector<int>& base_attr,
        const std::vector<int>& query_attr,
        const char* gt_file) {
    std::vector<std::vector<int>> gt = bench::ivecs_read_matrix(gt_file);
    std::vector<int> internal = bench::to_internal_attr(index, base_attr);
    (void)ef_base;  // sweep ef = 40..400 step 40 for the recall/latency plot
    for (size_t ef = 40; ef <= 400; ef += 40)
        run_scenario("attr_5 EQUAL filter (given attributes, ~20% sel, file GT)",
                     "attr5_20pct", index, xq, d, nq, k, ef, base_attr, internal,
                     query_attr, gt);
}

// Evaluate both methods on a synthetic EQUAL predicate with a target selectivity
// (equiprobable classes; selectivity = 1/#classes), using exact brute-force
// ground truth. Used to probe selectivities attr_5 cannot express (e.g. 10%).
void evaluate_synthetic(
        hnswlib::HierarchicalNSW<float>& index,
        const float* xb,
        size_t nb,
        const float* xq,
        size_t d,
        size_t nq,
        size_t k,
        size_t ef_base,
        double selectivity_pct) {
    int groups = std::max(1, (int)std::lround(100.0 / selectivity_pct));
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(0, groups - 1);
    std::vector<int> label_attr(nb);
    for (size_t i = 0; i < nb; i++)
        label_attr[i] = dist(rng);
    std::vector<int> q_wanted(nq);
    for (size_t i = 0; i < nq; i++)
        q_wanted[i] = dist(rng);

    std::vector<std::vector<int>> gt =
            bench::brute_force_filtered_gt(xb, nb, xq, d, nq, k, label_attr, q_wanted);
    std::vector<int> internal = bench::to_internal_attr(index, label_attr);

    char title[160], tag[32];
    snprintf(tag, sizeof(tag), "synth_%.0fpct", 100.0 / groups);
    (void)ef_base;  // sweep ef = 40..400 step 40 for the recall/latency plot
    for (size_t ef = 40; ef <= 400; ef += 40) {
        snprintf(title, sizeof(title),
                 "synthetic EQUAL filter, ~%.1f%% selectivity (exact GT)",
                 100.0 / groups);
        run_scenario(title, tag, index, xq, d, nq, k, ef, label_attr, internal,
                     q_wanted, gt);
    }
}

int main(int argc, char* argv[]) {
    const char* base_dir = "/home/zjc/theta/dataset/sift";
    size_t M = 32, efConstruction = 40, k = 10, efSearch = 64, nq = 1000;
    double synthetic_sel_pct = 10.0;  // selectivity to probe beyond attr_5's ~20%
    if (argc > 1)
        efSearch = strtoul(argv[1], nullptr, 10);
    if (argc > 2)
        nq = strtoul(argv[2], nullptr, 10);
    if (argc > 3)
        synthetic_sel_pct = atof(argv[3]);
    if (argc > 4)  // M controls graph density: hnswlib level-0 has 2*M neighbors
        M = strtoul(argv[4], nullptr, 10);

    std::string base_f = std::string(base_dir) + "/sift_base.fvecs";
    std::string query_f = std::string(base_dir) + "/sift_query.fvecs";
    std::string battr_f = std::string(base_dir) + "/attr_5/sift_base_attr_5.ivecs";
    std::string qattr_f = std::string(base_dir) + "/attr_5/sift_query_attr_5.ivecs";
    std::string gt_f =
            std::string(base_dir) + "/attr_5/sift_groundtruth_attr_5_k10.ivecs";

    double t0 = bench::elapsed();
    size_t d, nb, dq, nq_total;
    float* xb = bench::fvecs_read(base_f.c_str(), &d, &nb);
    float* xq = bench::fvecs_read(query_f.c_str(), &dq, &nq_total);
    std::vector<int> base_attr = bench::read_attributes(battr_f.c_str());
    std::vector<int> query_attr = bench::read_attributes(qattr_f.c_str());
    if (nq > nq_total)
        nq = nq_total;
    printf("[%.3f s] base: %zu x %zu, queries: %zu (using %zu)\n",
           bench::elapsed() - t0, nb, d, nq_total, nq);

    auto h = bench::build_index(xb, nb, d, M, efConstruction);
    printf("[%.3f s] Index built (single-threaded), M=%zu, level-0 neighbors=%zu\n",
           bench::elapsed() - t0, M, 2 * M);

    evaluate_attr5(h->index, xq, d, nq, k, efSearch, base_attr, query_attr,
                   gt_f.c_str());
    evaluate_synthetic(h->index, xb, nb, xq, d, nq, k, efSearch, synthetic_sel_pct);

    printf("\n[%.3f s] Done\n", bench::elapsed() - t0);
    delete[] xb;
    delete[] xq;
    return 0;
}
