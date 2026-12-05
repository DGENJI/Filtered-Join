/*
 * baseline_hnswbuild.cpp -- build a baseline HNSW index over the SIFT1M base
 * vectors using the header-only hnswlib implementation (single-threaded).
 *
 * The reusable core (vector IO + index construction) lives in bench_utils.h, so
 * this file is just a thin command-line driver around bench::build_index().
 *
 * Usage:
 *   baseline_hnswbuild [base_fvecs] [M] [efConstruction] [output_index]
 */

#include <cstdio>
#include <cstdlib>
#include <string>

#include "bench_utils.h"

int main(int argc, char* argv[]) {
    const char* base_fname = "/home/zjc/theta/dataset/sift/sift_base.fvecs";
    size_t M = 32;
    size_t efConstruction = 40;
    std::string index_fname;

    if (argc > 1)
        base_fname = argv[1];
    if (argc > 2)
        M = strtoul(argv[2], nullptr, 10);
    if (argc > 3)
        efConstruction = strtoul(argv[3], nullptr, 10);
    index_fname = (argc > 4) ? argv[4]
                             : "hnswlib_sift_M" + std::to_string(M) + "_efc" +
                                     std::to_string(efConstruction) + ".bin";

    double t0 = bench::elapsed();

    size_t d, nb;
    float* xb = bench::fvecs_read(base_fname, &d, &nb);
    printf("[%.3f s] Loaded %zu vectors of dim %zu from %s\n",
           bench::elapsed() - t0, nb, d, base_fname);

    printf("[%.3f s] Building HNSW (M=%zu, efC=%zu, single-threaded)\n",
           bench::elapsed() - t0, M, efConstruction);
    auto h = bench::build_index(xb, nb, d, M, efConstruction);
    printf("[%.3f s] Index built\n", bench::elapsed() - t0);

    h->index.saveIndex(index_fname);
    printf("[%.3f s] Saved index to %s\n", bench::elapsed() - t0,
           index_fname.c_str());

    delete[] xb;
    return 0;
}
