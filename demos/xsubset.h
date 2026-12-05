/*
 * xsubset.h -- which rows of the source matrix make up X, shared by every
 * binary in the pipeline.
 *
 * prebuild, akruskal_prebuild and simjoin_acorn_mst each build X independently.
 * If they disagreed by even one row, the cached window orders would describe a
 * different point set than the driver joins, and every reuse number would be
 * quietly wrong. So the choice lives here, in one function, and all three call
 * it.
 *
 *   default            even stride, r = i * nx_full / nx   (what SIFT used)
 *   SIMJOIN_XRANDOM=1  a uniform random subset without replacement, seeded by
 *                      SIMJOIN_XSEED (default 12345) and returned in ascending
 *                      row order so the result depends on the seed alone.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace xsub {

inline bool random_mode() {
    const char* r = getenv("SIMJOIN_XRANDOM");
    return r && atoi(r) != 0;
}

inline uint64_t seed() {
    const char* s = getenv("SIMJOIN_XSEED");
    return s && *s ? strtoull(s, nullptr, 10) : 12345ULL;
}

// The source rows that form X. nx <= nx_full.
inline std::vector<size_t> rows(size_t nx_full, size_t nx) {
    std::vector<size_t> out(nx);
    if (nx >= nx_full) {
        std::iota(out.begin(), out.end(), (size_t)0);
        return out;
    }
    if (!random_mode()) {
        for (size_t i = 0; i < nx; i++) out[i] = i * nx_full / nx;
        return out;
    }
    // Partial Fisher-Yates: exact sampling without replacement, and only nx
    // draws regardless of nx_full.
    std::vector<size_t> all(nx_full);
    std::iota(all.begin(), all.end(), (size_t)0);
    std::mt19937_64 g(seed());
    for (size_t i = 0; i < nx; i++) {
        std::uniform_int_distribution<size_t> pick(i, nx_full - 1);
        std::swap(all[i], all[pick(g)]);
        out[i] = all[i];
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace xsub
