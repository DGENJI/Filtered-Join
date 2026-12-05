# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

add_executable(demo_imi_flat EXCLUDE_FROM_ALL demo_imi_flat.cpp)
target_link_libraries(demo_imi_flat PRIVATE faiss)

add_executable(demo_imi_pq EXCLUDE_FROM_ALL demo_imi_pq.cpp)
target_link_libraries(demo_imi_pq PRIVATE faiss)

add_executable(demo_ivfpq_indexing EXCLUDE_FROM_ALL demo_ivfpq_indexing.cpp)
target_link_libraries(demo_ivfpq_indexing PRIVATE faiss)

add_executable(demo_nndescent EXCLUDE_FROM_ALL demo_nndescent.cpp)
target_link_libraries(demo_nndescent PRIVATE faiss)

add_executable(demo_sift1M EXCLUDE_FROM_ALL demo_sift1M.cpp)
target_link_libraries(demo_sift1M PRIVATE faiss)

add_executable(demo_weighted_kmeans EXCLUDE_FROM_ALL demo_weighted_kmeans.cpp)
target_link_libraries(demo_weighted_kmeans PRIVATE faiss)

add_executable(demo_residual_quantizer EXCLUDE_FROM_ALL demo_residual_quantizer.cpp)
target_link_libraries(demo_residual_quantizer PRIVATE faiss)

# add_executable(demo_new_test EXCLUDE_FROM_ALL demo_new_test.cpp)
# target_link_libraries(demo_new_test PRIVATE faiss)

# add_executable(demo_test_search EXCLUDE_FROM_ALL demo_test_search.cpp)
# target_link_libraries(demo_test_search PRIVATE faiss)

# add_executable(demo_test_search_small EXCLUDE_FROM_ALL demo_test_search_small.cpp)
# target_link_libraries(demo_test_search_small PRIVATE faiss)

# add_executable(demo_test_hybrid_small EXCLUDE_FROM_ALL demo_test_hybrid_small.cpp)
# target_link_libraries(demo_test_hybrid_small PRIVATE faiss)

# add_executable(demo_test_hybrid_large EXCLUDE_FROM_ALL demo_test_hybrid_large.cpp)
# target_link_libraries(demo_test_hybrid_large PRIVATE faiss)

# add_executable(make_indices EXCLUDE_FROM_ALL make_indices.cpp)
# target_link_libraries(make_indices PRIVATE faiss)

# add_executable(make_sift_indices EXCLUDE_FROM_ALL make_sift_indices.cpp)
# target_link_libraries(make_sift_indices PRIVATE faiss)

# add_executable(benchmark EXCLUDE_FROM_ALL benchmark.cpp)
# target_link_libraries(benchmark PRIVATE faiss)

add_executable(utils EXCLUDE_FROM_ALL utils.cpp)
target_link_libraries(utils PRIVATE faiss)

# add_executable(correlation EXCLUDE_FROM_ALL correlation.cpp)
# target_link_libraries(correlation PRIVATE faiss)


# add_executable(check_queries EXCLUDE_FROM_ALL check_queries.cpp)
# target_link_libraries(check_queries PRIVATE faiss)

# add_executable(trace_query EXCLUDE_FROM_ALL trace_query.cpp)
# target_link_libraries(trace_query PRIVATE faiss)

# add_executable(make_debug_index EXCLUDE_FROM_ALL make_debug_index.cpp)
# target_link_libraries(make_debug_index PRIVATE faiss)

# add_executable(print_edges EXCLUDE_FROM_ALL print_edges.cpp)
# target_link_libraries(print_edges PRIVATE faiss)

# add_executable(profile_query EXCLUDE_FROM_ALL profile_query.cpp)
# target_link_libraries(profile_query PRIVATE faiss)

# add_executable(prefilter EXCLUDE_FROM_ALL prefilter.cpp)
# target_link_libraries(prefilter PRIVATE faiss)

# add_executable(make_tripclick_indices EXCLUDE_FROM_ALL make_tripclick_indices.cpp)
# target_link_libraries(make_tripclick_indices PRIVATE faiss)

# add_executable(test_tripclick_indices EXCLUDE_FROM_ALL test_tripclick_indices.cpp)
# target_link_libraries(test_tripclick_indices PRIVATE faiss)


# add_executable(trace_tripclick_query EXCLUDE_FROM_ALL trace_tripclick_query.cpp)
# target_link_libraries(trace_tripclick_query PRIVATE faiss)

# add_executable(test_tripclick_dates EXCLUDE_FROM_ALL test_tripclick_dates.cpp)
# target_link_libraries(test_tripclick_dates PRIVATE faiss)

# add_executable(make_tripclick_dates_indices EXCLUDE_FROM_ALL make_tripclick_dates_indices.cpp)
# target_link_libraries(make_tripclick_dates_indices PRIVATE faiss)


# add_executable(make_tripclick_oracle_indices EXCLUDE_FROM_ALL make_tripclick_oracle_indices.cpp)
# target_link_libraries(make_tripclick_oracle_indices PRIVATE faiss)


# add_executable(make_laion_indices EXCLUDE_FROM_ALL make_laion_indices.cpp)
# target_link_libraries(make_laion_indices PRIVATE faiss)

# add_executable(test_laion_indices EXCLUDE_FROM_ALL test_laion_indices.cpp)
# target_link_libraries(test_laion_indices PRIVATE faiss)

# add_executable(test_laion_arb_pred EXCLUDE_FROM_ALL test_laion_arb_pred.cpp)
# target_link_libraries(test_laion_arb_pred PRIVATE faiss)

add_executable(test_acorn EXCLUDE_FROM_ALL test_acorn.cpp)
target_link_libraries(test_acorn PRIVATE faiss)

# faiss-native comparison of ACORN-1 vs HNSW for filtered search
find_package(OpenMP REQUIRED)
add_executable(test_faiss EXCLUDE_FROM_ALL test_faiss.cpp)
target_link_libraries(test_faiss PRIVATE faiss OpenMP::OpenMP_CXX)

# Header-only hnswlib demos (single-threaded; no OpenMP). They share
# bench_utils.h and hybrid_hnsw.h and only need ${PROJECT_SOURCE_DIR} on the
# include path so that "hnswlib/hnswlib.h" resolves.
add_executable(baseline_hnswbuild EXCLUDE_FROM_ALL baseline_hnswbuild.cpp)
target_include_directories(baseline_hnswbuild PRIVATE ${PROJECT_SOURCE_DIR})

add_executable(two-hop EXCLUDE_FROM_ALL two-hop.cpp)
target_include_directories(two-hop PRIVATE ${PROJECT_SOURCE_DIR})

add_executable(reuse EXCLUDE_FROM_ALL reuse.cpp)
target_include_directories(reuse PRIVATE ${PROJECT_SOURCE_DIR})

# SimJoin: approximate epsilon-similarity join (SIGMOD '25) on hnswlib HNSW.
# OpenMP is linked ONLY so the brute-force ground truth can be computed in
# parallel; every timed join stays strictly single-threaded (see simjoin.cpp).
add_executable(simjoin EXCLUDE_FROM_ALL simjoin.cpp)
target_include_directories(simjoin PRIVATE ${PROJECT_SOURCE_DIR})
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(simjoin PRIVATE OpenMP::OpenMP_CXX)
endif()

# SimJoin driven by an approximate MST built during HNSW construction
# (mst_construct.h). Header-only like simjoin; hnswlib is not modified.
add_executable(simjoin_mst EXCLUDE_FROM_ALL simjoin_mst.cpp)
target_include_directories(simjoin_mst PRIVATE ${PROJECT_SOURCE_DIR})
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(simjoin_mst PRIVATE OpenMP::OpenMP_CXX)
endif()

# Builds every reusable artefact once (graphs + window orders); nothing timed.
add_executable(prebuild EXCLUDE_FROM_ALL prebuild.cpp)
target_include_directories(prebuild PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(prebuild PRIVATE faiss)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(prebuild PRIVATE OpenMP::OpenMP_CXX)
endif()

# VecBench's own equal-filter workload: six methods on one HNSW graph.
add_executable(vecbench_join EXCLUDE_FROM_ALL vecbench_join.cpp)
target_include_directories(vecbench_join PRIVATE ${PROJECT_SOURCE_DIR})
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(vecbench_join PRIVATE OpenMP::OpenMP_CXX)
endif()

# Attribute-aware Kruskal window orders: builds + caches a whole theta sweep
# and reports how far each tree moves from the theta = 0 (plain Kruskal) tree.
# hnswlib-only, so no faiss link is needed.
add_executable(akruskal_prebuild EXCLUDE_FROM_ALL akruskal_prebuild.cpp)
target_include_directories(akruskal_prebuild PRIVATE ${PROJECT_SOURCE_DIR})
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(akruskal_prebuild PRIVATE OpenMP::OpenMP_CXX)
endif()

# The approximate MST window order applied to an ACORN-gamma graph.
add_executable(simjoin_acorn_mst EXCLUDE_FROM_ALL simjoin_acorn_mst.cpp)
target_include_directories(simjoin_acorn_mst PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(simjoin_acorn_mst PRIVATE faiss)
if(OpenMP_CXX_FOUND)
  target_link_libraries(simjoin_acorn_mst PRIVATE OpenMP::OpenMP_CXX)
endif()

# ACORN-gamma baseline for the same study. Unlike the simjoin demos this one
# links faiss: it uses the REAL faiss::IndexACORNFlat, because ACORN-gamma's
# claim is about its graph, not just its search, so porting it would defeat the
# purpose of having it as a reference baseline.
add_executable(acorn_gamma EXCLUDE_FROM_ALL acorn_gamma.cpp)
target_include_directories(acorn_gamma PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(acorn_gamma PRIVATE faiss)
if(OpenMP_CXX_FOUND)
  target_link_libraries(acorn_gamma PRIVATE OpenMP::OpenMP_CXX)
endif()
