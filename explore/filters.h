/*
 * filters.h -- the join predicate, defined in ONE place.
 *
 * A filter is a type with
 *     static constexpr const char* name;          // EX_FILTER=<name>, cache keys
 *     static bool pass(int x_attr, int y_attr);   // may base row y join probe x?
 *
 * That function is the only definition of the filter. explore_join derives
 * everything else from it:
 *   - the graph-search predicate      keep(id) = pass(x.attr, internal_attr[id])
 *   - ground truth                   exact top-k over { y : pass(x.attr, y.attr) }
 *   - the exact scans / batched exact join, VBASE, seed bridging, diagnostics
 *   - each probe's passing set and its size (selectivity), which decides
 *     whether an exact-scan plan applies -- it is never assumed that the
 *     passing set is a label class.
 * Probes with equal attributes therefore always have identical passing sets,
 * whatever the filter.
 *
 * To add a filter: define a struct below and add it to EX_FILTER_LIST.
 * The filter is a compile-time type, so pass() inlines into the search loops
 * and costs exactly what the hard-coded comparison did.
 */
#pragma once

namespace flt {

// y.attr == x.attr  (decomposes into one unfiltered sub-join per label)
struct Eq {
    static constexpr const char* name = "eq";
    static bool pass(int x, int y) { return y == x; }
};

// y.attr != x.attr  (does not decompose: each probe passes almost the base)
struct Neq {
    static constexpr const char* name = "neq";
    static bool pass(int x, int y) { return y != x; }
};

// X(FilterType) for every filter selectable with EX_FILTER
#define EX_FILTER_LIST(X) X(flt::Eq) X(flt::Neq)

} // namespace flt
