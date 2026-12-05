#!/usr/bin/env bash
# ============================================================================
#  EXPERIMENT 2 of 2 -- SIFT x SIFT       (X = the WHOLE 1M base: a true self-join)
#  Companion: ./run_query_join.sh         (X = the 10k query set)
#  They are kept apart because they are effectively different datasets, and
#  because the self-join is ~100x the work. Separate output folders.
# ============================================================================
#      ./run_self_join.sh
#
# RECORDS, for 9 methods x 8 selectivities x k in {10,100}:
#   recall, latency (search-only and with the window order charged in),
#   DISTANCE COMPUTATIONS per probe, index build time, index space
#
#   methods                            graph        filter        order
#   ---------------------------------  -----------  ------------  ---------
#   hnsw_post / kruskal_ / mst_        plain HNSW   post-filter   -/Kruskal/AMST
#   acorn1 / kruskal_ / mst_           plain HNSW   two-hop       -/Kruskal/AMST
#   acorn_gamma / kruskal_ / mst_      ACORN-gamma  two-hop       -/Kruskal/AMST
#
# Everything reusable is built ONCE by the prebuild step below and shared by
# every config: the HNSW graph (M and efC are fixed), the ACORN-gamma graphs
# (one per distinct gamma -- ACORN's construction never reads the attributes),
# the Kruskal order (label-agnostic, so one serves all selectivities), and all
# eight AMST orders (one construction pass, since the candidate list a point
# sees does not depend on the labels).
#
# OUTPUT -> plots/acorn_mst/query_join/
#   <case>_k<k>_c<nclass>.log
#   all_plots.csv   PLOT,<tag>,<method>,<ef>,<recall>,<ms_per_point>   (order charged in)
#   join_only.csv   PLOTJ,...                                          (search only)
#   dist_counts.csv DIST,<tag>,<method>,<ef>,<recall>,<distances_per_probe>
#   index_cost.csv  INDEX/METHOD,...,<build_s>,<graph_bytes>,<total_bytes>
#   mst_quality.csv MSTQ,<case>,<nclass>,<delta>,<same_label_frac>,<order_build_s>
#
# COST. This is the real thing: 1,000,000 probes, not a subsample. Measured at
# ~46 ms/probe (k=10) and ~73 ms/probe (k=100) across all nine methods and their
# full ef grids, that is ~13 h and ~20 h PER SELECTIVITY, i.e. about 11 days for
# the full 8 x 2 sweep. Trim before launching if that is too long -- e.g. one k,
# or fewer selectivities:
#     KS=10 ./run_self_join.sh
#     NCLASSES="2 20 200 1000" ./run_self_join.sh
#
# Resumable (a log ending in "Done" is skipped). Run detached -- this one will
# certainly outlive a terminal:
#     nohup ./run_self_join.sh > sj.out 2>&1 & disown
# Keep the machine otherwise idle: these are single-threaded latency numbers.
# ============================================================================
set -u
cd "$(dirname "$0")"
BIN=./build/demos/simjoin_acorn_mst
PRE=./build/demos/prebuild
OUT=plots/acorn_mst/self_join
SELF=1
XCAP=0          # 0 = the whole base; a true 1M x 1M self-join
NQ=1000; M=32; EFC=200
KS=${KS:-"10 100"}
NCLASSES=${NCLASSES:-"2 5 10 20 100 200 500 1000"}
# ---------------------------------------------------------------------------
#  efSearch GRIDS -- EDIT HERE
# ---------------------------------------------------------------------------
#  Comma-separated, no spaces. Leave a value empty ("") to fall back to the
#  binary's built-in default. Each can also be overridden from the command line
#  without editing this file, e.g.:
#       EFS_POST_K10=64,256,1024 EFS_TWOHOP_K10=32,128,512 ./run_self_join.sh
#
#  post-filtering needs ~k/selectivity candidates before it can return k
#  passers, so its grid is the one that has to reach high; the two-hop families
#  have no such requirement and stay small. Separate grids per k because the
#  useful range scales with k.
EFS_POST_K10=${EFS_POST_K10:-"30,50,100,200,300,500,800,1000"}
EFS_POST_K100=${EFS_POST_K100:-"200,400,800,1000,1300,1500,1800,2000"}

#  the two in-walk-filter families (plain-HNSW two-hop, and ACORN-gamma).
#  These are k-AWARE, like the post grids: every value must be >= k, because a
#  beam narrower than k cannot hold k results and such a point measures the beam
#  width rather than the method. 8 points each, matching the post grids -- the
#  earlier 4-point grid left the two-hop curves far coarser than post's.
EFS_TWOHOP_K10=${EFS_TWOHOP_K10:-"16,26,43,71,116,190,312,512"}
EFS_TWOHOP_K100=${EFS_TWOHOP_K100:-"100,126,159,201,254,321,405,512"}
# ---------------------------------------------------------------------------

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}   # prebuild + ground truth only;
                                                # every timed search is 1 thread
mkdir -p "$OUT"
if [ ! -x "$BIN" ] || [ ! -x "$PRE" ]; then
  cmake -B build >/dev/null && make -C build prebuild simjoin_acorn_mst || exit 1
fi

echo "=== prebuild (graphs + window orders; nothing here is timed) ==="
$PRE $SELF $M $EFC $XCAP || exit 1

echo
echo "=== sweep: 8 selectivities x k in $KS, 9 methods ==="
for k in $KS; do
for nclass in $NCLASSES; do
  log="$OUT/self_k${k}_c${nclass}.log"
  if [ -s "$log" ] && grep -q "^\[.*Done" "$log"; then
    echo "[skip] k=$k nclass=$nclass"; continue
  fi
  sel=$(awk "BEGIN{printf \"%g\", 100/$nclass}")
  printf '\n===== SIFT x SIFT  k=%s  nclass=%s (sel %s%%)  %s =====\n' \
      "$k" "$nclass" "$sel" "$(date +%H:%M:%S)"
  st=$(date +%s)
  if [ "$k" = "10" ]; then EFP="$EFS_POST_K10"; EFT="$EFS_TWOHOP_K10"
  else                     EFP="$EFS_POST_K100"; EFT="$EFS_TWOHOP_K100"; fi
  SIMJOIN_EFS_POST="$EFP" \
  SIMJOIN_EFS_ACORN1="${EFS_ACORN1:-$EFT}" \
  SIMJOIN_EFS_ACORNG="${EFS_ACORNG:-$EFT}" \
  $BIN $NQ $M $k $SELF $nclass $XCAP $EFC 2>&1 \
    | tee "$log" | grep --line-buffered -E '^\[|^  [A-Za-z]|^===|^---' || true
  printf -- '----- done in %s s (%s rows) -----\n' \
      "$(( $(date +%s) - st ))" "$(grep -c '^PLOT,' "$log")"
done
done

# Merge ONLY the configs that finished. A log from an interrupted run holds a
# partial ef grid; globbing *.log would silently fold that half-curve into the
# CSVs and there would be nothing in the data to reveal it.
DONE=""
for f in "$OUT"/*.log; do
  [ -e "$f" ] || continue
  grep -q '^\[.*Done' "$f" && DONE="$DONE $f"
done
if [ -z "$DONE" ]; then
  echo "no completed configs to merge"
else
  grep -h '^PLOT,'            $DONE | sort > "$OUT/all_plots.csv"
  grep -h '^PLOTJ,'           $DONE | sort > "$OUT/join_only.csv"
  grep -h '^DIST,'            $DONE | sort > "$OUT/dist_counts.csv"
  grep -hE '^INDEX,|^METHOD,' $DONE | sort > "$OUT/index_cost.csv"
  grep -h '^MSTQ,'            $DONE | sort > "$OUT/mst_quality.csv"
  echo "merged $(echo $DONE | wc -w) completed configs"
fi
echo
echo "=== SIFT x SIFT DONE -> $OUT ==="
wc -l "$OUT"/*.csv
