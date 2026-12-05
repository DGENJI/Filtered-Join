#!/usr/bin/env bash
# Filtered k-similarity join sweep: SimJoin reuse vs. its two selection-based
# baselines, over both join cases, both k, and three filter selectivities.
#
#   methods   hnsw_post / simjoin_post      (post-filtering)
#             acorn     / simjoin_acorn     (ACORN two-hop in-search filter)
#   cases     join = X is the whole 10k SIFT query set, Y = the whole 1M base
#             self = X is a 50k even-stride probe set over the SAME 1M base
#   k         10, 100          selectivity  20% / 10% / 5%  (attr_5/10/20, class 1)
#
# Y is ALWAYS the whole 1M base -- the data is never split. The self-join caps
# |X| at 50k only to bound the probe count (1M x 1M with ACORN at k=100 is a
# ~day of single-threaded work per ef point); the stride spans the whole base.
#
# Every config is one single-threaded process; the 12 configs run concurrently.
# Within a process the four methods are interleaved ef-by-ef, and each baseline
# runs immediately before its SimJoin counterpart, so a compared pair always sees
# the same machine conditions. Recall is deterministic (hnswlib fixed seed).
#
#   ./run_simjoin_filtered.sh [outdir]
set -u
cd "$(dirname "$0")/.."
BIN=./build/demos/simjoin
OUT=${1:-plots/filtered_join/logs}
mkdir -p "$OUT"

NQ_EVAL=1000
M=32
FILTER_C=1
# The sweep must not be timed against anyone else's ground-truth computation: a
# first pass measured post-filtering as FASTER at ef=128 than at ef=256 purely
# because the cheap configs reached their first ef points while the expensive
# ones were still brute-forcing GT on 4 OpenMP threads each. So GT is computed
# in a prepass below and cached on disk; the timed sweep then runs with
# OMP_NUM_THREADS=1 and every process doing nothing but single-threaded search.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

# ef grids, sized from a 1M pilot so each curve spans recall ~0.4 -> ~0.999.
# Post-filtering needs ~k/selectivity candidates before it can return k passers,
# so it runs an order of magnitude wider than ACORN at the same k.
efs_post()  { [ "$1" -eq 10 ] && echo "128,256,512,1024,2048" || echo "512,1024,2048,4096,8192"; }
efs_acorn() { [ "$1" -eq 10 ] && echo "32,64,128,256,512"     || echo "128,256,512,1024,2048"; }

configs() {  # case self xcap k nclass sel
  for case in join self; do
    if [ "$case" = self ]; then self=1; xcap=50000; else self=0; xcap=0; fi
    for k in 10 100; do
      for nclass in 5 10 20; do
        echo "$case $self $xcap $k $nclass $((100 / nclass))"
      done
    done
  done
}

# --- prepass: brute-force ground truth, cached to dataset/sift/gt_cache/ ------
echo "== GT prepass (cached; skipped when the files already exist) =="
GT_DIR=/home/zjc/theta/dataset/sift/gt_cache
while read -r case self xcap k nclass sel; do
  nx=$([ "$case" = self ] && echo "$xcap" || echo 10000)
  gt="$GT_DIR/filt_${case}_nx${nx}_ny1000000_C${nclass}c${FILTER_C}_k${k}_nq${NQ_EVAL}.ivecs"
  if [ -s "$gt" ]; then
    echo "  GT cached:  $case k=$k sel=${sel}%"
    continue
  fi
  SIMJOIN_GT_ONLY=1 $BIN 0 0 128 $NQ_EVAL $M $k $FILTER_C $self $nclass $xcap \
    > "$OUT/gt_${case}_k${k}_sel${sel}.log" 2>&1
  echo "  GT computed: $case k=$k sel=${sel}%"
done < <(configs)

# --- timed sweep: single-threaded, no OpenMP, all 12 configs concurrently -----
export OMP_NUM_THREADS=1
echo "== timed sweep =="
while read -r case self xcap k nclass sel; do
  log="$OUT/${case}_k${k}_sel${sel}.log"
  SIMJOIN_EFS_POST=$(efs_post $k) SIMJOIN_EFS_ACORN=$(efs_acorn $k) \
    $BIN 0 0 0 $NQ_EVAL $M $k $FILTER_C $self $nclass $xcap > "$log" 2>&1 &
  echo "launched $case k=$k sel=${sel}% -> $log (pid $!)"
done < <(configs)
wait
echo "ALL DONE"
# Only this sweep's own config logs -- the |X|-density and serial-verification
# runs live in $OUT/xdensity/ and $OUT/verify/ and use the same PLOT tags at
# different |X|, so merging them in would silently corrupt the CSV.
grep -h '^PLOT' "$OUT"/{join,self}_k*_sel*.log | sort > "$OUT/all_plots.csv"
echo "merged $(wc -l < "$OUT/all_plots.csv") PLOT rows -> $OUT/all_plots.csv"
