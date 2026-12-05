#!/usr/bin/env bash
# ACORN-gamma baseline sweep -- the 5th method of the filtered k-join study.
#
# ACORN-gamma cannot share the single hnswlib graph the other four methods use:
# its claim is about the GRAPH (denser upper levels, M_beta-compressed level 0,
# neighbour-of-neighbour pruning), so it gets its own faiss::IndexACORNFlat.
# gamma follows the paper's rule gamma ~ 1/selectivity (5 / 10 / 20), with
# M_beta = M = 32 -- the upstream ACORN README's own reference setting.
#
# PROTOCOL. These numbers are merged into the same all_plots.csv as the other
# four methods, so they must be measured the same way: 12 concurrent
# single-threaded search processes. Two things are therefore kept out of the
# timed phase entirely:
#   * the graph build -- cached to dataset/sift/acorn_cache/ by the prepass
#     below (three graphs serve all twelve configs), and
#   * the ground truth -- exact, index-independent, already cached by
#     run_simjoin_filtered.sh, so ACORN-gamma is scored against the same files.
# Verify afterwards with a serial re-run, as run_simjoin_filtered.sh's numbers
# were: recall must be reproduced exactly and the contention factor must match.
#
#   ./run_acorn_gamma.sh [outdir]
set -u
cd "$(dirname "$0")/.."
BIN=./build/demos/acorn_gamma
OUT=${1:-plots/filtered_join/logs}
mkdir -p "$OUT"

NQ_EVAL=1000
M=32
FILTER_C=1
M_BETA=32

configs() {  # case self xcap k nclass sel gamma
  for case in join self; do
    if [ "$case" = self ]; then self=1; xcap=50000; else self=0; xcap=0; fi
    for k in 10 100; do
      for nclass in 5 10 20; do
        echo "$case $self $xcap $k $nclass $((100 / nclass)) $nclass"
      done
    done
  done
}

# --- prepass: build the three graphs (gamma = 5, 10, 20), 32 threads, one at a
# time so no build ever overlaps another. Skipped when already cached.
echo "== ACORN-gamma index prepass =="
export OMP_NUM_THREADS=32
for g in 5 10 20; do
  idx="/home/zjc/theta/dataset/sift/acorn_cache/acorn_ny1000000_M${M}_g${g}_Mb${M_BETA}_C${g}.faissindex"
  if [ -s "$idx" ]; then echo "  cached:  gamma=$g"; continue; fi
  SIMJOIN_EFS=32 $BIN 0 $NQ_EVAL $M 10 $FILTER_C 0 $g 0 $g $M_BETA \
    > "$OUT/acorn_gamma_build_g${g}.log" 2>&1
  echo "  built:   gamma=$g"
done

# --- timed sweep: single-threaded, 12 concurrent, matching the simjoin sweep ---
export OMP_NUM_THREADS=1
echo "== timed sweep =="
while read -r case self xcap k nclass sel gamma; do
  log="$OUT/acorn_gamma_${case}_k${k}_sel${sel}.log"
  $BIN 0 $NQ_EVAL $M $k $FILTER_C $self $nclass $xcap $gamma $M_BETA \
    > "$log" 2>&1 &
  echo "launched $case k=$k sel=${sel}% gamma=$gamma -> $log (pid $!)"
done < <(configs)
wait
echo "ALL DONE"
grep -h '^PLOT' "$OUT"/acorn_gamma_{join,self}_k*_sel*.log | sort \
  > "$OUT/acorn_gamma_plots.csv"
echo "merged $(wc -l < "$OUT/acorn_gamma_plots.csv") rows -> $OUT/acorn_gamma_plots.csv"
