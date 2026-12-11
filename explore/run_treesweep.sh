#!/usr/bin/env bash
# Which window tree under a given filter? Kruskal vs attribute-aware Kruskal
# (theta), AMST (delta) and filter-aware Kruskal (theta); each tree with the
# SimJoin parent window and with step-3 seeds, BEAM search. One process per
# dataset, best of 3 reps, nothing else running.   Usage: run_treesweep.sh [eq|neq]
set -u
cd "$(dirname "$0")/.."
FILT=${1:-neq}
BIN=./explore/explore_join8
OUT=plots/explore_treesweep/$FILT; mkdir -p "$OUT"
for ds in sift glove gist; do
  log="$OUT/s_${ds}.log"
  if [ -s "$log" ] && grep -q '^\[.*Done' "$log"; then echo "[skip] $log"; continue; fi
  echo "##### $log  $(date +%T)"
  EX_FILTER=$FILT EX_REPS=3 EX_EFS=100,256,1024 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $BIN /home/zjc/theta/dataset/vb_$ds/subset 100 s_$ds "fresh_beam,treesweep" > "$log" 2>&1
  echo "   rows=$(grep -c '^PLOT,' "$log")  done=$(grep -c 'Done' "$log")"
done
echo "ALL DONE $(date +%T)"
