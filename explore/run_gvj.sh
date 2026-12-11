#!/usr/bin/env bash
# GVJ (explore/gvj.h) vs combo, AMST step-3, batched exact and VBASE, equality
# filter (VecBench). One process per dataset & probe set, best of 3 reps,
# nothing else running. Sweep variable: ef for graph methods, nprobe for GVJ.
set -u
cd "$(dirname "$0")/.."
BIN=./explore/explore_join9
OUT=plots/explore_gvj; mkdir -p "$OUT"
run() {  # $1 log  $2 dir  $3 tag  $4 methods  [env...]
  local log="$OUT/$1"
  if [ -s "$log" ] && grep -q '^\[.*Done' "$log"; then echo "[skip] $1"; return; fi
  echo "##### $1  $(date +%T)"
  env "${@:5}" EX_FILTER=eq EX_REPS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $BIN "$2" 100 "$3" "$4" > "$log" 2>&1
  echo "   rows=$(grep -c '^PLOT,' "$log")  done=$(grep -c 'Done' "$log")"
}
for ds in sift glove gist; do
  run "s_${ds}.log" /home/zjc/theta/dataset/vb_$ds/subset "s_$ds" \
      "combo,combo_amst_step3,jp_t300000,gvj,gvjL" EX_EFS=256,1024
done
for ds in sift glove gist; do
  run "q_${ds}.log" /home/zjc/theta/dataset/vb_$ds "q_$ds" \
      "combo,combo_amst_step3,jp_t300000,gvj,gvjL,vbase"
done
echo "ALL DONE $(date +%T)"
