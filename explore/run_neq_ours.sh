#!/usr/bin/env bash
# != filter: our seed rules and the baselines in ONE process per dataset, so the
# timings are comparable (the earlier split runs differed by up to ~1.4x in speed).
set -u
cd "$(dirname "$0")/.."
BIN=./explore/explore_join7
OUT=plots/explore_neq2; mkdir -p "$OUT"
M="fresh_beam,sj_beam,combo_beam,step3_beam,amst_combo_beam,amst3_beam,vbase,bexact"
run() {
  local log="$OUT/$1"
  if [ -s "$log" ] && grep -q '^\[.*Done' "$log"; then echo "[skip] $1"; return; fi
  echo "##### $1  $(date +%T)"
  env "${@:5}" EX_FILTER=neq OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $BIN "$2" 100 "$3" "$4" > "$log" 2>&1
  echo "   rows=$(grep -c '^PLOT,' "$log")  done=$(grep -c 'Done' "$log")"
}
for ds in sift glove gist; do
  run "s_${ds}.log" /home/zjc/theta/dataset/vb_$ds/subset "s_$ds" "$M" EX_REPS=3 EX_EFS=100,256,1024
done
for ds in sift glove gist; do
  run "q_${ds}.log" /home/zjc/theta/dataset/vb_$ds "q_$ds" "$M" EX_REPS=3
done
echo "ALL DONE $(date +%T)"
