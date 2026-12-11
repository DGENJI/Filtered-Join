#!/usr/bin/env bash
# Wave 2: seed-count control, tau sweep, AMST-step3 graph path, batched join plan.
set -u
cd "$(dirname "$0")/.."
BIN=./explore/explore_join3
OUT=plots/explore_phase3; mkdir -p "$OUT"
MQ="kruskal,combo,combo_step3,combo_amst_step3,combo_anc6,combo_anc8,hyb_t50000,hyb_t100000,hyb_t300000,hybA3_t50000,hybA3_t100000,jp_t50000,jp_t100000,jp_t300000,jpA3_t50000,jpA3_t100000,vbase"
MS="kruskal,combo,combo_step3,combo_amst_step3,combo_anc6,combo_anc8,hyb_t50000,hyb_t100000,hyb_t300000,hybA3_t50000,hybA3_t100000,jp_t50000,jp_t100000,jp_t300000,jpA3_t50000,jpA3_t100000"
run() {  # $1 log  $2 dir  $3 tag  $4 methods  [env...]
  local log="$OUT/$1"
  if [ -s "$log" ] && grep -q '^\[.*Done' "$log"; then echo "[skip] $1"; return; fi
  echo "##### $1  $(date +%T)"
  env "${@:5}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $BIN "$2" 100 "$3" "$4" > "$log" 2>&1
  echo "   rows=$(grep -c '^PLOT,' "$log")  done=$(grep -c 'Done' "$log")"
}
for ds in sift glove gist; do
  run "q_${ds}.log"  /home/zjc/theta/dataset/vb_$ds         "q_$ds" "$MQ" EX_REPS=3
done
for ds in sift glove gist; do
  run "s_${ds}.log"  /home/zjc/theta/dataset/vb_$ds/subset  "s_$ds" "$MS" EX_REPS=1 EX_EFS=256,1024
done
echo "ALL DONE $(date +%T)"
