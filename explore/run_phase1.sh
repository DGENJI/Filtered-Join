#!/usr/bin/env bash
# Phase-1 study: nearest/farthest pre-expansion (A), filter-bridged seeds (B),
# step-ball parent selection on Kruskal and AMST (C). Sequential on purpose --
# latency numbers must never contend. Resumable: skips logs that end in Done.
set -u
cd "$(dirname "$0")/.."
OUT=plots/explore_phase1; mkdir -p "$OUT"
MS="kruskal,combo,preexpand,combo_near,preexp_near,combo_fb,combo_step2,combo_step3,combo_amst,combo_amst_step1,combo_amst_step2,combo_amst_step3"
run() {  # $1 log  $2 dir  $3 tag  $4 methods  [env...]
  local log="$OUT/$1"
  if [ -s "$log" ] && grep -q '^\[.*Done' "$log"; then echo "[skip] $1"; return; fi
  echo "##### $1  $(date +%T)"
  env "${@:5}" OMP_NUM_THREADS=1 ./explore/explore_join "$2" 100 "$3" "$4" > "$log" 2>&1
  echo "   rows=$(grep -c '^PLOT,' "$log")  done=$(grep -c 'Done' "$log")"
}
for ds in sift glove gist; do   # 100 E2E probes: full ef grid, 3 reps
  run "q_${ds}.log" /home/zjc/theta/dataset/vb_$ds "q_$ds" "$MS,vbase" EX_REPS=3
done
for ds in sift glove gist; do   # 10,000-probe subset: 2 ef points, 1 rep
  run "s_${ds}.log" /home/zjc/theta/dataset/vb_$ds/subset "s_$ds" "$MS" EX_REPS=1 EX_EFS=256,1024
done
echo "ALL DONE $(date +%T)"
