#!/usr/bin/env bash
# Runs the VecBench study in increasing order of cost, so results accumulate
# early and a stop at any point still leaves complete datasets behind.
# GIST/subset (~43 h on its own) is deliberately NOT queued -- run it explicitly.
set -u
cd "$(dirname "$0")"
LOGDIR=${LOGDIR:-/home/zjc/theta/ACORN/plots/vecbench}
mkdir -p "$LOGDIR"
for job in "glove query" "sift query" "sift subset" "glove subset" "gist query"; do
  set -- $job
  ds=$1; case_=$2
  echo "############ $ds / $case_  $(date +%F\ %T) ############"
  ./run_vecbench.sh "$ds" "$case_" 2>&1 | tee "$LOGDIR/run_${ds}_${case_}.out" \
    | grep --line-buffered -E "^----- done|^done\.|^=== |rror|Killed|bad_alloc"
  echo "############ $ds / $case_ finished $(date +%F\ %T) ############"
done
echo "ALL QUEUED JOBS DONE"
