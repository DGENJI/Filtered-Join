#!/usr/bin/env bash
# Why does the self-join reuse more profitably than query x base? SimJoin's win
# comes from the parent window being a good warm start, which depends on how
# CLOSE the MST parent is -- i.e. on how dense X is. This sweeps |X| (an even
# stride over the whole 1M base, Y untouched at 1M) at one fixed ef per strategy
# and reports the reuse speedup as a function of that density.
#
# Runs strictly one process at a time so the latencies are uncontended, with a
# ground-truth prepass first for the same reason.
set -u
cd "$(dirname "$0")/.."
BIN=./build/demos/simjoin
OUT=${1:-plots/filtered_join/logs/xdensity}
mkdir -p "$OUT"
K=10; NCLASS=5; NQ=1000; M=32; C=1
XCAPS="5000 20000 50000 200000"

export OMP_NUM_THREADS=16
echo "== GT prepass =="
for xc in $XCAPS; do
  SIMJOIN_GT_ONLY=1 $BIN 0 0 128 $NQ $M $K $C 1 $NCLASS $xc >/dev/null 2>&1
  echo "  GT ready |X|=$xc"
done

export OMP_NUM_THREADS=1
echo "== timed runs (one at a time, uncontended) =="
for xc in $XCAPS; do
  SIMJOIN_EFS_POST=512 SIMJOIN_EFS_ACORN=128 \
    $BIN 0 0 0 $NQ $M $K $C 1 $NCLASS $xc > "$OUT/nx${xc}.log" 2>&1
  echo "  done |X|=$xc"
done
echo "XDENSITY DONE"
