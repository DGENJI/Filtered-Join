#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# The SimJoin / attribute-aware-Kruskal study on the VecBench datasets.
#
#   ./run_vecbench.sh <dataset> <case>
#     dataset : sift | glove | gist
#     case    : query   X = the dataset's own query set
#               subset  X = a RANDOM 10,000-point subset of the corpus
#                       (seeded; demos/xsubset.h picks the rows, and all three
#                        binaries call it so they cannot disagree)
#
# Nine baseline methods plus three per theta, on one set of graphs and one
# ground truth per config, so the only thing separating the curves is the
# window order.
#
# env: THETAS KS NCLASSES EFS_* XSEED OUT
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"

DS=${1:?usage: run_vecbench.sh <sift|glove|gist> <query|subset>}
CASE=${2:?usage: run_vecbench.sh <sift|glove|gist> <query|subset>}

DATA=/home/zjc/theta/dataset/$DS
[ -d "$DATA" ] || { echo "no such dataset dir: $DATA"; exit 1; }

case "$CASE" in
  query)  SELF=0; XCAP=0;     XRAND=0 ;;
  subset) SELF=1; XCAP=10000; XRAND=1 ;;
  *) echo "case must be query|subset"; exit 1 ;;
esac

OUT=${OUT:-plots/vecbench/${DS}_${CASE}}
mkdir -p "$OUT"
BIN=./build/demos/simjoin_acorn_mst
PRE=./build/demos/prebuild
APRE=./build/demos/akruskal_prebuild

M=32; EFC=200
XSEED=${XSEED:-12345}
KS=${KS:-"10 100"}
NCLASSES=${NCLASSES:-"2 5 10 20 100 200 500 1000"}
THETAS=${THETAS:-"0.005,0.01,0.02,0.03,0.05,0.1"}

# Recall is evaluated on the first NQ probes; the join itself always runs over
# all of X. 1000 matches the SIFT study, and for the query case on GIST/GLOVE
# (1000 queries) it is the whole set anyway.
NQ=${NQ:-1000}

EFS_POST_K10=${EFS_POST_K10:-"100,300,600,1000"}
EFS_POST_K100=${EFS_POST_K100:-"400,900,1400,2000"}
EFS_TWOHOP_K10=${EFS_TWOHOP_K10:-"32,64,128,256"}
EFS_TWOHOP_K100=${EFS_TWOHOP_K100:-"128,192,320,512"}

export SIMJOIN_DATA_DIR="$DATA"
export SIMJOIN_PREFIX="$DS"
export SIMJOIN_XRANDOM="$XRAND"
export SIMJOIN_XSEED="$XSEED"

echo "=== $DS / $CASE   data=$DATA  self=$SELF xcap=$XCAP xrandom=$XRAND seed=$XSEED"
echo "=== build ==="
cmake -B build >/dev/null && make -C build prebuild akruskal_prebuild simjoin_acorn_mst 2>&1 \
  | grep -Ei "error|Error [0-9]" && { echo "BUILD FAILED"; exit 1; }
echo ok

echo
echo "=== prebuild: HNSW + ACORN-gamma graphs, Kruskal + AMST orders ==="
# --line-buffered matters: this grep's stdout is a redirected FILE, so without
# it the progress lines sit in a 4 KB buffer and the run looks hung for an hour.
$PRE $SELF $M $EFC $XCAP 2>&1 | tee "$OUT/prebuild.log" | grep --line-buffered -E '^\[' || exit 1

echo
echo "=== prebuild: attribute-aware Kruskal orders, theta = $THETAS ==="
SIMJOIN_THETAS="$THETAS" $APRE $SELF $M $EFC $XCAP 2>&1 \
  | tee "$OUT/akruskal_orders.log" | grep --line-buffered -E '^\[' || exit 1

echo
echo "=== sweep: k in $KS x nclass in $NCLASSES ==="
for k in $KS; do
for nclass in $NCLASSES; do
  log="$OUT/${DS}_${CASE}_k${k}_c${nclass}.log"
  if [ -s "$log" ] && grep -q "^\[.*Done" "$log"; then
    echo "[skip] k=$k nclass=$nclass"; continue
  fi
  sel=$(awk "BEGIN{printf \"%g\", 100/$nclass}")
  printf '\n===== %s/%s  k=%s  nclass=%s (sel %s%%)  %s =====\n' \
      "$DS" "$CASE" "$k" "$nclass" "$sel" "$(date +%H:%M:%S)"
  st=$(date +%s)
  if [ "$k" = "10" ]; then EFP="$EFS_POST_K10"; EFT="$EFS_TWOHOP_K10"
  else                     EFP="$EFS_POST_K100"; EFT="$EFS_TWOHOP_K100"; fi
  OMP_NUM_THREADS=1 \
  SIMJOIN_THETAS="$THETAS" \
  SIMJOIN_EFS_POST="$EFP" \
  SIMJOIN_EFS_ACORN1="$EFT" \
  SIMJOIN_EFS_ACORNG="$EFT" \
  $BIN $NQ $M $k $SELF $nclass $XCAP $EFC 2>&1 \
    | tee "$log" | grep --line-buffered -E '^\[|^===' || true
  printf -- '----- done in %s s (%s rows) -----\n' \
      "$(( $(date +%s) - st ))" "$(grep -c '^PLOT,' "$log")"
done
done

echo
echo "=== merge (only logs that reached Done) ==="
for f in all_plots dist_counts index_cost akr_quality; do : > "$OUT/$f.csv"; done
for log in "$OUT"/${DS}_${CASE}_k*.log; do
  [ -s "$log" ] && grep -q "^\[.*Done" "$log" || { echo "[partial] $log"; continue; }
  grep "^PLOT," "$log" >> "$OUT/all_plots.csv"
  grep "^DIST," "$log" >> "$OUT/dist_counts.csv"
  grep -E "^(INDEX|METHOD)," "$log" >> "$OUT/index_cost.csv"
  grep "^AKRQ," "$log" >> "$OUT/akr_quality.csv"
done
grep "^AKR," "$OUT/akruskal_orders.log" > "$OUT/akr_structure.csv" 2>/dev/null
echo "rows: $(wc -l < "$OUT/all_plots.csv") PLOT"
echo done.
