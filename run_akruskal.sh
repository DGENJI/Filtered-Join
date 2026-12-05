#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Attribute-aware Kruskal (demos/akruskal.h) on query x SIFT.
#
# Sorts the Kruskal candidate edges by a PENALISED length:
#     key = len                 if the endpoints share a label
#     key = (1 + theta) * len   if they do not
# theta = 0 reproduces plain Kruskal exactly (verified: identical tree weight).
#
# Every theta only changes the window order, so the three backends (post-filter,
# ACORN-1-style two-hop, ACORN-gamma) are run against each theta and against the
# unchanged 9-method baseline in the SAME process, on the SAME graphs and the
# SAME ground truth. Any difference is the order and nothing else.
#
# Usage:  ./run_akruskal.sh
#   env THETAS    theta list           (default 0.1 .. 1.0 by 0.1)
#       KS        k values             (default 10)
#       NCLASSES  selectivities        (default all eight)
#       EFS_*     ef grids, see below
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"

OUT=${OUT:-plots/acorn_mst/akruskal}
mkdir -p "$OUT"
BIN=./build/demos/simjoin_acorn_mst
PRE=./build/demos/prebuild
APRE=./build/demos/akruskal_prebuild

SELF=0
XCAP=0          # 0 = all 10,000 queries
NQ=1000; M=32; EFC=200
KS=${KS:-"100 10"}
NCLASSES=${NCLASSES:-"2 5 10 20 100 200 500 1000"}
# A focused sweep: the wide 0.1..1.0 pass showed everything saturates by
# theta ~ 0.5 and that the only real gain sat at the SMALL end, so the
# interesting region is below 0.2, not above it.
THETAS=${THETAS:-"0.01,0.05,0.1,0.2"}

# Four ef points per backend. The theta sweep multiplies the run by |THETAS|,
# so the grids are deliberately shorter than the 8-point ones the headline
# 9-method figures use -- enough to place each theta's curve, not to resolve the
# converged tail. Post keeps a much wider grid than the two-hop families because
# it needs ~k/selectivity candidates before it can return k passers at all.
EFS_POST_K10=${EFS_POST_K10:-"100,300,600,1000"}
EFS_POST_K100=${EFS_POST_K100:-"400,900,1400,2000"}
EFS_TWOHOP_K10=${EFS_TWOHOP_K10:-"32,64,128,256"}
EFS_TWOHOP_K100=${EFS_TWOHOP_K100:-"128,192,320,512"}

echo "=== build ==="
cmake -B build >/dev/null && make -C build prebuild akruskal_prebuild simjoin_acorn_mst 2>&1 \
  | grep -Ei "error|Error [0-9]" && { echo "BUILD FAILED"; exit 1; }
echo "ok"

echo
echo "=== prebuild: graphs + Kruskal/AMST orders (nothing timed) ==="
$PRE $SELF $M $EFC $XCAP || exit 1

echo
echo "=== prebuild: attribute-aware Kruskal orders, theta = $THETAS ==="
SIMJOIN_THETAS="$THETAS" $APRE $SELF $M $EFC $XCAP 2>&1 | tee "$OUT/akruskal_orders.log" \
  | grep -E '^\[|^AKR,' || exit 1

echo
echo "=== sweep: query x SIFT, k in $KS, 9 baseline methods + 3 per theta ==="
for k in $KS; do
for nclass in $NCLASSES; do
  log="$OUT/akr_k${k}_c${nclass}.log"
  if [ -s "$log" ] && grep -q "^\[.*Done" "$log"; then
    echo "[skip] k=$k nclass=$nclass"; continue
  fi
  sel=$(awk "BEGIN{printf \"%g\", 100/$nclass}")
  printf '\n===== k=%s  nclass=%s (sel %s%%)  %s =====\n' \
      "$k" "$nclass" "$sel" "$(date +%H:%M:%S)"
  st=$(date +%s)
  if [ "$k" = "10" ]; then EFP="$EFS_POST_K10"; EFT="$EFS_TWOHOP_K10"
  else                     EFP="$EFS_POST_K100"; EFT="$EFS_TWOHOP_K100"; fi
  OMP_NUM_THREADS=1 \
  SIMJOIN_THETAS="$THETAS" \
  SIMJOIN_EFS_POST="$EFP" \
  SIMJOIN_EFS_ACORN1="$EFT" \
  SIMJOIN_EFS_ACORNG="$EFT" \
  $BIN $NQ $M $k $SELF $nclass $XCAP $EFC 2>&1 \
    | tee "$log" | grep --line-buffered -E '^\[|^===|^---' || true
  printf -- '----- done in %s s (%s rows) -----\n' \
      "$(( $(date +%s) - st ))" "$(grep -c '^PLOT,' "$log")"
done
done

echo
echo "=== merge (only logs that reached Done) ==="
for f in all_plots dist_counts index_cost akr_quality; do : > "$OUT/$f.csv"; done
for log in "$OUT"/akr_k*.log; do
  [ -s "$log" ] && grep -q "^\[.*Done" "$log" || { echo "[partial, skipped] $log"; continue; }
  grep "^PLOT,"  "$log" >> "$OUT/all_plots.csv"
  grep "^DIST,"  "$log" >> "$OUT/dist_counts.csv"
  grep -E "^(INDEX|METHOD)," "$log" >> "$OUT/index_cost.csv"
  grep "^AKRQ,"  "$log" >> "$OUT/akr_quality.csv"
done
grep "^AKR," "$OUT/akruskal_orders.log" > "$OUT/akr_structure.csv"
echo "rows: $(wc -l < "$OUT/all_plots.csv") PLOT, $(wc -l < "$OUT/akr_structure.csv") AKR"
echo "done."
