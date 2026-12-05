#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# The filtered join on VecBench's own equal-filter workload.
# Usage: ./run_vb.sh [dataset ...]        (default: sift glove gist)
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")"
BIN=./build/demos/vecbench_join

# EXP=query   VecBench's own E2E queries (~100 per dataset), k in {10,100}
# EXP=subset  10,000 base points sampled as probes, each filtered on its own
#             attribute; ground truth from dataset/make_vb_subset.py; k=100
EXP=${EXP:-query}
case "$EXP" in
  query)  OUT=plots/vb;        SUB="";        TAGP=vb;  KS=${KS:-"10 100"}; DEF_REPS=3 ;;
  subset) OUT=plots/vb_subset; SUB="/subset"; TAGP=vbs; KS=${KS:-"100"};    DEF_REPS=1 ;;
  *) echo "EXP must be query|subset"; exit 1 ;;
esac
mkdir -p "$OUT"

# PART=postorders runs ONLY methods 7-8 (post-filter + attribute-aware Kruskal,
# post-filter + AMST) into separate *_postorders.log files, leaving the finished
# six-method logs untouched. The window orders are deterministic, so they are
# rebuilt identically; ORDERCHK rows in the new logs let that be checked.
PART=${PART:-all}
case "$PART" in
  all)        SFX="";            unset VB_ONLY ;;
  postorders) SFX="_postorders"; export VB_ONLY=postorders ;;
  oneshot)    SFX="_oneshot";     export VB_ONLY=oneshot ;;
  famst)      SFX="_famst";       export VB_ONLY=famst
              export VB_FVALUES=${VB_FVALUES:-"1000,10000,100000"} ;;
  vbase)      SFX="_vbase";       export VB_ONLY=vbase
              # VBASE (OSDI'23) as a baseline: ef swept on the two-hop grid,
              # term_cond at MSVBASE's own default of 50.
              export VB_TERMCOND=${VB_TERMCOND:-50} ;;
  twohopef)   SFX="_ef2";         export VB_ONLY=twohop
              # three larger beams for the two-hop family only; the post grid is
              # already saturated at 12800 and is not re-run
              export VB_EFS_TWOHOP=${VB_EFS_TWOHOP:-"4096,8192,16384"} ;;
  *) echo "PART must be all|postorders|oneshot|famst|twohopef|vbase"; exit 1 ;;
esac

DATASETS=${*:-"sift glove gist"}
M=${M:-32}; EFC=${EFC:-200}
export VB_THETAS=${VB_THETAS:-"0.005,0.01,0.02,0.03,0.05,0.1"}
export VB_DELTAS=${VB_DELTAS:-"1,2,5,10,20,50,100,200"}
export VB_EFS_POST=${VB_EFS_POST:-"100,200,400,800,1600,3200,6400,12800"}
export VB_EFS_TWOHOP=${VB_EFS_TWOHOP:-"16,32,64,128,256,512,1024,2048"}
export VB_REPS=${VB_REPS:-$DEF_REPS}   # 100 probes need repeats; 10,000 do not

make -C build vecbench_join 2>&1 | grep -Ei "error|Error [0-9]" && { echo "BUILD FAILED"; exit 1; }

for ds in $DATASETS; do
  dir=/home/zjc/theta/dataset/vb_$ds$SUB
  [ -d "$dir" ] || { echo "[skip] no $dir (run dataset/make_vb_native.py / make_vb_subset.py)"; continue; }
  for k in $KS; do
    log="$OUT/${TAGP}_${ds}_k${k}${SFX}.log"
    if [ -s "$log" ] && grep -q "^\[.*Done" "$log"; then echo "[skip] $ds k=$k"; continue; fi
    printf '\n===== %s  k=%s  %s =====\n' "$ds" "$k" "$(date +%H:%M:%S)"
    st=$(date +%s)
    OMP_NUM_THREADS=1 $BIN "$dir" "$k" "$M" "$EFC" "${TAGP}_${ds}_k${k}" 2>&1 \
      | tee "$log" | grep --line-buffered -E '^\[|^===|^  ' || true
    printf -- '----- done in %s s (%s rows) -----\n' \
        "$(( $(date +%s) - st ))" "$(grep -c '^PLOT,' "$log")"
  done
done

echo; echo "=== merge ==="
for f in all_plots dist_counts order_quality index_cost; do : > "$OUT/$f.csv"; done
for log in "$OUT"/${TAGP}_*_k*.log; do
  [ -s "$log" ] && grep -q "^\[.*Done" "$log" || { echo "[partial] $log"; continue; }
  grep "^PLOT,"   "$log" >> "$OUT/all_plots.csv"
  grep "^DIST,"   "$log" >> "$OUT/dist_counts.csv"
  grep "^ORDERQ," "$log" >> "$OUT/order_quality.csv"
  grep "^INDEX,"  "$log" >> "$OUT/index_cost.csv"
done
echo "rows: $(wc -l < "$OUT/all_plots.csv") PLOT"
echo done.
