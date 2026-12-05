#!/usr/bin/env bash
# Progress of the VecBench filtered-join study (both experiments).
#   ./progress.sh            one-off
#   watch -n 30 ./progress.sh
cd "$(dirname "$0")"
DATASETS="sift glove gist"

status() {   # $1 = log file
  local log=$1
  if [ ! -e "$log" ]; then echo "queued"
  elif grep -q '^\[.*Done' "$log" 2>/dev/null; then echo "done      $(grep -c '^PLOT,' "$log") rows"
  elif grep -q '^=== ' "$log" 2>/dev/null; then echo "sweeping  $(grep -c '^PLOT,' "$log") rows so far"
  elif grep -q 'HNSW Y graph: ' "$log" 2>/dev/null; then echo "building window orders"
  else echo "building HNSW graph"; fi
}

printf '%s\n' "$(date '+%F %T')"
echo "==================================================================="
echo "SHARED SETTINGS (both experiments)"
echo "  datasets      : sift 1M x128 | glove 1.19M x200 | gist 1M x960"
echo "  attributes    : VecBench <ds>_scalar.bin (uint16, values 1..500), unchanged"
echo "  filter        : EQUAL only (range predicates not run: our methods do EQUAL)"
echo "  graph         : one HNSW over Y only -- selectivity is per probe, so no"
echo "                  single gamma exists and no ACORN-gamma graph is built"
echo "  fixed         : M=${M:-32}, efC=${EFC:-200}, metric = L2 on raw vectors"
echo "  ef  post      : ${VB_EFS_POST:-100,200,400,800,1600,3200,6400,12800}"
echo "  ef  two-hop   : ${VB_EFS_TWOHOP:-16,32,64,128,256,512,1024,2048} + 4096,8192,16384 (raised to k, deduped)"
echo "  theta         : ${VB_THETAS:-0.005,0.01,0.02,0.03,0.05,0.1}   (+ theta=0 = plain Kruskal)"
echo "  delta (AMST)  : ${VB_DELTAS:-1,2,5,10,20,50,100,200}"
echo
echo "METHODS (all on the one HNSW graph)"
echo "  1 hnsw_post            post-filter, fresh query per probe"
echo "  2 kruskal_post         SimJoin reuse (Kruskal order) + post-filter"
echo "  3 acorn1               two-hop in-walk filter, fresh query per probe"
echo "  4 kruskal_acorn1       SimJoin reuse (Kruskal order) + two-hop"
echo "  5 akr_t<theta>_acorn1  method 4 + attribute-aware Kruskal order"
echo "  6 mst_d<delta>_acorn1  method 4 + label-aware approximate MST order"
echo "  9 oneshot_d<delta>     method 6, but a same-attribute parent is answered by ONE"
echo "                         two-hop expansion of its result set, no beam search"
echo " 10 famst_F<F>_d<delta>  foundation AMST: first F nodes get a full attribute-aware"
echo "                         Kruskal MST, later nodes attach AMST-style."
echo "                         F in ${VB_FVALUES:-1000,10000,100000}, capped at |X|;"
echo "                         F>=|X| => pure attr-aware Kruskal, delta N/A (one variant)"
echo "  7 akr_t<theta>_post    method 2 + attribute-aware Kruskal order   (added run)"
echo "  8 mst_d<delta>_post    method 2 + label-aware approximate MST     (added run)"
echo "    methods 7-8 run separately into *_postorders.log on the SAME, rebuilt-"
echo "    identical window orders (ORDERCHK rows verify it); theta=0 is skipped"
echo "    for 7 because it is exactly method 2"
echo "==================================================================="

if pgrep -x vecbench_join >/dev/null; then
  echo "RUNNING: $(ps -o args= -C vecbench_join | head -1 | awk '{print $2, "k="$3}')"
else
  echo "NOT RUNNING (finished, or stopped)"
fi

echo
echo "EXPERIMENT A  VecBench E2E queries   -> plots/vb/"
echo "  probes: VecBench's own ~100 queries per dataset, each with its own"
echo "          filter value; ground truth = VecBench's E2E_*.json"
echo "  k in {10, 100}; repeats=3 (min wall time; only ~100 probes)"
for ds in $DATASETS; do for k in 10 100; do
  printf '    %-6s k=%-4s 1-6: %-24s 7-8: %-24s two-hop ef>2048: %s\n' "$ds" "$k" \
    "$(status plots/vb/vb_${ds}_k${k}.log)" "$(status plots/vb/vb_${ds}_k${k}_postorders.log)" \
    "$(status plots/vb/vb_${ds}_k${k}_ef2.log)"
  printf '    %-6s k=%-4s 9 one-shot: %-21s 10 foundation-AMST: %s\n' "$ds" "$k" \
    "$(status plots/vb/vb_${ds}_k${k}_oneshot.log)" "$(status plots/vb/vb_${ds}_k${k}_famst.log)"
done; done

echo
echo "EXPERIMENT B  10,000-point subset    -> plots/vb_subset/"
echo "  probes: 10,000 base points sampled uniformly (seed 12345), each"
echo "          filtered on its OWN attribute; ground truth = exact brute"
echo "          force (dataset/make_vb_subset.py), independently verified"
echo "  k = 100 only; repeats=1 (10,000 probes need no repeats)"
for ds in $DATASETS; do
  printf '    %-6s k=%-4s 1-6: %-24s 7-8: %-24s two-hop ef>2048: %s\n' "$ds" "100" \
    "$(status plots/vb_subset/vbs_${ds}_k100.log)" "$(status plots/vb_subset/vbs_${ds}_k100_postorders.log)" \
    "$(status plots/vb_subset/vbs_${ds}_k100_ef2.log)"
  printf '    %-6s k=%-4s 9 one-shot: %-21s 10 foundation-AMST: %s\n' "$ds" "100" \
    "$(status plots/vb_subset/vbs_${ds}_k100_oneshot.log)" "$(status plots/vb_subset/vbs_${ds}_k100_famst.log)"
done
echo
tail -4 plots/vb_postorders_run.out 2>/dev/null | grep "done in" | sed 's/^/  last: /'
