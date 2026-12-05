#!/usr/bin/env bash
# Sequential (never concurrent -- latency measurements must not contend):
#   1. foundation AMST re-run with the smaller F set {100, 1000, 5000}
#   2. combo vs every previously published method, same process
set -u
cd "$(dirname "$0")/.."

echo "############ 1/2  foundation AMST, F in {100,1000,5000}  $(date +%T)"
VB_FVALUES="100,1000,5000" PART=famst EXP=query  ./run_vb.sh
VB_FVALUES="100,1000,5000" PART=famst EXP=subset ./run_vb.sh

echo "############ 2/2  combo vs all prior methods  $(date +%T)"
mkdir -p plots/explore
MS="noreuse,kruskal,amst,famst,ancestors,preexpand,combo"
for ds in sift glove gist; do
  echo "===== explore query $ds $(date +%T)"
  OMP_NUM_THREADS=1 ./explore/explore_join /home/zjc/theta/dataset/vb_$ds 100 \
      ex_$ds "$MS" > plots/explore/ex_${ds}_k100.log 2>&1
  echo "----- done ($(grep -c '^PLOT,' plots/explore/ex_${ds}_k100.log) rows)"
done
for ds in sift glove gist; do
  echo "===== explore subset $ds $(date +%T)"
  OMP_NUM_THREADS=1 ./explore/explore_join /home/zjc/theta/dataset/vb_$ds/subset 100 \
      exs_$ds "$MS" > plots/explore/exs_${ds}_k100.log 2>&1
  echo "----- done ($(grep -c '^PLOT,' plots/explore/exs_${ds}_k100.log) rows)"
done
cat plots/explore/ex_*_k100.log  | grep "^PLOT," > plots/explore/all_plots.csv
cat plots/explore/ex_*_k100.log  | grep "^DIST," > plots/explore/dist_counts.csv
cat plots/explore/exs_*_k100.log | grep "^PLOT," > plots/explore/all_plots_subset.csv
cat plots/explore/exs_*_k100.log | grep "^DIST," > plots/explore/dist_counts_subset.csv
echo "ALL DONE $(date +%T)"
