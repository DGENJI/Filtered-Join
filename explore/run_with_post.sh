#!/usr/bin/env bash
# Waits for any running experiment, then re-runs the FULL comparison (two-hop
# family + post-filter family) in one process per dataset, so every latency is
# measured under the same machine state.
set -u
cd "$(dirname "$0")/.."
while pgrep -x vecbench_join >/dev/null; do sleep 30; done
echo "### prior run finished, starting full comparison $(date +%T)"
MS="noreuse,kruskal,amst,famst,ancestors,preexpand,combo,post,post_kruskal"
for ds in sift glove gist; do
  echo "===== query $ds $(date +%T)"
  EX_REPS=3 OMP_NUM_THREADS=1 ./explore/explore_join \
    /home/zjc/theta/dataset/vb_$ds 100 ex_$ds "$MS" > plots/explore/ex_${ds}_k100.log 2>&1
  echo "----- done ($(grep -c '^PLOT,' plots/explore/ex_${ds}_k100.log) rows)"
done
for ds in sift glove gist; do
  echo "===== subset $ds $(date +%T)"
  EX_REPS=1 OMP_NUM_THREADS=1 ./explore/explore_join \
    /home/zjc/theta/dataset/vb_$ds/subset 100 exs_$ds "$MS" > plots/explore/exs_${ds}_k100.log 2>&1
  echo "----- done ($(grep -c '^PLOT,' plots/explore/exs_${ds}_k100.log) rows)"
done
cat plots/explore/ex_*_k100.log  | grep "^PLOT," > plots/explore/all_plots.csv
cat plots/explore/ex_*_k100.log  | grep "^DIST," > plots/explore/dist_counts.csv
cat plots/explore/exs_*_k100.log | grep "^PLOT," > plots/explore/all_plots_subset.csv
cat plots/explore/exs_*_k100.log | grep "^DIST," > plots/explore/dist_counts_subset.csv
echo "ALL DONE $(date +%T)"
