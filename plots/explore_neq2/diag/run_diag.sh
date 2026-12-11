#!/usr/bin/env bash
cd /home/zjc/theta/ACORN
O=plots/explore_neq2/diag
for ds in sift glove gist; do
  for set in subset q; do
    d=/home/zjc/theta/dataset/vb_$ds; [ $set = subset ] && d=$d/subset
    EX_DIAG=1 EX_FILTER=neq EX_REPS=1 EX_EFS=100,256 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      ./explore/explore_join6 $d 100 ${set}_$ds diag > $O/neq_${set}_$ds.log 2>&1
    EX_DIAG=1 EX_REPS=1 EX_EFS=100 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      ./explore/explore_join6 $d 100 ${set}_$ds diag > $O/eq_${set}_$ds.log 2>&1
    echo "$ds $set done"
  done
done
echo ALL DONE
