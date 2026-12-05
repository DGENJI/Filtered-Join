# explore/ — new ideas, isolated from the published study

Self-contained. Includes the existing headers read-only; nothing here is
referenced by demos/, run_vb.sh, progress.sh or any plots/vb* output.

Protocol for every idea (deliberately light, so iteration is cheap):
  * query x dataset, k = 100, all three datasets (sift / glove / gist)
  * the same cached HNSW graph and the same VecBench ground truth
  * the Kruskal SimJoin baseline is re-run IN THE SAME PROCESS, so recall and
    latency are compared without cross-run machine noise
  * verdict = best recall over the ef grid vs that baseline, plus a check of
    whether any point of the new method is Pareto-better (recall and ms)

Results land in plots/explore/.
