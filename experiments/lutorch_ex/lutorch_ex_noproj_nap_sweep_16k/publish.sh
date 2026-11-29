#!/bin/bash
# commit + push results (deepspike-ml, branch experiment/nap-sweep-h100); shares the branch with gpustar: fetch + rebase first
G="git -C $HOME/work/wt/ml-nap"; D=research/tally_transformer/results/series_nap_sweep_h100
$G add -A $D
$G commit -qm "series_nap_sweep_h100: $1

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"; echo "commit rc=$?"
for i in 1 2 3; do
  timeout 90 $G fetch -q origin; 
  if $G rev-parse -q --verify origin/experiment/nap-sweep-h100 >/dev/null; then $G rebase -q origin/experiment/nap-sweep-h100 || { $G rebase --abort; echo "rebase conflict"; exit 1; }; fi
  timeout 120 $G push -q origin experiment/nap-sweep-h100:experiment/nap-sweep-h100 && { echo "push ok"; exit 0; }
done; echo "push FAILED"
