#!/bin/bash
# commit + push results (deepspike-ml, branch experiment/noproj-nodec); shares the branch with gpustar: fetch + rebase first
G="git -C $HOME/work/wt/ml-nodec"; D=research/tally_transformer/results/series_nodec_16k
$G add -A $D
$G commit -qm "series_nodec_16k: $1

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"; echo "commit rc=$?"
for i in 1 2 3; do
  timeout 90 $G fetch -q origin; 
  if $G rev-parse -q --verify origin/experiment/noproj-nodec >/dev/null; then $G rebase -q origin/experiment/noproj-nodec || { $G rebase --abort; echo "rebase conflict"; exit 1; }; fi
  timeout 120 $G push -q origin experiment/noproj-nodec:experiment/noproj-nodec && { echo "push ok"; exit 0; }
done; echo "push FAILED"
