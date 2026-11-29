#!/bin/bash
# The whole no-projection conf-score 16K series, one run after another (restartable: a run whose summary.json says step 16000 is skipped).
# usage: chain.sh   (env: OUT_ROOT, RES_REPO)
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/work; NP=$W/lutorch16k/noproj
OUT_ROOT=${OUT_ROOT:-$NP/out}; RES_REPO=${RES_REPO:-$W/repos/DeepSpike-AI/wt-noproj-results}
RES=$RES_REPO/research/tally_transformer/results/series_conf_score_noproj_16k
export PATH=$W/envs/cc-shim:$PATH
export AWS_ACCESS_KEY_ID=$DEEPSPIKE_DATA_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$DEEPSPIKE_DATA_SECRET_ACCESS_KEY AWS_ENDPOINT_URL_S3=https://storage.eu-north1.nebius.cloud AWS_DEFAULT_REGION=eu-north1
AWS=$W/envs/awscli/bin/aws
RUNS="relu_nogate relu_gate sum_abs_margins relu_gate_positive relu_popcount_gate relu2_gate silu_gate gelu_gate sq_margin_gate"
mkdir -p $OUT_ROOT

publish() {   # update the results README (+ commit/push, never fatal)
  python3 $HERE/make_table.py $OUT_ROOT $RES > /dev/null 2>&1 || echo "[chain] make_table failed"
  ( cd $RES_REPO && git add research/tally_transformer/results/series_conf_score_noproj_16k && \
    git commit -q -m "conf-score noproj 16K series: $1

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" && timeout 120 git push -q origin HEAD:experiment/conf-score-noproj-16k ) 2>&1 | tail -3 || true
}

for r in $RUNS; do
  name=lutorch_ex_noproj_${r}_16k; d=$OUT_ROOT/$name
  if python3 -c "import json,sys;sys.exit(0 if json.load(open('$d/summary.json')).get('step')==16000 else 1)" 2>/dev/null; then echo "[chain] skip $name (done)"; continue; fi
  echo "[chain] $(date -u +%FT%TZ) START $name"
  rm -f $d/status.txt $d/summary_failed.json
  mkdir -p $d
  for attempt in 1 2; do
    bash $HERE/run_one.sh $r $d; rc=${PIPESTATUS[0]}
    echo "[chain] $(date -u +%FT%TZ) $name attempt $attempt exit $rc"
    [ $rc -eq 0 ] && break
    [ $rc -eq 42 ] && break                      # diverged: failure policy, no retry, no tuning
    sleep 20                                     # infrastructure crash: retry once (resumes from the last 1000-step checkpoint)
  done
  if [ $rc -eq 42 ]; then
    echo "[chain] $name FAILED (diverged): $(python3 -c "import json;print(json.load(open('$d/summary_failed.json'))['reason'])")"
  elif [ $rc -ne 0 ]; then
    echo "FAILED: crashed (exit $rc) twice, see train.log" > $d/status.txt; echo "[chain] $name FAILED (crash)"
  else
    S3=s3://deepspike-data/anatoly/tally_transformer/$name/ckpt/ckpt.pt
    if [ -n "$(timeout 120 $AWS s3 ls $S3 2>/dev/null)" ]; then echo "[chain] REFUSING to overwrite $S3"
    else
      for t in 1 2; do timeout 1800 $AWS s3 cp --no-progress $d/ckpt.pt $S3 && echo $S3 > $d/uploaded.txt && break; sleep 30; done
      [ -f $d/uploaded.txt ] && echo "[chain] uploaded $S3" || echo "[chain] checkpoint upload FAILED for $name"
    fi
  fi
  publish "$r"
done
echo "[chain] $(date -u +%FT%TZ) ALL DONE"
publish "final"
