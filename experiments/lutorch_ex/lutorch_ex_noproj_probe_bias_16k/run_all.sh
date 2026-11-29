#!/bin/bash
# One job: 20-step smoke with live W&B check (smoke run deleted afterwards) -> the 16K run -> checkpoint upload + size check.
# usage: run_all.sh   (outside the sandbox: W&B + S3)
HERE=$(cd "$(dirname "$0")" && pwd); W=$HOME/work; NP=$W/lutorch16k/noproj
OUT=$NP/out/lutorch_ex_noproj_probe_bias_16k; SM=$NP/out/lutorch_ex_noproj_probe_bias_16k_smoke
export PATH=$W/envs/cc-shim:$PATH
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY
export WANDB_DIR=$NP/wandb WANDB_CACHE_DIR=$NP/.wandb_cache WANDB_CONFIG_DIR=$NP/.wandb_config WANDB_DATA_DIR=$NP/.wandb_data
source $W/envs/deepspike-ml-env.sh
rm -rf $SM; mkdir -p $SM
echo "[all] $(date -u +%FT%TZ) smoke 20 steps"
EXP_NAME_OVERRIDE=lutorch_ex_noproj_probe_bias_16k_smoke bash $HERE/run_one.sh $SM 20 || { echo "[all] SMOKE FAILED"; exit 1; }
python - <<'P' || { echo "[all] SMOKE W&B CHECK FAILED"; exit 1; }
import wandb
api = wandb.Api(overrides={"base_url": "https://api.forge.coreweave.com", "entity": "deepspike-inc"})
runs = [r for r in api.runs("deepspike-inc/tally_transformer", filters={"display_name": "lutorch_ex_noproj_probe_bias_16k_smoke"})]
assert runs, "smoke run not found on the server"
for r in runs:
    import json as _j
    sj = _j.dumps(dict(r.summary._json_dict)); hk = list(r.scan_history(keys=["probe_bias/L0/max_abs"], page_size=10))
    print("[smoke-check] summary has probe_bias:", "probe_bias" in sj, "history rows:", len(hk), flush=True)
    ok = ("probe_bias" in sj or len(hk) > 0) and r.group == "lutorch_ex" and "probe_bias" in r.tags
    print("[smoke-check]", r.id, r.state, r.group, r.tags, "probe_bias logged:", ok, flush=True)
    assert ok, "probe_bias metrics/tag/group missing"
    r.delete(delete_artifacts=True); print("[smoke-check] deleted", r.id, flush=True)
P
echo "[all] $(date -u +%FT%TZ) START 16k"
mkdir -p $OUT; rm -f $OUT/summary_failed.json
bash $HERE/run_one.sh $OUT; rc=${PIPESTATUS[0]}
if [ $rc -eq 42 ]; then echo "[all] DIVERGED (failed, no tuning): $(cat $OUT/summary_failed.json)"; exit 42; fi
if [ $rc -ne 0 ]; then echo "[all] crashed rc=$rc, retry once (resumes from last ckpt)"; sleep 20; bash $HERE/run_one.sh $OUT; rc=${PIPESTATUS[0]}; fi
[ $rc -eq 0 ] || { echo "[all] FAILED rc=$rc"; exit $rc; }
export AWS_ACCESS_KEY_ID=$DEEPSPIKE_DATA_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$DEEPSPIKE_DATA_SECRET_ACCESS_KEY AWS_ENDPOINT_URL_S3=https://storage.eu-north1.nebius.cloud AWS_DEFAULT_REGION=eu-north1
AWS=$W/envs/awscli/bin/aws; S3=s3://deepspike-data/anatoly/tally_transformer/lutorch_ex_noproj_probe_bias_16k/ckpt/ckpt.pt
if [ -n "$(timeout 120 $AWS s3 ls $S3 2>/dev/null)" ]; then echo "[all] REFUSING to overwrite $S3"; exit 3; fi
for t in 1 2; do timeout 1800 $AWS s3 cp --no-progress $OUT/ckpt.pt $S3 && break; sleep 30; done
LOC=$(stat -c %s $OUT/ckpt.pt); REM=$(timeout 120 $AWS s3 ls $S3 | awk '{print $3}')
echo "[all] ckpt local=$LOC remote=$REM"; [ "$LOC" = "$REM" ] && echo $S3 > $OUT/uploaded.txt && echo "[all] UPLOAD VERIFIED $S3" || echo "[all] UPLOAD MISMATCH"
echo "[all] $(date -u +%FT%TZ) DONE"
