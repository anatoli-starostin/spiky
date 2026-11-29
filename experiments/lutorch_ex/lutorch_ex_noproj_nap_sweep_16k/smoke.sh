#!/bin/bash
# 20-step smoke of ${R:-nap6_pm} with a live W&B check (retries ~2 min, the API lags); the smoke run is always deleted afterwards.
export R=${R:-nap6_pm}; HERE=$(cd "$(dirname "$0")" && pwd); W=$HOME/work; NP=$W/lutorch16k/noproj; SM=$NP/out/lutorch_ex_noproj_${R:-nap6_pm}_16k_smoke
export PATH=$W/envs/cc-shim:$PATH WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY
export WANDB_DIR=$NP/wandb WANDB_CACHE_DIR=$NP/.wandb_cache WANDB_CONFIG_DIR=$NP/.wandb_config WANDB_DATA_DIR=$NP/.wandb_data
source $W/envs/deepspike-ml-env.sh
rm -rf $SM; mkdir -p $SM
CART=${CART:-conf_n1} EXP_NAME_OVERRIDE=lutorch_ex_noproj_${R:-nap6_pm}_16k_smoke bash $HERE/run_one.sh ${R:-nap6_pm} $SM 20 || { echo "[smoke] FAILED"; exit 1; }
export SMOKE_NAME=lutorch_ex_noproj_${R}_16k_smoke
python - <<'P'
import os, wandb, time, json as _j
api = wandb.Api(overrides={"base_url": "https://api.forge.coreweave.com", "entity": "deepspike-inc"})
N = os.environ['SMOKE_NAME']
def find(): return list(api.runs("deepspike-inc/tally_transformer", filters={"display_name": N}))
ok_any = False
for attempt in range(9):
    ok_any = False
    for r in find():
        r.load(force=True); hk = list(r.scan_history(keys=["val_bpb"], page_size=10)); sj = _j.dumps(dict(r.summary._json_dict))
        ok = (len(hk) > 0 or "val_bpb" in sj) and r.group == "lutorch_ex" and "nap_sweep" in r.tags and (os.environ.get("CART") != "fmh" or "manifesto_hard" in r.tags)
        print("[smoke-check]", attempt, r.id, r.state, r.group, r.tags, "hist rows", len(hk), "ok", ok, flush=True); ok_any = ok_any or ok
    if ok_any: break
    time.sleep(15)
for r in find(): r.delete(delete_artifacts=True); print("[smoke-check] deleted", r.id, flush=True)
assert ok_any, "metrics/tag/group missing"
print("[smoke] W&B CHECK OK")
P
