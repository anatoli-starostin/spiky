#!/bin/bash
# usage: run_one.sh RUN OUT_DIR [SMOKE_STEPS]   (RUN = <run>.json in this folder; RTX 5090, gpustar-lab)
# No-projection control geometry (NO_INPUT_PROJ=1 ANCHOR_MODE=single), 16K schedule; <RUN>.json differs from the control ONLY in nap (lut_n_anchor_pairs) and tph (lut_tables_per_head).
# CART default fconf_n1 (FusedConfidenceLUT read_top_n=1); conf_n1 = reference ConfidenceLUT. Tags = series tags + nap_sweep.
set -o pipefail
RUN=$1; OUT_DIR=$2
HERE=$(cd "$(dirname "$0")" && pwd)
source $HOME/work/envs/deepspike-ml-env.sh
W=$HOME/work/lutorch16k; NP=$W/noproj
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$W/tools PYTHONPATH=$W/stubs:$NP/xspiky     # xspiky: lutorch_ex = the score-generalised checkout (branch experiment/conf-score-generalized)
export ABL47_CONFIG=$HERE/$RUN.json OUT_DIR=$OUT_DIR CART=${CART:-fconf_n1} RUN_TAG=16k CKPT_EVERY=${CKPT_EVERY:-1000}
export EXP_NAME=${EXP_NAME_OVERRIDE:-$(python3 -c "import json,sys;print(json.load(open('$HERE/$RUN.json'))['exp_name'])")}
export NO_INPUT_PROJ=1 ANCHOR_MODE=single DIVERGE_AFTER_STEP=${DIVERGE_AFTER_STEP:-500}
export WANDB_PROJECT_OVERRIDE=tally_transformer WANDB_ENTITY=deepspike-inc WANDB_PROJECT=tally_transformer WANDB_RUN_GROUP=lutorch_ex
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY
export EXTRA_TAGS=${EXTRA_TAGS:-lutorch_ex,$CART,single-probe,no-input-projection,fan-out,16k,conf-score,nap_sweep,${RUN%%_*},$RUN$([ "$CART" = fmh ] && echo ,manifesto_hard)}
# writable W&B dirs (read-only ~/.cache broke wandb init on this worker)
export WANDB_DIR=$NP/wandb WANDB_CACHE_DIR=$NP/.wandb_cache WANDB_CONFIG_DIR=$NP/.wandb_config WANDB_DATA_DIR=$NP/.wandb_data
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR $WANDB_CONFIG_DIR $WANDB_DATA_DIR $OUT_DIR
if [ -n "$3" ]; then export SMOKE_STEPS=$3 SMOKE_EVAL_EVERY=$3; fi
cd $HERE/..
python -u train_multi.py 2>&1 | tee -a $OUT_DIR/train.log
