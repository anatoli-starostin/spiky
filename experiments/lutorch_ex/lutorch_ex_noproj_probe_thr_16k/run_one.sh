#!/bin/bash
# usage: run_one.sh OUT_DIR [SMOKE_STEPS]   (RTX 5090, gpustar-lab)
# No-projection single-anchor geometry + PROBE_THR=1 (trainable zero-init threshold per probe, 4096/layer, inside ConfidenceLUT), old score (abs margins + sigmoid gate),
# reference ConfidenceLUT read_top_n=1 (CART=conf_n1), 16K schedule, seed 1. Otherwise identical to ../lutorch_ex_conf_score_noproj_16k/run_one.sh.
set -o pipefail
OUT_DIR=$1
HERE=$(cd "$(dirname "$0")" && pwd)
source $HOME/work/envs/deepspike-ml-env.sh
W=$HOME/work/lutorch16k; NP=$W/noproj
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$W/tools PYTHONPATH=$W/stubs:$NP/xspiky
export ABL47_CONFIG=$HERE/config.json OUT_DIR=$OUT_DIR CART=conf_n1 RUN_TAG=16k CKPT_EVERY=${CKPT_EVERY:-1000}
export EXP_NAME=${EXP_NAME_OVERRIDE:-lutorch_ex_noproj_probe_thr_16k}
export NO_INPUT_PROJ=1 ANCHOR_MODE=single PROBE_THR=1 DIVERGE_AFTER_STEP=${DIVERGE_AFTER_STEP:-500}
export WANDB_PROJECT_OVERRIDE=tally_transformer WANDB_ENTITY=deepspike-inc WANDB_PROJECT=tally_transformer WANDB_RUN_GROUP=lutorch_ex
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY
export EXTRA_TAGS=lutorch_ex,conf_n1,single-probe,no-input-projection,fan-out,16k,conf-score,probe_thr
export WANDB_DIR=$NP/wandb WANDB_CACHE_DIR=$NP/.wandb_cache WANDB_CONFIG_DIR=$NP/.wandb_config WANDB_DATA_DIR=$NP/.wandb_data
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR $WANDB_CONFIG_DIR $WANDB_DATA_DIR $OUT_DIR
if [ -n "$2" ]; then export SMOKE_STEPS=$2 SMOKE_EVAL_EVERY=$2; fi
cd $HERE/..
python -u train_multi.py 2>&1 | tee -a $OUT_DIR/train.log
