#!/bin/bash
# usage: run_convert.sh OUT_DIR [extra args of convert_conf_to_manifesto.py]  (RTX 5090, gpustar-lab; no training)
# CKPT default = the nap4_pm 16k confidence checkpoint. Needs the lutorch_ex of branch experiment/fused-manifesto-hard-fast+ (xspiky link).
set -o pipefail
OUT=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
source $HOME/work/envs/deepspike-ml-env.sh
W=$HOME/work/lutorch16k; NP=$W/noproj
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$W/tools PYTHONPATH=$W/stubs:$NP/xspiky
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY
export WANDB_DIR=$NP/wandb WANDB_CACHE_DIR=$NP/.wandb_cache WANDB_CONFIG_DIR=$NP/.wandb_config WANDB_DATA_DIR=$NP/.wandb_data
mkdir -p $OUT $WANDB_DIR $WANDB_CACHE_DIR $WANDB_CONFIG_DIR $WANDB_DATA_DIR
CKPT=${CKPT:-$NP/out/lutorch_ex_noproj_nap4_pm_16k/ckpt.pt}
cd $HERE
python -u convert_conf_to_manifesto.py --ckpt $CKPT --out-dir $OUT "$@" 2>&1 | tee -a $OUT/run.log
