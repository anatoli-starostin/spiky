#!/bin/bash
# Launch (gpustar-lab, RTX 5090). usage: run.sh OUT_DIR [SMOKE_STEPS]
# Env overlay as in ../lutorch_ex_conf_n1_16k_1125 (TRAIN_MULTI_LAUNCH.md): $W holds stubs/, tools/, xspiky/spiky (lutorch from
# research/ffn_replacement_fix @ c4a750b2, lutorch_ex = this branch's src/spiky/lutorch_ex), nanochat HEAD 92d63d4.
set -eo pipefail
source $HOME/work/envs/deepspike-ml-env.sh
W=$HOME/work/lutorch16k
HERE=$(cd "$(dirname "$0")" && pwd)
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$W/tools PYTHONPATH=$W/stubs:$W/xspiky
export ABL47_CONFIG=${ABL47_CONFIG:-$HERE/config.json} OUT_DIR=$1 CART=conf_n1 RUN_TAG=${RUN_TAG:-16k}
export EXP_NAME=${EXP_NAME:-lutorch_ex_conf_n1_sumabs_16k} CKPT_EVERY=1000
export WANDB_API_KEY=$WANDB_SPIKY_API_KEY WANDB_BASE_URL=https://api.wandb.ai WANDB_ENTITY=anatoli-starostin-relocation WANDB_PROJECT=Spiky WANDB_RUN_GROUP=lutorch_ex
# writable W&B dirs (read-only ~/.cache has broken wandb init on this worker)
export WANDB_DIR=$W/wandb_run WANDB_CACHE_DIR=$W/.wandb_cache WANDB_CONFIG_DIR=$W/.wandb_config WANDB_DATA_DIR=$W/.wandb_data
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR $WANDB_CONFIG_DIR $WANDB_DATA_DIR
if [ -n "$2" ]; then export SMOKE_STEPS=$2 SMOKE_EVAL_EVERY=$2 WANDB_MODE=disabled; fi
mkdir -p $OUT_DIR
cd $HERE/..
python -u train_multi.py 2>&1 | tee -a $OUT_DIR/train.log
