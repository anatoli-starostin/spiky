# env for the noproj nodec (source me)
export CUDA_HOME=/usr/local/cuda
export TORCH_EXTENSIONS_DIR=$HOME/work/torch_ext/noproj-nodec
export PATH=$HOME/work/envs/deepspike-ml-torch291/bin:$PATH
export AWS_BIN=$HOME/work/envs/awscli/bin/aws
W=$HOME/work/lutorch_nodec
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$HOME/work/lutorch_inproj/tools PYTHONPATH=$W/stubs:$W/xspiky
export TRAIN_MULTI_DIR=$HOME/work/wt/noproj-nodec/experiments/lutorch_ex
export NO_INPUT_PROJ=1 NO_DECOMPRESS=1 ANCHOR_MODE=single DIVERGE_AFTER_STEP=500 CKPT_EVERY=1000
export WANDB_API_KEY=$WANDB_DEEPSPIKE_API_KEY WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_ENTITY=deepspike-inc WANDB_PROJECT=tally_transformer WANDB_RUN_GROUP=lutorch_ex WANDB_PROJECT_OVERRIDE=tally_transformer
export WANDB_DIR=$W/wandb_run WANDB_CACHE_DIR=$W/.wandb_cache WANDB_CONFIG_DIR=$W/.wandb_config WANDB_DATA_DIR=$W/.wandb_data
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR $WANDB_CONFIG_DIR $WANDB_DATA_DIR $TORCH_EXTENSIONS_DIR
