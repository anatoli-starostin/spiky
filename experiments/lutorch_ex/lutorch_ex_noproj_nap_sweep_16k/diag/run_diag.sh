#!/bin/bash
# usage: run_diag.sh SCRIPT.py [args]   (RTX 5090, gpustar-lab; no training)
HERE=$(cd "$(dirname "$0")" && pwd)
source $HOME/work/envs/deepspike-ml-env.sh
W=$HOME/work/lutorch16k; NP=$W/noproj
export NANOCHAT_BASE_DIR=$HOME/work/nanochat_base NANOCHAT_ROOT=$HOME/work/repos/karpathy/nanochat
export TOOLS_DIR=$W/tools PYTHONPATH=$W/stubs:$NP/xspiky MPLBACKEND=Agg MPLCONFIGDIR=$HOME/work/.cache/mpl
cd $HERE
python -u "$@"
