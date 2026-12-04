#!/bin/bash
# Full pipeline: fp32 extraction (100k train + 10k heldout), bf16 comparison on 160 seqs, upload to a NEW s3 path.
set -o pipefail
set -e
W=$HOME/work
REPO=$W/wt/ffn-dataset/experiments/lut_nanochat
cd $REPO/nanochat
source $W/ffn_ds_env.sh   # PY
export NANOCHAT_BASE_DIR=$W/tasks/t-20261204224129977439f299fd/base TORCH_EXTENSIONS_DIR=$W/torch_ext/lut_nanochat PYTHONPATH=$PWD HF_HOME=$W/.cache/huggingface
S=$REPO/analysis/ffn_dataset/extract_ffn_pairs.py
OUT=$W/ffn_dataset_d24adamw_L12
BPB="re-eval (base_eval-style, bos-bestfit val): 0.763175 (80*524288 tok, dbs16), 0.764246 (40*524288 tok); meta val_bpb 0.763161"
NANOCHAT_DTYPE=float32 $PY $S gen --out $OUT --bpb-note "$BPB" 2>&1 | tee $OUT.gen.log
NANOCHAT_DTYPE=bfloat16 $PY $S gen --out $W/ffn_ds_bf16cmp --n-seq-train 160 --n-seq-heldout 16 > $W/ffn_ds_bf16cmp.log 2>&1
echo "== bf16 (eval numerics) vs fp32 extraction, first 1280 pairs" | tee $OUT.compare.log
$PY $S compare --a $OUT --b $W/ffn_ds_bf16cmp 2>&1 | tee -a $OUT.compare.log
export AWS_ACCESS_KEY_ID="$DEEPSPIKE_DATA_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$DEEPSPIKE_DATA_SECRET_ACCESS_KEY" AWS_ENDPOINT_URL_S3=https://storage.eu-north1.nebius.cloud AWS_DEFAULT_REGION=eu-north1
DST=s3://deepspike-data/anatoly/lut_nanochat/ffn_dataset_d24adamw_L12/
if [ -n "$($W/envs/awscli/bin/aws s3 ls $DST)" ]; then echo "DST exists, abort"; exit 1; fi
cp $OUT.compare.log $OUT/bf16_vs_fp32_compare.log
$W/envs/awscli/bin/aws s3 cp --recursive $OUT $DST
$W/envs/awscli/bin/aws s3 ls --human-readable $DST
