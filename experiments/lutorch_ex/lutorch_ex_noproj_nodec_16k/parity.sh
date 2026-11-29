set -o pipefail
W=$HOME/work/lutorch_nodec; source $W/env.sh; cd $TRAIN_MULTI_DIR
mkdir -p $HOME/work/runs/nodec
for c in ${CFGS:-t64 t128 t256}; do for k in conf_n1 fconf_n1; do
export CART=$k ABL47_CONFIG=$PWD/lutorch_ex_noproj_nodec_16k/nodec_$c.json OUT_DIR=$HOME/work/runs/nodec/par_${c}_$k RUN_TAG=par EXP_NAME=par_$k SMOKE_STEPS=60 SMOKE_EVAL_EVERY=60 WANDB_MODE=disabled
rm -rf $OUT_DIR; timeout 2400 python -u train_multi.py > ~/work/runs/nodec/par_${c}_$k.log 2>&1; echo $c $k rc=$?; grep -E "params=|^step +(1|5|20|40|60) |VAL|Error|error" ~/work/runs/nodec/par_${c}_$k.log | tail -12; done; done
echo ALLDONE
