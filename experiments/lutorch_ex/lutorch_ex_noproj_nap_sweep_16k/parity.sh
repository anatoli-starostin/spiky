set -o pipefail
W=$HOME/work/lutorch_nap; source $W/env.sh; cd $TRAIN_MULTI_DIR
mkdir -p $HOME/work/runs/nap
for c in ${CFGS:-pm tph pd}; do for k in conf_n1 fconf_n1; do
export CART=$k ABL47_CONFIG=$PWD/lutorch_ex_noproj_nap_sweep_16k/nap10_$c.json OUT_DIR=$HOME/work/runs/nap/par_${c}_$k RUN_TAG=par EXP_NAME=par_$k SMOKE_STEPS=60 SMOKE_EVAL_EVERY=60 WANDB_MODE=disabled
rm -rf $OUT_DIR; timeout 2400 python -u train_multi.py > ~/work/runs/nap/par_${c}_$k.log 2>&1; echo $c $k rc=$?; grep -E "params=|^step +(1|5|20|40|60) |VAL|Error|error" ~/work/runs/nap/par_${c}_$k.log | tail -12; done; done
echo ALLDONE
