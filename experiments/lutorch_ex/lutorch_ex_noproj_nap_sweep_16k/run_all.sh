#!/bin/bash
# ONE restartable chain for the gpustar-lab half of the nap sweep (nap=6): smoke is done separately (smoke.sh); here the 3 runs one after
# another; a run whose summary.json says step 16000 is skipped; a failing/diverged run does not stop the chain; checkpoint upload + size check per run.
# usage: run_all.sh   (outside the sandbox: W&B + S3)
HERE=$(cd "$(dirname "$0")" && pwd); W=$HOME/work; NP=$W/lutorch16k/noproj; OUT_ROOT=${OUT_ROOT:-$NP/out}
export PATH=$W/envs/cc-shim:$PATH
export AWS_ACCESS_KEY_ID=$DEEPSPIKE_DATA_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$DEEPSPIKE_DATA_SECRET_ACCESS_KEY AWS_ENDPOINT_URL_S3=https://storage.eu-north1.nebius.cloud AWS_DEFAULT_REGION=eu-north1
AWS=$W/envs/awscli/bin/aws
# class per run (60-step parity vs reference, see README): pm = reference ConfidenceLUT (fused agrees only to ~3 digits there and is slower), tph/pd = fused; nap4_pm: fused agrees to 4+ digits at step 60 (7.4773 vs 7.4773) but is 3.3x slower (1303 vs 390 ms/step) -> reference
cart_of() { case $1 in nap6_pm|nap4_pm) echo conf_n1;; nap4_manifesto_hard) echo fmh;; *) echo fconf_n1;; esac; }
for r in ${RUNS:-nap6_pm nap6_tph nap6_pd}; do
  name=$(python3 -c "import json;print(json.load(open('$HERE/$r.json'))['exp_name'])"); d=$OUT_ROOT/$name
  if python3 -c "import json,sys;sys.exit(0 if json.load(open('$d/summary.json')).get('step')==16000 else 1)" 2>/dev/null; then echo "[chain] skip $name (done)"; continue; fi
  echo "[chain] $(date -u +%FT%TZ) START $name"; rm -f $d/status.txt $d/summary_failed.json; mkdir -p $d
  for attempt in 1 2; do
    CART=$(cart_of $r) bash $HERE/run_one.sh $r $d; rc=${PIPESTATUS[0]}
    echo "[chain] $(date -u +%FT%TZ) $name attempt $attempt exit $rc"
    [ $rc -eq 0 ] && break
    [ $rc -eq 42 ] && break                      # diverged: failure policy, no retry, no tuning
    sleep 20                                     # infrastructure crash: retry once (resumes from the last 1000-step checkpoint)
  done
  if [ $rc -eq 42 ]; then echo "[chain] $name FAILED (diverged): $(python3 -c "import json;print(json.load(open('$d/summary_failed.json'))['reason'])")"; continue
  elif [ $rc -ne 0 ]; then echo "FAILED: crashed (exit $rc) twice, see train.log" > $d/status.txt; echo "[chain] $name FAILED (crash)"; continue; fi
  S3=s3://deepspike-data/anatoly/tally_transformer/$name/ckpt/ckpt.pt
  if [ -n "$(timeout 120 $AWS s3 ls $S3 2>/dev/null)" ]; then echo "[chain] $name: REFUSING to overwrite $S3"; continue; fi
  for t in 1 2; do timeout 1800 $AWS s3 cp --no-progress $d/ckpt.pt $S3 && break; sleep 30; done
  LOC=$(stat -c %s $d/ckpt.pt); REM=$(timeout 120 $AWS s3 ls $S3 | awk '{print $3}')
  echo "[chain] $name ckpt local=$LOC remote=$REM"; [ "$LOC" = "$REM" ] && echo $S3 > $d/uploaded.txt && echo "[chain] $name UPLOAD VERIFIED $S3" || echo "[chain] $name UPLOAD MISMATCH"
  echo "[chain] $(date -u +%FT%TZ) $name DONE"
done
echo "[chain] ALL DONE"
