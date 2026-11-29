#!/usr/bin/env python
"""Chain: the 3 no-decompress one-head runs (t64/t128/t256) (16000 steps, seed 1, CART=fconf_n1 unless CHAIN_CART), one after another.
Restartable: a run with summary.json (n_steps 16000) or failed.json is skipped; an interrupted run resumes from its ckpt.
Divergence (train_multi exit 42 / NaN/inf / loss > 10 after step 500) -> run stopped, failed.json, chain continues.
Infra crash -> one retry (resume from ckpt)."""
import os, sys, re, json, math, time, subprocess
HOME = os.path.expanduser("~"); W = f"{HOME}/work/lutorch_nodec"
RUNS = ["t64", "t128", "t256"]
CART = os.environ.get("CHAIN_CART", "fconf_n1")
N_STEPS = int(os.environ.get("CHAIN_STEPS", "16000"))
ROOT = os.environ.get("CHAIN_ROOT", f"{HOME}/work/runs/nodec")
TM = f"{HOME}/work/wt/noproj-nodec/experiments/lutorch_ex"
CFGDIR = f"{TM}/lutorch_ex_noproj_nodec_16k"
EVENTS = f"{ROOT}/chain_events.log"
S3 = "s3://deepspike-data/anatoly/tally_transformer"
SMOKE = os.environ.get("CHAIN_SMOKE")
RUNS = os.environ.get("CHAIN_RUNS", ",".join(RUNS)).split(",")
os.makedirs(ROOT, exist_ok=True)

def ev(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    open(EVENTS, "a").write(line + "\n")

def name(run): return f"lutorch_ex_noproj_nodec_{run}_16k" + (os.environ.get("NAME_SUFFIX", ""))
def outdir(run): return f"{ROOT}/{name(run)}"

def done(run):
    p = f"{outdir(run)}/summary.json"
    if os.path.exists(p):
        try: return json.load(open(p)).get("n_steps") == N_STEPS
        except Exception: return False
    return False

def env_for(run):
    e = dict(os.environ)
    src = subprocess.run(["bash", "-c", f"source {W}/env.sh >/dev/null 2>&1; env -0"], capture_output=True).stdout.split(b"\0")
    for kv in src:
        if b"=" in kv:
            k, v = kv.decode().split("=", 1); e[k] = v
    e.update(CART=CART, ABL47_CONFIG=f"{CFGDIR}/nodec_{run}.json", OUT_DIR=outdir(run), RUN_TAG="16k", EXP_NAME=name(run),
             EXTRA_TAGS=f"lutorch_ex,{CART},single-probe,no-input-projection,16k,conf-score,nodec,one_head,nodec_{run}" + (",smoke" if SMOKE else ""),
             CKPT_EVERY="1000")
    for k in ("SMOKE_STEPS", "SMOKE_EVAL_EVERY", "WANDB_MODE"): e.pop(k, None)
    if SMOKE: e.update(SMOKE_STEPS=SMOKE, SMOKE_EVAL_EVERY=SMOKE)
    return e

STEP = re.compile(r"^step\s+(\d+) loss=(\S+)")
VAL = re.compile(r"^\[VAL\] step (\d+): bpb=(\S+)")

def bad(x):
    try: v = float(x)
    except ValueError: return True
    return not math.isfinite(v)

def stop(p):
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill()

def train_once(run, attempt):
    od = outdir(run); os.makedirs(od, exist_ok=True)
    log = open(f"{od}/train.log", "a"); log.write(f"\n=== attempt {attempt} {time.ctime()} ===\n"); log.flush()
    p = subprocess.Popen(["python", "-u", "train_multi.py"], env=env_for(run), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=TM)
    last_step, last = 0, ""
    for line in p.stdout:
        log.write(line); log.flush(); last = line
        m = STEP.match(line)
        if m:
            last_step = int(m.group(1))
            if last_step > 500 and (bad(m.group(2)) or float(m.group(2)) > 10):
                ev(f"{run}: DIVERGED at step {last_step}: loss={m.group(2)} -> stopping run"); stop(p)
                return "diverged", dict(step=last_step, reason=f"loss={m.group(2)} at step {last_step} (NaN/inf or >10 after step 500)")
        m = VAL.match(line)
        if m:
            if int(m.group(1)) > 500 and (bad(m.group(2)) or float(m.group(2)) > 10):
                ev(f"{run}: DIVERGED at eval step {m.group(1)}: bpb={m.group(2)} -> stopping run"); stop(p)
                return "diverged", dict(step=int(m.group(1)), reason=f"val bpb={m.group(2)} at step {m.group(1)}")
            ev(f"{run}: val step {m.group(1)} bpb={m.group(2)}")
    rc = p.wait()
    if rc == 42:
        return "diverged", dict(step=last_step, reason=last.strip() or "train_multi DIVERGED stop (exit 42)")
    return ("ok" if rc == 0 else "crashed"), dict(rc=rc, last_step=last_step, last_line=last.strip())

def s3env():
    e = env_for("t64")
    e.update(AWS_ACCESS_KEY_ID=os.environ["DEEPSPIKE_DATA_ACCESS_KEY_ID"], AWS_SECRET_ACCESS_KEY=os.environ["DEEPSPIKE_DATA_SECRET_ACCESS_KEY"],
             AWS_ENDPOINT_URL_S3="https://storage.eu-north1.nebius.cloud", AWS_DEFAULT_REGION="eu-north1")
    return e

def upload_ckpt(run):
    if SMOKE: return None
    ck = f"{outdir(run)}/ckpt.pt"; dst = f"{S3}/{name(run)}/ckpt/ckpt.pt"; aws = os.environ.get("AWS_BIN", f"{HOME}/work/envs/awscli/bin/aws")
    e = s3env()
    ls = subprocess.run([aws, "s3", "ls", dst], env=e, capture_output=True, text=True)
    if ls.stdout.strip():
        ev(f"{run}: S3 path already exists, NOT overwriting: {dst}"); return None
    r = subprocess.run(["timeout", "1500", aws, "s3", "cp", ck, dst, "--only-show-errors"], env=e, capture_output=True, text=True)
    ls = subprocess.run([aws, "s3", "ls", dst], env=e, capture_output=True, text=True)
    ok = r.returncode == 0 and ls.stdout.split()[2:3] == [str(os.path.getsize(ck))]
    ev(f"{run}: ckpt upload {'OK' if ok else 'FAILED ' + r.stderr[-300:]} -> {dst} ({ls.stdout.strip()})")
    return dst if ok else None       # the local ckpt is kept (needed if a resume is ever wanted); verified size equal on S3

def tag_failed(run):
    try:
        import wandb
        api = wandb.Api(overrides=dict(base_url=os.environ["WANDB_BASE_URL"], entity="deepspike-inc"))
        r = api.run(f"deepspike-inc/tally_transformer/{name(run)}"); r.tags = list(r.tags) + ["diverged", "failed"]; r.update()
    except Exception as ex:
        ev(f"{run}: could not tag W&B run failed: {ex}")

def publish(msg):
    if SMOKE: return
    r = subprocess.run(["python", f"{W}/make_results.py"], capture_output=True, text=True)
    if r.returncode: ev(f"make_results failed: {r.stderr[-400:]}"); return
    ev(f"results published ({msg}): " + subprocess.run(["bash", f"{W}/publish.sh", msg], capture_output=True, text=True).stdout[-300:].strip())

def run_one(run):
    od = outdir(run)
    if done(run): ev(f"{run}: summary.json with step {N_STEPS} exists -> skip"); return
    if os.path.exists(f"{od}/failed.json"): ev(f"{run}: failed.json exists -> skip"); return
    ev(f"{run}: START ({name(run)}, CART={CART})")
    t0 = time.time(); status = None
    for attempt in (1, 2):
        status, info = train_once(run, attempt)
        if status != "crashed": break
        ev(f"{run}: CRASH attempt {attempt}: {info}")
        if attempt == 2: break
        ev(f"{run}: retrying once (resumes from ckpt if one exists)")
    if status == "diverged":
        json.dump(dict(status="diverged", **info), open(f"{od}/failed.json", "w"))
        tag_failed(run); publish(f"{run} FAILED (diverged)"); return
    if status == "crashed":
        json.dump(dict(status="infra_failed", **info), open(f"{od}/infra_failed.json", "w"))
        publish(f"{run} infra failure"); return
    s = json.load(open(f"{od}/summary.json"))
    ev(f"{run}: DONE best val bpb={s['best_val_bpb']:.4f} final={s.get('final_val_bpb')} hours={s['hours']} params={s['total_params']:,} ({(time.time()-t0)/60:.0f} min wall)")
    up = upload_ckpt(run)
    json.dump(dict(ckpt_s3=up), open(f"{od}/s3.json", "w"))
    publish(f"{run} done")

if __name__ == "__main__":
    ev(f"CHAIN START runs={RUNS} CART={CART} steps={N_STEPS}")
    for r in RUNS:
        try: run_one(r)
        except Exception as ex:
            ev(f"{r}: chain error {type(ex).__name__}: {ex} (continuing)")
    ev("CHAIN DONE")
