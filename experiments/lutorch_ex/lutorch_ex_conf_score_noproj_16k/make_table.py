"""Results README for the no-projection conf-score 16K series. usage: make_table.py OUT_ROOT RESULTS_DIR"""
import os, sys, csv, json, shutil, statistics
OUT, RES = sys.argv[1], sys.argv[2]
RUNS = [("relu_nogate","relu","none","none","-"),("relu_gate","relu","none","sigmoid","all"),("sum_abs_margins","abs","none","none","-"),
        ("relu_gate_positive","relu","none","sigmoid","positive"),("relu_popcount_gate","relu","popcount","sigmoid","all"),
        ("relu2_gate","relu2","none","sigmoid","all"),("silu_gate","silu","none","sigmoid","all"),("gelu_gate","gelu","none","sigmoid","all"),
        ("sq_margin_gate","square","none","sigmoid","all")]
BASE, RG, STEPS = 1.1724, 1.1792, (2000, 4000, 8000, 12000, 16000)
WB = "https://forge.coreweave.com/wandb/deepspike-inc/tally_transformer/runs/"
S3 = "s3://deepspike-data/anatoly/tally_transformer/{}/ckpt/ckpt.pt"
def rd(p):
    try: return json.load(open(p))
    except Exception: return None
os.makedirs(RES, exist_ok=True)
rows, notes = [], []
for r, mf, mn, g, gb in RUNS:
    name = f"lutorch_ex_noproj_{r}_16k"; d = os.path.join(OUT, name)
    summ, fail = rd(f"{d}/summary.json"), rd(f"{d}/summary_failed.json")
    try: m = {int(x["step"]): x for x in csv.DictReader(open(f"{d}/metrics.csv"))}
    except Exception: m = {}
    st = open(f"{d}/status.txt").read().strip() if os.path.exists(f"{d}/status.txt") else ""
    if summ and summ.get("step") == 16000: status = "ok"
    elif fail: status = f"FAILED: {fail['reason']}"
    elif st: status = st
    elif m: status = f"running (step {max(m)})"
    else: status = "pending"
    cur = {s: float(m[s]["val_bpb"]) for s in STEPS if s in m}
    fin = cur.get(16000)
    ms = [float(x["step_ms"]) for x in m.values()]
    msstr = f"{statistics.mean(ms):.0f}" if ms else "-"
    delta = f"{fin-BASE:+.4f}" if fin is not None else "-"
    deltarg = f"{fin-RG:+.4f}" if fin is not None else "-"
    cells = [f"{cur[s]:.4f}" if s in cur else "-" for s in STEPS]
    s3 = S3.format(name) if os.path.exists(f"{d}/uploaded.txt") else "(not uploaded)"
    rows.append(f"| {r} | {mf} | {mn} | {g} | {gb} | {cells[-1] if fin is not None else '-'} | " + " | ".join(cells[:-1]) + f" | {delta} | {deltarg} | {msstr} | {status} |")
    notes.append(f"| [{name}]({WB}{name}) | `{s3}` |")
    if m or summ or fail:
        os.makedirs(f"{RES}/{name}", exist_ok=True)
        for f in ("metrics.csv", "summary.json", "summary_failed.json", "status.txt"):
            if os.path.exists(f"{d}/{f}"): shutil.copy(f"{d}/{f}", f"{RES}/{name}/{f}")
txt = f"""# Generalised confidence score, 16K series, NO-PROJECTION half (RTX 5090, gpustar-lab)

Geometry: the 'no projection' control = single-coordinate probes (fan-out, `anchor_mode="single"`, no input projection), N=384, h_in=1, h_out=8,
tph=64, nap=8, d_in=384, d_out=48 (512 tables/layer), output decompress Linear(384,384) kept, 6 layers, n_embd 384, ConfidenceLUT read_top_n=1,
table/head dropout 0.2, cell-TV penalty (lambda 10), lr 3e-4, 16K schedule (warm-up 1600, cosine to 0.1x), seed 1, 16000 steps from scratch,
67.35M params, eval every 500. Everything except the four score keys (`lut_conf_margin_fn`, `lut_conf_margin_norm`, `lut_conf_score_gate`,
`lut_conf_gate_bits`) is identical across runs and identical to the control `lutorch_ex_conf_n1_single_noproj_16k` (old score = abs margins, sigmoid gate, no
normalisation), which is the **base: val bpb {BASE} at 16000 (1.2997 at 5000)** and was not rerun (W&B `lutorch_ex_conf_n1_single_noproj_16k_merged`).

Class: **FusedConfidenceLUT (`CART=fconf_n1`)**, chosen after a parity check against the reference `ConfidenceLUT` (`CART=conf_n1`) on this geometry
(relu_gate config, 60 steps, seed 1: train losses agree to 4 digits at steps 1-60, val bpb 2.3240 fused vs 2.3242 reference; ~8% faster: ~110 vs ~120 ms/step).
The class is logged in the W&B config (`cart_class`, `cart`) of every run.

Code: spiky branch `experiment/conf-score-noproj-16k` (the generalised score library `experiment/conf-score-generalized` @ 1b79b3b2 + the no-projection
geometry + `experiments/lutorch_ex/lutorch_ex_conf_score_noproj_16k/`: configs, `run_one.sh`, `chain.sh`, `make_table.py`).

| run | margin_fn | margin_norm | score_gate | gate_bits | final val bpb (16000) | 2000 | 4000 | 8000 | 12000 | delta vs {BASE} | delta vs relu_gate ({RG}) | ms/step | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (control, old score; not rerun) | abs | none | sigmoid | all | {BASE} | - | - | - | - | 0 | - | - | ok (reference) |
""" + "\n".join(rows) + f"""

Differences below about 0.004 bpb are inconclusive with one seed (seed 1 only). ms/step = mean of the per-step time logged at the eval steps (metrics.csv `step_ms`).
Failure policy: a run whose train loss is NaN/inf or > 10 after step 500 is stopped, marked FAILED with the step, and the chain continues; nothing is tuned.

## W&B runs (deepspike-inc/tally_transformer, group `lutorch_ex`, logged live) and checkpoints

| W&B run | checkpoint (final step, model + optimizer) |
|---|---|
""" + "\n".join(notes) + "\n"
open(f"{RES}/README.md", "w").write(txt)
print(txt)
