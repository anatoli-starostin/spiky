#!/usr/bin/env python
"""Regenerate research/tally_transformer/results/series_nap_sweep_h100/ (README + per-run files) from the run folders."""
import os, csv, json, re, shutil, statistics
HOME = os.path.expanduser("~")
ROOT = os.environ.get("CHAIN_ROOT", f"{HOME}/work/runs/nap")
DST = f"{HOME}/work/wt/ml-nap/research/tally_transformer/results/series_nap_sweep_h100"
CFG = f"{HOME}/work/wt/noproj-nap/experiments/lutorch_ex/lutorch_ex_noproj_nap_sweep_16k"
STEPS = [2000, 4000, 8000, 12000, 16000]
CTRL_N = 1.1724
RUNS = [("pm", "PARAM-MATCHED", 10, 16, "16 * 2^10 = 16384 cells per head = 64 * 2^8"),
        ("tph", "TPH-MATCHED", 10, 64, "4x the table parameters of the control"),
        ("pd", "PROBE-DENSITY-MATCHED", 10, 51, "51 * 10 = 510 probes per head (control 64 * 8 = 512)")]
nm = lambda r: f"lutorch_ex_noproj_nap10_{r}_16k"
def metrics(p):
    rows = {}
    if os.path.exists(p):
        for x in csv.DictReader(open(p)): rows[int(x["step"])] = float(x["val_bpb"])
    return rows
def ms_median(p):
    ms = []
    if os.path.exists(p):
        for l in open(p, errors="replace"):
            m = re.match(r"^step\s+(\d+) loss=\S+ ema=\S+ tv=\S+ lr=\S+ step_ms=(\d+)", l)
            if m and int(m.group(1)) >= 100: ms.append(int(m.group(1)))
    return statistics.median(ms) if ms else None
def f(x): return "-" if x is None else f"{x:.4f}"
def fm(x): return "-" if x is None else f"{x:.0f}"
# control: steps <= 5000 from the 5k16s run (same 16K schedule; the control resumed from its step-5000 checkpoint), then the 16k run
cm = metrics(f"{HOME}/work/runs/lutorch_ex_conf_n1_single_noproj_5k16s/metrics.csv"); cm.update(metrics(f"{HOME}/work/runs/lutorch_ex_conf_n1_single_noproj_16k/metrics.csv"))
def ms_csv(p): return statistics.median(float(x["step_ms"]) for x in csv.DictReader(open(p)))
cms = statistics.median([ms_csv(f"{HOME}/work/runs/lutorch_ex_conf_n1_single_noproj_5k16s/metrics.csv"), ms_csv(f"{HOME}/work/runs/lutorch_ex_conf_n1_single_noproj_16k/metrics.csv")])
ds = []
for r, label, nap, tph, why in RUNS:
    od = f"{ROOT}/{nm(r)}"; d = dict(run=r, label=label, nap=nap, tph=tph, why=why, od=od, bpb={}, status="pending")
    if os.path.isdir(od):
        d["bpb"] = metrics(f"{od}/metrics.csv"); d["ms"] = ms_median(f"{od}/train.log")
        if os.path.exists(f"{od}/failed.json"): j = json.load(open(f"{od}/failed.json")); d["status"] = f"FAILED: diverged at step {j['step']} ({j['reason'][:120]})"
        elif os.path.exists(f"{od}/infra_failed.json"): d["status"] = "INFRA-FAILED (crashed twice)"
        elif os.path.exists(f"{od}/summary.json") and json.load(open(f"{od}/summary.json")).get("n_steps") == 16000:
            d["status"] = "done"; d["summary"] = json.load(open(f"{od}/summary.json"))
        else: d["status"] = f"running / interrupted (last val step {max(d['bpb']) if d['bpb'] else '-'})"
        if os.path.exists(f"{od}/s3.json"): d["s3"] = json.load(open(f"{od}/s3.json")).get("ckpt_s3")
    ds.append(d)
L = ["""# No-projection control: nap sweep, nap = 10 (ds-h100-anatoly half; gpustar-lab runs nap = 6)

Fork of the no-projection control `lutorch_ex_conf_n1_single_noproj_16k` (val 1.1724): LUTSpec h_in = 1, h_out = 8, d_in = 384, d_out = 48,
`anchor_mode = 'single'`, 6 blocks, score abs margins + sigmoid gate, table dropout 0.2, cell TV lambda 10, seed 1, 16000 steps, same lr /
schedule / everything else. **Only `lut_n_anchor_pairs` (nap) and `lut_tables_per_head` (tph) change** (configs: spiky branch
`experiment/noproj-nap-sweep-h100`, `experiments/lutorch_ex/lutorch_ex_noproj_nap_sweep_16k/nap10_<run>.json`; the control config is
`lutorch_ex_conf_n1_single_noproj_5k16s/config.json`). Total tables per layer = 8 * tph. Trained with `FusedConfidenceLUT` (`fconf_n1`);
the control used the reference class `ConfidenceLUT` (`conf_n1`): 60-step parity check below. Delta = val bpb - 1.1724 (control); |delta| < 0.004 is noise.

| run | what is matched | nap | tph | tables/layer | cells/head (tph * 2^nap) | probes/head (tph * nap) |
|---|---|---|---|---|---|---|
| control | - | 8 | 64 | 512 | 16384 | 512 |"""]
for d in ds: L[0] += f"\n| `{nm(d['run'])}` | {d['label']}: {d['why']} | {d['nap']} | {d['tph']} | {8*d['tph']} | {d['tph']*2**d['nap']} | {d['tph']*d['nap']} |"
L.append("\n## Results (val bpb)\n\n| run | status | " + " | ".join(str(s) for s in STEPS) + " | final delta vs control | total params | ms/step (median) | W&B | checkpoint |\n|" + "---|" * (len(STEPS) + 7))
L.append(f"| control (nap 8, tph 64) | done | " + " | ".join(f(cm.get(s)) for s in STEPS) + f" | - | 67,350,540 | {fm(cms)} (reference class, median of eval-step times) | `lutorch_ex_conf_n1_single_noproj_16k` | - |")
for d in ds:
    p = d.get("summary", {}).get("total_params")
    row = " | ".join(f(d["bpb"].get(s)) for s in STEPS)
    delta = f"{d['bpb'][16000]-CTRL_N:+.4f}" if 16000 in d["bpb"] else "-"
    L.append(f"| `{nm(d['run'])}` | {d['status']} | {row} | {delta} | {f'{p:,}' if p else '-'} | {fm(d.get('ms'))} | `{nm(d['run'])}` | {d.get('s3') or '-'} |")
L.append("\n## Delta vs control (val bpb - control at the same step)\n\n| run | " + " | ".join(str(s) for s in STEPS) + " |\n|" + "---|" * (len(STEPS) + 1))
for d in ds: L.append(f"| `{nm(d['run'])}` | " + " | ".join(f"{d['bpb'][s]-cm[s]:+.4f}" if s in d["bpb"] and s in cm else "-" for s in STEPS) + " |")
L.append("""
## Notes

* Control values at steps <= 5000 come from `lutorch_ex_conf_n1_single_noproj_5k16s` (the same 16K schedule cut at step 5000; the control run resumed from its step-5000 checkpoint).
* Fused vs reference parity (60 steps, same seed, train loss at step 60; reference `conf_n1` / fused `fconf_n1`): pm 7.5982 / 7.5979 (val bpb 2.3360 / 2.3358), tph 7.4987 / 7.4984 (2.3030 / 2.3030), pd 7.5232 / 7.5221 (2.3108 / 2.3108). Same params and step-1 loss; the fused class was used for all three runs.
* Params: pm has 67,350,540 parameters = the control's (identical table parameters, 16 * 2^10 = 64 * 2^8 cells per head); tph 180,596,748; pd 149,925,900.
* ms/step column: median of the per-step times printed every 20 steps (step >= 100); the control row is the median of its eval-step times and used the (slower) reference class.
* Cell-TV scale: `cell_tv_penalty` is the MEAN over Hamming-1 cell pairs and tables (per-pair squared difference, d_out summed), so the lambda = 10 penalty does not grow with table count or size; kept at 10 for all runs.
* W&B: project `deepspike-inc/tally_transformer`, group `lutorch_ex`, tags include `nap_sweep`, `nap10`, `no-input-projection`, `single-probe`.
""")
os.makedirs(DST, exist_ok=True)
open(f"{DST}/README.md", "w").write("\n".join(L))
for d in ds:
    o = f"{DST}/{nm(d['run'])}"
    if not os.path.isdir(d["od"]): continue
    os.makedirs(o, exist_ok=True)
    shutil.copy(f"{CFG}/nap10_{d['run']}.json", f"{o}/config.json")
    for fn in ("metrics.csv", "summary.json", "summary_failed.json", "failed.json", "s3.json", "final_stats.json"):
        if os.path.exists(f"{d['od']}/{fn}"): shutil.copy(f"{d['od']}/{fn}", o)
    if os.path.exists(f"{d['od']}/train.log"):
        keep = [l for l in open(f"{d['od']}/train.log", errors="replace") if re.match(r"^(step|\[VAL\]|\[init\]|CART=|=== )", l)]
        open(f"{o}/train.log", "w").writelines(keep[-1500:])
