#!/usr/bin/env python
"""Regenerate research/tally_transformer/results/series_nodec_16k/ (README + per-run files) from the run folders."""
import os, csv, json, re, shutil, statistics
HOME = os.path.expanduser("~")
ROOT = os.environ.get("CHAIN_ROOT", f"{HOME}/work/runs/nodec")
DST = f"{HOME}/work/wt/ml-nodec/research/tally_transformer/results/series_nodec_16k"
CFG = f"{HOME}/work/wt/noproj-nodec/experiments/lutorch_ex/lutorch_ex_noproj_nap_sweep_16k"
STEPS = [2000, 4000, 8000, 12000, 16000]
CTRL_N = 1.1724
RUNS = [("t64", "PARAM-MATCHED", 64, "64 * 256 * 384 = 6.29M table params/layer = the control's 512 * 256 * 48"),
        ("t128", "2x tables", 128, "2x the control's table parameters"),
        ("t256", "4x tables", 256, "4x the control's table parameters")]
nm = lambda r: f"lutorch_ex_noproj_nodec_{r}_16k"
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
for r, label, tph, why in RUNS:
    od = f"{ROOT}/{nm(r)}"; d = dict(run=r, label=label, nap=8, tph=tph, why=why, od=od, bpb={}, status="pending")
    if os.path.isdir(od):
        d["bpb"] = metrics(f"{od}/metrics.csv"); d["ms"] = ms_median(f"{od}/train.log")
        if os.path.exists(f"{od}/failed.json"): j = json.load(open(f"{od}/failed.json")); d["status"] = f"FAILED: diverged at step {j['step']} ({j['reason'][:120]})"
        elif os.path.exists(f"{od}/infra_failed.json"): d["status"] = "INFRA-FAILED (crashed twice)"
        elif os.path.exists(f"{od}/summary.json") and json.load(open(f"{od}/summary.json")).get("n_steps") == 16000:
            d["status"] = "done"; d["summary"] = json.load(open(f"{od}/summary.json"))
        else: d["status"] = f"running / interrupted (last val step {max(d['bpb']) if d['bpb'] else '-'})"
        if os.path.exists(f"{od}/s3.json"): d["s3"] = json.load(open(f"{od}/s3.json")).get("ckpt_s3")
    ds.append(d)
L = ["""# No input projection, NO decompression, one head with full-width cells (ds-h100-anatoly)

Fork of the no-projection control `lutorch_ex_conf_n1_single_noproj_16k` (val 1.1724): same 6-layer model (n_embd 384), score abs margins + sigmoid gate,
`anchor_mode = 'single'` (single raw-coordinate probes), nap = 8, table dropout 0.2, cell TV lambda 10, seed 1, 16000 steps, same lr / schedule /
regularisation. **Only the cartridge geometry changes**: ONE head with FULL-WIDTH outputs and no decompress layer:
`LUTSpec(h_in=1, h_out=1, nap=8, d_in=384, d_out=384, tph=<tables per layer>)`, and a thin `DirectCartridge` wrapper (`experiments/lutorch_ex/noproj_geometry.py`; `ProjectionMHL` refuses compress=False + decompress=False, so the cartridge is reshaped [B,384] -> [B,1,384] -> [B,384] directly).
Each cell stores a 384-d vector, so table params/layer = tph * 256 * 384. Control: h_out = 8, d_out = 48, tph = 64 (512 tables/layer) + a 384x384 decompress Linear (with bias) per layer.
Configs: spiky branch `experiment/noproj-nodec`, `experiments/lutorch_ex/lutorch_ex_noproj_nodec_16k/nodec_<run>.json` (control config: `control_ref.json`;
only exp_name, lut_n_heads = 1, lut_inner_out_dim = 384, lut_tables_per_head, lut_n_anchor_pairs = 8 differ). Delta = val bpb - 1.1724; |delta| < 0.004 is noise.

| run | what is matched | tables/layer (1 head) | table params/layer |
|---|---|---|---|
| control | - | 512 (8 heads x 64), d_out 48 | 6,291,456 (+147,840 decompress) |"""]
for d in ds: L[0] += f"\n| `{nm(d['run'])}` | {d['label']}: {d['why']} | {d['tph']} | {d['tph']*256*384:,} |"
L.append("\n## Results (val bpb)\n\n| run | status | " + " | ".join(str(s) for s in STEPS) + " | final delta vs control | total params | ms/step (median) | W&B | checkpoint |\n|" + "---|" * (len(STEPS) + 7))
L.append(f"| control (8 heads x tph 64, d_out 48, + decompress) | done | " + " | ".join(f(cm.get(s)) for s in STEPS) + f" | - | 67,350,540 | {fm(cms)} (reference class, median of eval-step times) | `lutorch_ex_conf_n1_single_noproj_16k` | - |")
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
* NOTES_PLACEHOLDER
""")
os.makedirs(DST, exist_ok=True)
open(f"{DST}/README.md", "w").write("\n".join(L))
for d in ds:
    o = f"{DST}/{nm(d['run'])}"
    if not os.path.isdir(d["od"]): continue
    os.makedirs(o, exist_ok=True)
    shutil.copy(f"{CFG}/nodec_{d['run']}.json", f"{o}/config.json")
    for fn in ("metrics.csv", "summary.json", "summary_failed.json", "failed.json", "s3.json", "final_stats.json"):
        if os.path.exists(f"{d['od']}/{fn}"): shutil.copy(f"{d['od']}/{fn}", o)
    if os.path.exists(f"{d['od']}/train.log"):
        keep = [l for l in open(f"{d['od']}/train.log", errors="replace") if re.match(r"^(step|\[VAL\]|\[init\]|CART=|=== )", l)]
        open(f"{o}/train.log", "w").writelines(keep[-1500:])
