"""prune_frac (table-level read cut) p = 0.2 / 0.3 / 0.4 against prune_tau matched to the same reads per (sample,
table), and the unpruned ladder, at the champion shape. Same setups and timing helpers as bench_ladder:
training (train mode, champion options affine + dropout 0.2, float32 and int8 tables) fwd / bwd / step ms at
B = 16,384 and 24,576; deployed int8 (affine) forward at B = 1, 64, 4,096, 16,384, 24,576.
tau is bisected per cartridge instance so that read_stats()["read"] equals the prune_frac one on the same input.

    PYTHONPATH=src python src/spiky/lutorch_ex/benchmarks/results_ladder_2026-12-12_5090/prune_frac_bench.py OUT.json
"""
import json, sys, time
import torch
from spiky.lutorch_ex.benchmarks.bench_ladder import (make_fused, train_timings, eval_ms, CH, gpu_state, git_commit,
                                                      TRAIN_B)
from spiky.lutorch_ex import DeployedLadderLUT

FRACS = (0.2, 0.3, 0.4)
INFER_B = (1, 64, 4096, 16384, 24576)
state = gpu_state(0)
torch.manual_seed(0)
xs = {B: torch.randn(B, 8, 48, device="cuda") for B in sorted(set(TRAIN_B) | set(INFER_B))}
xm = xs[16384][:4096]                                   # the input the reads are matched on


def set_prune(c, tau=0.0, frac=0.0):
    c.prune_tau, c.prune_frac = 0.0, 0.0
    c.prune_tau, c.prune_frac = float(tau), float(frac)


def matched_tau(c, target):
    lo, hi = 0.0, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2
        set_prune(c, tau=mid)
        if c.read_stats(xm)["read"] > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def settings(c):
    """[(name, tau, frac, reads)] for one instance: plain, then each p and its matched tau."""
    out = []
    set_prune(c)
    out.append(("plain", 0.0, 0.0, c.read_stats(xm)["read"]))
    for p in FRACS:
        set_prune(c, frac=p)
        target = c.read_stats(xm)["read"]
        out.append((f"frac {p}", 0.0, p, target))
        t = matched_tau(c, target)
        set_prune(c, tau=t)
        out.append((f"tau-matched {p}", t, 0.0, c.read_stats(xm)["read"]))
    set_prune(c)
    return out


rows = []
f = lambda v: "-" if v is None else f"{v:.3f}"
print("training (champion: affine, dropout 0.2):", flush=True)
for quant in ("fp32", "int8"):
    c = make_fused(dict(CH, **({"table_quant": "int8"} if quant == "int8" else {})))
    sets = settings(c)
    for B in TRAIN_B:
        for name, tau, frac, reads in sets:
            set_prune(c, tau, frac)
            fwd, bwd, step, peak = train_timings(c, xs[B], 20)
            r = dict(section="train", quant=quant, setting=name, tau=tau, frac=frac, reads=reads, B=B, fwd_ms=fwd,
                     bwd_ms=bwd, step_ms=step, peak_mib=peak)
            rows.append(r)
            print(f"  train {quant} B={B:6d} {name:18s} tau {tau:.4f} reads {reads:.3f}  fwd {f(fwd)}  bwd {f(bwd)}"
                  f"  step {f(step)} ms  peak {peak:.0f} MiB", flush=True)
    del c
    torch.cuda.empty_cache()

print("deploy (int8, affine, eval, no grad):", flush=True)
c = make_fused(dict(table_affine=True, table_quant="int8"))
c.eval()
for name, tau, frac, reads in settings(c):
    set_prune(c, tau, frac)
    p = c.to_deployment()
    dep = DeployedLadderLUT(c.spec, p["tensors"], p["meta"], device="cuda")
    for B in INFER_B:
        ms = eval_ms(dep, xs[B], 50 if B <= 4096 else 20)
        rows.append(dict(section="deploy", quant="int8", setting=name, tau=tau, frac=frac, reads=reads, B=B,
                         fwd_ms=ms))
        print(f"  deploy B={B:6d} {name:18s} tau {tau:.4f} reads {reads:.3f}  fwd {ms:.4f} ms", flush=True)
    del dep, p
json.dump(dict(header=dict(gpu=torch.cuda.get_device_name(0), commit=git_commit(), gpu_state_before=state,
                           torch=torch.__version__, time=time.strftime("%Y-%m-%d %H:%M:%S")), rows=rows),
          open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
