"""Kernel overhead of the table-level cut: prune_frac vs a prune_tau matched to the same reads/table (training fwd,
fused) and the deploy kernel (int8, no grad)."""
import torch
from spiky.lutorch_ex import LUTSpec
from spiky.lutorch_ex.cartridges.fused_ladder import FusedLadderLUT
from spiky.lutorch_ex.cartridges.deployed_ladder import DeployedLadderLUT
spec = LUTSpec(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
base = dict(seed=1000, probe_scope="global", table_affine=True, table_quant="int8", step_shift_levels=8, weight_init_std=0.05)
def t(fn, n=100):
    for _ in range(10): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
f = FusedLadderLUT(spec, **base).cuda()
with torch.no_grad(): f.aff_mult.uniform_(0.5, 1.5)
x0 = torch.randn(4096, 8, 48, device="cuda")
f.prune_frac = 0.4; target = f.read_stats(x0)["read"]; f.prune_frac = 0.0
lo, hi = 0.0, 2.0
for _ in range(40):
    f.prune_tau = (lo + hi) / 2
    (lo, hi) = (f.prune_tau, hi) if f.read_stats(x0)["read"] > target else (lo, f.prune_tau)
tau_m = (lo + hi) / 2; f.prune_tau = 0.0
print(f"target reads {target:.3f}, matched tau {tau_m:.4f}")
for B in (1, 64, 4096, 16384, 24576):
    x = torch.randn(B, 8, 48, device="cuda")
    res = {}
    for name, kw in [("plain", dict(prune_tau=0.0, prune_frac=0.0)), ("tau-matched", dict(prune_tau=tau_m, prune_frac=0.0)),
                     ("frac0.4", dict(prune_tau=0.0, prune_frac=0.4))]:
        for k, v in kw.items(): setattr(f, k, v)
        f.train()
        tr = t(lambda: f(x)) if B >= 4096 else float("nan")          # training fwd (grad mode, no backward)
        f.eval()
        p = f.to_deployment()
        dep = DeployedLadderLUT(spec, p["tensors"], p["meta"], device="cuda")
        with torch.no_grad():
            td = t(lambda: dep(x))
            st = f.read_stats(x[:4096])
        res[name] = (tr, td, st["read"])
        print(f"B={B:6d} {name:12s} train-fwd {tr:7.4f} ms  deploy-fwd {td:7.4f} ms  reads/table {st['read']:.2f}", flush=True)
    a, b = res["tau-matched"], res["frac0.4"]
    print(f"   frac vs matched tau: train-fwd {100*(b[0]/a[0]-1):+.1f}%  deploy {100*(b[1]/a[1]-1):+.1f}%")
