"""H100 tau sweep at the champion shape: training fwd ms (B=16384, float32 and int8) and deployed int8 inference
(B=4096) against the rows read per (sample, table). Same timing helpers and setups as bench_ladder."""
import json, sys, torch
from spiky.lutorch_ex.benchmarks.bench_ladder import make_fused, deployed_from, train_timings, eval_ms, CH
torch.manual_seed(0)
x = torch.randn(16384, 8, 48, device="cuda")
out = []
for tau in [0.0, 0.05, 0.1, 0.2, 0.33, 0.5, 0.75, 1.0, 1.5]:
    for q in [None, "int8"]:
        o = dict(CH, prune_tau=tau, **({"table_quant": q} if q else {}))
        c = make_fused(o)
        st = c.read_stats(x[:4096])
        fwd, bwd, step, peak = train_timings(c, x, 20)
        r = dict(tau=tau, quant=q or "fp32", reads=float(st["read"].float().mean()) if hasattr(st["read"], "float") else st["read"], fwd_ms=fwd, step_ms=step)
        if q == "int8":
            d, _, _ = deployed_from(dict(table_affine=True, table_quant="int8", prune_tau=tau))
            r["infer4096_ms"] = eval_ms(d, x[:4096], 50)
        out.append(r); print(r, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
