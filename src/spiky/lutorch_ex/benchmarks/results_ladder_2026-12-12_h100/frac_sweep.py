"""H100 prune_frac sweep at the champion shape: prune_frac p = 0.2 / 0.3 / 0.4 against a prune_tau bisected to the
same rows read per (sample, table), training forward / backward / step (float32 and int8 STE, B = 16,384 and 24,576)
and the deployed int8 forward (eval, B = 1, 64, 4,096, 16,384). Same timing helpers and setups as bench_ladder.

    python src/spiky/lutorch_ex/benchmarks/results_ladder_2026-12-12_h100/frac_sweep.py OUT.json"""
import json, sys, torch
from spiky.lutorch_ex.benchmarks.bench_ladder import make_fused, deployed_from, train_timings, eval_ms, CH

FRACS = (0.2, 0.3, 0.4)
torch.manual_seed(0)
xs = {B: torch.randn(B, 8, 48, device="cuda") for B in (1, 64, 4096, 16384, 24576)}
xr = xs[16384][:4096]                        # the input the reads are measured (and matched) on


def reads(c):
    return float(c.read_stats(xr)["read"])


def match_tau(c, target):
    """Bisect c.prune_tau so that the rows read equal target (c has prune_frac 0)."""
    lo, hi = 0.0, 2.0
    for _ in range(40):
        c.prune_tau = (lo + hi) / 2
        lo, hi = (c.prune_tau, hi) if reads(c) > target else (lo, c.prune_tau)
    c.prune_tau = (lo + hi) / 2
    return c.prune_tau


out = []
# ---- training (champion options: affine, dropout 0.2), float32 and int8 STE
for q in (None, "int8"):
    base = dict(CH, **({"table_quant": q} if q else {}))
    cases = [("none", 0.0, dict(base))]
    for p in FRACS:
        f = make_fused(dict(base, prune_frac=p))
        t = reads(f)
        g = make_fused(dict(base))
        tau = match_tau(g, t)
        cases += [(f"frac {p}", p, dict(base, prune_frac=p)), (f"tau-matched {p}", p, dict(base, prune_tau=tau))]
        del f, g
    for name, p, o in cases:
        c = make_fused(o)
        r = dict(section="train", quant=q or "fp32", case=name, p=p, prune_tau=o.get("prune_tau", 0.0),
                 prune_frac=o.get("prune_frac", 0.0), reads=reads(c))
        for B in (16384, 24576):
            fwd, bwd, step, peak = train_timings(c, xs[B], 20)
            r[f"B{B}"] = dict(fwd_ms=fwd, bwd_ms=bwd, step_ms=step, peak_mib=peak)
        out.append(r); print(r, flush=True)
        del c; torch.cuda.empty_cache()

# ---- deployed int8 forward (affine, no dropout, as bench_ladder's deploy rows)
dbase = dict(table_affine=True, table_quant="int8")
cases = [("none", 0.0, dict(dbase))]
for p in FRACS:
    f = make_fused(dict(dbase, prune_frac=p))
    t = reads(f)
    g = make_fused(dict(dbase))
    tau = match_tau(g, t)
    cases += [(f"frac {p}", p, dict(dbase, prune_frac=p)), (f"tau-matched {p}", p, dict(dbase, prune_tau=tau))]
    del f, g
for name, p, o in cases:
    dep, f, _ = deployed_from(o)
    r = dict(section="deploy", quant="int8", case=name, p=p, prune_tau=o.get("prune_tau", 0.0),
             prune_frac=o.get("prune_frac", 0.0), reads=reads(f))
    for B in (1, 64, 4096, 16384):
        r[f"B{B}"] = dict(fwd_ms=eval_ms(dep, xs[B], 50))
    out.append(r); print(r, flush=True)
    del dep, f; torch.cuda.empty_cache()

json.dump(out, open(sys.argv[1], "w"), indent=1)
