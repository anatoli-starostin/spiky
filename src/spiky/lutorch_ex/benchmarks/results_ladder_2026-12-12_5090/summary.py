"""Mean of the two RTX 5090 repeats (bench_ladder and prune_frac_bench) -> summary_5090.json, and the markdown
tables quoted in LADDER.md on stdout.   python summary.py  (from this folder)"""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
ld = lambda n: json.load(open(os.path.join(H, n + ".json")))


def mean_rows(a, b, key):
    out = []
    for r, s in zip(a["rows"], b["rows"]):
        assert all(r[k] == s[k] for k in key)
        m = dict(r)
        for k in ("fwd_ms", "bwd_ms", "step_ms"):
            if r.get(k) is not None:
                m[k] = (r[k] + s[k]) / 2
                m[k + "_spread_pct"] = abs(r[k] - s[k]) / m[k] * 100
        out.append(m)
    return out


bench = mean_rows(ld("ladder_conf_bench_5090"), ld("ladder_conf_bench_5090_repeat"), ("section", "impl", "option", "B"))
frac = mean_rows(ld("prune_frac_5090"), ld("prune_frac_5090_repeat"), ("section", "quant", "setting", "B"))
json.dump(dict(header=ld("ladder_conf_bench_5090")["header"], bench=bench, prune_frac=frac),
          open(os.path.join(H, "summary_5090.json"), "w"), indent=1)

g = lambda rows, **kw: next(r for r in rows if all(r[k] == v for k, v in kw.items()))
f2 = lambda v: f"{v:.2f}"
print("| B | cartridge | fwd | bwd | step | peak MiB |\n| --- | --- | --- | --- | --- | --- |")
for B in (16384, 24576):
    for impl, opt in [("research", "champion (affine, drop 0.2)"), ("fused", "plain"),
                      ("fused", "champion (affine, drop 0.2)"), ("fused", "champion + int8"),
                      ("fused", "champion + int4"), ("fused", "champion + tau 0.33"),
                      ("fused", "champion + int8 + shift + tau"), ("fused", "champion, bf16 latent + int8"),
                      ("conf", "conf n=2 (single nap10 global)"), ("conf", "conf n=1 (single nap10 global)"),
                      ("conf-quant", "conf p2_int8 STE n=2 (pairs nap8)")]:
        r = g(bench, section="train", impl=impl, option=opt, B=B)
        print(f"| {B:,} | {impl if impl != 'fused' else 'ladder'}: {opt} | {f2(r['fwd_ms'])} | {f2(r['bwd_ms'])} | "
              f"**{f2(r['step_ms'])}** | {r['peak_mib']:.0f} |")
print("\n| cartridge | B = 1 | B = 64 | B = 4,096 |\n| --- | --- | --- | --- |")
for impl, opt in [("research", "fp32 table (affine)"), ("fused", "fp32 table (affine)"), ("deployed", "int8"),
                  ("deployed", "int4"), ("deployed", "int8 + tau 0.33"), ("conf", "conf fp32 n=2 (single nap10)"),
                  ("conf-depl", "conf p2 int8 n=2 (pairs nap8)"), ("conf-depl", "conf p2 int8 n=1 (pairs nap8)")]:
    print(f"| {impl}: {opt} | " + " | ".join(f"{g(bench, section='infer', impl=impl, option=opt, B=B)['fwd_ms']:.3f}"
                                             for B in (1, 64, 4096)) + " |")
print("\nprune_frac:")
print("| quant | B | p | reads | matched tau | fwd plain / tau / frac | step plain / tau / frac | fwd frac vs tau |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for q in ("fp32", "int8"):
    for B in (16384, 24576):
        pl = g(frac, section="train", quant=q, setting="plain", B=B)
        for p in (0.2, 0.3, 0.4):
            fr = g(frac, section="train", quant=q, setting=f"frac {p}", B=B)
            ta = g(frac, section="train", quant=q, setting=f"tau-matched {p}", B=B)
            print(f"| {q} | {B:,} | {p} | {fr['reads']:.2f} | {ta['tau']:.3f} | {pl['fwd_ms']:.3f} / {ta['fwd_ms']:.3f} / "
                  f"{fr['fwd_ms']:.3f} | {pl['step_ms']:.2f} / {ta['step_ms']:.2f} / {fr['step_ms']:.2f} | "
                  f"{100 * (fr['fwd_ms'] / ta['fwd_ms'] - 1):+.1f}% |")
print("\n| B | plain | " + " | ".join(f"tau ({p}) / frac {p}" for p in (0.2, 0.3, 0.4)) + " |")
print("| --- | --- | --- | --- | --- |")
for B in (1, 64, 4096, 16384, 24576):
    us = lambda s: g(frac, section="deploy", setting=s, B=B)["fwd_ms"]
    fmt = (lambda v: f"{v * 1000:.1f} us") if B <= 64 else (lambda v: f"{v:.3f}")
    print(f"| {B:,} | {fmt(us('plain'))} | " + " | ".join(
        f"{fmt(us(f'tau-matched {p}'))} / {fmt(us(f'frac {p}'))} ({100 * (us(f'frac {p}') / us(f'tau-matched {p}') - 1):+.1f}%)"
        for p in (0.2, 0.3, 0.4)) + " |")
