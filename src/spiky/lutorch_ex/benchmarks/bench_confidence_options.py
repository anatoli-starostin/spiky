"""Timings of FusedConfidenceLUT for every combination of the score options (margin_fn x margin_norm x score_gate x
gate_bits), forward + backward, at one training-like geometry and one nap = 1 ("ReLU-MLP-like") geometry. The measurement
is bench_snapshot's own (``measure``: L2 flushed before each timed iteration, CUDA events, median of ``--repeats``; kernel
time from the profiler), so the numbers compare with its records.

    python -m spiky.lutorch_ex.benchmarks.bench_confidence_options --geometry train --n 1 --out o.json --md o.md
    python -m spiky.lutorch_ex.benchmarks.bench_confidence_options --cls quantised --geometry train --n 2 ...

Geometries: ``train`` = h = 8, d_in = d_out = 48 (384 input features), tph = 64, nap = 8, single anchors, B = 32768
vectors (``train8k``: B = 8192); ``mlp`` = one head, d_in = d_out = tph = 384, nap = 1, single anchors (a table = one
hidden unit), B = 8192. The default combination is the first row: compare it with ``bench_snapshot`` and with the
2026-10-15 records. Rows of the option combinations are relative to that default row.
"""
from __future__ import annotations

import argparse
import itertools
import json

import torch

import spiky.lutorch_ex as lx
from spiky.lutorch_ex.lut_spec import LUTSpec

from .bench_snapshot import environment, measure

GEOMETRIES = {
    "train": (dict(h_in=8, h_out=8, tph=64, nap=8, d_in=48, d_out=48, anchor_mode="single"), 32768),
    "train8k": (dict(h_in=8, h_out=8, tph=64, nap=8, d_in=48, d_out=48, anchor_mode="single"), 8192),
    "mlp": (dict(h_in=1, h_out=1, tph=384, nap=1, d_in=384, d_out=384, anchor_mode="single"), 8192),
}


def combos(cls="fused"):
    gates = (("sigmoid", "all"), ("sigmoid", "positive"), ("none", None))
    fns = ("abs", "relu", "relu2", "silu", "gelu") if cls == "fused" else ("abs", "relu", "relu2")   # p2_int8: no signed m
    for mf, nm, (sg, gb) in itertools.product(fns, ("none", "popcount", "nap"), gates):
        yield dict(margin_fn=mf, margin_norm=nm, score_gate=sg, **({"gate_bits": gb} if gb else {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=list(GEOMETRIES), default="train")
    ap.add_argument("--n", type=int, choices=(1, 2), default=1)
    ap.add_argument("--cls", choices=("fused", "quantised"), default="fused",
                    help="FusedConfidenceLUT or FusedQuantisedConfidenceLUT (pairs anchors only: its geometry here is pairs)")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--out", default="options.json")
    ap.add_argument("--md", default="options.md")
    args = ap.parse_args()
    sk, B = GEOMETRIES[args.geometry]
    if args.cls == "quantised":
        sk = dict(sk, anchor_mode="pairs", nap=min(sk["nap"], 8))
    spec = LUTSpec(**sk)
    Cls = lx.FusedConfidenceLUT if args.cls == "fused" else lx.FusedQuantisedConfidenceLUT
    dtype = getattr(torch, args.dtype)
    rows = []
    for kw in combos(args.cls):
        extra = {"read_tau_init": 0.5} if args.n == 2 else {}
        name = f"{Cls.__name__} n={args.n} " + " ".join(f"{k}={v}" for k, v in kw.items())
        r = measure(name, lambda s, kw=kw, extra=extra: Cls(s, seed=1, read_top_n=args.n, **kw, **extra),
                    spec, B, dtype, args.warmup, args.repeats)
        r.update(options=kw, geometry=args.geometry)
        rows.append(r)
        print(name, r.get("train_total", {}).get("median_ms"), flush=True)
    json.dump({"environment": environment(), "geometry": sk, "batch": B, "n": args.n, "rows": rows},
              open(args.out, "w"), indent=1)
    base = rows[0]["train_total"]["median_ms"]
    with open(args.md, "w") as f:
        f.write(f"{Cls.__name__} geometry {args.geometry} {sk} B={B}, n={args.n}, {args.dtype}; train total = forward + backward, ms "
                f"(median of {args.repeats}); first row = the default score\n\n")
        f.write("| margin_fn | margin_norm | score_gate | gate_bits | eval fwd ms | train fwd ms | train bwd ms | train total ms | "
                "GPU ms | vs default |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            o = r["options"]
            if "train_total" not in r:
                f.write(f"| {o['margin_fn']} | {o['margin_norm']} | {o['score_gate']} | {o.get('gate_bits', '-')} | {r.get('status')} |\n")
                continue
            t = r["train_total"]["median_ms"]
            f.write(f"| {o['margin_fn']} | {o['margin_norm']} | {o['score_gate']} | {o.get('gate_bits', '-')} | "
                    f"{r['eval_forward']['median_ms']:.3f} | {r['train_forward']['median_ms']:.3f} | "
                    f"{r['train_backward']['median_ms']:.3f} | {t:.3f} | {r['train_total'].get('gpu_ms', float('nan')):.3f} | "
                    f"{t / base:.2f}x |\n")


if __name__ == "__main__":
    main()
