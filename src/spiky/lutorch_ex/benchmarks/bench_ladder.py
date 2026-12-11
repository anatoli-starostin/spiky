"""Benchmark of the ladder cartridge (FusedLadderLUT training, DeployedLadderLUT inference) on one CUDA GPU.

    python -m spiky.lutorch_ex.benchmarks.bench_ladder --out ladder_bench          # from the repository root, with
                                                                                  # PYTHONPATH=src or spiky installed
Options: ``--quick`` (fewer options and repetitions), ``--baseline-dir DIR`` (a directory holding the research
``pareto16`` package whose fused ladder kernel is timed as the baseline), ``--reference`` (also time the PyTorch
LadderLUT, at B = 4,096: its embedding_bag backward fails at 16,384 x 512 tables), ``--reps N``.

Geometry: the champion layer, ``LUTSpec(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")``
with global probes (8 x 64 = 512 tables of 1024 x 48 cells, 25.2 M table values), inputs ``x ~ N(0, 1)`` of shape
``[B, 8, 48]``. Training at B = 16,384 (32 x 512 tokens) and 24,576; inference at B = 1, 64, 4,096.

Columns: ``fwd`` / ``bwd`` / ``step`` ms (CUDA events; the median over rounds of the mean over ``reps`` calls; the
backward includes everything autograd runs for the cartridge), ``peak MiB`` (the training step's peak allocation above
what is allocated before it), ``reads`` / ``active`` (table rows read per (sample, table) by the forward, and the rows
the unpruned ladder would read, measured on the benchmark's input -- a trained model's inputs give other counts),
``logical GB/s`` (the row bytes the forward's loads request per second: B x tables x kept x reads x d_out x bytes
per value read). It is not DRAM traffic: one group's tables (12.6 MB in float32) stay resident in L2 while the CTAs of
that group run, so most rows come from L2 (and L1), and the figure can exceed the DRAM peak several times. DRAM bytes
need Nsight Compute counters (not measured here); compare the figure with the GPU's L2 bandwidth instead.

Output: a table on stdout and ``<out>.json`` / ``<out>.csv``. The header names the GPU and warns when nvidia-smi shows
it busy before the run (another process's utilisation or memory): such numbers are indicative only.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import torch

from spiky.lutorch_ex import LUTSpec, FusedLadderLUT, LadderLUT, DeployedLadderLUT

CHAMPION = dict(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
TRAIN_B = (16384, 24576)
INFER_B = (1, 64, 4096)


# ---------------------------------------------------------------------------------------------------- device

def peak_dram_bandwidth(dev: int = 0):
    """Peak DRAM bandwidth in bytes/s from cudaDeviceGetAttribute (memory clock x bus width x 2), or None."""
    cands = []
    root = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia")
    for pat in ("cu*/lib/libcudart.so*", "cuda_runtime/lib/libcudart.so*"):
        cands += glob.glob(os.path.join(root, pat))
    cands += ["libcudart.so"]
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            v = ctypes.c_int()
            if lib.cudaDeviceGetAttribute(ctypes.byref(v), 36, dev) != 0:     # cudaDevAttrMemoryClockRate (kHz)
                continue
            clk = v.value
            if lib.cudaDeviceGetAttribute(ctypes.byref(v), 37, dev) != 0:     # cudaDevAttrGlobalMemoryBusWidth
                continue
            return 2.0 * clk * 1e3 * v.value / 8
        except OSError:
            continue
    return None


def gpu_state(dev: int = 0) -> dict:
    """nvidia-smi utilisation / memory of the device before the run (None fields when nvidia-smi is missing)."""
    out = dict(util_pct=None, mem_used_mib=None, other_processes=None)
    try:
        q = subprocess.run(["nvidia-smi", "-i", str(dev), "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        u, m = q.stdout.strip().split(",")[:2]
        out.update(util_pct=float(u), mem_used_mib=float(m))
        p = subprocess.run(["nvidia-smi", "-i", str(dev), "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        out["other_processes"] = len([s for s in p.stdout.split() if s.strip()])
    except Exception:                       # no nvidia-smi: unknown
        pass
    return out


def git_commit() -> str:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "?"
    except Exception:
        return "?"


# ---------------------------------------------------------------------------------------------------- timing

def time_ms(fn, reps: int, rounds: int = 3, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    res = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        res.append(a.elapsed_time(b) / reps)
    return statistics.median(res)


def train_timings(module, x, reps):
    """(fwd ms, bwd ms, step ms, peak MiB) of a training step (train mode, grad enabled)."""
    module.train()
    xg = x.clone().requires_grad_()
    go = torch.randn(x.shape[0], module.spec.h_out, module.spec.d_out, device=x.device, dtype=x.dtype)
    params = [p for p in module.parameters() if p.requires_grad]

    def fwd():
        return module(xg)

    def step():
        y = module(xg)
        torch.autograd.backward(y, go, inputs=[xg] + params)

    fwd_ms = time_ms(fwd, reps)
    step_ms = time_ms(step, reps)
    for p in params + [xg]:
        p.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    for p in params + [xg]:
        p.grad = None
    return fwd_ms, step_ms - fwd_ms, step_ms, peak


def eval_ms(module, x, reps):
    module.eval()
    with torch.no_grad():
        return time_ms(lambda: module(x), reps)


# ---------------------------------------------------------------------------------------------------- setups

def make_fused(opts: dict, seed: int = 1000):
    kw = {k: v for k, v in opts.items() if k not in ("latent", "input")}
    c = FusedLadderLUT(LUTSpec(**CHAMPION), seed=seed, probe_scope="global", **kw).cuda()
    with torch.no_grad():                    # a trained-looking state: non-zero affine, tables of std ~0.02
        c.weights.normal_(0, 0.02)
        if c.table_affine:
            c.aff_mult.normal_(0.1, 0.02)
            c.aff_bias.normal_(0, 0.01)
    if opts.get("latent") == "bf16":
        c.weights.data = c.weights.data.bfloat16()
    return c


def make_reference(opts: dict):
    f = make_fused(opts)
    kw = {k: v for k, v in opts.items() if k not in ("latent", "input")}
    r = LadderLUT(LUTSpec(**CHAMPION), seed=1000, probe_scope="global", **kw).cuda()
    r.load_state_dict(f.state_dict())
    r.weights.data = r.weights.data.to(f.weights.dtype)
    return r


def make_baseline(baseline_dir: str):
    """The research fused ladder (affine zero-init, dropout 0.2): the cartridge this one was ported from."""
    sys.path.insert(0, baseline_dir)
    from pareto16.ladder.cartridge import LadderCartridge                      # noqa: E402
    c = LadderCartridge(LUTSpec(**CHAMPION), seed=1000, init_std=1e-3, drop=0.2, impl="fused", scope="global",
                        affine_zero=True).cuda()
    with torch.no_grad():
        c.weights.normal_(0, 0.02)
        c.aff_mult.normal_(0.1, 0.02)
        c.aff_bias.normal_(0, 0.01)
    c.spec = LUTSpec(**CHAMPION)
    return c


def deployed_from(opts: dict):
    f = make_fused(opts)
    p = f.to_deployment()
    return DeployedLadderLUT(f.spec, p["tensors"], p["meta"], device="cuda"), f


CH = dict(table_affine=True, table_dropout_rate=0.2)            # the champion's training options
TRAIN_OPTIONS = [
    ("plain", dict()),
    ("champion (affine, drop 0.2)", dict(CH)),
    ("champion + int8", dict(CH, table_quant="int8")),
    ("champion + int4", dict(CH, table_quant="int4")),
    ("champion + int4 row scales", dict(CH, table_quant="int4", quant_gran="row")),
    ("champion + shift 8 levels", dict(CH, step_shift_levels=8)),
    ("champion + tau 0.33", dict(CH, prune_tau=0.33)),
    ("champion + int8 + shift + tau", dict(CH, table_quant="int8", step_shift_levels=8, prune_tau=0.33)),
    ("champion, bf16 latent + int8", dict(CH, table_quant="int8", latent="bf16")),
    ("champion, bf16 input", dict(CH, input="bf16")),
]
QUICK_TRAIN = {"champion (affine, drop 0.2)", "champion + int8", "champion + tau 0.33"}
DEPLOY_OPTIONS = [
    ("int8", dict(table_affine=True, table_quant="int8")),
    ("int4", dict(table_affine=True, table_quant="int4")),
    ("int8 + shift 8", dict(table_affine=True, table_quant="int8", step_shift_levels=8)),
    ("int8 + tau 0.33", dict(table_affine=True, table_quant="int8", prune_tau=0.33)),
    ("int4 + shift 8 + tau 0.33", dict(table_affine=True, table_quant="int4", step_shift_levels=8, prune_tau=0.33)),
]


# ---------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="ladder_bench", help="output prefix (<out>.json, <out>.csv)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--baseline-dir", default=None)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        sys.exit("bench_ladder needs a CUDA GPU")
    state = gpu_state(a.device)                     # before anything of ours runs: no CUDA context of ours yet
    torch.cuda.set_device(a.device)
    props = torch.cuda.get_device_properties(a.device)
    peak_bw = peak_dram_bandwidth(a.device)
    reps = a.reps or (5 if a.quick else 20)
    busy = (state["util_pct"] or 0) > 5 or (state["mem_used_mib"] or 0) > 1024 or (state["other_processes"] or 0) > 0
    head = dict(gpu=props.name, capability=f"{props.major}.{props.minor}", sms=props.multi_processor_count,
                l2_mib=props.L2_cache_size / 2 ** 20, peak_dram_gbps=None if peak_bw is None else peak_bw / 1e9,
                torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                commit=git_commit(), time=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_state_before=state, busy=busy,
                reps=reps)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, L2 "
          f"{head['l2_mib']:.0f} MiB, peak DRAM {head['peak_dram_gbps'] or float('nan'):.0f} GB/s); torch "
          f"{torch.__version__}, CUDA {torch.version.cuda}; commit {head['commit']}")
    if busy:
        print(f"WARNING: GPU busy before the run (utilisation {state['util_pct']}%, {state['mem_used_mib']} MiB used,"
              f" {state['other_processes']} other compute processes): timings are indicative only.")
    spec = LUTSpec(**CHAMPION)
    rows = []

    def add(section, impl, option, B, fwd=None, bwd=None, step=None, peak=None, reads=None, active=None,
            bytes_per_value=4, keep=1.0):
        gbps = None
        if fwd and reads is not None:
            gbps = B * spec.n_tables * keep * reads * spec.d_out * bytes_per_value / (fwd * 1e-3) / 1e9
        row = dict(section=section, impl=impl, option=option, B=B, fwd_ms=fwd, bwd_ms=bwd, step_ms=step,
                   peak_mib=peak, reads=reads, active=active, fwd_logical_gbps=gbps)
        rows.append(row)
        f = lambda v, p=3: "-" if v is None else f"{v:.{p}f}"
        print(f"  {section:5s} {impl:9s} {option:34s} B={B:6d}  fwd {f(fwd):>7s}  bwd {f(bwd):>7s}  step "
              f"{f(step):>7s} ms  peak {f(peak, 0):>6s} MiB  reads {f(reads, 2):>5s}/{f(active, 2):>5s}  "
              f"{f(gbps, 0):>5s} logical GB/s", flush=True)

    # ---- training
    print("training (train mode, forward + backward):")
    for B in TRAIN_B:
        x32 = torch.randn(B, 8, 48, device="cuda")
        if a.baseline_dir:
            try:
                bl = make_baseline(a.baseline_dir)
                fwd, bwd, step, peak = train_timings(bl, x32, reps)
                add("train", "research", "champion (affine, drop 0.2)", B, fwd, bwd, step, peak)
                del bl
            except Exception as e:                    # report and go on
                print(f"  baseline failed: {type(e).__name__}: {e}")
        for name, opts in TRAIN_OPTIONS:
            if a.quick and name not in QUICK_TRAIN:
                continue
            c = make_fused(opts)
            x = x32.bfloat16() if opts.get("input") == "bf16" else x32
            st = c.read_stats(x32[:4096])
            fwd, bwd, step, peak = train_timings(c, x, reps)
            # bytes per value the forward reads: the int8 copy of a quantised table, else the latent table (the
            # affine multiplier is folded into the reads)
            bpv = 1 if opts.get("table_quant") else 2 if opts.get("latent") == "bf16" else 4
            add("train", "fused", name, B, fwd, bwd, step, peak, st["read"], st["active"], bpv,
                keep=1.0 - opts.get("table_dropout_rate", 0.0))
            del c
            torch.cuda.empty_cache()
        del x32

    # ---- inference
    print("inference (eval, no grad):")
    for B in INFER_B:
        x = torch.randn(B, 8, 48, device="cuda")
        if a.baseline_dir:
            try:
                bl = make_baseline(a.baseline_dir)
                add("infer", "research", "fp32 table (affine)", B, eval_ms(bl, x, reps))
                del bl
            except Exception as e:
                print(f"  baseline failed: {type(e).__name__}: {e}")
        c = make_fused(dict(table_affine=True))
        st = c.read_stats(x[:4096])
        add("infer", "fused", "fp32 table (affine)", B, eval_ms(c, x, reps), reads=st["read"], active=st["active"])
        del c
        for name, opts in DEPLOY_OPTIONS:
            if a.quick and "shift" in name and "tau" not in name:
                continue
            dep, f = deployed_from(opts)
            st = f.read_stats(x[:4096])
            bpv = 1 if opts["table_quant"] == "int8" else 0.5
            add("infer", "deployed", name, B, eval_ms(dep, x, reps), reads=st["read"], active=st["active"],
                bytes_per_value=bpv)
            del dep, f
            torch.cuda.empty_cache()

    # ---- the PyTorch reference, last (an embedding_bag backward failure at large B corrupts the CUDA context):
    # B = 4,096; at 16,384 x 512 tables its backward exceeds PyTorch's embedding_bag size limit.
    if a.reference:
        print("reference (PyTorch LadderLUT, eager training forward):")
        x = torch.randn(4096, 8, 48, device="cuda")
        r = make_reference(dict(CH))
        fwd, bwd, step, peak = train_timings(r, x, max(2, reps // 5))
        add("train", "reference", "champion (affine, drop 0.2)", 4096, fwd, bwd, step, peak)
        f = make_fused(dict(CH))
        fwd, bwd, step, peak = train_timings(f, x, reps)
        add("train", "fused", "champion (affine, drop 0.2)", 4096, fwd, bwd, step, peak)

    out = dict(header=head, rows=rows)
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}.json and {a.out}.csv")


if __name__ == "__main__":
    main()
