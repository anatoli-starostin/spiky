"""Per-thread ladder ranking methods (one thread = one (sample, table)), timed on the GPU at nap 8 / 10 / 16; see
LADDER.md (Kernels). Each method's forward items (cell, weight > 0) are checked equal to the research ranking on N(0, 1)
margins and on heavily tied ones. SASS instruction counts need cuobjdump (CUOBJDUMP=path, else skipped).

    PYTHONPATH=src python -m spiky.lutorch_ex.benchmarks.ladder_ranking.rank_bench
"""
import os, sys, statistics, subprocess, re, shutil
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["A_research_NM16", "A_research_NAPexact", "B_allpairs_sym", "C_sortnet", "C_sortnet_stable", "D_succmin",
         "E_sortnet+tau+po2", "none (baseline)"]
ext = load(name="lutorch_ex_ladder_rank_bench", sources=[os.path.join(HERE, "rank_bench.cu")], extra_cflags=["-O3"],
           extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)
CUOBJ = os.environ.get("CUOBJDUMP") or shutil.which("cuobjdump")


def sass_counts():
    if not CUOBJ:
        return {}
    so = ext.__file__
    out = subprocess.run([CUOBJ, "-sass", so], capture_output=True, text=True).stdout
    counts, cur = {}, None
    for line in out.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1); counts[cur] = 0; continue
        if cur and re.match(r"\s+/\*[0-9a-f]{4}\*/", line):
            counts[cur] += 1
    res = {}
    for k, v in counts.items():
        m = re.search(r"rank_kernelILi(\d+)ELi(\d+)E", k)
        if m:
            res[(int(m.group(1)), int(m.group(2)))] = v
    return res


def items(nap, method, u, tau=0.0):
    N = u.shape[1]
    h = torch.empty(1, dtype=torch.int32, device="cuda")
    oc = torch.empty(N, nap, dtype=torch.int32, device="cuda")
    ow = torch.empty(N, nap, device="cuda")
    ext.run(u, nap, method, 1, tau, h, oc, ow)
    oc = torch.where(ow > 0, oc, torch.full_like(oc, -1))
    ow = torch.where(ow > 0, ow, torch.zeros_like(ow))
    key, idx = oc.sort(1)
    return key, ow.gather(1, idx)


def main():
    N = 16384 * 512
    sc = sass_counts()
    torch.manual_seed(0)
    for nap in (8, 10, 16):
        u = torch.randn(nap, N, device="cuda")
        ut = (torch.randn(nap, N, device="cuda") * 2).round() / 2          # many ties and zeros
        h = torch.empty(N, dtype=torch.int32, device="cuda")
        dummy_c = torch.empty(1, dtype=torch.int32, device="cuda"); dummy_w = torch.empty(1, device="cuda")
        refs = [items(nap, 1, x) for x in (u, ut)]
        base = 0.0
        for m, name in reversed(list(enumerate(NAMES))):
            ok = "-"
            if m < 6:
                ok = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
                         for a, b in zip([items(nap, m, x) for x in (u, ut)], refs))
            fn = lambda: ext.run(u, nap, m, 0, 0.1, h, dummy_c, dummy_w)
            for _ in range(3): fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(20):
                a, b = torch.cuda.Event(True), torch.cuda.Event(True)
                a.record(); fn(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
            ms = statistics.median(ts)
            if m == 7: base = ms
            print(f"nap {nap:2d} {name:22s} {ms:7.3f} ms (16 tables/thread)  {(ms - base) * 1e6 / (16 * N):6.4f} ns/table  sass {sc.get((nap, m), -1):5d}  "
                  f"forward items == research: {ok}", flush=True)


if __name__ == "__main__":
    main()
