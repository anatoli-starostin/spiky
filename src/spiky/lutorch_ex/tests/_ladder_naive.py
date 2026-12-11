"""Ground truth for the ladder tests: the ladder read as the literal loop (python, no autograd).

Per table: P = the probes with a positive margin; while P is not empty: read the cell whose bits are P times the
smallest margin in P, subtract that margin from every margin in P, drop the probes that reached zero. With a step
threshold ``tau`` (variant b2), the steps are collected first (ascending margin) and pruned / merged as documented in
``_ladder_math``; with ``shift = (levels, exp_max)`` each read weight is rounded to a power of two (log rounding)."""
from __future__ import annotations

import math

import torch


def po2(w: float, levels: int, exp_max: int) -> float:
    if w <= 0:
        return 0.0
    lo = exp_max - levels + 1
    if w < math.ldexp(1.0, lo - 1):
        return 0.0
    m, e = math.frexp(w)                                     # w = m * 2**e, m in [0.5, 1)
    m32 = torch.tensor(m, dtype=torch.float32).item()        # the float32 mantissa comparison of the kernels
    r = e if m32 >= torch.tensor(2.0 ** -0.5, dtype=torch.float32).item() else e - 1
    return math.ldexp(1.0, min(max(r, lo), exp_max))


def table_steps(u):
    """u: list of k floats -> list of (cell, weight) in ascending-margin order (the loop's firing order)."""
    k = len(u)
    m = [max(float(v), 0.0) for v in u]
    P = {j for j in range(k) if m[j] > 0}
    steps = []
    while P:
        cell = sum(1 << (k - 1 - j) for j in P)
        mn = min(m[j] for j in P)
        steps.append((cell, mn))
        for j in P:
            m[j] -= mn
        P = {j for j in P if m[j] > 0}
    return steps


def prune(steps, tau):
    if tau <= 0:
        return steps
    kept = [w >= tau for _, w in steps]
    if not any(kept):
        return []
    out = [[c, w] for c, w in steps]
    pend = 0.0
    last = None
    for i, (c, w) in enumerate(steps):
        if kept[i]:
            out[i][1] = w + pend
            pend, last = 0.0, i
        else:
            pend += w
            out[i][1] = 0.0
    out[last][1] += pend
    return [(c, w) for c, w in out if w > 0]


def ladder_naive(u: torch.Tensor, W: torch.Tensor, tau: float = 0.0, shift=None) -> torch.Tensor:
    """u [B, G, tph, k], W [G, tph, 2**k, d_out] -> [B, G, d_out] (float64)."""
    B, G, tph, k = u.shape
    out = torch.zeros(B, G, W.shape[-1], dtype=torch.float64)
    Wd = W.double()
    for b in range(B):
        for g in range(G):
            for t in range(tph):
                for cell, w in prune(table_steps(u[b, g, t].tolist()), tau):
                    if shift is not None:
                        w = po2(w, *shift)
                    out[b, g] += w * Wd[g, t, cell]
    return out
