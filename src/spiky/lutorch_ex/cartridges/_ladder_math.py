"""The ladder cartridge's mathematics in plain PyTorch: the definition every ladder class implements.

Notation (one table, ``k = nap`` probes, margins ``u_j``; the probes and the cell bit order are those of every
lutorch_ex cartridge: probe ``j`` is bit ``k - 1 - j`` of the cell index):

* clamped margins ``m_j = max(u_j, 0)``, sorted ascending ``m_(1) <= ... <= m_(k)`` (stable: ties keep probe order);
* step weights ``w_i = m_(i) - m_(i-1)`` (``m_(0) = 0``), all ``>= 0``;
* step cells ``C_i`` = the bit pattern of the probes of rank ``>= i`` whose margin is positive (a suffix of the
  sorted order);
* the table reads ``y = sum_i w_i W[C_i]``. A step with ``w_i = 0`` reads nothing; the all-zeros cell never
  contributes. The read is continuous and piecewise linear in the margins (a generalised ReLU).

Gradients: the cell indices are stop-grad. A row ``W[C_i]`` receives ``w_i * go``; the margin of the probe at rank
``r`` receives ``[u > 0] * (R_r - R_(r+1))`` with ``R_i = W[C_i] . go`` (``R_(k+1) = 0``), which is autograd's
gradient through the sort.

Options, each the identity when off (all of them compose):

* **Table quantisation** (:func:`fake_quant_tables`): the read uses ``Q(v)``, ``v`` the effective table (the latent
  table times the per-table affine multiplier when there is one), symmetric ``bits``-bit levels with an absmax scale
  per (table, output channel) (``"tablecol"``, cell 0 excluded: it is never read) or per (table, cell) row
  (``"row"``); straight-through gradient (identity with respect to ``v``; the scales are not trained).
  ``q = clamp(rint(v * (qmax / amax)), -qmax, qmax)``, value ``q * (amax / qmax)``, ``qmax = 2**(bits-1) - 1``.
* **Power-of-two step weights** (:func:`shift_po2`): ``w -> 2**e``, ``e = round(log2 w)`` (log-domain rounding:
  the mantissa is compared with the float32 value of ``2**-0.5``) clamped to the window ``[exp_max - levels + 1,
  exp_max]``; ``w < 2**(exp_max - levels)`` (half the lowest level) gives 0, a step that is not read.
  Straight-through: the row gradient uses the quantised weight, the margin gradient the identity.
* **Step-weight threshold** ``tau`` (:func:`prune_b2`, forward only): active steps with ``w < tau`` are not read;
  their weight moves to the nearest kept step of higher rank (fewer bits, larger margin), or, above the highest kept
  step, to the highest kept step; a table with no kept step reads nothing. The backward is the gradient of the
  unpruned read (straight-through), unread rows included. With the shift option the pruned weights are quantised
  after the merge.
* **Table-level read cut** ``p`` (:func:`prune_frac_kept`, forward only; the alternative to ``tau``, the two are
  mutually exclusive): in each table of each sample, of its ``n`` active steps (``w > 0``) the
  ``c = floor(p * n + 0.5)`` smallest are not read (``p * n + 0.5`` in float32, IEEE, no fused multiply-add; ties of
  equal weights by rank: the lower rank is cut first). The threshold is thus local to the ladder (the ``c``-th
  smallest step weight of that table for that token). The cut steps' weight moves by the same b2 rule as ``tau``
  (to the nearest kept step of higher rank, above the highest kept step to the highest kept step), and the backward
  is again the straight-through gradient of the unpruned read. With the shift option the weights are quantised after the merge.
* **Table dropout**: whole tables, kept ones scaled by ``1 / (1 - p)`` (see ``ManifestoLUT._table_dropout_mask``).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

#: The log-rounding midpoint of the mantissa (``frexp`` mantissa in [0.5, 1)): ``e = E`` when ``m >= 2**-0.5``, else
#: ``E - 1``. Compared in float32 in the CUDA kernels; the same constant rounded to the tensor's dtype here.
SQRT_HALF = 2.0 ** -0.5
QUANT_BITS = (8, 4)
QUANT_GRANS = ("tablecol", "row")


def qmax_of(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def ladder_steps(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``u [..., k]`` margins -> ``(cells [..., k] int64, w [..., k])`` in ascending-margin order (step ``i`` reads
    ``w_i * W[cells_i]``). ``w`` is differentiable in ``u``; ``cells`` are stop-grad within-table cell ids."""
    k = u.shape[-1]
    m = F.relu(u)                                              # subgradient 0 at u == 0
    order = torch.sort(m, dim=-1, stable=True).indices
    ms = m.gather(-1, order)
    powers = torch.tensor([1 << (k - 1 - j) for j in range(k)], device=u.device, dtype=torch.int64)
    bits = ((u.detach() > 0).to(torch.int64) * powers).gather(-1, order)
    cells = bits.flip(-1).cumsum(-1).flip(-1)                   # suffix sums: the probes ranked >= i
    w = ms - F.pad(ms[..., :-1], (1, 0))
    return cells, w


@torch.no_grad()
def prune_b2(w: torch.Tensor, tau: float) -> torch.Tensor:
    """The step-weight threshold (forward weights): see the module docstring. ``w [..., k]`` ascending-margin order.
    ``tau <= 0`` returns ``w`` unchanged."""
    if tau <= 0:
        return w
    return merge_b2(w, (w > 0) & (w >= tau))


def frac_cut_count(n: torch.Tensor, p: float) -> torch.Tensor:
    """The number of steps the table-level cut removes from a table with ``n`` active steps: ``floor(p * n + 0.5)``,
    evaluated in float32 exactly as the CUDA kernel does (``__fmul_rn`` then ``__fadd_rn``)."""
    pf = torch.tensor(p, dtype=torch.float32, device=n.device)
    return torch.floor(pf * n.to(torch.float32) + torch.tensor(0.5, dtype=torch.float32, device=n.device)).to(torch.int64)


@torch.no_grad()
def prune_frac_kept(w: torch.Tensor, p: float) -> torch.Tensor:
    """The steps the table-level cut keeps, bool ``[..., k]`` (``w [..., k]`` ascending-margin order): the active
    steps (``w > 0``) whose place in the ascending (weight, rank) order of the table's active steps is ``>= c``,
    ``c = frac_cut_count(n, p)``. ``p <= 0`` keeps every active step."""
    pos = w > 0
    if p <= 0:
        return pos
    k = w.shape[-1]
    n = pos.sum(-1)
    c = frac_cut_count(n, p)
    wi, wj = w.unsqueeze(-1), w.unsqueeze(-2)                       # [..., i, j]
    idx = torch.arange(k, device=w.device)
    before = (wj < wi) | ((wj == wi) & (idx.view(1, k) < idx.view(k, 1)))
    place = (before & pos.unsqueeze(-2)).sum(-1)                    # active steps ordered before step i
    return pos & (place >= c.unsqueeze(-1))


@torch.no_grad()
def prune_frac(w: torch.Tensor, p: float) -> torch.Tensor:
    """The table-level read cut (forward weights): see the module docstring. ``p <= 0`` returns ``w`` unchanged."""
    if p <= 0:
        return w
    return merge_b2(w, prune_frac_kept(w, p))


@torch.no_grad()
def prune_steps(w: torch.Tensor, tau: float = 0.0, frac: float = 0.0) -> torch.Tensor:
    """The forward's pruned step weights: ``tau`` (threshold) or ``frac`` (table-level cut), at most one of them."""
    if tau > 0 and frac > 0:
        raise ValueError("prune_tau and prune_frac are mutually exclusive (both > 0)")
    return prune_frac(w, frac) if frac > 0 else prune_b2(w, tau)


@torch.no_grad()
def merge_b2(w: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """The b2 merge: the steps not in ``kept`` are not read, their weight moves to the nearest kept step of higher
    rank, above the highest kept step to the highest kept step; no kept step: nothing is read."""
    k = w.shape[-1]
    out = torch.zeros_like(w)
    pend = torch.zeros_like(w[..., 0])
    last = torch.full(w.shape[:-1], -1, dtype=torch.long, device=w.device)
    for i in range(k):
        wi = w[..., i]
        out[..., i] = torch.where(kept[..., i], wi + pend, torch.zeros_like(wi))
        pend = torch.where(kept[..., i], torch.zeros_like(pend), pend + wi.clamp_min(0))
        last = torch.where(kept[..., i], torch.full_like(last, i), last)
    has = last >= 0
    return out + torch.zeros_like(w).scatter(-1, last.clamp_min(0).unsqueeze(-1),
                                             torch.where(has, pend, torch.zeros_like(pend)).unsqueeze(-1))


@torch.no_grad()
def shift_po2(w: torch.Tensor, levels: int, exp_max: int) -> torch.Tensor:
    """Power-of-two step weights (``w >= 0``): see the module docstring."""
    lo = exp_max - levels + 1
    mant, ex = torch.frexp(w)
    e = (ex - 1 + (mant >= torch.tensor(SQRT_HALF, dtype=w.dtype)).to(ex.dtype)).clamp(lo, exp_max)
    q = torch.ldexp(torch.ones_like(w), e)
    return torch.where(w < math.ldexp(1.0, lo - 1), torch.zeros_like(w), q)


class _Straight(torch.autograd.Function):
    """Forward value ``q`` (computed outside, no grad), gradient identity to ``x``."""

    @staticmethod
    def forward(ctx, x, q):
        return q

    @staticmethod
    def backward(ctx, g):
        return g, None


def straight_through(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return _Straight.apply(x, q.to(x.dtype))


@torch.no_grad()
def table_absmax(v: torch.Tensor, gran: str) -> torch.Tensor:
    """``v [G, tph, K, d_out]`` -> the absmax of each scale group, keepdim, clamped at 1e-12: ``[G, tph, 1, d_out]``
    (``"tablecol"``, cell 0 excluded) or ``[G, tph, K, 1]`` (``"row"``)."""
    a = v.abs()
    amax = a[:, :, 1:].amax(dim=2, keepdim=True) if gran == "tablecol" else a.amax(dim=3, keepdim=True)
    return amax.clamp_min(1e-12)


@torch.no_grad()
def quantise_tables(v: torch.Tensor, bits: int, gran: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """``v [G, tph, K, d_out]`` -> ``(q int8 [G, tph, K, d_out], scale float32 keepdim)``; ``q * scale`` is the
    fake-quant value."""
    qmax = qmax_of(bits)
    vf = v if v.dtype == torch.float64 else v.float()
    amax = table_absmax(vf, gran)
    qm = torch.full_like(amax, qmax)          # tensor / tensor: an IEEE division (a Python-scalar division in ATen is a
    q = torch.clamp(torch.round(vf * (qm / amax)), -qmax, qmax)   # multiplication by the reciprocal), as the kernels
    return q.to(torch.int8), amax / qm


def fake_quant_tables(v: torch.Tensor, bits: int, gran: str) -> torch.Tensor:
    """The quantise-dequantise value of the effective table ``v``, straight-through gradient."""
    q, s = quantise_tables(v, bits, gran)
    return straight_through(v, q.to(v.dtype) * s.to(v.dtype))


def ladder_read(u: torch.Tensor, W: torch.Tensor, *, keep: Optional[torch.Tensor] = None, tau: float = 0.0,
                shift: Optional[Tuple[int, int]] = None, index_dtype: torch.dtype = torch.int64,
                frac: float = 0.0, counts: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The reference read: ``u [B, G, tph, k]`` margins, ``W [G, tph, 2**k, d_out]`` effective (already quantised)
    tables, ``keep [B, G, tph]`` the table-dropout factor (0 or ``1/(1-p)``) or None, ``tau`` the step threshold,
    ``shift = (levels, exp_max)`` or None, ``frac`` the table-level cut. Returns ``[B, G, d_out]``. One
    ``embedding_bag`` of ``k`` rows per table (two when pruned: the pruned read gives the value, the unpruned read
    the gradient). ``counts`` (optional, ``[G * tph * 2**k]``): +1 per (sample, step) whose row gets a non-zero
    gradient weight (the visit counts of LadderBase.track_visits)."""
    B, G, tph, k = u.shape
    K, d_out = W.shape[2], W.shape[3]
    cells, w = ladder_steps(u)
    wr = w if shift is None else straight_through(w, shift_po2(w.detach(), *shift))
    if keep is not None:
        wr = wr * keep.to(wr.dtype).unsqueeze(-1)
    base = (torch.arange(G * tph, device=u.device, dtype=torch.int64) * K).view(1, G, tph, 1)
    idx = (cells + base).to(index_dtype).reshape(B * G, tph * k)
    W2 = W.reshape(-1, d_out)
    y = F.embedding_bag(idx, W2, per_sample_weights=wr.reshape(B * G, tph * k).to(W.dtype), mode="sum")
    if counts is not None:
        with torch.no_grad():
            hit = (wr.detach() != 0).reshape(-1)
            counts.add_(torch.bincount((cells + base).reshape(-1)[hit], minlength=counts.numel()).to(counts.dtype))
    if tau > 0 or frac > 0:
        wp = prune_steps(w.detach(), tau, frac)
        if shift is not None:
            wp = shift_po2(wp, *shift)
        if keep is not None:
            wp = wp * keep.detach().to(wp.dtype).unsqueeze(-1)
        yp = F.embedding_bag(idx, W2.detach(), per_sample_weights=wp.reshape(B * G, tph * k).to(W.dtype),
                             mode="sum")
        y = y + (yp - y).detach()
    return y.reshape(B, G, d_out)


@torch.no_grad()
def step_counts(u: torch.Tensor, tau: float = 0.0, shift: Optional[Tuple[int, int]] = None, frac: float = 0.0):
    """``(active, read)`` per table, ``[B, G, tph]`` float: the steps with ``w > 0`` (rows the unpruned forward reads)
    and the steps the forward actually reads (after the threshold and the power-of-two rounding, which can zero a
    small step)."""
    _, w = ladder_steps(u)
    wr = prune_steps(w, tau, frac)
    if shift is not None:
        wr = shift_po2(wr, *shift)
    return (w > 0).sum(-1).float(), (wr > 0).sum(-1).float()


def ladder_cell_tv(weights: torch.Tensor, nap: int) -> torch.Tensor:
    """The ladder's cell total variation, ``weights [n_tables, 2**nap, d_out]``: the sum of ``||W[c] - W[c']||**2``
    over the Hamming-1 cell pairs of every table EXCEPT the pairs that touch cell 0 (never read), divided by the
    number of ALL pairs ``n_tables * nap * 2**(nap-1)``. Computed in float32 (float64 for a float64 table)."""
    w = weights if weights.dtype == torch.float64 else weights.float()
    n_tables, K, d_out = w.shape
    t = w.reshape(n_tables, *([2] * nap), d_out)
    tv = w.new_zeros(())
    for ax in range(1, nap + 1):
        d = t.diff(dim=ax)
        tv = tv + (d * d).sum()
    for j in range(nap):
        d = w[:, 0] - w[:, 1 << j]
        tv = tv - (d * d).sum()
    return tv / (n_tables * nap * (1 << (nap - 1)))
