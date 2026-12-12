"""Shared scaffolding of the ladder family: its options, parameters and buffers, nothing that runs a read.

:class:`LadderBase` adds to :class:`~spiky.lutorch_ex.cartridges.manifesto_base.ManifestoLUT` (tables, anchors,
routing, table dropout) the ladder's options (the maths is in :mod:`._ladder_math`):

* ``probe_scope``: ``"head"`` (default; the probes of group ``g`` read its input head, the anchors of every other
  cartridge) or ``"global"`` (the probes read any coordinate of the whole input ``[h_in * d_in]``,
  :func:`~spiky.lutorch_ex.anchors.global_even_coverage`; ``anchor_a`` / ``anchor_b`` then hold flat coordinates).
* ``table_affine``: a per-table, per-output-channel affine ``a_t * read_t + b_t``, both zero at initialisation (the
  layer outputs exactly 0 at init; the tables keep their random init). ``a_t`` multiplies every row of table ``t``,
  so it is folded into the rows (``W * a``) before the read and before quantisation. Parameters ``aff_mult``,
  ``aff_bias`` ``[G, tph, d_out]``; the biases are not dropped by table dropout.
* ``table_quant``: ``None`` (float tables), ``"int8"`` or ``"int4"``: straight-through fake quantisation of the
  effective table, latent weights in the table's own dtype (float32 or bfloat16); ``quant_gran`` ``"tablecol"``
  (default, one scale per (table, output channel)) or ``"row"`` (one per (table, cell)).
* ``step_shift_levels``: ``None`` or the number of power-of-two levels of the step weights (window top
  ``step_shift_exp_max``, default 1).
* ``prune_tau``: the step-weight threshold of the forward read (0 = off). A plain attribute: a trainer may ramp it.
* ``prune_frac``: the table-level read cut ``p`` (0 = off): in each (sample, table) the ``floor(p * n + 0.5)``
  smallest of its ``n`` active steps are not read (b2 merge, as ``tau``). A plain attribute as well; mutually
  exclusive with ``prune_tau`` (a forward with both > 0 raises).

All of them are the identity when off: the default is the plain ladder.

Visit counts (for :class:`~spiky.lutorch_ex.optim.TableMuon`'s row normalisation): with ``track_visits = True`` (a
plain attribute, off by default) every training read that carries gradient (a forward with grad enabled and a table
that requires grad) adds, per table cell, the number of (sample, step) terms whose row gets a non-zero gradient
weight -- the ``n_c`` of ``dL/dW[c] = sum over the reads of c``. The fused class counts inside its backward kernel
(one integer atomic per gradient row term), the reference class from its forward cells (``bincount``). The counts
accumulate over calls (micro-batches) in an int32 buffer ``[G * tph * K]`` until :meth:`LadderBase.take_visit_counts`
returns them as ``[G, tph, K]`` and resets them.

Tables as matrices (for an external optimizer, e.g. :class:`~spiky.lutorch_ex.optim.TableMuon`):
:meth:`LadderBase.table_matrix_view` returns the trained table parameter ``weights`` (the latent weights when
``table_quant`` is set, in the table's own dtype; the plain table otherwise) with its per-table matrix view
``[G * tph, K = 2**nap, d_out]`` (one ``[cells, out]`` matrix per table, table ``t`` of group ``g`` at index
``g * tph + t``). The view is a ``Tensor.view`` of the parameter (no copy, shared storage); the gradient
``weights.grad`` has the parameter's shape and (contiguous) layout, so the same view applies to it. Cell 0 (the
all-zeros cell) is never read by the ladder; its gradient is zero up to rounding noise.

Derived state and in-place updates: the only state derived from the parameters and kept between calls is
:class:`~spiky.lutorch_ex.cartridges.fused_ladder.FusedLadderLUT`'s inference cache (the effective table with the
affine folded in and, quantised, its int8 copy and scales). It is keyed on the parameters' identity and on two
counters, NOT on the tensors' ``_version`` alone (a fused optimizer kernel or a write through ``.data`` does not bump
it): :data:`optimizer_steps` (every ``torch.optim.Optimizer.step``, any optimizer, through a global step post-hook
registered when this module is imported) and the module's own generation, bumped by :meth:`invalidate_caches` (and
by ``load_state_dict``). An in-place write outside an optimizer step must call :meth:`invalidate_caches` (or
:func:`invalidate_table_caches` on the model). The deployment export (:meth:`to_deployment`) is rebuilt on every call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.optim.optimizer import register_optimizer_step_post_hook

from ..anchors import global_even_coverage
from . import _ladder_math as lm
from .manifesto_base import ManifestoLUT, _COMPILE_ENABLED

PROBE_SCOPES = ("head", "global")

# -- the optimizer-step epoch: every torch optimizer step (any class, fused / foreach / custom subclasses: the hook is
# called by torch.optim.Optimizer's step wrapper) bumps it, which invalidates every cached derived table.
_OPT_STEPS = [0]


def _bump_optimizer_steps(*_args, **_kw):
    _OPT_STEPS[0] += 1


register_optimizer_step_post_hook(_bump_optimizer_steps)


def optimizer_steps() -> int:
    """Number of ``torch.optim.Optimizer.step`` calls since import (all optimizers of the process)."""
    return _OPT_STEPS[0]


def invalidate_table_caches(module: nn.Module) -> int:
    """Call :meth:`LadderBase.invalidate_caches` on every ladder cartridge in ``module`` (after an in-place write to
    the parameters outside an optimizer step). Returns the number of cartridges."""
    n = 0
    for m in module.modules():
        if isinstance(m, LadderBase):
            m.invalidate_caches()
            n += 1
    return n


@dataclass(frozen=True)
class TableMatrixView:
    """The ladder table parameter as a batch of per-table matrices (see the module docstring).

    ``param``: the ``nn.Parameter`` (``[G, tph, K, d_out]``, contiguous); ``shape``: ``(G * tph, K, d_out)``;
    ``strides``: the view's element strides ``(K * d_out, d_out, 1)``; ``never_read_rows``: the cells the ladder never
    reads (``(0,)``). :meth:`matrices` / :meth:`grad_matrices` return the views (no copy)."""
    param: nn.Parameter
    shape: Tuple[int, int, int]
    strides: Tuple[int, int, int]
    never_read_rows: Tuple[int, ...] = (0,)

    def matrices(self) -> torch.Tensor:
        """``param`` viewed as ``[G * tph, K, d_out]`` (shares storage; writes go to the parameter)."""
        return _matrix_view(self.param, self.shape)

    def grad_matrices(self) -> Optional[torch.Tensor]:
        """``param.grad`` viewed as ``[G * tph, K, d_out]``, or None before a backward."""
        g = self.param.grad
        return None if g is None else _matrix_view(g, self.shape)


def _matrix_view(t: torch.Tensor, shape) -> torch.Tensor:
    if not t.is_contiguous():
        raise RuntimeError(f"ladder table tensor {tuple(t.shape)} is not contiguous: no matrix view without a copy")
    return t.view(shape)
TABLE_QUANTS = (None, "int8", "int4")


class LadderBase(ManifestoLUT):
    """Ladder cartridge state; see the module docstring. Args beyond :class:`ManifestoLUT`'s (``seed``,
    ``weight_init_std``, ``table_dropout_rate``, ``index_dtype``): ``probe_scope``, ``table_affine``,
    ``table_quant``, ``quant_gran``, ``step_shift_levels``, ``step_shift_exp_max``, ``prune_tau``, ``prune_frac``."""

    _HAS_UNCERTAINTY_FUNC = False

    def __init__(self, spec, *, probe_scope: str = "head", table_affine: bool = False,
                 table_quant: Optional[str] = None, quant_gran: str = "tablecol",
                 step_shift_levels: Optional[int] = None, step_shift_exp_max: int = 1, prune_tau: float = 0.0,
                 prune_frac: float = 0.0,
                 **kw):
        super().__init__(spec, **kw)
        if probe_scope not in PROBE_SCOPES:
            raise ValueError(f"{type(self).__name__}: probe_scope must be one of {PROBE_SCOPES}, got {probe_scope!r}")
        if table_quant not in TABLE_QUANTS:
            raise ValueError(f"{type(self).__name__}: table_quant must be one of {TABLE_QUANTS}, got {table_quant!r}")
        if quant_gran not in lm.QUANT_GRANS:
            raise ValueError(f"{type(self).__name__}: quant_gran must be one of {lm.QUANT_GRANS}, got {quant_gran!r}")
        if step_shift_levels is not None and not 1 <= int(step_shift_levels) <= 24:
            raise ValueError(f"{type(self).__name__}: step_shift_levels must be in [1, 24] or None, "
                             f"got {step_shift_levels}")
        self.probe_scope = probe_scope
        self.table_affine = bool(table_affine)
        self.table_quant = table_quant
        self.quant_gran = quant_gran
        self.step_shift_levels = None if step_shift_levels is None else int(step_shift_levels)
        self.step_shift_exp_max = int(step_shift_exp_max)
        self.prune_tau = float(prune_tau)
        self.prune_frac = float(prune_frac)
        self._prune_args()
        G, tph, nap, d_in = spec.n_groups, spec.tph, spec.nap, spec.d_in
        if probe_scope == "global":
            a, b = global_even_coverage(spec.h_in * d_in, G, tph, nap, pairs=not self.single, seed=kw.get("seed", 0))
            self.anchor_a = a                      # the buffers registered by ManifestoLUT, replaced (same keys)
            if b is not None:
                self.anchor_b = b
        if self.table_affine:
            self.aff_mult = nn.Parameter(torch.zeros(G, tph, spec.d_out))
            self.aff_bias = nn.Parameter(torch.zeros(G, tph, spec.d_out))
        self._param_gen = 0
        self.track_visits = False
        self._visit_counts = None
        self._refresh_coords()

    # -- coordinates -------------------------------------------------------------------------------------------------

    def _refresh_coords(self) -> None:
        """The probes' flat coordinates in ``x.reshape(B, h_in * d_in)``, ``[G, tph * nap]`` (int64 for the
        reference read; non-persistent, rebuilt from the anchors after a ``load_state_dict``)."""
        G, an = self.spec.n_groups, self.spec.tph * self.spec.nap
        off = 0 if self.probe_scope == "global" else (self.in_head * self.spec.d_in).view(G, 1)
        fa = (self.anchor_a.reshape(G, an) + off).contiguous()
        fb = None if self.anchor_b is None else (self.anchor_b.reshape(G, an) + off).contiguous()
        self.register_buffer("_flat_a", fa, persistent=False)
        self.register_buffer("_flat_b", fb, persistent=False)

    def _load_from_state_dict(self, *args, **kw):
        super()._load_from_state_dict(*args, **kw)
        self._refresh_coords()
        self.invalidate_caches()

    # -- tables as matrices; cached derived state --------------------------------------------------------------------

    def table_matrix_view(self) -> TableMatrixView:
        """The table parameter and its per-table matrix view ``[G * tph, K, d_out]``; see :class:`TableMatrixView`."""
        G, tph, K, d_out = self.weights.shape
        return TableMatrixView(self.weights, (G * tph, K, d_out), (K * d_out, d_out, 1), (0,))

    def _visit_buffer(self) -> Optional[torch.Tensor]:
        """The int32 visit-count buffer ``[G * tph * K]`` the next training read adds to, or None (not tracking, or
        a read without gradient to the table)."""
        if not (self.track_visits and torch.is_grad_enabled() and self.weights.requires_grad):
            return None
        n = self.weights.shape[0] * self.weights.shape[1] * self.weights.shape[2]
        c = self._visit_counts
        if c is None or c.numel() != n or c.device != self.weights.device:
            c = self._visit_counts = torch.zeros(n, dtype=torch.int32, device=self.weights.device)
        return c

    def take_visit_counts(self) -> torch.Tensor:
        """The visit counts accumulated since the last call, ``[G, tph, K]`` int32 (zeros if nothing was read), and
        reset them (see the module docstring)."""
        G, tph, K = self.weights.shape[:3]
        c = self._visit_counts
        if c is None:
            return torch.zeros(G, tph, K, dtype=torch.int32, device=self.weights.device)
        out = c.view(G, tph, K).clone()
        c.zero_()
        return out

    def invalidate_caches(self) -> None:
        """Drop every cached state derived from the parameters (call after an in-place write to ``weights`` /
        ``aff_mult`` outside a ``torch.optim.Optimizer.step``; optimizer steps invalidate by themselves)."""
        self._param_gen = getattr(self, "_param_gen", 0) + 1
        self.__dict__.pop("_eff_cache", None)

    def _cache_epoch(self) -> tuple:
        """The part of a cache key that changes on every optimizer step and every :meth:`invalidate_caches`."""
        return (_OPT_STEPS[0], getattr(self, "_param_gen", 0))

    # -- options -----------------------------------------------------------------------------------------------------

    @property
    def quant_bits(self) -> Optional[int]:
        return None if self.table_quant is None else int(self.table_quant[3:])

    def _prune_args(self):
        """``(tau, frac)`` of the forward read, checked (at most one of them > 0, ``frac < 1``)."""
        tau, frac = float(self.prune_tau), float(getattr(self, "prune_frac", 0.0))
        if tau > 0 and frac > 0:
            raise ValueError(f"{type(self).__name__}: prune_tau ({tau}) and prune_frac ({frac}) are mutually exclusive")
        if not frac < 1.0:
            raise ValueError(f"{type(self).__name__}: prune_frac must be < 1, got {frac}")
        return tau, frac

    @property
    def shift(self):
        """``(levels, exp_max)`` of the power-of-two step weights, or None."""
        return None if self.step_shift_levels is None else (self.step_shift_levels, self.step_shift_exp_max)

    def extra_repr(self) -> str:
        return (f"probe_scope={self.probe_scope!r}, table_affine={self.table_affine}, table_quant={self.table_quant!r}"
                f", quant_gran={self.quant_gran!r}, shift={self.shift}, prune_tau={self.prune_tau}, prune_frac={self.prune_frac}"
                f", table_dropout_rate={self.table_dropout_rate}")

    # -- the reference pieces shared by every ladder class -----------------------------------------------------------

    def margins(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, h_in, d_in]`` -> the probes' margins ``[B, G, tph, nap]`` in x's dtype."""
        B = x.shape[0]
        xf = x.reshape(B, -1)
        u = xf[:, self._flat_a]
        if self._flat_b is not None:
            u = u - xf[:, self._flat_b]
        return u.reshape(B, self.spec.n_groups, self.spec.tph, self.spec.nap)

    def effective_tables(self) -> torch.Tensor:
        """The table the forward reads, ``[G, tph, K, d_out]`` in the computation dtype (float32 for a low-precision
        table): ``W``, times the affine multiplier, fake-quantised (straight-through)."""
        W = self.weights if self.weights.dtype == torch.float64 else self.weights.float()
        if self.table_affine:
            W = W * self.aff_mult.to(W.dtype).unsqueeze(2)
        if self.table_quant is not None:
            W = lm.fake_quant_tables(W, self.quant_bits, self.quant_gran)
        return W

    def bias_sum(self, dtype) -> Optional[torch.Tensor]:
        """``[G, d_out]``: the per-table biases summed over each group's tables (None without the affine)."""
        return self.aff_bias.to(dtype).sum(1) if self.table_affine else None

    @torch.no_grad()
    def read_stats(self, x: torch.Tensor) -> dict:
        """Per (sample, table) means over ``x``: ``active`` (steps with weight > 0, the rows the plain ladder reads),
        ``read`` (the rows this cartridge's forward reads: after ``prune_tau`` / ``prune_frac`` and the power-of-two
        rounding) and
        ``positive`` (probes with a positive margin, the rows the backward reads)."""
        u = self.margins(x.float() if x.dtype != torch.float64 else x)
        tau, frac = self._prune_args()
        act, rd = lm.step_counts(u, tau, self.shift, frac=frac)
        return dict(active=act.mean().item(), read=rd.mean().item(), positive=(u > 0).float().sum(-1).mean().item())

    @torch.no_grad()
    def calibrate_step_shift(self, x: torch.Tensor, candidates=range(-12, 6)) -> int:
        """Set ``step_shift_exp_max`` to the window top with the least squared error of the power-of-two step weights
        on the batch ``x`` (the positive steps; log rounding, ``step_shift_levels`` levels). Returns it."""
        if self.step_shift_levels is None:
            raise ValueError("calibrate_step_shift needs step_shift_levels")
        _, w = lm.ladder_steps(self.margins(x.float()))
        w = lm.prune_steps(w, *self._prune_args())
        w = w[w > 0]
        errs = {t: ((lm.shift_po2(w, self.step_shift_levels, t) - w) ** 2).sum().item() for t in candidates}
        self.step_shift_exp_max = int(min(errs, key=errs.get))
        return self.step_shift_exp_max

    # -- regulariser -------------------------------------------------------------------------------------------------

    def cell_tv(self) -> torch.Tensor:
        """The ladder's cell total variation (:func:`._ladder_math.ladder_cell_tv`): the Hamming-1 pairs of every
        table except those touching cell 0, which the ladder never reads, over the count of all pairs; on the latent
        table, in float32. Compiled on CUDA (static shapes), eager on the CPU, as ``ManifestoLUT.cell_tv``."""
        w = self.weights.reshape(-1, *self.weights.shape[2:])
        if _COMPILE_ENABLED and w.is_cuda:
            if self._compiled_tv is None:
                self._compiled_tv = torch.compile(lm.ladder_cell_tv, dynamic=False)
            return self._compiled_tv(w, self.spec.nap)
        return lm.ladder_cell_tv(w, self.spec.nap)

    # -- deployment ---------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def to_deployment(self) -> dict:
        """Compact payload (format ``"ladder_q"``): the effective table (affine folded) quantised to int8 or int4
        (``table_quant``; a float-trained cartridge is quantised to int8 here, post-training), its scales, the
        summed biases, the anchors and the read options. Nothing is folded into ``ProjectionMHL``'s decompress
        (``decompress_scale`` is None), so a wrapper without one exports too. Rebuilt as
        :class:`~spiky.lutorch_ex.cartridges.deployed_ladder.DeployedLadderLUT`."""
        from .deployed_ladder import pack_int4
        bits = self.quant_bits or 8
        W = self.weights.float()
        if self.table_affine:
            W = W * self.aff_mult.float().unsqueeze(2)
        q, s = lm.quantise_tables(W, bits, self.quant_gran)
        G, tph, K, d_out = W.shape
        q = q.reshape(G * tph, K, d_out)
        tensors = {
            "qtable": pack_int4(q) if bits == 4 else q.contiguous(),
            "scale": (s.reshape(G * tph, d_out) if self.quant_gran == "tablecol" else s.reshape(G * tph, K))
            .float().contiguous(),
            "anchor_a": self.anchor_a.clone(), "in_head": self.in_head.clone(), "out_head": self.out_head.clone(),
        }
        if self.anchor_b is not None:
            tensors["anchor_b"] = self.anchor_b.clone()
        if self.table_affine:
            tensors["bias"] = self.aff_bias.float().sum(1).contiguous()
        return {
            "format": "ladder_q",
            "decompress_scale": None,
            "tensors": tensors,
            "meta": {
                "cartridge": type(self).__name__, "bits": bits, "quant_gran": self.quant_gran,
                "probe_scope": self.probe_scope, "prune_tau": self.prune_tau, "prune_frac": self.prune_frac,
                "step_shift_levels": self.step_shift_levels, "step_shift_exp_max": self.step_shift_exp_max,
                "spec": {"h_in": self.spec.h_in, "h_out": self.spec.h_out, "tph": self.spec.tph,
                         "nap": self.spec.nap, "d_in": self.spec.d_in, "d_out": self.spec.d_out,
                         "anchor_mode": self.spec.anchor_mode},
            },
        }

    @classmethod
    def from_deployment(cls, spec, tensors: dict, meta: dict, device=None):
        from .deployed_ladder import DeployedLadderLUT
        return DeployedLadderLUT(spec, tensors, meta, device=device)


from ..deploy_registry import register_rebuilder  # noqa: E402  (bottom import, as quantised_confidence)

register_rebuilder("ladder_q", LadderBase.from_deployment)
