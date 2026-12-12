"""FusedLadderLUT — the fused twin of LadderLUT: its forward and backward in hand-written CUDA (``csrc/ladder.cu``).

Same options, maths, ``state_dict`` and interface as :class:`~spiky.lutorch_ex.cartridges.ladder.LadderLUT` (both
build on :class:`~spiky.lutorch_ex.cartridges.ladder_base.LadderBase`; neither inherits the other's forward). Every
option runs inside the kernels: the probe gather (head or global scope, singles or pairs), the ranks, step weights
and cells (in registers), the step threshold ``tau`` (pruned steps are not read), the power-of-two step weights,
table dropout, the per-table affine multiplier and the int8 / int4 fake quantisation (applied to each row element as
it is read; the (table, channel) or row scales come from one small kernel per call), the bias, and on the backward
the straight-through gradients of the table, the affine multiplier and the input. The kernels' structure is
described at the top of ``csrc/ladder.cu``; the launch configuration is :class:`LadderKnobs` (``knobs=``).

Precision: float32 / bfloat16 / float16 input (float16 is cast to float32 first; bfloat16 is read by the kernels),
float32 or bfloat16 tables (latent weights; a bfloat16 table's gradient accumulates in float32 and is rounded once).
The margins, the read and the reductions run in float32; the output is rounded once to the input's dtype.

Not covered (a RuntimeError naming the case and LadderLUT): a CPU input, a float64 input or table, nap > 16,
d_out > 256. A missing extension raises NativeUnavailableError with its cause. No fallback.

Table dropout draws its keep flags with ``torch.rand(B, G, tph) < 1 - p`` -- the same draws as LadderLUT's mask, so
the two classes drop the same tables for the same RNG state.
"""
from __future__ import annotations

import torch

from . import _fallback
from . import _fused_ladder_cuda as fl
from .ladder_base import LadderBase

LadderKnobs = fl.LadderKnobs


class FusedLadderLUT(LadderBase):
    """The fused twin of :class:`LadderLUT`; see the module docstring. Args: those of :class:`LadderBase`, plus
    ``knobs`` (a :class:`LadderKnobs`; default from the environment)."""

    def __init__(self, spec, *, knobs: fl.LadderKnobs | None = None, **kw):
        super().__init__(spec, **kw)
        self.knobs = knobs if knobs is not None else fl.LadderKnobs()

    def _refresh_coords(self) -> None:
        super()._refresh_coords()
        self.register_buffer("_fa32", self._flat_a.to(torch.int32).reshape(-1).contiguous(), persistent=False)
        self.register_buffer("_fb32", None if self._flat_b is None else
                             self._flat_b.to(torch.int32).reshape(-1).contiguous(), persistent=False)

    def _keep_flags(self, B: int, device):
        if not (self.training and self.table_dropout_rate > 0.0 and torch.is_grad_enabled()):
            return None
        return torch.rand(B, self.spec.n_groups, self.spec.tph, device=device) < (1.0 - self.table_dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        fl.require_cuda(self, x)
        B = x.shape[0]
        z = x.reshape(B, -1)
        z = (z if z.dtype in (torch.float32, torch.bfloat16) else z.float()).contiguous()
        spec = self.spec
        tau, frac = self._prune_args()
        cfg = dict(G=spec.n_groups, tph=spec.tph, nap=spec.nap, d_out=spec.d_out, bits=self.quant_bits or 0,
                   gran=self.quant_gran, shift=self.shift, tau=tau, frac=frac,
                   keep_scale=1.0 / (1.0 - self.table_dropout_rate), knobs=self.knobs, counts=self._visit_buffer())
        aff = self.aff_mult.float().contiguous() if self.table_affine else None
        bias = self.bias_sum(torch.float32).contiguous() if self.table_affine else None
        if not torch.is_grad_enabled() and (self.table_affine or self.table_quant):
            cfg["tables"] = self._cached_effective_table(aff)
        y = fl.FusedLadder.apply(z, self.weights, aff, bias, self._fa32, self._fb32, self._keep_flags(B, x.device),
                                 cfg)
        return self._route(y, x).to(x.dtype)

    def _cached_effective_table(self, aff):
        """Inference (no grad): the effective table Q(W a) of the current parameters (and, quantised, its int8 copy and
        scales), kept between calls and rebuilt when a parameter or an option changes. Keyed on the optimizer-step
        epoch and the module's generation (:meth:`LadderBase.invalidate_caches`), plus the tensors' identity, dtype and
        version counters (which alone would miss a fused optimizer's in-place update or a write through ``.data``)."""
        key = (self._cache_epoch(), self.weights.data_ptr(), self.weights._version, self.weights.dtype,
               None if aff is None else (self.aff_mult.data_ptr(), self.aff_mult._version),
               self.quant_bits, self.quant_gran)
        cache = getattr(self, "_eff_cache", None)
        if cache is None or cache[0] != key:
            spec = self.spec
            tabs = fl.effective_table(self.weights.reshape(-1, spec.d_out), aff, spec.n_groups * spec.tph, spec.nap,
                                      self.quant_bits or 0, self.quant_gran)
            self._eff_cache = cache = (key, tabs)
        return cache[1]

    def cell_tv(self) -> torch.Tensor:
        """The ladder cell-TV in two CUDA kernels for a CUDA float32 / bfloat16 table (NativeUnavailableError when the
        extension is missing); the PyTorch formula of ``LadderBase.cell_tv`` for a table elsewhere."""
        if self.weights.is_cuda and self.weights.dtype in (torch.float32, torch.bfloat16):
            if fl.EXT.get() is None:
                _fallback.raise_unavailable(type(self).__name__, fl.EXT.name)
            return fl.fused_cell_tv(self.weights, self.spec.nap)
        return super().cell_tv()
