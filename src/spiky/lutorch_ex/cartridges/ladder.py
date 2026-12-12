"""LadderLUT — the margin-ladder cartridge (a generalised-ReLU lookup), the reference class.

Per table the ``nap`` probe margins ``u_j`` (pairs ``z[a] - z[b]`` or singles ``z[a]``) are clamped at zero and
sorted; each gap between consecutive sorted margins is a *step* whose weight is the gap and whose cell is the bit
pattern of the probes above it. The table returns the weighted sum of its step rows:

    y_t = sum_i (m_(i) - m_(i-1)) * W_t[C_i]

It is the loop "read the cell of the positive probes times their smallest margin, subtract that margin, drop the
probes that reached zero, repeat" in closed form: at most ``nap`` rows per table, no score, no temperature. The cell
indices are stop-grad; the margins (hence the input) receive their gradient through the step weights. The maths and
every option (per-table affine, int8 / int4 tables, power-of-two step weights, the step-weight threshold ``tau``) are
in :mod:`._ladder_math` and :mod:`.ladder_base`.

This class is PyTorch only (one ``embedding_bag`` per read), CPU and CUDA, float32 / float64 and, as float32 maths
with one rounding per leaf, bfloat16 / float16 (``ReferenceForward``). Its eval forward is ``torch.compile``d on CUDA;
its training forward runs eager. :class:`~spiky.lutorch_ex.cartridges.fused_ladder.FusedLadderLUT` is the fused CUDA
twin (same maths, same ``state_dict``); :class:`~spiky.lutorch_ex.cartridges.deployed_ladder.DeployedLadderLUT` the
inference-only quantised form.
"""
from __future__ import annotations

import torch

from . import _ladder_math as lm
from .ladder_base import LadderBase
from .reference_base import ReferenceForward


class LadderLUT(ReferenceForward, LadderBase):
    """The ladder cartridge, reference implementation; see the module docstring and :class:`LadderBase` for the
    arguments."""

    _COMPILE_TRAIN = False

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        u = self.margins(x)
        B = x.shape[0]
        keep = self._table_dropout_mask(B, x.device, u.dtype)
        dt = self.index_dtype
        if dt == torch.int32 and self._index_dtype_auto and \
                B * self.spec.n_groups * self.spec.tph * self.spec.nap > torch.iinfo(torch.int32).max:
            dt = torch.int64
        tau, frac = self._prune_args()
        y = lm.ladder_read(u, self.effective_tables(), keep=keep, tau=tau, shift=self.shift,
                           index_dtype=dt, frac=frac, counts=self._visit_buffer())
        if self.table_affine:
            y = y + self.bias_sum(y.dtype)
        return self._route(y, x)
