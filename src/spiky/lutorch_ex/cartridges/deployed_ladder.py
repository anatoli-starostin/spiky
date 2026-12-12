"""DeployedLadderLUT -- the inference-only quantised form of a ladder cartridge, built from its deployment export
(``LadderBase.to_deployment``, format ``"ladder_q"``; ``export_deployment`` / ``load_deployment``).

It holds the effective table (affine multiplier folded in) as real integers -- int8 ``[n_tables, K, d_out]``, or int4
packed two per byte ``[n_tables, K, d_out / 2]`` (low nibble = even channel) -- with float32 scales per (table,
channel) or per (table, cell) row, the summed per-table biases, the anchors and the read options (``prune_tau``, ``prune_frac``, the
power-of-two step weights). No float table is ever allocated.

The read: per table ``sum_i w_i * q[C_i]``, times the scale. With power-of-two step weights the multiply is a shift:
on CUDA the per-table sum is an exact int32 sum of ``q << (e_i - e_lo)`` (per-(table, channel) scales), scaled once by
``s * 2**e_lo``; the step threshold ``tau`` skips the pruned steps' rows. It equals the fake-quant training forward
of the cartridge it was exported from up to float32 rounding (the order of the sums).

On CUDA it is one kernel (``csrc/ladder.cu``, ladder_deploy_fwd), for a float32 / bfloat16 / float16 input (float16 is
cast to float32), ``nap <= 16`` and ``d_out`` a multiple of 4 up to 256; anything else raises, naming the
case, and a missing extension raises NativeUnavailableError. On the CPU it is the torch definition (the reference
read of the dequantised table), float32 or float64. The output is in the input's dtype.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..lut_spec import LUTSpec
from . import _fallback
from . import _fused_ladder_cuda as fl
from . import _ladder_math as lm
from ._cuda_ext import not_covered
from .ladder_base import LadderBase
from .manifesto_base import resolve_index_dtype


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 values in [-8, 7], last dim even -> uint8, two per byte (low nibble = even index)."""
    lo = q[..., 0::2].to(torch.int32) & 0xF
    hi = q[..., 1::2].to(torch.int32) & 0xF
    return (lo | (hi << 4)).to(torch.uint8).contiguous()


def unpack_int4(p: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`pack_int4` -> int8."""
    v = p.to(torch.int32)
    lo = ((v & 0xF) ^ 8) - 8
    hi = (((v >> 4) & 0xF) ^ 8) - 8
    return torch.stack([lo, hi], dim=-1).flatten(-2).to(torch.int8)


class DeployedLadderLUT(LadderBase):
    """Inference-only int8 / int4 ladder cartridge; see the module docstring. Built by ``from_deployment``."""

    _HAS_TRAINABLE_TABLE = False

    def __init__(self, spec: LUTSpec, tensors: dict, meta: dict, device=None, knobs: Optional[fl.LadderKnobs] = None):
        nn.Module.__init__(self)                     # no float table: skip ManifestoLUT.__init__
        self.spec = spec
        self.index_dtype = resolve_index_dtype(None, spec)
        self._index_dtype_auto = True
        self.single = spec.anchor_mode == "single"
        self.table_dropout_rate = 0.0
        self.bits = int(meta["bits"])
        if self.bits not in lm.QUANT_BITS:
            raise ValueError(f"DeployedLadderLUT: bits must be one of {lm.QUANT_BITS}, got {self.bits}")
        self.table_quant = f"int{self.bits}"
        self.quant_gran = meta["quant_gran"]
        self.probe_scope = meta["probe_scope"]
        self.prune_tau = float(meta.get("prune_tau", 0.0))
        self.prune_frac = float(meta.get("prune_frac", 0.0))
        lv = meta.get("step_shift_levels")
        self.step_shift_levels = None if lv is None else int(lv)
        self.step_shift_exp_max = int(meta.get("step_shift_exp_max", 1))
        self.table_affine = "bias" in tensors
        self.knobs = knobs if knobs is not None else fl.LadderKnobs()
        self._compiled_tv = None
        dev = torch.device(device) if device is not None else None
        for name in ("qtable", "scale", "anchor_a", "in_head", "out_head", "anchor_b", "bias"):
            if name in tensors:
                t = tensors[name]
                self.register_buffer(name, t.to(dev) if dev is not None else t)
        if "anchor_b" not in tensors:
            self.anchor_b = None
        self._refresh_coords()
        self.register_buffer("_fa32", self._flat_a.to(torch.int32).reshape(-1).contiguous(), persistent=False)
        self.register_buffer("_fb32", None if self._flat_b is None else
                             self._flat_b.to(torch.int32).reshape(-1).contiguous(), persistent=False)

    def cell_tv(self) -> torch.Tensor:
        raise TypeError(f"{type(self).__name__} is inference-only: it holds an integer table and no trainable "
                        "table, so the cell-TV regulariser does not apply to it (cell_tv_penalty skips it)")

    def to_deployment(self) -> dict:
        raise TypeError(f"{type(self).__name__} is already a deployment form")

    def decompress_scale(self):
        return None

    def dequantised_tables(self, dtype=torch.float32) -> torch.Tensor:
        """The table the read uses, ``[G, tph, K, d_out]`` (``q * scale``)."""
        G, tph, K, d_out = self.spec.n_groups, self.spec.tph, self.spec.n_cells, self.spec.d_out
        q = unpack_int4(self.qtable) if self.bits == 4 else self.qtable
        q = q.reshape(G, tph, K, d_out).to(dtype)
        s = self.scale.to(dtype)
        s = s.reshape(G, tph, 1, d_out) if self.quant_gran == "tablecol" else s.reshape(G, tph, K, 1)
        return q * s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        if x.is_cuda:
            return self._forward_kernel(x)
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """The torch definition (the CPU path): the reference read of the dequantised table."""
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{type(self).__name__}: on the CPU the input must be torch.float32 or torch.float64, "
                            f"got {x.dtype}")
        u = self.margins(x)
        tau, frac = self._prune_args()
        y = lm.ladder_read(u, self.dequantised_tables(x.dtype), tau=tau, shift=self.shift,
                           index_dtype=torch.int64, frac=frac)
        if self.table_affine:
            y = y + self.bias.to(y.dtype)
        return self._route(y, x)

    def _forward_kernel(self, x: torch.Tensor) -> torch.Tensor:
        probs = fl.problems(self, x, train_kernels=False)
        if self.spec.d_out % 4 or self.spec.d_out > 256:
            probs.append(f"d_out={self.spec.d_out} (the deploy kernel takes a multiple of 4, at most 256)")
        if probs:
            raise RuntimeError(not_covered(type(self).__name__, probs, None))
        ext = fl.EXT.get()
        if ext is None:
            _fallback.raise_unavailable(type(self).__name__, fl.EXT.name)
        B = x.shape[0]
        z = x.reshape(B, -1)
        z = (z if z.dtype in (torch.float32, torch.bfloat16) else z.float()).contiguous()
        spec, kn = self.spec, self.knobs
        sl, se = self.shift or (0, 0)
        tau, frac = self._prune_args()
        y = ext.ladder_deploy_fwd(z, self._fa32, self._fb32, self.qtable, self.scale, self.bits,
                                  1 if self.quant_gran == "row" else 0,
                                  self.bias if self.table_affine else None, None, 1.0, tau, frac, sl, se,
                                  spec.n_groups, spec.tph, spec.nap, spec.d_out, kn.deploy_threads,
                                  kn.deploy_split, kn.deploy_samples)
        return self._route(y, x).to(x.dtype)
