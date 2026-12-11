"""The CUDA implementation of FusedLadderLUT and DeployedLadderLUT (``csrc/ladder.cu``): the extension, the launch
knobs, the check that a call is a case the kernels cover, and the autograd Functions around the kernels. The maths
is in :mod:`._ladder_math`; the kernels' structure is described at the top of ``csrc/ladder.cu``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar, Optional

import torch

from . import _fallback
from . import _ladder_math as lm
from ._cuda_ext import Extension, device_problem, not_covered
from ._dtypes import _CUDA_INPUT_DTYPES, _CUDA_TABLE_DTYPES, unsupported_dtype

EXT = Extension("lutorch_ex_ladder", ["ladder.cu"], extra_cuda_cflags=["-lineinfo"])   # -lineinfo: profiler source view only
REFERENCE = "LadderLUT"
#: The largest d_out the kernels take (16 lanes x 4 chunks of 4 channels, or x 16 single channels).
MAX_D_OUT = 256
#: Dynamic shared memory one backward CTA may use for its table-gradient slice (sm_90 / sm_120 allow 227 KiB / 99 KiB
#: per block; the launcher asks the device).
_SMEM_HEADROOM = 1024


@dataclass(kw_only=True)
class LadderKnobs:
    """Launch configuration of the ladder kernels; a field left at None takes ``LUTORCH_EX_LADDER_CUDA_<FIELD>`` from
    the environment, else the built-in default (0 = choose per call).

    * ``fwd_teams``: 16-lane teams per forward CTA (default 8: 128 threads; at most 16).
    * ``fwd_split``: teams sharing one sample's tables (0: 1 when there are enough samples to fill the GPU, else up to
      ``fwd_teams``).
    * ``bwd_teams``: teams per backward CTA (default 32: 512 threads; at most 32).
    * ``bwd_chunks``: sample chunks per table (0: enough that the tables in flight fit in a quarter of L2).
    * ``bwd_mode``: how the backward accumulates the table gradient: 0 auto (= 3), 2 a shared-memory copy of the
      table's gradient (float atomics; when it fits), 3 global vector reductions.
    * ``deploy_teams`` / ``deploy_split``: the inference kernel's ``fwd_teams`` / ``fwd_split``.
    """
    ENV: ClassVar[str] = "LADDER"
    fwd_teams: Optional[int] = None
    fwd_split: Optional[int] = None
    bwd_teams: Optional[int] = None
    bwd_chunks: Optional[int] = None
    bwd_mode: Optional[int] = None
    deploy_teams: Optional[int] = None
    deploy_split: Optional[int] = None

    _DEFAULTS: ClassVar[dict] = dict(fwd_teams=8, fwd_split=0, bwd_teams=32, bwd_chunks=0, bwd_mode=0,
                                     deploy_teams=8, deploy_split=0)

    def __post_init__(self):
        for f, d in self._DEFAULTS.items():
            if getattr(self, f) is None:
                setattr(self, f, int(os.environ.get(f"LUTORCH_EX_{self.ENV}_CUDA_{f.upper()}", d)))


_SM_COUNT: dict = {}


def _device_info(dev: torch.device):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM_COUNT:
        props = torch.cuda.get_device_properties(i)
        smem = getattr(props, "shared_memory_per_block_optin", 0) or 48 * 1024
        _SM_COUNT[i] = (props.multi_processor_count, smem)
    return _SM_COUNT[i]


def _split(knob: int, teams: int, n_rows: int, G: int, sms: int) -> int:
    """Teams per sample in the row-major kernels: the knob, or (0) the smallest power-of-two split giving at least
    4 CTAs per SM, capped at ``teams``."""
    if knob:
        return max(1, min(knob, teams))
    split = 1
    while split < teams and G * -(-n_rows * split // teams) < 4 * sms:
        split *= 2
    return split


def fwd_launch(teams: int, split_knob: int, B: int, G: int, D: int, d_out: int, device) -> tuple:
    """(teams, split) of a row-major launch: the split for the batch, then fewer teams until the CTA's staged z rows
    (and split partials) fit in shared memory."""
    sms, smem = _device_info(device)
    split = _split(split_knob, teams, B, G, sms)
    while teams > split and 4 * ((teams // split) * D + (teams * d_out if split > 1 else 0)) > smem - _SMEM_HEADROOM:
        teams -= split
    return teams, split


def problems(module, x: torch.Tensor, train_kernels: bool = True) -> list:
    """The cases the kernels do not cover, as problem strings (empty: covered)."""
    out = [p for p in (device_problem(x),) if p]
    if x.dtype not in _CUDA_INPUT_DTYPES:
        out.append(unsupported_dtype("input", x.dtype, _CUDA_INPUT_DTYPES))
    if train_kernels:
        if module.weights.dtype not in _CUDA_TABLE_DTYPES:
            out.append(unsupported_dtype("table", module.weights.dtype, _CUDA_TABLE_DTYPES))
        if module.spec.d_out > MAX_D_OUT:
            out.append(f"d_out={module.spec.d_out} (max {MAX_D_OUT})")
    if module.spec.nap > 16:
        out.append(f"nap={module.spec.nap} (max 16)")
    D = module.spec.h_in * module.spec.d_in
    if x.is_cuda and 4 * D > _device_info(x.device)[1] - _SMEM_HEADROOM:
        out.append(f"an input of {D} values per sample (the kernels stage a sample's input in shared memory: at "
                   f"most {(_device_info(x.device)[1] - _SMEM_HEADROOM) // 4} values on this device)")
    if module.spec.h_in * module.spec.d_in > torch.iinfo(torch.int32).max:
        out.append("an input wider than int32 coordinates")
    return out


def require_cuda(module, x: torch.Tensor) -> None:
    """Raise unless the kernels can run this call: a RuntimeError naming every case they do not cover, or the
    classified NativeUnavailableError when only the extension is missing."""
    probs = problems(module, x)
    if probs:
        raise RuntimeError(not_covered(type(module).__name__, probs, REFERENCE))
    if EXT.get() is None:
        _fallback.raise_unavailable(type(module).__name__, EXT.name)


def effective_table(W2: torch.Tensor, aff: Optional[torch.Tensor], n_tables: int, nap: int, bits: int, gran: str):
    """The float32 table the read uses, ``Q(W a)`` (one kernel pass; see ``prep_kernel`` in csrc/ladder.cu)."""
    return EXT.get().ladder_prep(W2, aff, n_tables, nap, bits, 1 if gran == "row" else 0, True, False)[0]


def bwd_launch(kn: "LadderKnobs", G: int, tph: int, B: int, nap: int, d_out: int, read_bytes: int, device) -> tuple:
    """(chunks, shared-memory limit) of the backward launch. The backward is table-major: each resident CTA works on
    one table, whose gradient (float32) and rows are then hot in L2. ``bwd_chunks=0`` splits each table's samples into
    enough chunks (CTAs ordered chunk-fastest) that the tables in flight -- about 2 CTAs per SM -- take at most a
    quarter of L2 (measured on the H100: 8 chunks at the champion shape, 25% faster than 1), and never chunks of fewer
    than 512 samples."""
    sms, smem = _device_info(device)
    chunks = kn.bwd_chunks
    if not chunks:
        l2 = _l2_bytes(device)
        per_table = (d_out << nap) * (4 + read_bytes)
        in_flight = 2 * sms
        chunks = max(1, min(-(-in_flight * per_table // max(1, l2 // 4)), B // 512))
    return chunks, smem - _SMEM_HEADROOM


_L2: dict = {}


def _l2_bytes(dev: torch.device) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _L2:
        _L2[i] = int(getattr(torch.cuda.get_device_properties(i), "L2_cache_size", 0) or 40 * 2 ** 20)
    return _L2[i]


class FusedLadder(torch.autograd.Function):
    """``z [B, D]`` (float32 / bfloat16), latent table, affine multiplier (float32 or None), per-group bias sum
    (float32 or None) -> ``[B, G, d_out]`` float32. The straight-through options are in ``cfg``."""

    @staticmethod
    def forward(ctx, z, weights, aff, bias, fa, fb, keep, cfg):
        ext = EXT.get()
        G, tph, nap, d_out = cfg["G"], cfg["tph"], cfg["nap"], cfg["d_out"]
        W2 = weights.reshape(-1, d_out)
        R = cfg.get("R")
        if R is None:
            R = W2 if (aff is None and not cfg["bits"]) else effective_table(W2, aff, G * tph, nap, cfg["bits"],
                                                                              cfg["gran"])
        sl, se = cfg["shift"] or (0, 0)
        kn = cfg["knobs"]
        teams, split = fwd_launch(kn.fwd_teams, kn.fwd_split, z.shape[0], G, z.shape[1], d_out, z.device)
        out = ext.ladder_fwd(z, fa, fb, R, keep, cfg["keep_scale"], cfg["tau"], sl, se, bias, G, tph, nap,
                             teams, split)
        ctx.save_for_backward(z, weights, aff, fa, fb, keep, R)
        ctx.cfg, ctx.has_bias = cfg, bias is not None
        return out

    @staticmethod
    def backward(ctx, go):
        z, weights, aff, fa, fb, keep, R = ctx.saved_tensors
        cfg = ctx.cfg
        G, tph, nap, d_out = cfg["G"], cfg["tph"], cfg["nap"], cfg["d_out"]
        chunks, smem = bwd_launch(cfg["knobs"], G, tph, z.shape[0], nap, d_out, R.element_size(), z.device)
        sl, se = cfg["shift"] or (0, 0)
        gz, gW, ga = EXT.get().ladder_bwd(go.float().contiguous(), z, fa, fb, R, weights.reshape(-1, d_out), aff,
                                          keep, cfg["keep_scale"], sl, se, G, tph, nap, cfg["knobs"].bwd_teams,
                                          chunks, smem, cfg["knobs"].bwd_mode)
        g_bias = go.sum(0) if ctx.has_bias else None
        return (gz.to(z.dtype), gW.view_as(weights), ga.view(G, tph, d_out) if aff is not None else None, g_bias,
                None, None, None, None)


class _CellTV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, nap):
        Wc = W.contiguous()
        npairs = (Wc.numel() // (Wc.shape[-1] << nap)) * nap * (1 << (nap - 1))
        ctx.save_for_backward(Wc)
        ctx.nap, ctx.npairs = nap, npairs
        return EXT.get().ladder_tv_fwd(Wc, nap)[0] / npairs

    @staticmethod
    def backward(ctx, go):
        (W,) = ctx.saved_tensors
        return EXT.get().ladder_tv_bwd(W, ctx.nap, 2.0 / ctx.npairs) * go.to(W.dtype), None


def fused_cell_tv(W: torch.Tensor, nap: int) -> torch.Tensor:
    """The ladder cell-TV (:func:`._ladder_math.ladder_cell_tv`) in two kernels: a fused forward and the analytic
    gradient (float32 maths; the gradient in the table's dtype)."""
    return _CellTV.apply(W, nap)
