"""Spec / projection builders for train_multi.py. Flags off = the original geometry (h_in=h_out=lut_n_heads, per-head
compress n_embd -> h*d_in, anchor pairs). NO_INPUT_PROJ=1 = fan-out without input projection: LUTSpec(h_in=1, h_out=h,
d_in=n_embd), ProjectionMHL(compress=False), so every head reads the WHOLE stream (decompress h*d_out -> n_embd kept). NO_DECOMPRESS=1 (+ NO_INPUT_PROJ=1): DirectCartridge, the cartridge output (h_out*d_out == n_embd) is the FFN output."""
import torch.nn as nn
from spiky.lutorch_ex import LUTSpec, ProjectionMHL
from spiky.lutorch_ex.projection import SupportsDecompressBake


def make_spec(cfg, no_input_proj=False, anchor_mode="pairs"):
    return LUTSpec(h_in=1 if no_input_proj else cfg["lut_n_heads"], h_out=cfg["lut_n_heads"],
                   tph=cfg["lut_tables_per_head"], nap=cfg["lut_n_anchor_pairs"],
                   d_in=cfg["n_embd"] if no_input_proj else cfg["lut_inner_in_dim"],
                   d_out=cfg["lut_inner_out_dim"], anchor_mode=anchor_mode)


class DirectCartridge(nn.Module):
    """No compress AND no decompress: ``[B, n_embd] -> cartridge [B, 1, d_in] -> [B, h_out*d_out == n_embd]``.
    ProjectionMHL refuses both switches off, so this is the thin wrapper the library docs point to. Same parameter
    names as ProjectionMHL's cartridge (``self.cartridge.*``); no other parameters."""

    def __init__(self, cart, n_embd):
        super().__init__()
        spec = cart.spec
        assert spec.h_in * spec.d_in == n_embd == spec.h_out * spec.d_out, (spec, n_embd)
        self.cartridge, self.spec = cart, spec

    def forward(self, x):
        B = x.shape[0]
        y = self.cartridge(x.reshape(B, self.spec.h_in, self.spec.d_in)).reshape(B, self.spec.out_features)
        if isinstance(self.cartridge, SupportsDecompressBake):      # nothing to fold into: apply directly (as ProjectionMHL)
            scale = self.cartridge.decompress_scale()
            if scale is not None: y = y * scale.reshape(1, -1)
        return y


def make_proj(cart, n_embd, no_input_proj=False, no_decompress=False):
    """no_decompress=True (needs h_out*d_out == n_embd): the cartridge output goes straight to the residual."""
    if no_decompress and no_input_proj:
        return DirectCartridge(cart, n_embd)
    return ProjectionMHL(cart, d_model=n_embd, compress=not no_input_proj, decompress=not no_decompress)
