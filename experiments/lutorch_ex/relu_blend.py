"""'ReLU blend' cartridge for the no-projection single-anchor geometry (replaces the LUT cartridge, CART=relu_blend).

Geometry (LUTSpec h_in=1, h_out=8, tph=64, nap=8, d_in=384, d_out=48, anchor_mode='single'): the control draws, per head g (= table
group), anchors ``anchor_a[g]`` of shape [tph, nap] = 64 x 8 = 512 single coordinates of the 384-d FFN input (canonical full
coverage, seed + g). Here the SAME 512 anchors per head (same function, same seed -> identical buffers) are gathered as raw values,
passed through relu (no threshold / bias / margin / score / gate) and mixed by a per-head Linear(512 -> 48) with bias:
    y[b, g, :] = relu(h[b, anchor_a[g].flatten()]) @ W[g] + bias[g]        W: [8, 512, 48], bias: flat [8*48]
Output [B, 8, 48] -> ProjectionMHL's decompress (384 -> 384, zero-init) as in the control. No tables -> cell-TV is 0 (cell_tv_penalty
returns a grad-less zero), no table dropout. Init: nn.Linear default (kaiming-uniform a=sqrt(5): U(+-1/sqrt(512)) for W and bias).
Note 512 anchors per head are drawn from 384 coordinates, so some coordinates occur twice in a head (duplicate columns)."""
import math
import torch
import torch.nn as nn
from spiky.lutorch_ex import MultiHeadLUT
from spiky.lutorch_ex.anchors import canonical_full_coverage_singles


class ReluBlend(MultiHeadLUT):
    def __init__(self, spec, seed=0, **_ignored):
        super().__init__(spec)
        assert spec.anchor_mode == "single" and spec.h_in == 1, "relu blend: no-projection single-anchor geometry"
        G, tph, nap = spec.n_groups, spec.tph, spec.nap
        self.n_in = tph * nap
        self.register_buffer("anchor_a", canonical_full_coverage_singles(spec.d_in, G, tph, nap, seed=seed))   # [G, tph, nap], == control's
        self.register_buffer("anchor_flat", self.anchor_a.reshape(G * self.n_in).clone())
        g = torch.Generator().manual_seed(seed + 7919)
        bound = 1.0 / math.sqrt(self.n_in)                         # nn.Linear default init bound (fan_in = 512)
        self.proj_weight = nn.Parameter((torch.rand(G, self.n_in, spec.d_out, generator=g) * 2 - 1) * bound)
        self.proj_bias = nn.Parameter((torch.rand(G * spec.d_out, generator=g) * 2 - 1) * bound)   # flat 1-D -> no weight decay

    def forward(self, x):
        self._check_input(x)
        G, d_out = self.spec.n_groups, self.spec.d_out
        B = x.shape[0]
        v = torch.relu(x[:, 0, :].index_select(1, self.anchor_flat).reshape(B, G, self.n_in))     # one gather [B, G, 512]
        y = torch.einsum("bgk,gko->bgo", v, self.proj_weight.to(v.dtype))
        return y + self.proj_bias.to(v.dtype).reshape(1, G, d_out)
