"""Per-layer trainable probe bias for the no-projection single-anchor geometry.

In the no-projection fan-out geometry (LUTSpec h_in=1, anchor_mode="single", d_in=n_embd) every probe reads ONE raw
coordinate of the 384-d pre-FFN stream h (after the pre-FFN norm): bit = [h[a] > 0], margin |h[a]|. ``ProbeBiasFFN`` feeds
the cartridge u = h + b with b a trainable nn.Parameter of shape (n_embd,) per layer, initialised to ZEROS, so the probe
reads coordinate a with threshold -b[a]: bit = [h[a] + b[a] > 0], margin |h[a] + b[a]|.
NOTE: b is per input COORDINATE, not per probe: 8 groups x 64 tables x 8 bits = 4096 probes draw their coordinate from
384, so each b[j] is shared by the ~10.7 probes that read coordinate j (every probe still has exactly one trainable
scalar threshold, shared with the other probes on the same coordinate).
No kernel change: the vector is added outside the cartridge, gradient reaches b through the cartridge's input gradient.
"""
import torch
import torch.nn as nn


class ProbeBiasFFN(nn.Module):
    def __init__(self, proj, n_embd):
        super().__init__()
        self.proj = proj                                  # ProjectionMHL(cart, compress=False): the control FFN
        self.probe_bias = nn.Parameter(torch.zeros(n_embd))   # fp32; ndim 1 -> no weight decay (as the control's 1-D params)

    def forward(self, x):
        return self.proj(x.float() + self.probe_bias)


def probe_bias_stats(model):
    """{'probe_bias/L{i}/mean_abs': .., 'probe_bias/L{i}/max_abs': ..} over the blocks."""
    out = {}
    for i, b in enumerate(model.blocks):
        pb = getattr(b.ffn, "probe_bias", None)
        if pb is None:
            continue
        a = pb.detach().abs()
        out[f"probe_bias/L{i}/mean_abs"] = float(a.mean()); out[f"probe_bias/L{i}/max_abs"] = float(a.max())
    return out
