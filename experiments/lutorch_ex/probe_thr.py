"""Per-PROBE trainable threshold for the no-projection single-anchor geometry (reference ConfidenceLUT, conf_n1).

Every probe (address bit) reads ONE raw coordinate a of the 384-d stream h: bit = [h[a] > 0], margin |h[a]|. Here each of the
n_groups x tph x nap probes (8 x 64 x 8 = 4096 per layer; h_in=1, so n_groups = h_out = 8) owns a trainable scalar t_p, ZERO init:
    u_p = h[a_p] + t_p ;  bit = [u_p > 0] ; margin |u_p|  (score = sum|u| * sigmoid gate, unchanged).
Implemented INSIDE the reference class (subclass ``ProbeThrConfidenceLUT`` overriding ``_addresses``; the library is untouched, the
kernels are not involved): the cartridge input stays the 384-d vector, t is added to the gathered values before sign/margin.
t is a flat 1-D nn.Parameter (G*tph*nap,), fp32 -> exempt from weight decay like the control's 1-D params, in clip_grad_norm_.
"""
import torch
import torch.nn as nn
from spiky.lutorch_ex import ConfidenceLUT


class ProbeThrConfidenceLUT(ConfidenceLUT):
    def __init__(self, spec, **kw):
        super().__init__(spec, **kw)
        assert self.single, "per-probe threshold implemented for anchor_mode='single'"
        self.probe_thr = nn.Parameter(torch.zeros(spec.n_groups * spec.tph * spec.nap))

    def _addresses(self, x):
        self._check_input(x)
        G, tph, nap = self.spec.n_groups, self.spec.tph, self.spec.nap
        B = x.shape[0]
        z = x[:, self.in_head, :]
        idx_a = self.anchor_a.reshape(1, G, tph * nap).expand(B, G, tph * nap)
        z_a = z.gather(2, idx_a).reshape(B, G, tph, nap)
        u = z_a + self.probe_thr.to(z_a.dtype).reshape(G, tph, nap)      # <- the only change vs ManifestoLUT._addresses
        dt = self.index_dtype
        if dt == torch.int32 and getattr(self, "_index_dtype_auto", False) and B * G * tph * 2 > torch.iinfo(torch.int32).max:
            dt = torch.int64
        powers = self.powers.to(dt)
        c = ((u > 0).to(dt) * powers).sum(dim=-1, dtype=dt)
        u_abs_star, j_star = u.abs().min(dim=-1)
        c_alt = c ^ powers[j_star]
        return z, u, c, j_star, u_abs_star, c_alt


def probe_thr_stats(model):
    """{'probe_thr/L{i}/mean_abs': .., 'probe_thr/L{i}/max_abs': ..} over the blocks."""
    out = {}
    for i, b in enumerate(model.blocks):
        pt = getattr(getattr(b.ffn, "cart", None), "probe_thr", None)
        if pt is None:
            continue
        a = pt.detach().abs()
        out[f"probe_thr/L{i}/mean_abs"] = float(a.mean()); out[f"probe_thr/L{i}/max_abs"] = float(a.max())
    return out
