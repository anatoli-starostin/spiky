"""FusedLadderLUT against LadderLUT (the reference): forward and every gradient for every option combination, the edge
cases, the launch variants, a large batch, the state_dict, the refusals, the cell-TV kernel and training with Lion /
SGD+momentum on bfloat16 latent tables.

Tolerances (float32): the kernels sum in a different order than embedding_bag, so outputs and gradients are compared
with ``atol = 2e-5 * max|reference|`` (rtol 2e-5); measured errors are about 1e-7 to 2e-6 relative. A bfloat16 input or
output is compared after rounding both to bfloat16 (one ulp, 2**-8 relative)."""
import itertools

import pytest
import torch

from spiky.lutorch_ex import LUTSpec, LadderLUT, FusedLadderLUT, LadderKnobs
from spiky.lutorch_ex.cartridges import _fallback
from spiky.lutorch_ex.cartridges import _fused_ladder_cuda as fl
from spiky.lutorch_ex.cartridges import _ladder_math as lm
from spiky.lutorch_ex.tests._requires_extension import require_cuda, require_extension

DEV = "cuda"


@pytest.fixture(scope="module", autouse=True)
def _ext():
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)


def _pair(spec_kw, *, wdt=torch.float32, knobs=None, seed=2, **kw):
    spec = LUTSpec(**spec_kw)
    r = LadderLUT(spec, seed=seed, weight_init_std=0.5, **kw).to(DEV)
    f = FusedLadderLUT(spec, seed=seed, weight_init_std=0.5, knobs=knobs, **kw).to(DEV)
    if r.table_affine:
        with torch.no_grad():
            r.aff_mult.uniform_(0.5, 1.5)
            r.aff_bias.normal_()
    f.load_state_dict(r.state_dict())
    if wdt != torch.float32:
        r.weights.data = r.weights.data.to(wdt)
        f.weights.data = f.weights.data.to(wdt)
    return r, f


def _close(a, b, name, tol=2e-5):
    a, b = a.float(), b.float()
    scale = b.abs().max().item() + 1e-12
    err = (a - b).abs().max().item()
    assert err <= tol * scale + 1e-30, f"{name}: max err {err:.3e} vs scale {scale:.3e}"


def _check(r, f, x, *, train=True, tol=2e-5, seed=5):
    r.train(train)
    f.train(train)
    xr = x.clone().requires_grad_()
    xf = x.clone().requires_grad_()
    torch.manual_seed(seed)
    yr = r(xr)
    torch.manual_seed(seed)
    yf = f(xf)
    assert yf.dtype == x.dtype and yf.shape == yr.shape
    lowp = x.dtype != torch.float32
    if lowp:
        _close(yf, yr.to(x.dtype), "y", tol=2 ** -7)
    else:
        _close(yf, yr, "y", tol)
    go = torch.randn_like(yr)
    yr.backward(go)
    yf.backward(go)
    _close(xf.grad, xr.grad, "grad x", 2 ** -7 if lowp else tol)
    gtol = 2 ** -7 if (lowp or r.weights.dtype != torch.float32) else tol
    _close(f.weights.grad, r.weights.grad, "grad W", gtol)
    assert f.weights.grad.dtype == f.weights.dtype
    if r.table_affine:
        _close(f.aff_mult.grad, r.aff_mult.grad, "grad aff_mult", 2 ** -7 if lowp else 1e-4)
        _close(f.aff_bias.grad, r.aff_bias.grad, "grad aff_bias", 2 ** -7 if lowp else tol)


SMALL = dict(h_in=2, h_out=2, tph=8, nap=6, d_in=16, d_out=12)

OPTIONS = [dict(), dict(table_affine=True), dict(table_quant="int8"), dict(table_quant="int4", quant_gran="row"),
           dict(table_quant="int8", table_affine=True), dict(step_shift_levels=8), dict(prune_tau=0.3),
           dict(table_dropout_rate=0.3),
           dict(table_affine=True, table_quant="int4", step_shift_levels=4, step_shift_exp_max=0, prune_tau=0.3,
                table_dropout_rate=0.2), dict(prune_frac=0.4),
           dict(table_affine=True, table_quant="int8", step_shift_levels=8, prune_frac=0.4, table_dropout_rate=0.2)]


@pytest.mark.parametrize("mode,scope", [("single", "head"), ("pairs", "head"), ("single", "global"),
                                        ("pairs", "global")])
@pytest.mark.parametrize("opts", OPTIONS, ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items()) or "plain")
def test_fused_matches_reference_options(mode, scope, opts):
    r, f = _pair(dict(SMALL, anchor_mode=mode), probe_scope=scope, **opts)
    x = torch.randn(64, 2, 16, device=DEV)
    _check(r, f, x)
    _check(r, f, x, train=False)


@pytest.mark.parametrize("kind", ["ties", "all_neg", "all_pos", "zeros"])
@pytest.mark.parametrize("opts", [dict(), dict(prune_tau=0.4, step_shift_levels=8), dict(prune_frac=0.4),
                                  dict(prune_frac=0.25, step_shift_levels=8), dict(prune_frac=0.9)])
def test_fused_edge_cases(kind, opts):
    r, f = _pair(dict(SMALL, anchor_mode="single"), table_affine=True, **opts)
    g = torch.Generator(device=DEV).manual_seed(3)
    if kind == "ties":
        x = torch.randint(-2, 3, (48, 2, 16), device=DEV, generator=g).float() * 0.5
    elif kind == "all_neg":
        x = -torch.rand(48, 2, 16, device=DEV, generator=g) - 0.1
    elif kind == "all_pos":
        x = torch.rand(48, 2, 16, device=DEV, generator=g) + 0.1
    else:
        x = torch.zeros(48, 2, 16, device=DEV)
    _check(r, f, x)


@pytest.mark.parametrize("nap", [1, 2, 3, 4, 6, 10, 12, 16])
@pytest.mark.parametrize("frac", [0.4, 0.5])
def test_fused_frac_nap(nap, frac):
    """The table-level cut at every sorting-network size, on ties (exact equal step weights: the cut order by rank
    must match the reference) and gaussian inputs; n = 0, 1, 2 active steps occur for small nap."""
    spec = dict(h_in=2, h_out=2, tph=5, nap=nap, d_in=max(nap, 8), d_out=16, anchor_mode="single")
    r, f = _pair(spec, table_affine=True, prune_frac=frac)
    g = torch.Generator(device=DEV).manual_seed(nap)
    d = max(nap, 8)
    _check(r, f, torch.randint(-3, 4, (64, 2, d), device=DEV, generator=g).float() * 0.25)
    _check(r, f, torch.randn(64, 2, d, device=DEV, generator=g))
    with torch.no_grad():
        st = f.read_stats(torch.randn(256, 2, d, device=DEV, generator=g))
    assert st["read"] <= st["active"]


def test_fused_frac_zero_is_bitwise_plain():
    """prune_frac = 0 runs the plain ladder: the forward bitwise equal to a cartridge without it (the gradients up to the
    order of the backward's float atomics)."""
    spec = dict(SMALL, anchor_mode="single")
    _, f0 = _pair(spec, table_affine=True, step_shift_levels=8, seed=4)
    _, f1 = _pair(spec, table_affine=True, step_shift_levels=8, seed=4, prune_frac=0.0)
    f1.load_state_dict(f0.state_dict())
    x = torch.randn(64, 2, 16, device=DEV)
    x0, x1 = x.clone().requires_grad_(), x.clone().requires_grad_()
    y0, y1 = f0(x0), f1(x1)
    assert torch.equal(y0, y1)
    go = torch.randn_like(y0)
    y0.backward(go); y1.backward(go)
    _close(x1.grad, x0.grad, "grad x", 1e-6)                          # the backward's float atomics: not bitwise
    _close(f1.weights.grad, f0.weights.grad, "grad W", 1e-6)
    f1.prune_frac = 0.4                                                 # settable: a ramp
    with torch.no_grad():
        assert not torch.equal(f0(x), f1(x))


def test_tau_prunes_everything():
    r, f = _pair(dict(SMALL, anchor_mode="pairs"), table_affine=True, prune_tau=1e6)
    x = torch.randn(32, 2, 16, device=DEV)
    _check(r, f, x)
    with torch.no_grad():
        torch.testing.assert_close(f(x), f.aff_bias.sum(1).expand(32, -1, -1), rtol=0, atol=0)
    assert f.read_stats(x)["read"] == 0


@pytest.mark.parametrize("nap,d_out", [(1, 4), (2, 8), (4, 6), (10, 48), (8, 64), (5, 80), (7, 130), (16, 4),
                                       (3, 256), (9, 20), (12, 16), (13, 24)])
def test_fused_geometries(nap, d_out):
    """Every row layout: 4-channel stripes (up to 64 lanes), single channels (d_out % 4 != 0), nap 1..16 (every
    sorting-network size of the forward, with and without padding probes)."""
    spec = dict(h_in=2, h_out=2, tph=3, nap=nap, d_in=max(nap, 8), d_out=d_out, anchor_mode="single")
    r, f = _pair(spec, table_affine=True, step_shift_levels=6, prune_tau=0.2)
    _check(r, f, torch.randn(40, 2, max(nap, 8), device=DEV))


@pytest.mark.parametrize("h_in,h_out", [(1, 4), (4, 1)])
def test_fused_fan_out_fan_in(h_in, h_out):
    spec = dict(h_in=h_in, h_out=h_out, tph=4, nap=5, d_in=12, d_out=8, anchor_mode="pairs")
    r, f = _pair(spec, table_affine=True, table_dropout_rate=0.25)
    _check(r, f, torch.randn(50, h_in, 12, device=DEV))


@pytest.mark.parametrize("xdt,wdt", [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16),
                                     (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float32)])
@pytest.mark.parametrize("opts", [dict(), dict(table_affine=True, table_quant="int8")])
def test_fused_low_precision(xdt, wdt, opts):
    r, f = _pair(dict(SMALL, anchor_mode="single"), wdt=wdt, **opts)
    _check(r, f, torch.randn(64, 2, 16, device=DEV).to(xdt))


@pytest.mark.parametrize("knobs", [LadderKnobs(bwd_mode=2), LadderKnobs(bwd_mode=3, bwd_chunks=3),
                                   LadderKnobs(fwd_threads=64, fwd_split=4, fwd_samples=3, bwd_teams=2),
                                   LadderKnobs(fwd_threads=512, fwd_split=2, bwd_teams=8, bwd_chunks=2)],
                         ids=["smem", "chunks", "split4", "split2"])
@pytest.mark.parametrize("B", [1, 3, 257])
@pytest.mark.parametrize("quant", [None, "int8"])
def test_fused_launch_variants(knobs, B, quant):
    """Forward geometries (threads, table split, samples per CTA) on both forward reads: the latent table with the
    affine multiplier folded in, and the int8 copy of the quantised table."""
    r, f = _pair(dict(SMALL, anchor_mode="pairs"), knobs=knobs, probe_scope="global", table_affine=True,
                 table_quant=quant, prune_tau=0.2, table_dropout_rate=0.2)
    _check(r, f, torch.randn(B, 2, 16, device=DEV))


@pytest.mark.parametrize("knobs", [LadderKnobs(fwd_threads=32), LadderKnobs(fwd_threads=64, fwd_split=2),
                                   LadderKnobs(fwd_threads=96, fwd_samples=1)], ids=["t32", "t64-split2", "t96-s1"])
def test_fused_table_rounds(knobs):
    """More tables per group than forward threads: a CTA builds and reads its tables in several rounds (the last one
    partial), with and without a table split."""
    spec = dict(h_in=2, h_out=2, tph=70, nap=6, d_in=16, d_out=12, anchor_mode="single")
    r, f = _pair(spec, knobs=knobs, table_affine=True, prune_tau=0.1, step_shift_levels=5)
    _check(r, f, torch.randn(37, 2, 16, device=DEV))


@pytest.mark.parametrize("B", [16384, 24576])
@pytest.mark.parametrize("prune", [dict(prune_tau=0.05), dict(prune_frac=0.4)], ids=["tau", "frac"])
def test_fused_champion_shape_large_batch(B, prune):
    """8 heads x 64 tables x nap 10, d_out 48, global single probes, affine, the training batch sizes. The fused class
    runs the whole batch; the reference runs it in chunks of 4096 samples (PyTorch's embedding_bag backward fails on
    the whole batch at 24,576) and its table gradients are summed. No dropout (a chunked reference would draw a
    different mask); test_fused_launch_variants and the option tests cover dropout."""
    spec = dict(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
    r, f = _pair(spec, seed=1000, probe_scope="global", table_affine=True, **prune)
    x = torch.randn(B, 8, 48, device=DEV)
    go = torch.randn(B, 8, 48, device=DEV)
    xf = x.clone().requires_grad_()
    yf = f(xf)
    yf.backward(go)
    ys, gxs = [], []
    for k in range(0, B, 4096):
        xr = x[k:k + 4096].clone().requires_grad_()
        y = r(xr)
        y.backward(go[k:k + 4096])
        ys.append(y.detach())
        gxs.append(xr.grad)
    _close(yf, torch.cat(ys), "y", 5e-5)
    _close(xf.grad, torch.cat(gxs), "grad x", 5e-5)
    _close(f.weights.grad, r.weights.grad, "grad W", 5e-5)
    _close(f.aff_mult.grad, r.aff_mult.grad, "grad aff_mult", 1e-4)
    _close(f.aff_bias.grad, r.aff_bias.grad, "grad aff_bias", 5e-5)


def test_state_dict_round_trip_between_classes():
    r, f = _pair(dict(SMALL, anchor_mode="pairs"), probe_scope="global", table_affine=True, table_quant="int4")
    assert r.state_dict().keys() == f.state_dict().keys()
    with torch.no_grad():
        f.weights.add_(0.1)
    r.load_state_dict(f.state_dict())
    x = torch.randn(16, 2, 16, device=DEV)
    with torch.no_grad():
        _close(f(x), r(x), "y")


def test_refusals():
    spec = LUTSpec(**SMALL, anchor_mode="single")
    f = FusedLadderLUT(spec)
    with pytest.raises(RuntimeError, match="LadderLUT"):
        f(torch.randn(4, 2, 16))                                  # CPU input
    f = f.to(DEV)
    with pytest.raises(RuntimeError, match="float64"):
        f(torch.randn(4, 2, 16, device=DEV, dtype=torch.float64))
    f.double()
    with pytest.raises(RuntimeError, match="table dtype"):
        f(torch.randn(4, 2, 16, device=DEV))


def test_missing_extension_raises(monkeypatch):
    f = FusedLadderLUT(LUTSpec(**SMALL, anchor_mode="single")).to(DEV)
    monkeypatch.setattr(fl.EXT, "get", lambda: None)
    _fallback.record_cause(fl.EXT.name, _fallback.Cause("compile_failed", "simulated"))
    with pytest.raises(_fallback.NativeUnavailableError):
        f(torch.randn(4, 2, 16, device=DEV))


@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
def test_fused_cell_tv(wdt):
    r, f = _pair(dict(SMALL, anchor_mode="single"), wdt=wdt)
    tr, tf = r.cell_tv(), f.cell_tv()
    _close(tf, tr, "tv", 1e-5)
    tr.backward()
    tf.backward()
    _close(f.weights.grad, r.weights.grad, "tv grad", 1e-5 if wdt == torch.float32 else 2 ** -7)
    assert f.weights.grad.dtype == wdt


# ---------------------------------------------------------------------------------------------- training

class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023): update = sign(b1 m + (1 - b1) g), m <- b2 m + (1 - b2) g, decoupled weight decay.
    The state is kept in the parameter's dtype."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-group["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


@pytest.mark.parametrize("cls", [LadderLUT, FusedLadderLUT])
@pytest.mark.parametrize("quant", ["int8", "int4"])
@pytest.mark.parametrize("opt", ["lion", "sgd"])
def test_training_with_bf16_latents(cls, quant, opt):
    """A few optimiser steps on a regression target reduce the loss; the latent tables stay bfloat16."""
    torch.manual_seed(0)
    spec = LUTSpec(h_in=4, h_out=4, tph=8, nap=6, d_in=12, d_out=8, anchor_mode="single")
    c = cls(spec, seed=1, probe_scope="global", table_affine=True, table_quant=quant, weight_init_std=0.1).to(DEV)
    with torch.no_grad():
        c.aff_mult.fill_(1.0)
    c.weights.data = c.weights.data.bfloat16()
    x = torch.randn(512, 4, 12, device=DEV)
    target = torch.tanh(x[:, :, :8] * 2)
    params = [c.weights, c.aff_mult, c.aff_bias]
    o = Lion(params, lr=3e-3) if opt == "lion" else torch.optim.SGD(params, lr=0.5, momentum=0.9)
    losses = []
    for _ in range(30):
        o.zero_grad()
        loss = (c(x) - target).pow(2).mean()
        loss.backward()
        o.step()
        losses.append(loss.item())
    assert c.weights.dtype == torch.bfloat16 and c.weights.grad.dtype == torch.bfloat16
    assert losses[-1] < 0.7 * losses[0], losses
