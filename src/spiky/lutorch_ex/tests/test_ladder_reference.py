"""LadderLUT (the reference class): the closed form against the literal loop, every option, the straight-through
gradients, the regulariser, the anchors and the state_dict. CPU only (the fused twin is tested in
test_ladder_fused.py)."""
import itertools
import math
import os
import sys

import pytest
import torch

from spiky.lutorch_ex import LUTSpec, ProjectionMHL, cell_tv_penalty
from spiky.lutorch_ex.anchors import global_even_coverage
from spiky.lutorch_ex.cartridges import _ladder_math as lm
from spiky.lutorch_ex.cartridges.ladder import LadderLUT
from spiky.lutorch_ex.tests._ladder_naive import ladder_naive, po2

SMALL = dict(h_in=2, h_out=2, tph=3, nap=5, d_in=8, d_out=4)


def _cart(mode="single", scope="head", spec_kw=None, **kw):
    spec = LUTSpec(**{**SMALL, **(spec_kw or {})}, anchor_mode=mode)
    kw.setdefault("weight_init_std", 1.0)
    return LadderLUT(spec, seed=3, probe_scope=scope, **kw).double()


def _special_inputs(kind, B=6, h=2, d=8):
    g = torch.Generator().manual_seed(11)
    if kind == "gauss":
        return torch.randn(B, h, d, generator=g, dtype=torch.float64)
    if kind == "ties":           # few distinct values: exact ties and exact zeros among the margins
        return torch.randint(-2, 3, (B, h, d), generator=g).double() * 0.5
    if kind == "all_neg":
        return -torch.rand(B, h, d, generator=g, dtype=torch.float64) - 0.1
    if kind == "all_pos":
        return torch.rand(B, h, d, generator=g, dtype=torch.float64) + 0.1
    if kind == "all_equal":
        return torch.full((B, h, d), 0.7, dtype=torch.float64)
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------- forward vs the loop

@pytest.mark.parametrize("mode,scope", [("single", "head"), ("pairs", "head"), ("single", "global"),
                                        ("pairs", "global")])
@pytest.mark.parametrize("kind", ["gauss", "ties", "all_neg", "all_pos", "all_equal"])
@pytest.mark.parametrize("tau,shift", [(0.0, None), (0.4, None), (0.0, (8, 1)), (0.4, (4, 0)), (100.0, None)])
def test_reference_matches_loop(mode, scope, kind, tau, shift):
    c = _cart(mode, scope, prune_tau=tau, step_shift_levels=None if shift is None else shift[0],
              step_shift_exp_max=1 if shift is None else shift[1])
    x = _special_inputs(kind)
    y = c(x)
    yn = ladder_naive(c.margins(x), c.weights, tau, shift)
    torch.testing.assert_close(y, yn, rtol=0, atol=1e-12)
    if (kind == "all_neg" and mode == "single") or tau == 100.0:
        assert y.abs().max() == 0                         # nothing positive / every step pruned: reads nothing


@pytest.mark.parametrize("nap", [1, 2, 8])
def test_reference_matches_loop_nap(nap):
    c = _cart(spec_kw=dict(nap=nap))
    x = _special_inputs("gauss")
    torch.testing.assert_close(c(x), ladder_naive(c.margins(x), c.weights), rtol=0, atol=1e-12)


def test_fan_in_and_fan_out():
    for h_in, h_out in ((1, 3), (3, 1)):
        c = LadderLUT(LUTSpec(h_in=h_in, h_out=h_out, tph=2, nap=4, d_in=6, d_out=4, anchor_mode="pairs"),
                      seed=1, weight_init_std=1.0).double()
        x = torch.randn(5, h_in, 6, dtype=torch.float64)
        yn = ladder_naive(c.margins(x), c.weights)
        ref = yn if h_out == 3 else yn.sum(1, keepdim=True)
        torch.testing.assert_close(c(x), ref, rtol=0, atol=1e-12)


def test_closed_form_hand_example():
    """One table, nap 3, margins (0.5, -1, 0.2): steps 0.2 * W[101b] then 0.3 * W[100b]."""
    c = LadderLUT(LUTSpec(h_in=1, h_out=1, tph=1, nap=3, d_in=3, d_out=1, anchor_mode="single"), seed=0).double()
    with torch.no_grad():
        c.weights.copy_(torch.arange(8, dtype=torch.float64).view(1, 1, 8, 1) + 1)
    perm = c.anchor_a[0, 0].tolist()                       # probe j reads coordinate perm[j]
    x = torch.zeros(1, 1, 3, dtype=torch.float64)
    for j, v in enumerate((0.5, -1.0, 0.2)):
        x[0, 0, perm[j]] = v
    assert c(x).item() == pytest.approx(0.2 * (0b101 + 1) + 0.3 * (0b100 + 1))


def test_continuity_across_zero_and_ties():
    c = _cart()
    x = _special_inputs("gauss", B=1)
    d = torch.randn_like(x)
    ts = torch.linspace(-1, 1, 401, dtype=torch.float64)
    ys = torch.stack([c(x + t * d) for t in ts]).flatten(1)
    assert (ys[1:] - ys[:-1]).abs().max() < 0.2           # piecewise linear: no jumps


def test_shift_rounding():
    w = torch.tensor([0.0, 1e-9, 2.0 ** -8, 2.0 ** -7 * 1.01, 0.70710677, 0.70710683, 1.0, 1.41421, 1.4143, 3.0, 50.0])
    q = lm.shift_po2(w, 8, 1)
    ref = torch.tensor([po2(float(v), 8, 1) for v in w])
    assert torch.equal(q, ref)
    assert q[-1] == 2.0 and q[1] == 0 and q[2] == 0 and q[3] == 2.0 ** -6


# ---------------------------------------------------------------------------------------------- gradients

def test_gradcheck_plain():
    c = _cart(table_dropout_rate=0.0)
    x = _special_inputs("gauss", B=3).requires_grad_()
    torch.autograd.gradcheck(lambda x, W: lm.ladder_read(c.margins(x), W), (x, c.weights), eps=1e-6, atol=1e-6)


def test_closed_form_gradient():
    """Rows get w_i * go; the probe at rank r gets [u > 0] (R_r - R_(r+1))."""
    c = _cart(spec_kw=dict(h_in=1, h_out=1, tph=1))
    x = _special_inputs("gauss", B=1, h=1).requires_grad_()
    u = c.margins(x)
    u.retain_grad()
    y = lm.ladder_read(u, c.weights)
    go = torch.randn_like(y)
    y.backward(go)
    cells, w = lm.ladder_steps(u.detach())
    R = (c.weights[0, 0, cells[0, 0, 0]] * go[0, 0]).sum(-1)              # [k]
    order = torch.sort(u.detach().clamp_min(0)[0, 0, 0], stable=True).indices
    gu = torch.zeros(c.spec.nap, dtype=torch.float64)
    for r, j in enumerate(order.tolist()):
        if u[0, 0, 0, j] > 0:
            gu[j] = R[r] - (R[r + 1] if r + 1 < c.spec.nap else 0.0)
    torch.testing.assert_close(u.grad[0, 0, 0], gu)


@pytest.mark.parametrize("shift", [None, (8, 1)])
def test_tau_gradient_is_the_unpruned_gradient(shift):
    """Straight-through threshold: every gradient equals the tau = 0 gradient (same shift)."""
    kw = dict(table_affine=True, step_shift_levels=None if shift is None else shift[0])
    c0, c1 = _cart(**kw), _cart(prune_tau=0.6, **kw)
    with torch.no_grad():
        c0.aff_mult.normal_(); c0.aff_bias.normal_()
    c1.load_state_dict(c0.state_dict())
    x = _special_inputs("gauss")
    grads = []
    for c in (c0, c1):
        xx = x.clone().requires_grad_()
        y = c(xx)
        y.backward(torch.ones_like(y))
        grads.append([xx.grad, c.weights.grad, c.aff_mult.grad, c.aff_bias.grad])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
    assert not torch.allclose(c0(x), c1(x))                # but the forward differs


def test_shift_gradient_is_straight_through():
    """Shift: rows get Q(w) * go, margins the unquantised-ladder formula with the same rows."""
    c = _cart(step_shift_levels=4, step_shift_exp_max=0)
    x = _special_inputs("gauss").requires_grad_()
    u = c.margins(x)
    W = c.weights.detach().clone().requires_grad_()
    cells, w = lm.ladder_steps(u)
    q = lm.shift_po2(w.detach(), 4, 0)
    G, tph, K, d = W.shape
    rows = W.reshape(-1, d)[(cells + (torch.arange(G * tph) * K).view(1, G, tph, 1))]   # [B,G,tph,k,d]
    y_ref = ((w + (q - w).detach()).unsqueeze(-1) * rows).sum((2, 3))
    go = torch.randn_like(y_ref)
    gx_ref, gW_ref = torch.autograd.grad(y_ref, (x, W), go)
    gx, gW = torch.autograd.grad(lm.ladder_read(c.margins(x), W, shift=(4, 0)), (x, W), go)
    torch.testing.assert_close(gx, gx_ref)
    torch.testing.assert_close(gW, gW_ref)


@pytest.mark.parametrize("q", ["int8", "int4"])
@pytest.mark.parametrize("gran", ["tablecol", "row"])
def test_quant_forward_and_ste(q, gran):
    c = _cart(table_affine=True, table_quant=q, quant_gran=gran)
    with torch.no_grad():
        c.aff_mult.uniform_(0.5, 1.5)
    x = _special_inputs("gauss")
    # forward = the plain read of the dequantised effective table
    qt, s = lm.quantise_tables(c.weights.float() * c.aff_mult.float().unsqueeze(2), int(q[3:]), gran)
    deq = (qt.double() * s.double())
    torch.testing.assert_close(c(x), ladder_naive(c.margins(x), deq) + c.aff_bias.sum(1), rtol=0, atol=1e-6)
    assert qt.abs().max() <= lm.qmax_of(int(q[3:]))
    # STE: gradients = those of the unquantised read evaluated with the quantised rows
    y = c(x)
    go = torch.randn_like(y)
    gW, ga = torch.autograd.grad(y, (c.weights, c.aff_mult), go)
    E = deq.clone().requires_grad_()
    gE, = torch.autograd.grad(lm.ladder_read(c.margins(x), E), (E,), go)
    torch.testing.assert_close(gW, gE * c.aff_mult.unsqueeze(2), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(ga, (gE * c.weights).sum(2), rtol=1e-6, atol=1e-9)


def test_quant_scale_excludes_cell0():
    c = _cart(table_quant="int8")
    with torch.no_grad():
        c.weights[:, :, 0] = 1e6                          # never read; must not inflate the scale
    _, s = lm.quantise_tables(c.weights, 8, "tablecol")
    assert s.max() < 1.0


# ---------------------------------------------------------------------------------------------- the rest

def test_affine_zero_init_outputs_zero_and_trains():
    c = _cart(table_affine=True)
    x = _special_inputs("gauss")
    assert c(x).abs().max() == 0
    y = c(x)
    y.sum().backward()
    assert c.aff_mult.grad.abs().max() > 0 and c.aff_bias.grad.abs().max() > 0


def test_cell_tv_excludes_cell0_pairs():
    c = _cart()
    W = c.weights.reshape(-1, 32, 4)
    tv, n = 0.0, 0
    for t in range(W.shape[0]):
        for cell in range(32):
            for j in range(5):
                o = cell ^ (1 << j)
                if o > cell:
                    n += 1
                    if cell != 0:
                        tv += ((W[t, cell] - W[t, o]) ** 2).sum().item()
    assert c.cell_tv().item() == pytest.approx(tv / n)
    assert cell_tv_penalty(c).item() == pytest.approx(tv / n)


def test_global_even_coverage():
    a, b = global_even_coverage(48, 4, 8, 5, pairs=False, seed=2)
    assert a.shape == (4, 8, 5) and b is None
    cnt = torch.bincount(a.flatten(), minlength=48)
    assert cnt.max() - cnt.min() <= 1                     # 160 slots over 48 coordinates
    assert all(len(set(r)) == 5 for r in a.reshape(-1, 5).tolist())
    a, b = global_even_coverage(48, 4, 8, 5, pairs=True, seed=2)
    assert all(len(set(r)) == 10 for r in torch.cat([a, b], -1).reshape(-1, 10).tolist())


def test_global_scope_reads_other_heads():
    c = _cart(scope="global")
    assert c._flat_a.max() >= SMALL["d_in"]               # some probe reads the second head


def test_dropout_train_only():
    c = _cart(table_dropout_rate=0.5)
    x = _special_inputs("gauss")
    c.eval()
    y_eval = c(x)
    c.train()
    torch.manual_seed(0)
    y_tr = c(x)
    assert not torch.allclose(y_eval, y_tr)
    with torch.no_grad():
        torch.testing.assert_close(c(x), y_eval)          # no grad: nothing dropped


def test_state_dict_keys_and_reload():
    c = _cart(scope="global", table_affine=True)
    keys = set(c.state_dict())
    assert {"weights", "anchor_a", "aff_mult", "aff_bias", "powers", "in_head", "out_head"} <= keys
    assert not any(k.startswith("_flat") for k in keys)
    d = _cart(scope="head", table_affine=True)
    d.load_state_dict(c.state_dict())                      # the anchors travel with the state_dict
    d.probe_scope = "global"
    d._refresh_coords()
    x = _special_inputs("gauss")
    torch.testing.assert_close(d(x), c(x))


def test_read_stats_and_calibrate():
    c = _cart(prune_tau=0.5, step_shift_levels=8)
    x = _special_inputs("gauss", B=64)
    st = c.read_stats(x)
    assert 0 < st["read"] < st["active"] <= st["positive"] <= c.spec.nap
    top = c.calibrate_step_shift(x)
    assert -12 <= top <= 5


def test_low_precision_runs_as_float32():
    c = LadderLUT(LUTSpec(**SMALL, anchor_mode="single"), seed=3, weight_init_std=1.0, table_quant="int8")
    c32 = LadderLUT(LUTSpec(**SMALL, anchor_mode="single"), seed=3, weight_init_std=1.0, table_quant="int8")
    c.weights.data = c.weights.data.bfloat16()
    c32.weights.data = c.weights.data.float()
    x = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    y = c(x)
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), c32(x.float()).bfloat16().float())
    y.float().sum().backward()
    assert c.weights.grad.dtype == torch.bfloat16


def test_in_projection_wrapper():
    spec = LUTSpec(h_in=4, h_out=4, tph=4, nap=6, d_in=8, d_out=8, anchor_mode="single")
    m = ProjectionMHL(LadderLUT(spec, seed=1, probe_scope="global", table_affine=True), d_model=32,
                      decompress=False)
    x = torch.randn(10, 32)
    assert m(x).abs().max() == 0                          # zero affine: exactly 0 at init
    assert m(x).shape == (10, 32)


def test_unknown_kwarg_and_bad_options():
    spec = LUTSpec(**SMALL, anchor_mode="single")
    with pytest.raises(TypeError):
        LadderLUT(spec, read_top_n=1)
    with pytest.raises(ValueError):
        LadderLUT(spec, table_quant="int2")
    with pytest.raises(ValueError):
        LadderLUT(spec, probe_scope="local")


# ---------------------------------------------------------------------------------------------- table-level cut

@pytest.mark.parametrize("mode,scope", [("single", "head"), ("pairs", "global")])
@pytest.mark.parametrize("kind", ["gauss", "ties", "all_neg", "all_pos", "all_equal"])
@pytest.mark.parametrize("frac,shift", [(0.4, None), (0.25, None), (0.5, None), (0.4, (8, 1)), (0.9, None)])
def test_frac_reference_matches_loop(mode, scope, kind, frac, shift):
    c = _cart(mode, scope, prune_frac=frac, step_shift_levels=None if shift is None else shift[0],
              step_shift_exp_max=1 if shift is None else shift[1])
    x = _special_inputs(kind, B=16)
    torch.testing.assert_close(c(x), ladder_naive(c.margins(x), c.weights, 0.0, shift, frac=frac), rtol=0, atol=1e-12)


@pytest.mark.parametrize("nap", [1, 2, 3, 8])
def test_frac_reference_matches_loop_nap(nap):
    c = _cart(spec_kw=dict(nap=nap), prune_frac=0.4)
    for kind in ("gauss", "ties"):
        x = _special_inputs(kind, B=32)
        torch.testing.assert_close(c(x), ladder_naive(c.margins(x), c.weights, frac=0.4), rtol=0, atol=1e-12)


def test_frac_counts_and_ties():
    """n = 0, 1, 2, 5 active steps: c = floor(0.4 n + 0.5) = 0, 0, 1, 2; tied weights cut lower rank first."""
    w = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0],        # n 0
                      [0.0, 0.0, 0.0, 0.0, 0.7],        # n 1 -> nothing cut
                      [0.0, 0.0, 0.0, 0.3, 0.3],        # n 2 -> rank 3 cut (tie: lower rank first)
                      [0.2, 0.1, 0.1, 0.5, 0.1]],       # n 5 -> ranks 1, 2 cut (the 0.1 tie, lower ranks)
                     dtype=torch.float64)
    kept = lm.prune_frac_kept(w, 0.4)
    assert kept.tolist() == [[False] * 5, [False, False, False, False, True], [False, False, False, False, True],
                             [True, False, False, True, True]]
    wp = lm.prune_frac(w, 0.4)
    assert torch.equal(wp.sum(-1), w.sum(-1))                       # b2 merge keeps the total weight
    assert wp[3].tolist() == pytest.approx([0.2, 0.0, 0.0, 0.7, 0.1])
    assert lm.frac_cut_count(torch.arange(11), 0.4).tolist() == [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4]


def test_frac_zero_is_no_pruning():
    c0, c1 = _cart(), _cart(prune_frac=0.0)
    x = _special_inputs("gauss")
    assert torch.equal(c0(x), c1(x))
    c1.prune_frac = 0.4                                             # a settable attribute
    assert not torch.equal(c0(x), c1(x))


def test_frac_gradient_is_the_unpruned_gradient():
    kw = dict(table_affine=True)
    c0, c1 = _cart(**kw), _cart(prune_frac=0.4, **kw)
    with torch.no_grad():
        c0.aff_mult.normal_(); c0.aff_bias.normal_()
    c1.load_state_dict(c0.state_dict())
    x0 = _special_inputs("gauss").requires_grad_()
    x1 = x0.detach().clone().requires_grad_()
    go = torch.randn(6, 2, 4, dtype=torch.float64)
    c0(x0).backward(go); c1(x1).backward(go)
    torch.testing.assert_close(x0.grad, x1.grad)
    for a, b in zip(c0.parameters(), c1.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


def test_frac_read_stats_and_exclusive_with_tau():
    c = _cart(prune_frac=0.4)
    x = _special_inputs("gauss", B=256)
    st = c.read_stats(x)
    assert 0.5 * st["active"] < st["read"] < 0.75 * st["active"]
    c.prune_tau = 0.1
    with pytest.raises(ValueError):
        c(x)
    with pytest.raises(ValueError):
        LadderLUT(LUTSpec(**SMALL, anchor_mode="single"), prune_tau=0.1, prune_frac=0.4)
    with pytest.raises(ValueError):
        LadderLUT(LUTSpec(**SMALL, anchor_mode="single"), prune_frac=1.0)


# ---------------------------------------------------------------------------------------------- the research oracle

ORACLE = os.environ.get("LUTORCH_EX_LADDER_ORACLE")


@pytest.mark.skipif(not ORACLE, reason="set LUTORCH_EX_LADDER_ORACLE to the directory holding the research "
                                       "implementation's `pareto16` package")
@pytest.mark.parametrize("affine", [True, False])
def test_matches_research_implementation(affine):
    """The ladder this cartridge was ported from (its reference read), on the 8 heads x 64 tables x nap 10 global
    single-probe configuration with the zero-init per-table affine: same anchors and initial tables for the same seed,
    and bitwise the same forward and gradients for the same parameters (CPU, float32)."""
    sys.path.insert(0, ORACLE)
    from pareto16.ladder.cartridge import LadderCartridge
    spec = LUTSpec(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
    o = LadderCartridge(spec, seed=1000, init_std=1e-3, drop=0.0, impl="ref", scope="global", affine_zero=affine)
    c = LadderLUT(spec, seed=1000, probe_scope="global", table_affine=affine)
    assert torch.equal(o.glob, c._flat_a) and torch.equal(o.weights, c.weights)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in o.parameters():
            p.normal_(0, 0.05)
    c.load_state_dict(o.state_dict(), strict=False)
    x1 = torch.randn(64, 8, 48, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    y1, y2 = o(x1), c(x2)
    assert torch.equal(y1, y2)
    go = torch.randn_like(y1)
    y1.backward(go)
    y2.backward(go)
    assert torch.equal(x1.grad, x2.grad)
    for (n1, p1), (n2, p2) in zip(sorted(o.named_parameters()), sorted(c.named_parameters())):
        assert n1 == n2 and torch.equal(p1.grad, p2.grad), n1
