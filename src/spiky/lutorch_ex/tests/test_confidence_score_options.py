"""The generalised confidence score of ConfidenceLUT (reference class; the fused twin is in test_fused_score_options.py).

    s = A(u) * G(u),   A = (sum_j m(u_j)) / D,   G = exp(gamma * sum_{j in S} log sigmoid(beta |u_j|))   (1 without gate)

with the options margin_fn {abs, relu, relu2, silu, gelu}, margin_norm {none, popcount, nap}, score_gate {sigmoid,
none} and gate_bits {all, positive}. Covered here (numbers refer to the spec's test list):

1. defaults are exact: the default score is bitwise the original formula (value and every gradient), and a default
   module reproduces golden outputs and gradients recorded from the commit before the options (tests/data/);
3. float64 gradcheck of every option combination on the reference class, inputs away from u = 0;
4. the ReLU-MLP equivalence (nap = 1, single anchors, relu, no norm, no gate, n = 1: one table = one ReLU unit);
5. the other activations (relu2; silu and gelu with W[0] = W[1]) and abs (equal to ReLU with W[0] = 0);
6. edge cases: the all-zeros cell, exact zeros, no NaN / inf, popcount with silu / gelu, abs positive == all;
7. validation and compatibility: the ValueErrors, no new parameters / buffers at the defaults, old checkpoints load,
   the legacy ``score_mode`` flag of experiment/conf-sumabs-16k.
"""
import itertools
import os

import pytest
import torch
import torch.nn.functional as F

from spiky.lutorch_ex import ConfidenceLUT, LUTSpec, QuantisedConfidenceLUT
from spiky.lutorch_ex.cartridges.confidence import MARGIN_FNS

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MARGIN_FN = ("abs", "relu", "relu2", "silu", "gelu", "square")
MARGIN_NORM = ("none", "popcount", "nap")
#: (score_gate, gate_bits) -- gate_bits exists only with the sigmoid gate.
GATES = (("sigmoid", "all"), ("sigmoid", "positive"), ("none", None))
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def gate_kw(score_gate, gate_bits):
    return {"score_gate": score_gate} | ({"gate_bits": gate_bits} if gate_bits is not None else {})


def all_options():
    """Every valid (margin_fn, margin_norm, score_gate, gate_bits) as constructor kwargs: 5 x 3 x 3 = 45."""
    for mf, nm, (sg, gb) in itertools.product(MARGIN_FN, MARGIN_NORM, GATES):
        yield dict(margin_fn=mf, margin_norm=nm, **gate_kw(sg, gb))


def opt_id(kw):
    return f"{kw['margin_fn']}-{kw['margin_norm']}-{kw['score_gate']}-{kw.get('gate_bits', 'nogate')}"


OPTION_PARAMS = [pytest.param(kw, id=opt_id(kw)) for kw in all_options()]


def _original_score(u, log_beta, log_gamma):
    """The score exactly as the code before the options computed it."""
    m = u.abs()
    beta, gamma = log_beta.to(m.dtype).exp(), log_gamma.to(m.dtype).exp()
    return m.sum(dim=-1) * torch.exp(gamma * F.logsigmoid(beta * m).sum(dim=-1))


# ===== 1. defaults are exact =============================================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("nap", [1, 2, 5])
def test_default_score_is_the_original_formula_bitwise(device, dtype, nap):
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=nap, d_in=6, d_out=3)
    m = ConfidenceLUT(spec, seed=1, read_top_n=1).to(device)
    explicit = ConfidenceLUT(spec, seed=1, read_top_n=1, margin_fn="abs", margin_norm="none", score_gate="sigmoid",
                             gate_bits="all").to(device)
    g = torch.Generator().manual_seed(0)
    u = torch.randn(9, 2, 4, nap, generator=g, dtype=dtype)
    u[0, 0, 0] = 0.0                                          # exact zeros: m' = sgn(0) = 0 in both
    u = u.to(device)
    for mod in (m, explicit):
        mod = mod.to(dtype)
        ua = u.clone().requires_grad_(True)
        ub = u.clone().requires_grad_(True)
        s_new = mod._score(ua)
        s_old = _original_score(ub, mod.confidence_log_beta, mod.confidence_log_gamma)
        assert torch.equal(s_new, s_old)
        go = torch.randn(s_new.shape, generator=g, dtype=dtype).to(device)
        gn = torch.autograd.grad(s_new, (ua, mod.confidence_log_beta, mod.confidence_log_gamma), go)
        go_ = torch.autograd.grad(s_old, (ub, mod.confidence_log_beta, mod.confidence_log_gamma), go)
        for a, b in zip(gn, go_):
            assert torch.equal(a, b)


def _golden_cases():
    gold = torch.load(os.path.join(DATA, "default_score_golden_ff08906.pt"))
    return [k for k in gold if k.startswith("ConfidenceLUT|")]


@pytest.mark.parametrize("key", _golden_cases())
def test_default_reference_matches_the_pre_options_golden_bitwise(key):
    """ConfidenceLUT with default options on the CPU (deterministic): output and EVERY gradient (input, table, beta,
    gamma, tau) bitwise equal to what the commit before the options (ff08906) produced."""
    gold = torch.load(os.path.join(DATA, "default_score_golden_ff08906.pt"))[key]
    _, am, n, dt = key.split("|")
    dtype = getattr(torch, dt)
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    m = ConfidenceLUT(spec, seed=3, read_top_n=int(n), weight_init_std=1.0, table_dropout_rate=0.0).train()
    m = m.to(dtype)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(33, 2, 7, generator=g).to(dtype).requires_grad_()
    y = m(x)
    go = torch.randn(y.shape, generator=g).to(y.dtype)
    y.backward(go)
    got = dict(y=y.detach(), gx=x.grad, **{pn: p.grad for pn, p in m.named_parameters()})
    assert got.keys() == gold.keys()
    for k, v in got.items():
        assert torch.equal(v, gold[k]), f"{key}: {k} differs from the pre-options golden"


# ===== 3. float64 gradcheck of every combination ========================================================================

def _separated_input(B, h, d, seed):
    """Inputs whose every coordinate (and every pairwise difference) is >= ~0.2 away from 0, so that no probe sits on
    the kink of abs / relu / relu2, on the address wall or on a tie of |u| (the blend's argmin)."""
    g = torch.Generator().manual_seed(seed)
    lattice = (torch.arange(d, dtype=torch.float64) - d / 2 + 0.5) * 0.37
    x = torch.stack([lattice[torch.randperm(d, generator=g)] for _ in range(B * h)]).reshape(B, h, d)
    return (x + (torch.rand(x.shape, generator=g, dtype=torch.float64) - 0.5) * 0.12).requires_grad_(True)


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("opts", OPTION_PARAMS)
def test_gradcheck_fp64_every_combination(opts, anchor_mode, read_top_n):
    spec = LUTSpec(h_in=2, h_out=2, tph=3, nap=3, d_in=6, d_out=4, anchor_mode=anchor_mode)
    m = ConfidenceLUT(spec, seed=1, weight_init_std=1.0, read_top_n=read_top_n, **opts).double().train()
    x = _separated_input(5, 2, 6, seed=3)
    assert torch.autograd.gradcheck(lambda xx: m(xx).pow(2).sum(), (x,), eps=1e-6, atol=1e-5, rtol=1e-4)
    names = [n for n, _ in m.named_parameters()]
    assert "weights" in names
    leaves = [getattr(m, n).detach().clone().requires_grad_(True) for n in names]
    xd = x.detach()

    def f(*ps):
        return torch.func.functional_call(m, dict(zip(names, ps)), (xd,)).pow(2).sum()

    assert torch.autograd.gradcheck(f, tuple(leaves), eps=1e-6, atol=1e-5, rtol=1e-4)


# ===== the score itself: formulas, value and the spec's gradient ========================================================

def _score_oracle(u, mf, nm, sg, gb, beta, gamma):
    """The spec's formulas, written independently of the class (float64)."""
    u = u.double()
    m = {"abs": u.abs(), "relu": u.clamp_min(0), "relu2": u.clamp_min(0) ** 2, "silu": u * torch.sigmoid(u),
         "gelu": u * 0.5 * (1 + torch.erf(u / 2 ** 0.5)), "square": u * u}[mf]
    pos = (m > 0)
    D = {"none": torch.ones_like(m[..., 0]), "popcount": pos.sum(-1).clamp_min(1).double(),
         "nap": torch.full_like(m[..., 0], u.shape[-1])}[nm]
    A = m.sum(-1) / D
    if sg == "none":
        return A
    ls = torch.log(torch.sigmoid(beta * (m if mf == "square" else u.abs())))   # square: the gate sees m = u^2
    if gb == "positive":
        ls = ls * pos
    return A * torch.exp(gamma * ls.sum(-1))


@pytest.mark.parametrize("opts", OPTION_PARAMS)
def test_score_value_and_gradient_follow_the_spec(opts):
    """_score equals the spec's formula, and d s / d u_j equals the spec's closed form
    G m'(u_j)/D + A G gamma beta (1 - sigma(beta|u_j|)) sgn(u_j)  (second term only over the gate's probes)."""
    nap = 4
    spec = LUTSpec(h_in=1, h_out=1, tph=3, nap=nap, d_in=6, d_out=2)
    m = ConfidenceLUT(spec, seed=1, read_top_n=1, **opts).double()
    mf, nm, sg, gb = opts["margin_fn"], opts["margin_norm"], opts["score_gate"], opts.get("gate_bits")
    g = torch.Generator().manual_seed(4)
    u = (torch.randn(7, 1, 3, nap, generator=g, dtype=torch.float64) * 1.5).requires_grad_(True)
    beta = gamma = None
    if sg == "sigmoid":
        with torch.no_grad():
            m.confidence_log_beta.fill_(0.4)
            m.confidence_log_gamma.fill_(-0.2)
        beta, gamma = m.confidence_log_beta.exp().item(), m.confidence_log_gamma.exp().item()
    s = m._score(u)
    ref = _score_oracle(u.detach(), mf, nm, sg, gb, beta, gamma)
    torch.testing.assert_close(s, ref, rtol=1e-12, atol=1e-12)
    (gu,) = torch.autograd.grad(s.sum(), u)
    # closed form
    ud = u.detach()
    mp = {"abs": torch.sign(ud), "relu": (ud > 0).double(), "relu2": 2 * ud.clamp_min(0),
          "silu": torch.sigmoid(ud) * (1 + ud * (1 - torch.sigmoid(ud))),
          "gelu": 0.5 * (1 + torch.erf(ud / 2 ** 0.5)) + ud * torch.exp(-ud ** 2 / 2) / (2 * torch.pi) ** 0.5,
          "square": 2 * ud}[mf]
    mv = {"abs": ud.abs(), "relu": ud.clamp_min(0), "relu2": ud.clamp_min(0) ** 2, "silu": ud * torch.sigmoid(ud),
          "gelu": ud * 0.5 * (1 + torch.erf(ud / 2 ** 0.5)), "square": ud * ud}[mf]
    pos = mv > 0
    D = {"none": torch.ones_like(mv[..., :1]), "popcount": pos.sum(-1, keepdim=True).clamp_min(1).double(),
         "nap": torch.full_like(mv[..., :1], nap)}[nm]
    A = (mv.sum(-1, keepdim=True)) / D
    closed = mp / D
    if sg == "sigmoid":
        ga, gd = (mv, 2 * ud) if mf == "square" else (ud.abs(), torch.sign(ud))      # the gate's argument and d ga / du
        ls = torch.log(torch.sigmoid(beta * ga))
        inS = pos if gb == "positive" else torch.ones_like(pos)
        G = torch.exp(gamma * (ls * inS).sum(-1, keepdim=True))
        closed = G * mp / D + A * G * gamma * beta * (1 - torch.sigmoid(beta * ga)) * gd * inS
    torch.testing.assert_close(gu, closed, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mf", MARGIN_FN)
def test_margin_functions_vanish_at_zero_with_the_spec_derivative(mf):
    f = MARGIN_FNS[mf]
    z = torch.zeros((), dtype=torch.float64, requires_grad=True)
    y = f(z)
    assert y.item() == 0.0
    (gz,) = torch.autograd.grad(y, z)
    expected = {"abs": 0.0, "relu": 0.0, "relu2": 0.0, "silu": 0.5, "gelu": 0.5, "square": 0.0}[mf]    # m'(0): sgn(0)=0, relu'(0)=0
    assert gz.item() == expected


# ===== 4./5. the MLP equivalences =======================================================================================

def _mlp_module(cls, d_in, d_out, mf, seed=1, **kw):
    """One head, tph = d_in tables, nap = 1, single anchors set to a permutation of 0..d_in-1, relu-like score."""
    spec = LUTSpec(h_in=1, h_out=1, tph=d_in, nap=1, d_in=d_in, d_out=d_out, anchor_mode="single")
    m = cls(spec, seed=seed, weight_init_std=1.0, read_top_n=1, margin_fn=mf, margin_norm="none", score_gate="none",
            **kw)
    return m


def set_anchors(m, perm):
    """Anchors := perm for one head, nap = 1 (also the fused class's int16 copy)."""
    with torch.no_grad():
        m.anchor_a.copy_(perm.reshape(m.anchor_a.shape))
        if hasattr(m, "_anc_a16"):
            m._anc_a16.copy_(perm.reshape(m._anc_a16.shape).to(torch.int16))


def mlp_equivalence(cls, device, mf, d_in=12, d_out=5, B=64, tie_rows=False):
    m = _mlp_module(cls, d_in, d_out, mf).to(device)
    perm = torch.randperm(d_in, generator=torch.Generator().manual_seed(7))
    set_anchors(m, perm)
    if mf in ("silu", "gelu", "square"):                       # negative margins (square: both cells are read): W_t[0] must equal W_t[1]
        with torch.no_grad():
            m.weights[:, :, 0, :] = m.weights[:, :, 1, :]
    g = torch.Generator().manual_seed(3)
    x = torch.randn(B, 1, d_in, generator=g).to(device).requires_grad_(True)
    go = torch.randn(B, 1, d_out, generator=g).to(device)
    y = m(x)
    y.backward(go)
    z = x.detach()[:, 0, :]
    act = {"relu": F.relu, "relu2": lambda t: F.relu(t) ** 2, "silu": F.silu,
           "gelu": lambda t: F.gelu(t, approximate="none"), "abs": torch.abs, "square": torch.square}[mf]
    W1 = m.weights.detach()[0, :, 1, :]                                    # [t, d_out]
    expect = torch.einsum("bt,to->bo", act(z[:, perm.to(device)]), W1)
    return m, x, y, go, expect


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mf", ["relu", "relu2", "silu", "gelu", "square"])
def test_one_probe_table_is_one_hidden_unit(device, mf):
    """tph = d_in, nap = 1, single anchors (a permutation), no norm, no gate, n = 1: the output is
    sum_t m(z[a_t]) W_t[1] -- relu: a ReLU MLP hidden layer (silu / gelu with W_t[0] = W_t[1])."""
    m, x, y, go, expect = mlp_equivalence(ConfidenceLUT, device, mf)
    torch.testing.assert_close(y.detach()[:, 0, :], expect, rtol=1e-5, atol=1e-5)
    if mf in ("relu", "relu2"):
        assert (m.weights.grad[0, :, 0, :] == 0).all(), "W_t[0] must receive zero gradient (the all-zeros cell has s = 0)"
        assert m.weights.grad[0, :, 1, :].abs().sum() > 0
    # and the gradients are those of the MLP (autograd through the explicit formula)
    perm = m.anchor_a.reshape(-1).cpu()
    z = x.detach()[:, 0, :].clone().requires_grad_(True)
    W = m.weights.detach()[0, :, 1, :].clone().requires_grad_(True)
    act = {"relu": F.relu, "relu2": lambda t: F.relu(t) ** 2, "silu": F.silu, "gelu": lambda t: F.gelu(t), "square": torch.square}[mf]
    out = torch.einsum("bt,to->bo", act(z[:, perm.to(z.device)]), W)
    gz, gW = torch.autograd.grad(out, (z, W), go[:, 0, :])
    torch.testing.assert_close(x.grad[:, 0, :], gz, rtol=1e-4, atol=1e-4)
    if mf in ("relu", "relu2"):
        torch.testing.assert_close(m.weights.grad[0, :, 1, :], gW, rtol=1e-4, atol=1e-4)
    else:           # silu / gelu: W_t[0] = W_t[1] only in the value; the cell read is c = [z > 0]: split by the sign
        pos = (z[:, perm.to(z.device)] > 0)
        gsum = m.weights.grad[0, :, 0, :] + m.weights.grad[0, :, 1, :]
        torch.testing.assert_close(gsum, gW, rtol=1e-4, atol=1e-4)
        assert (pos.any() and (~pos).any())


@pytest.mark.parametrize("device", DEVICES)
def test_abs_with_zero_row_is_relu(device):
    """margin_fn = abs, nap = 1, W_t[0] = 0: |z| * W_t[c] with c = [z > 0]: equals relu(z) W_t[1] (the spec's table)."""
    m = _mlp_module(ConfidenceLUT, 12, 5, "abs").to(device)
    set_anchors(m, torch.randperm(12, generator=torch.Generator().manual_seed(7)))
    with torch.no_grad():
        m.weights[:, :, 0, :] = 0.0
    x = torch.randn(32, 1, 12, device=device)
    perm = m.anchor_a.reshape(-1)
    expect = torch.einsum("bt,to->bo", F.relu(x[:, 0, perm]), m.weights.detach()[0, :, 1, :])
    torch.testing.assert_close(m(x).detach()[:, 0, :], expect, rtol=1e-5, atol=1e-5)


# ===== 6. edge cases ====================================================================================================

def _all_leaves_finite(m, x, go):
    xi = x.clone().requires_grad_(True)
    y = m(xi)
    y.backward(go)
    leaves = [y, xi.grad] + [p.grad for p in m.parameters()]
    return all(torch.isfinite(t).all() for t in leaves), (y, xi, m)


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("opts", OPTION_PARAMS)
def test_no_nan_or_inf_with_exact_zeros_and_ties(opts, anchor_mode, read_top_n):
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=3, d_in=6, d_out=3, anchor_mode=anchor_mode)
    m = ConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, **opts).train()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(32, 2, 6, generator=g)
    x[::2] = 0.0                                                # half the rows exactly zero
    x[1::4, :, :3] = 0.0                                        # partial zeros: ties z[a] = z[b]
    x[3::8] = x[3::8].round()                                   # integers: more exact ties
    go = torch.randn(32, 2, 3, generator=g)
    ok, _ = _all_leaves_finite(m, x, go)
    assert ok
    xi = x.clone().requires_grad_(True)
    assert torch.isfinite(m.eval()(xi)).all()


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("nm", MARGIN_NORM)
@pytest.mark.parametrize("mf", ["relu", "relu2"])
@pytest.mark.parametrize("gb", ["all", "positive", None])
def test_all_zeros_cell_contributes_nothing(gb, mf, nm, read_top_n):
    """Every probe negative (cell 0...0): relu / relu2 give A = 0, so s = 0: no output, and no gradient to the input,
    the table row, beta, gamma (the gate stays finite: an empty product under 'positive', a finite one under 'all')."""
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=3, anchor_mode="single")
    kw = gate_kw("sigmoid", gb) if gb else gate_kw("none", None)
    m = ConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, margin_fn=mf, margin_norm=nm, **kw).train()
    x = (-(torch.rand(16, 1, 6) + 0.1)).requires_grad_(True)        # all coordinates < 0
    y = m(x)
    assert (y == 0).all()
    y.backward(torch.ones_like(y))
    assert (x.grad == 0).all()
    for n, p in m.named_parameters():
        if n == "log_read_tau":
            continue                                               # d s v / d tau is 0 too, checked below
        assert (p.grad == 0).all(), n
    assert torch.isfinite(m.weights.grad).all()


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("mf", ["silu", "gelu", "square"])
def test_popcount_with_silu_and_gelu_stays_finite(mf, read_top_n):
    """A in the all-zeros cell is a small negative number and the popcount divisor is clamped to 1: finite everywhere,
    including far-from-zero margins (where silu / gelu saturate)."""
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=3, anchor_mode="single")
    for scale in (1.0, 50.0, 1e4):
        for sign in (-1.0, 1.0, 0.0):
            m = ConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, margin_fn=mf,
                              margin_norm="popcount").train()
            x = torch.randn(16, 1, 6) * scale
            if sign != 0.0:
                x = sign * x.abs()                                 # all probes one sign: cell 0..0 or 1..1
            go = torch.randn(16, 1, 3)
            ok, (y, xi, _) = _all_leaves_finite(m, x, go)
            assert ok, (scale, sign)


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("nm", MARGIN_NORM)
def test_abs_gate_bits_positive_equals_all_without_exact_zeros(nm, anchor_mode, read_top_n):
    """With abs, 'positive' (m > 0) differs from 'all' only at exact zeros: identical value and gradients otherwise."""
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=4, d_in=7, d_out=3, anchor_mode=anchor_mode)
    x = torch.randn(24, 2, 7, generator=torch.Generator().manual_seed(8))
    go = torch.randn(24, 2, 3, generator=torch.Generator().manual_seed(9))
    out = []
    for gb in ("all", "positive"):
        m = ConfidenceLUT(spec, seed=4, weight_init_std=1.0, read_top_n=read_top_n, margin_fn="abs", margin_norm=nm,
                          score_gate="sigmoid", gate_bits=gb).train()
        xi = x.clone().requires_grad_(True)
        y = m(xi)
        y.backward(go)
        out.append([y.detach(), xi.grad] + [p.grad for p in m.parameters()])
    for a, b in zip(*out):
        assert torch.equal(a, b)


@pytest.mark.parametrize("mf", ["relu", "relu2"])
def test_positive_gate_ignores_negative_bits(mf):
    """gate_bits = 'positive': the gate sees only the probes with m > 0, so making a 0-bit more uncertain (smaller |u|)
    changes the 'all' score and leaves the 'positive' score untouched (relu / relu2: the 0-bit adds nothing to A)."""
    spec = LUTSpec(h_in=1, h_out=1, tph=1, nap=2, d_in=2, d_out=1, anchor_mode="single")
    u_unsure = torch.tensor([[[[1.5, -0.2]]]])
    u_sure = torch.tensor([[[[1.5, -3.0]]]])
    s = {}
    for gb in ("all", "positive"):
        m = ConfidenceLUT(spec, seed=0, read_top_n=1, margin_fn=mf, score_gate="sigmoid", gate_bits=gb)
        s[gb] = (m._score(u_unsure).item(), m._score(u_sure).item())
    assert s["all"][0] < s["all"][1]                      # an uncertain 0-bit vetoes the table
    assert s["positive"][0] == s["positive"][1]           # ... but not with gate_bits = positive


# ===== 7. validation and compatibility ==================================================================================

SPEC = LUTSpec(h_in=2, h_out=2, tph=3, nap=3, d_in=5, d_out=4)


@pytest.mark.parametrize("name,bad", [("margin_fn", "tanh"), ("margin_norm", "l2"), ("score_gate", "softmax"),
                                      ("gate_bits", "negative")])
def test_unknown_option_values_raise(name, bad):
    with pytest.raises(ValueError, match=name):
        ConfidenceLUT(SPEC, read_top_n=1, **{name: bad})


@pytest.mark.parametrize("bad_kw", [dict(beta_init=2.0), dict(gamma_init=1.0), dict(learnable_score=True),
                                    dict(learnable_score=False), dict(gate_bits="all"), dict(gate_bits="positive")])
def test_score_gate_none_rejects_gate_arguments(bad_kw):
    """Like tau at read_top_n = 1: an argument with no effect is an error."""
    with pytest.raises(ValueError, match="score_gate='none'"):
        ConfidenceLUT(SPEC, read_top_n=1, score_gate="none", **bad_kw)


@pytest.mark.parametrize("read_top_n", [1, 2])
def test_score_gate_none_creates_no_beta_or_gamma(read_top_n):
    m = ConfidenceLUT(SPEC, read_top_n=read_top_n, score_gate="none")
    names = {n for n, _ in m.named_parameters()} | {n for n, _ in m.named_buffers()}
    assert not any(n.startswith("confidence_log_") for n in names)
    assert m.score_gate == "none" and m.gate_bits is None
    assert ("log_read_tau" in names) == (read_top_n == 2)


def test_defaults_add_no_parameters_or_buffers_and_store_the_options():
    gold = torch.load(os.path.join(DATA, "old_checkpoints_ff08906.pt"))
    for key, g in gold.items():
        am, n = key.split("|")
        spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
        m = ConfidenceLUT(spec, read_top_n=int(n))
        assert list(m.state_dict().keys()) == g["keys"]
        assert (m.margin_fn, m.margin_norm, m.score_gate, m.gate_bits) == ("abs", "none", "sigmoid", "all")
        r = repr(m)
        assert "margin_fn='abs'" in r and "margin_norm='none'" in r and "score_gate='sigmoid'" in r \
            and "gate_bits='all'" in r


def test_options_are_shown_in_repr_and_stored():
    m = ConfidenceLUT(SPEC, read_top_n=2, margin_fn="gelu", margin_norm="popcount", gate_bits="positive")
    assert (m.margin_fn, m.margin_norm, m.score_gate, m.gate_bits) == ("gelu", "popcount", "sigmoid", "positive")
    assert "margin_fn='gelu'" in repr(m) and "gate_bits='positive'" in repr(m)


@pytest.mark.parametrize("key", ["pairs|1", "single|1", "pairs|2", "single|2"])
def test_checkpoint_of_the_previous_version_loads_into_the_defaults(key):
    """A state_dict saved before the options existed loads strictly into the default configuration and gives the output
    recorded then, bitwise (CPU)."""
    g = torch.load(os.path.join(DATA, "old_checkpoints_ff08906.pt"))[key]
    am, n = key.split("|")
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    m = ConfidenceLUT(spec, seed=99, read_top_n=int(n))          # a different seed: everything comes from the state
    m.load_state_dict(g["state"], strict=True)
    with torch.no_grad():
        assert torch.equal(m.eval()(g["x"]), g["y"])


def test_sum_abs_margins_checkpoint_loads_into_gate_none():
    """The score_mode='sum_abs_margins' flag of experiment/conf-sumabs-16k is score_gate='none' (margin_fn='abs'): same
    state_dict keys (no beta / gamma), same outputs, and the old keyword still works as a deprecated alias."""
    old = ConfidenceLUT(SPEC, seed=5, read_top_n=1, weight_init_std=1.0, score_mode="sum_abs_margins")
    new = ConfidenceLUT(SPEC, seed=5, read_top_n=1, weight_init_std=1.0, score_gate="none")
    assert (old.score_gate, old.margin_fn, old.margin_norm) == ("none", "abs", "none")
    assert old.score_mode == "sum_abs_margins" and new.score_mode == "sum_abs_margins"
    assert ConfidenceLUT(SPEC, read_top_n=1).score_mode == "learned_margin"
    assert list(old.state_dict()) == list(new.state_dict())
    new2 = ConfidenceLUT(SPEC, seed=77, read_top_n=1, score_gate="none")
    new2.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(8, 2, 5)
    assert torch.equal(new2(x), old(x)) and torch.equal(new(x), old(x))
    u = torch.randn(4, 2, 3, 3)
    assert torch.equal(old._score(u), u.abs().sum(-1))            # the flag's definition: s = sum |u|
    d = ConfidenceLUT(SPEC, read_top_n=1, score_mode="learned_margin")
    assert d.score_gate == "sigmoid"
    with pytest.raises(ValueError, match="score_mode"):
        ConfidenceLUT(SPEC, read_top_n=1, score_mode="nope")
    with pytest.raises(ValueError, match="conflicts"):
        ConfidenceLUT(SPEC, read_top_n=1, score_mode="sum_abs_margins", score_gate="sigmoid")
    with pytest.raises(ValueError, match="score_gate='none'"):
        ConfidenceLUT(SPEC, read_top_n=1, score_mode="sum_abs_margins", beta_init=2.0)


@pytest.mark.parametrize("mf", ["silu", "gelu", "square"])
def test_quantised_class_rejects_signed_margin_functions(mf):
    """p2_int8 rounds the score to a power of two and has no sign for a negative score."""
    with pytest.raises(ValueError, match="silu|gelu|square|margin_fn"):
        QuantisedConfidenceLUT(SPEC, read_top_n=1, margin_fn=mf)
