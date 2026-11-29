"""FusedConfidenceLUT with the generalised score options (margin_fn x margin_norm x score_gate x gate_bits).

The score options are compile-time template parameters of the kernels (csrc/fused_confidence.cu: MF / NM / GT); the
Python side picks the extension built for the option triple (_fused_confidence_cuda.ext_for), the default triple being
the extension that always existed. Covered here (numbers refer to the spec's test list):

1. the default fused class reproduces golden outputs recorded from the commit before the options, and equals the
   explicit default options bit for bit;
2. fused == reference for EVERY combination of the 45 valid (margin_fn, margin_norm, score_gate, gate_bits), n = 1 and 2,
   pairs and single anchors, float32 and bfloat16 input: value, input gradient, table gradient and the scalar gradients
   (beta, gamma, tau), at the tolerances of test_fused_vs_reference.py (the same ``_checks``, float64 truth for the
   learned scalars), at the canonical small geometry and at nap = 1; and the compiled reference == the eager one in
   float64 for representative combinations (the oracle here is the eager reference, so the compile path is its own test);
4. the ReLU-MLP equivalence through the kernels, 5. the other activations, 6. the edge cases (all-zeros cell, exact
   zeros, no NaN / inf, popcount with silu / gelu, abs positive == all), 7. validation of the fused class.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from spiky.lutorch_ex import ConfidenceLUT, FusedConfidenceLUT, FusedQuantisedConfidenceLUT, LUTSpec
from spiky.lutorch_ex.cartridges._fused_confidence_cuda import EXT, ext_for, option_codes
from spiky.lutorch_ex.tests._requires_extension import requires_extension
from spiky.lutorch_ex.tests import test_fused_vs_reference as H
from spiky.lutorch_ex.tests.test_confidence_score_options import (DATA, MARGIN_FN, MARGIN_NORM, OPTION_PARAMS,
                                                                   all_options, gate_kw, mlp_equivalence, opt_id,
                                                                   set_anchors)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(scope="module", autouse=True)
def _build_every_extension():
    """JIT-build the extension of every option triple once, in parallel (one nvcc each, ~30 s): the 45 builds would
    take over 20 minutes one after the other."""
    if not torch.cuda.is_available():
        return

    def build(kw):
        spec = LUTSpec(h_in=1, h_out=1, tph=1, nap=1, d_in=2, d_out=4)
        return ext_for(option_codes(FusedConfidenceLUT(spec, read_top_n=1, **kw))).get()

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        mods = list(ex.map(build, list(all_options())))
    assert all(m is not None for m in mods), "an extension failed to build"


def _cart(kw, n):
    kw = dict(read_top_n=n, beta_init=1.7, gamma_init=0.8, **kw) if kw.get("score_gate") != "none" else dict(read_top_n=n, **kw)
    if n == 2:
        kw["read_tau_init"] = 0.6
    return (f"Confidence n={n} {opt_id(kw) if 'margin_fn' in kw else ''}", FusedConfidenceLUT, ConfidenceLUT, kw, "confidence")


# ===== 2. fused == reference, every combination =========================================================================

#: (id, h_in, h_out, d, tph, nap, batch): the harness's small per-head geometry, a fan-in, and nap = 1.
GEOMS = [("small-per-head", 4, 4, 12, 6, 5, 128), ("nap1", 2, 2, 8, 8, 1, 256), ("fan-in", 4, 1, 12, 6, 3, 96)]
DTYPES = [H.DTYPES[0], H.DTYPES[1]]                                       # fp32, bf16 (table and input)


def _opt_cases():
    for kw in all_options():
        for n in (1, 2):
            for dt in DTYPES:
                for anchor_mode in ("pairs", "single"):
                    for geom in GEOMS:
                        yield pytest.param(kw, n, dt, anchor_mode, geom,
                                           id=f"{opt_id(kw)}-n{n}-{dt[0]}-{anchor_mode}-{geom[0]}")


@pytest.mark.parametrize("kw,n,dt,anchor_mode,geom", list(_opt_cases()))
def test_fused_matches_reference_every_combination(kw, n, dt, anchor_mode, geom):
    cart = _cart(kw, n)
    name, Fused, Ref, ckw, ext = cart
    ref, fused, x, go = H._pair(cart, dt, anchor_mode, geom)
    low = dt[2] != torch.float32
    ref.train(); fused.train()
    a = H._leaves(fused, x, go)
    if low:
        # The contract of a bfloat16 module (ConfidenceLUT's docstring): float32 maths on the bfloat16 values, one rounding
        # per leaf. The eager reference cannot run bfloat16 (embedding_bag's backward has no bfloat16 kernel; the
        # compiled one does, pinned bit-exact to this by test_reference_low_precision.py), so the oracle here is the
        # float32 eager reference on the same values, each leaf rounded once.
        ref32 = Ref(fused.spec, seed=H.SEED, weight_init_std=0.5, **ckw).cuda().float()
        ref32.load_state_dict({k: v.float() for k, v in ref.state_dict().items()})
        ref32.train()
        b = {k: v.to(dt[2]) for k, v in H._leaves(H._Eager(ref32), x.float(), go.float()).items()}
        oracle, ref_eval = H._Eager(ref32), lambda: oracle(x.float()).to(dt[2])
    else:
        oracle = H._Eager(ref)                                             # the eager reference (compile: below)
        b = H._leaves(oracle, x, go)
        ref_eval = lambda: oracle(x)
    assert a.keys() == b.keys(), f"leaves {sorted(a)} vs {sorted(b)}"
    ref.eval(); fused.eval()
    with torch.no_grad():
        a["eval value"], b["eval value"] = fused(x), ref_eval()
    for leaf in b:
        assert a[leaf].dtype == b[leaf].dtype, f"{leaf}: dtype {a[leaf].dtype} vs {b[leaf].dtype}"
    scalars = [leaf for leaf in b if leaf not in H.TENSOR_LEAVES and not leaf.startswith("eval ")]
    assert ("grad confidence_log_beta" in b) == (kw["score_gate"] == "sigmoid")      # no gate: no beta / gamma leaf
    truth = H._scalar_truth(Ref, ckw, fused.spec, ref.state_dict(), x, go) if scalars else {}
    n_terms = x.shape[0] * fused.spec.n_groups * fused.spec.tph * fused.spec.d_out
    for leaf, check, e, bound in H._checks(a, b, truth, dt[2], n_terms):
        assert e < bound, f"{name} {leaf} ({check}): error {e:.2e} >= {bound:.1e}"


#: Combinations the compiled-vs-eager reference check runs (every margin_fn, every norm, every gate variant at least once).
COMPILE_CASES = [dict(margin_fn="abs", margin_norm="none", **gate_kw("sigmoid", "all")),
                 dict(margin_fn="relu", margin_norm="none", **gate_kw("sigmoid", "all")),
                 dict(margin_fn="relu", margin_norm="popcount", **gate_kw("sigmoid", "positive")),
                 dict(margin_fn="relu2", margin_norm="nap", **gate_kw("none", None)),
                 dict(margin_fn="silu", margin_norm="none", **gate_kw("sigmoid", "all")),
                 dict(margin_fn="gelu", margin_norm="popcount", **gate_kw("sigmoid", "positive")),
                 dict(margin_fn="square", margin_norm="none", **gate_kw("sigmoid", "all")),
                 dict(margin_fn="square", margin_norm="popcount", **gate_kw("sigmoid", "positive")),
                 dict(margin_fn="abs", margin_norm="nap", **gate_kw("none", None))]


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("kw", [pytest.param(k, id=opt_id(k)) for k in COMPILE_CASES])
def test_compiled_reference_matches_the_eager_reference_float64(kw, n):
    """The reference trains COMPILED on CUDA (Inductor): the options must survive it. float64, as for the quantised
    pair's layer 2, so a tight bound checks the logic and not float32 re-association."""
    torch._dynamo.reset()
    spec = LUTSpec(h_in=4, h_out=4, tph=6, nap=5, d_in=12, d_out=8)
    extra = dict(read_tau_init=0.6) if n == 2 else {}
    ref = ConfidenceLUT(spec, seed=3, weight_init_std=0.5, read_top_n=n, **kw, **extra).cuda().double().train()
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(256, 4, 12, device="cuda", generator=g, dtype=torch.float64)
    go = torch.randn(256, 4, 8, device="cuda", generator=g, dtype=torch.float64)
    eager = H._Eager(ref)
    a, b = H._leaves(ref, x, go), H._leaves(eager, x, go)
    for leaf in b:
        assert H._rel(a[leaf], b[leaf]) < 1e-12, leaf


# ===== 1. defaults: the golden of the pre-options commit =================================================================

def _golden_fused_cases():
    gold = torch.load(os.path.join(DATA, "default_score_golden_ff08906.pt"))
    return [k for k in gold if k.startswith("FusedConfidenceLUT|")]


@pytest.mark.parametrize("key", _golden_fused_cases())
def test_default_fused_matches_the_pre_options_golden(key):
    """Default options, fused: output, input gradient and the learned scalars' gradients as the commit before the
    options produced them, the table gradient within the atomics' float32 re-association (the kernel is the same)."""
    requires_extension("confidence")
    gold = torch.load(os.path.join(DATA, "default_score_golden_ff08906.pt"))[key]
    _, am, n, dt = key.split("|")
    dtype = getattr(torch, dt)
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    m = FusedConfidenceLUT(spec, seed=3, read_top_n=int(n), weight_init_std=1.0, table_dropout_rate=0.0).cuda().train()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(33, 2, 7, generator=g).cuda().to(dtype).requires_grad_()
    y = m(x)
    go = torch.randn(y.shape, generator=g).cuda().to(y.dtype)
    y.backward(go)
    got = dict(y=y.detach(), gx=x.grad, **{pn: p.grad for pn, p in m.named_parameters()})
    assert got.keys() == gold.keys()
    for k, v in got.items():
        tol = H._tol(v.dtype, dtype)
        assert H._rel(v.cpu(), gold[k]) <= tol, f"{key}: {k}"


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
def test_default_options_spelled_out_run_the_default_kernels(n, anchor_mode):
    requires_extension("confidence")
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=anchor_mode)
    a = FusedConfidenceLUT(spec, seed=3, read_top_n=n, weight_init_std=1.0).cuda().train()
    b = FusedConfidenceLUT(spec, seed=3, read_top_n=n, weight_init_std=1.0, margin_fn="abs", margin_norm="none",
                           score_gate="sigmoid", gate_bits="all").cuda().train()
    assert option_codes(a) == option_codes(b) == (0, 0, 1) and ext_for(option_codes(a)) is EXT
    x = torch.randn(33, 2, 7, device="cuda")
    go = torch.randn(33, 2, 6, device="cuda")
    outs = []
    for m in (a, b):
        xi = x.clone().requires_grad_(True)
        y = m(xi)
        y.backward(go)
        outs.append([y.detach(), xi.grad, m.confidence_log_beta.grad, m.confidence_log_gamma.grad])
    for u, v in zip(*outs):
        assert torch.equal(u, v)


# ===== 4./5. the MLP equivalences through the kernels ====================================================================

@pytest.mark.parametrize("mf", ["relu", "relu2", "silu", "gelu"])
def test_fused_one_probe_table_is_one_hidden_unit(mf):
    """Same setup as the reference test: tph = d_in, nap = 1, single anchors (a permutation), no norm, no gate, n = 1:
    the kernel's output is sum_t m(z[a_t]) W_t[1]; W_t[0] gets zero gradient for relu / relu2."""
    requires_extension("confidence")
    m, x, y, go, expect = mlp_equivalence(FusedConfidenceLUT, "cuda", mf)
    torch.testing.assert_close(y.detach()[:, 0, :], expect, rtol=1e-5, atol=1e-5)
    ref, xr, yr, _, _ = mlp_equivalence(ConfidenceLUT, "cuda", mf)
    torch.testing.assert_close(y.detach(), yr.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(m.weights.grad, ref.weights.grad, rtol=1e-4, atol=1e-4)
    if mf in ("relu", "relu2"):
        assert (m.weights.grad[0, :, 0, :] == 0).all()


# ===== 6. edge cases ====================================================================================================

def _grad_leaves(m, x, go):
    m.zero_grad(set_to_none=True)
    xi = x.clone().requires_grad_(True)
    y = m(xi)
    y.backward(go)
    return [y.detach(), xi.grad] + [p.grad for p in m.parameters()]


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("kw", OPTION_PARAMS)
def test_fused_no_nan_or_inf_with_exact_zeros_and_ties(kw, anchor_mode, read_top_n):
    requires_extension("confidence")
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=3, d_in=6, d_out=4, anchor_mode=anchor_mode)
    extra = dict(read_tau_init=0.6) if read_top_n == 2 else {}
    m = FusedConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, **kw, **extra).cuda().train()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(32, 2, 6, generator=g)
    x[::2] = 0.0
    x[1::4, :, :3] = 0.0
    x[3::8] = x[3::8].round()
    x = x.cuda()
    go = torch.randn(32, 2, 4, generator=g).cuda()
    for t in _grad_leaves(m, x, go):
        assert torch.isfinite(t).all()
    # the kernel agrees with the reference on these ties too (same >0 address rule, same m'(0) = 0)
    ref = ConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, **kw, **extra).cuda().train()
    ref.load_state_dict(m.state_dict())
    a, b = _grad_leaves(m, x, go), _grad_leaves(H._Eager(ref), x, go)
    for u, v in zip(a, b):
        if u.dim():
            assert H._rel(u, v) < 1e-4
        else:                       # a learned scalar's gradient is one long sum with cancellation (the matrix test bounds it)
            torch.testing.assert_close(u, v, rtol=1e-3, atol=2e-3)


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("nm", MARGIN_NORM)
@pytest.mark.parametrize("mf", ["relu", "relu2"])
@pytest.mark.parametrize("gb", ["all", "positive", None])
def test_fused_all_zeros_cell_contributes_nothing(gb, mf, nm, read_top_n):
    requires_extension("confidence")
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=3, anchor_mode="single")
    kw = gate_kw("sigmoid", gb) if gb else gate_kw("none", None)
    extra = dict(read_tau_init=0.6) if read_top_n == 2 else {}
    m = FusedConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, margin_fn=mf, margin_norm=nm,
                           **kw, **extra).cuda().train()
    x = (-(torch.rand(16, 1, 6, device="cuda") + 0.1)).requires_grad_(True)
    y = m(x)
    assert (y == 0).all()
    y.backward(torch.ones_like(y))
    assert (x.grad == 0).all()
    for n, p in m.named_parameters():
        assert torch.isfinite(p.grad).all() and (n == "log_read_tau" or (p.grad == 0).all()), n


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("mf", ["silu", "gelu"])
def test_fused_popcount_with_silu_and_gelu_stays_finite(mf, read_top_n):
    requires_extension("confidence")
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=4, anchor_mode="single")
    extra = dict(read_tau_init=0.6) if read_top_n == 2 else {}
    for scale in (1.0, 50.0, 1e4):
        for sign in (-1.0, 1.0, 0.0):
            m = FusedConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=read_top_n, margin_fn=mf,
                                   margin_norm="popcount", **extra).cuda().train()
            x = torch.randn(16, 1, 6, device="cuda") * scale
            if sign != 0.0:
                x = sign * x.abs()
            for t in _grad_leaves(m, x, torch.randn(16, 1, 4, device="cuda")):
                assert torch.isfinite(t).all(), (scale, sign)


@pytest.mark.parametrize("read_top_n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("nm", MARGIN_NORM)
def test_fused_abs_gate_bits_positive_equals_all_without_exact_zeros(nm, anchor_mode, read_top_n):
    requires_extension("confidence")
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=4, d_in=7, d_out=3, anchor_mode=anchor_mode)
    x = torch.randn(24, 2, 7, generator=torch.Generator().manual_seed(8)).cuda()
    go = torch.randn(24, 2, 3, generator=torch.Generator().manual_seed(9)).cuda()
    extra = dict(read_tau_init=0.6) if read_top_n == 2 else {}
    out = []
    for gb in ("all", "positive"):
        m = FusedConfidenceLUT(spec, seed=4, weight_init_std=1.0, read_top_n=read_top_n, margin_fn="abs",
                               margin_norm=nm, score_gate="sigmoid", gate_bits=gb, **extra).cuda().train()
        out.append(_grad_leaves(m, x, go))
    for a, b in zip(*out):
        assert H._rel(a, b) < 1e-5


def test_fused_gate_none_passes_no_scalars_and_returns_no_scalar_gradients():
    requires_extension("confidence")
    spec = LUTSpec(h_in=2, h_out=2, tph=4, nap=3, d_in=6, d_out=4)
    for n in (1, 2):
        m = FusedConfidenceLUT(spec, seed=2, weight_init_std=1.0, read_top_n=n, margin_fn="relu", score_gate="none").cuda()
        names = {k for k, _ in m.named_parameters()}
        assert names == ({"weights", "log_read_tau"} if n == 2 else {"weights"})


# ===== 7. validation of the fused class =================================================================================

SPEC = LUTSpec(h_in=2, h_out=2, tph=3, nap=3, d_in=5, d_out=4)


@pytest.mark.parametrize("name,bad", [("margin_fn", "tanh"), ("margin_norm", "l2"), ("score_gate", "softmax"),
                                      ("gate_bits", "negative")])
def test_fused_unknown_option_values_raise(name, bad):
    with pytest.raises(ValueError, match=name):
        FusedConfidenceLUT(SPEC, read_top_n=1, **{name: bad})


@pytest.mark.parametrize("bad_kw", [dict(beta_init=2.0), dict(gamma_init=1.0), dict(learnable_score=True),
                                    dict(gate_bits="all")])
def test_fused_score_gate_none_rejects_gate_arguments(bad_kw):
    with pytest.raises(ValueError, match="score_gate='none'"):
        FusedConfidenceLUT(SPEC, read_top_n=1, score_gate="none", **bad_kw)


@pytest.mark.parametrize("mf", ["silu", "gelu", "square"])
def test_fused_quantised_rejects_signed_margin_functions(mf):
    with pytest.raises(ValueError, match="silu|gelu|square|margin_fn"):
        FusedQuantisedConfidenceLUT(SPEC, read_top_n=1, margin_fn=mf)


def test_fused_state_dict_equals_reference_for_every_option_combination():
    for kw in all_options():
        f = FusedConfidenceLUT(SPEC, read_top_n=2, **kw)
        r = ConfidenceLUT(SPEC, read_top_n=2, **kw)
        assert list(f.state_dict()) == list(r.state_dict())
        r.load_state_dict(f.state_dict(), strict=True)
        assert (f.margin_fn, f.margin_norm, f.score_gate, f.gate_bits) == (r.margin_fn, r.margin_norm, r.score_gate, r.gate_bits)
