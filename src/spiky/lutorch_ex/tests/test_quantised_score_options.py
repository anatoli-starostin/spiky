"""The generalised confidence score in the quantised family (phase 2): QuantisedConfidenceLUT, FusedQuantisedConfidenceLUT,
DeployedQuantisedConfidenceLUT, export_deployment / load_deployment.

The quantised read takes the score through the log domain, k' = round(log2 S + (gamma ls)/ln2 - c_q), with S = (sum_j m(u_j)) / D
and ls the gate's logsigmoid sum: the normalisation replaces S, the log term is dropped without the gate and runs over the
probes with m > 0 for gate_bits = positive; an empty score (relu / relu2, S == 0) is a skipped table. margin_fn is abs, relu
or relu2 (silu / gelu are refused: a power of two has no sign). Covered (spec test 8):

* defaults match the code before the options (golden outputs recorded at ff08906: reference bitwise on the CPU, the fused
  and deployed classes' values bit-exact, gradients within the atomics' round-off);
* fused == eager reference for every valid combination (3 x 3 x 3 = 27) and both read widths: the integers and values bit
  for bit, gradients at the tolerances of test_fused_vs_reference.py (its own ``test_fused_matches_reference`` is the check);
* deployed kernel == the torch definition (CPU) for every combination; relu with S = 0 skips the table, no NaN / inf in the
  forward or any gradient; export / load_deployment round-trip the options and refuse an inconsistent export.
"""
import itertools
import os

import pytest
import torch
import torch.nn as nn

from spiky.lutorch_ex import (DeployedQuantisedConfidenceLUT, FusedQuantisedConfidenceLUT, LUTSpec, ProjectionMHL,
                              QuantisedConfidenceLUT, export_deployment, load_deployment)
from spiky.lutorch_ex.cartridges import _pow2
from spiky.lutorch_ex.cartridges._fused_quantised_cuda import ext_for, option_codes
from spiky.lutorch_ex.deploy import _load_payload, _save_payload
from spiky.lutorch_ex.tests import test_fused_vs_reference as H
from spiky.lutorch_ex.tests._requires_extension import requires_extension

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CUDA = torch.cuda.is_available()
GATES = (("sigmoid", "all"), ("sigmoid", "positive"), ("none", None))


def quant_options():
    for mf, nm, (sg, gb) in itertools.product(("abs", "relu", "relu2"), ("none", "popcount", "nap"), GATES):
        yield dict(margin_fn=mf, margin_norm=nm, score_gate=sg, **({"gate_bits": gb} if gb else {}))


def opt_id(kw):
    return f"{kw['margin_fn']}-{kw['margin_norm']}-{kw['score_gate']}-{kw.get('gate_bits', 'nogate')}"


OPTS = [pytest.param(kw, id=opt_id(kw)) for kw in quant_options()]


def _kw(kw, n):
    out = dict(read_top_n=n, **kw)
    if kw.get("score_gate", "sigmoid") == "sigmoid":
        out.update(beta_init=1.7, gamma_init=0.8)
    if n == 2:
        out["read_tau_init"] = 0.6
    return out


@pytest.fixture(scope="module")
def built_extensions():
    """Build every option triple's extension once, in parallel (about 1 minute each, one nvcc)."""
    if not CUDA:
        return
    from concurrent.futures import ThreadPoolExecutor
    spec = LUTSpec(h_in=1, h_out=1, tph=1, nap=2, d_in=4, d_out=4)

    def build(kw):
        return ext_for(option_codes(QuantisedConfidenceLUT(spec, read_top_n=1, **kw))).get()

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        mods = list(ex.map(build, list(quant_options())))
    assert all(m is not None for m in mods), "an extension failed to build"


# ===== defaults match the pre-options code ===============================================================================

def _gold():
    return torch.load(os.path.join(DATA, "quant_default_golden_ff08906.pt"))


@pytest.mark.parametrize("key", [k for k in _gold() if k.startswith("QuantisedConfidenceLUT|")])
def test_default_reference_matches_the_pre_options_golden_bitwise(key):
    gold = _gold()[key]
    _, am, n, dt = key.split("|")
    dtype = getattr(torch, dt)
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    m = QuantisedConfidenceLUT(spec, seed=3, read_top_n=int(n), weight_init_std=1.0, table_dropout_rate=0.0).train().to(dtype)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(33, 2, 7, generator=g).to(dtype).requires_grad_()
    y = m(x)
    go = torch.randn(y.shape, generator=g).to(y.dtype)
    y.backward(go)
    got = dict(y=y.detach(), gx=x.grad, **{pn: p.grad for pn, p in m.named_parameters()})
    assert got.keys() == gold.keys()
    for k, v in got.items():
        assert torch.equal(v, gold[k]), f"{key}: {k} differs from the pre-options golden"


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("key", [k for k in _gold() if k.startswith("FusedQuantisedConfidenceLUT|")])
def test_default_fused_matches_the_pre_options_golden(key):
    """Value bit for bit (the forward's order is fixed); gradients within the float32 re-association of the atomics."""
    requires_extension("quantised")
    gold = _gold()[key]
    _, am, n, dt = key.split("|")
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    m = FusedQuantisedConfidenceLUT(spec, seed=3, read_top_n=int(n), weight_init_std=1.0, table_dropout_rate=0.0).cuda().train()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(33, 2, 7, generator=g).cuda().requires_grad_()
    y = m(x)
    go = torch.randn(y.shape, generator=g).cuda()
    y.backward(go)
    got = dict(y=y.detach(), gx=x.grad, **{pn: p.grad for pn, p in m.named_parameters()})
    assert got.keys() == gold.keys()
    assert torch.equal(got["y"].cpu(), gold["y"])
    for k, v in got.items():
        assert H._rel(v.cpu(), gold[k]) <= H.FP32_TOL, f"{key}: {k}"


@pytest.mark.parametrize("key", [k for k in _gold() if k.startswith("Deployed|")])
def test_default_deployed_matches_the_pre_options_golden_bitwise(key):
    gold = _gold()[key]
    _, am, n, dev = key.split("|")
    if dev == "cuda" and not CUDA:
        pytest.skip("needs a CUDA device")
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6, anchor_mode=am)
    pl = QuantisedConfidenceLUT(spec, seed=3, read_top_n=int(n), weight_init_std=1.0).to_deployment()
    if "keys" in gold:
        assert sorted(pl["tensors"]) == gold["keys"]                  # the default export has the same tensors as before
    dep = DeployedQuantisedConfidenceLUT(spec, pl["tensors"], pl["meta"])
    x = torch.randn(33, 2, 7, generator=torch.Generator().manual_seed(2))
    if dev == "cuda":
        requires_extension("quantised")
        dep, x = dep.cuda(), x.cuda()
    assert torch.equal(dep(x).detach().cpu(), gold["y"])


def test_old_export_without_option_metadata_loads_as_the_default_score():
    spec = LUTSpec(h_in=2, h_out=2, tph=5, nap=4, d_in=7, d_out=6)
    pl = QuantisedConfidenceLUT(spec, seed=3, read_top_n=2, weight_init_std=1.0).to_deployment()
    meta = {k: v for k, v in pl["meta"].items() if k not in ("margin_fn", "margin_norm", "score_gate", "gate_bits")}
    dep = DeployedQuantisedConfidenceLUT(spec, pl["tensors"], meta)
    assert (dep.margin_fn, dep.margin_norm, dep.score_gate, dep.gate_bits) == ("abs", "none", "sigmoid", "all")
    x = torch.randn(8, 2, 7)
    assert torch.equal(dep(x), DeployedQuantisedConfidenceLUT(spec, pl["tensors"], pl["meta"])(x))


# ===== fused == reference, every combination ==============================================================================

def _cart(kw, n):
    return (f"Quantised n={n} {opt_id(kw)}", FusedQuantisedConfidenceLUT, QuantisedConfidenceLUT, _kw(kw, n), "quantised")


GEOMS = [("small-per-head", 4, 4, 12, 6, 5, 128), ("nap3-fan-in", 4, 1, 12, 8, 3, 96), ("nap2", 2, 2, 8, 6, 2, 160)]


def _cases():
    for kw in quant_options():
        for n in (1, 2):
            for geom in GEOMS:
                yield pytest.param(kw, n, geom, id=f"{opt_id(kw)}-n{n}-{geom[0]}")


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("kw,n,geom", list(_cases()))
def test_fused_matches_reference_every_combination(built_extensions, kw, n, geom):
    """The harness's own check (test_fused_vs_reference.test_fused_matches_reference): layer 1, fused vs the eager reference,
    value / eval value / integer read bit for bit, gradients and learned scalars at the harness tolerances."""
    H.test_fused_matches_reference(_cart(kw, n), H.DTYPES[0], "pairs", geom)


# ===== the deployed kernel vs the torch definition ==========================================================================

@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("anchor_mode", ["pairs", "single"])
@pytest.mark.parametrize("kw", OPTS)
def test_deployed_kernel_equals_the_torch_definition(built_extensions, kw, anchor_mode, n):
    """The deployed int8 read on CUDA (deploy_fwd) == the torch definition on the CPU (_pow2), exactly: the same integers.
    Also == the trained cartridge's eval value to round-off (the scale is folded into the decompress weight)."""
    requires_extension("quantised")
    spec = LUTSpec(h_in=2, h_out=2, tph=6, nap=5, d_in=9, d_out=8, anchor_mode=anchor_mode)
    ref = QuantisedConfidenceLUT(spec, seed=5, weight_init_std=0.5, **_kw(kw, n))
    pl = ref.to_deployment()
    dep = DeployedQuantisedConfidenceLUT(spec, pl["tensors"], pl["meta"])
    assert (dep.margin_fn, dep.margin_norm, dep.score_gate, dep.gate_bits) == \
        (ref.margin_fn, ref.margin_norm, ref.score_gate, ref.gate_bits)
    x = torch.randn(64, 2, 9, generator=torch.Generator().manual_seed(1))
    y_cpu = dep(x)
    y_cuda = dep.cuda()(x.cuda()).cpu()
    assert torch.equal(y_cpu, y_cuda)
    # the wrapper: deployed (scale folded into decompress) vs the trained cartridge's eval value
    scale = pl["decompress_scale"].reshape(1, 2, 8)
    with torch.no_grad():
        ref_out = ref.eval()(x)
    torch.testing.assert_close(y_cpu * scale, ref_out, rtol=1e-6, atol=1e-6)


# ===== an empty score: relu with S = 0 skips the table ===================================================================

def _quant_modules(kw, n, spec):
    mods = [QuantisedConfidenceLUT(spec, seed=2, weight_init_std=1.0, **_kw(kw, n))]
    if CUDA:
        mods.append(FusedQuantisedConfidenceLUT(spec, seed=2, weight_init_std=1.0, **_kw(kw, n)).cuda())
        mods[0] = mods[0].cuda()
    return mods


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("nm", ["none", "popcount", "nap"])
@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("mf", ["relu", "relu2"])
def test_relu_with_an_empty_score_skips_the_table_without_nan(built_extensions, mf, gate, nm, n):
    """Every probe margin is 0 (constant rows) so S = 0: the table is skipped (shift 'not read'), the output is exactly 0, and neither the value nor
    any gradient is NaN / inf. Mixed batches: the tables with S > 0 still read."""
    sg, gb = gate
    kw = dict(margin_fn=mf, margin_norm=nm, score_gate=sg, **({"gate_bits": gb} if gb else {}))
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=4)
    for m in _quant_modules(kw, n, spec):
        dev = m.weights.device
        m.train()
        # constant rows: every margin z[a] - z[b] is exactly 0 (pairs), so S = 0 for every table
        x = (torch.rand(16, 1, 1, device=dev) - 0.5).expand(16, 1, 6).contiguous().requires_grad_(True)
        y = m(x)
        assert (y == 0).all(), f"{type(m).__name__}: an empty score must read nothing"
        y.backward(torch.ones_like(y))
        for t in [x.grad] + [p.grad for p in m.parameters()]:
            assert torch.isfinite(t).all()
        assert (x.grad == 0).all()
        # a mixed batch: some tables have a positive probe
        xm = torch.randn(64, 1, 6, device=dev).requires_grad_(True)
        ym = m(xm)
        assert torch.isfinite(ym).all()
        ym.pow(2).sum().backward()
        for t in [xm.grad] + [p.grad for p in m.parameters()]:
            assert torch.isfinite(t).all()
        if CUDA and type(m) is QuantisedConfidenceLUT:       # the reference's integers: tables with S == 0 are skipped
            z, u, c, j, ua, ca = m._addresses(xm.detach())
            mu = _pow2.margin_values(u, mf)
            empty = mu.sum(-1) == 0
            if n == 1:
                _, skip = _pow2.single_exponent(u.abs(), torch.zeros((), device=dev), *m._betagamma(u.dtype),
                                                m._quant, m._opts(), u)
            else:
                _, _, skip, _ = _pow2.blend_exponents(u.abs(), ua.unsqueeze(-1), m.log_read_tau.exp(),
                                                      torch.zeros((), device=dev), *m._betagamma(u.dtype), m._quant,
                                                      m._opts(), u)
            assert skip[empty].all()


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("mf", ["relu", "relu2"])
def test_deployed_read_of_an_empty_score_is_zero(built_extensions, mf, n):
    spec = LUTSpec(h_in=1, h_out=1, tph=4, nap=3, d_in=6, d_out=4)
    kw = dict(margin_fn=mf)
    ref = QuantisedConfidenceLUT(spec, seed=2, weight_init_std=1.0, **_kw(kw, n))
    pl = ref.to_deployment()
    dep = DeployedQuantisedConfidenceLUT(spec, pl["tensors"], pl["meta"])
    x = (torch.rand(16, 1, 1) - 0.5).expand(16, 1, 6).contiguous()          # every margin exactly 0: S = 0
    assert (dep(x) == 0).all()
    if CUDA:
        assert (dep.cuda()(x.cuda()) == 0).all()


# ===== validation ========================================================================================================

SPEC = LUTSpec(h_in=2, h_out=2, tph=3, nap=3, d_in=5, d_out=4)


@pytest.mark.parametrize("mf", ["silu", "gelu", "square"])
@pytest.mark.parametrize("cls", [QuantisedConfidenceLUT, FusedQuantisedConfidenceLUT])
def test_signed_margin_functions_are_rejected(cls, mf):
    with pytest.raises(ValueError, match="no sign|not modelled|margin_fn"):
        cls(SPEC, read_top_n=1, margin_fn=mf)


@pytest.mark.parametrize("cls", [QuantisedConfidenceLUT, FusedQuantisedConfidenceLUT])
def test_gate_none_creates_no_beta_gamma_and_rejects_gate_arguments(cls):
    m = cls(SPEC, read_top_n=2, score_gate="none")
    assert not any(n.startswith("confidence_log_") for n in list(dict(m.named_parameters())) + list(dict(m.named_buffers())))
    with pytest.raises(ValueError, match="score_gate='none'"):
        cls(SPEC, read_top_n=1, score_gate="none", beta_init=2.0)


# ===== export / load_deployment ==========================================================================================

N_EMBD = 48
LSPEC = dict(h_in=4, h_out=4, tph=8, nap=6, d_in=12, d_out=12)


class _Toy(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.embed = nn.Linear(N_EMBD, N_EMBD)
        self.ff = ProjectionMHL(QuantisedConfidenceLUT(LUTSpec(**LSPEC), seed=1, weight_init_std=1e-2, quant_mode="p2_int8",
                                                       **kw), d_model=N_EMBD)

    def forward(self, x):
        x = self.embed(x)
        return x + self.ff(x)


def _skeleton(kw):
    def make():
        with torch.device("meta"):
            return _Toy(**kw)
    return make


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("kw", [pytest.param(k, id=opt_id(k)) for k in quant_options()
                                if k["margin_fn"] != "relu2" or k["margin_norm"] == "none"])
def test_export_and_load_deployment_round_trip_the_options(tmp_path, kw, n):
    torch.manual_seed(0)
    full = _kw(kw, n)
    m = _Toy(**full).eval()
    with torch.no_grad():
        m.ff.cartridge.weights.normal_(0.0, 1e-2)
    x = torch.randn(16, N_EMBD)
    path = str(tmp_path / "d.lxq")
    meta = export_deployment(m, path)
    ff_meta = meta["ffns"]["ff"]
    assert (ff_meta["margin_fn"], ff_meta["margin_norm"], ff_meta["score_gate"], ff_meta["gate_bits"]) == \
        (kw["margin_fn"], kw["margin_norm"], kw["score_gate"], kw.get("gate_bits"))
    dep = load_deployment(path, _skeleton(full), device="cpu")
    cart = dep.ff.cartridge
    assert isinstance(cart, DeployedQuantisedConfidenceLUT)
    assert (cart.margin_fn, cart.margin_norm, cart.score_gate, cart.gate_bits) == \
        (kw["margin_fn"], kw["margin_norm"], kw["score_gate"], kw.get("gate_bits"))
    assert ("confidence_log_beta" in dict(cart.named_buffers())) == (kw["score_gate"] == "sigmoid")
    with torch.no_grad():
        y_ref, y_dep = m(x), dep(x)
    assert (y_dep - y_ref).norm() / y_ref.norm().clamp_min(1e-30) < 1e-2          # the harness of test_deploy.py
    assert torch.isfinite(y_dep).all()


def test_load_deployment_refuses_an_inconsistent_export(tmp_path):
    torch.manual_seed(0)
    m = _Toy(read_top_n=2, margin_fn="relu", score_gate="none").eval()
    path = str(tmp_path / "d.lxq")
    export_deployment(m, path)
    tensors, meta = _load_payload(path)

    def reload(meta_edit=None, tensor_edit=None):
        t, md = dict(tensors), json_copy(meta)
        if meta_edit:
            meta_edit(md["ffns"]["ff"])
        if tensor_edit:
            tensor_edit(t)
        p = str(tmp_path / "bad.lxq")
        _save_payload(p, t, md)
        return load_deployment(p, _skeleton(dict(read_top_n=2, margin_fn="relu", score_gate="none")), device="cpu")

    reload()                                                                          # untouched: loads
    with pytest.raises(ValueError, match="margin_fn"):
        reload(lambda f: f.update(margin_fn="silu"))
    with pytest.raises(ValueError, match="margin_norm"):
        reload(lambda f: f.update(margin_norm="l2"))
    with pytest.raises(ValueError, match="score_gate"):                              # claims a gate, carries no beta / gamma
        reload(lambda f: f.update(score_gate="sigmoid", gate_bits="all"))
    with pytest.raises(ValueError, match="gate_bits"):
        reload(lambda f: f.update(gate_bits="positive"))
    with pytest.raises(ValueError, match="score_gate"):                              # carries beta / gamma, claims none
        reload(tensor_edit=lambda t: t.update({"ff::confidence_log_beta": torch.zeros(()),
                                               "ff::confidence_log_gamma": torch.zeros(())}))


def json_copy(x):
    import json
    return json.loads(json.dumps(x))
