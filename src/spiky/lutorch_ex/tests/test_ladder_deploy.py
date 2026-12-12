"""DeployedLadderLUT: the export payload, the int4 packing, the deployed read against the fake-quant training forward
(CPU torch definition and the CUDA kernel), shift multipliers and tau in deployment, and export_deployment /
load_deployment through ProjectionMHL with and without a decompress projection.

Tolerances: the CPU deployed read runs the same torch maths as the training forward on the same dequantised table,
so it is compared at float32 round-off (atol 1e-6 * scale); the CUDA kernel sums in another order (and, with
power-of-two step weights, as integers), atol 2e-5 * scale."""
import itertools

import pytest
import torch
import torch.nn as nn

from spiky.lutorch_ex import (LUTSpec, LadderLUT, FusedLadderLUT, DeployedLadderLUT, ProjectionMHL,
                              export_deployment, load_deployment)
from spiky.lutorch_ex.cartridges import _fused_ladder_cuda as fl
from spiky.lutorch_ex.cartridges import _ladder_math as lm
from spiky.lutorch_ex.cartridges.deployed_ladder import pack_int4, unpack_int4
from spiky.lutorch_ex.tests._requires_extension import require_cuda, require_extension

SPEC = dict(h_in=2, h_out=2, tph=6, nap=7, d_in=16, d_out=16)


def _trained(mode="single", scope="global", **kw):
    torch.manual_seed(0)
    c = LadderLUT(LUTSpec(**SPEC, anchor_mode=mode), seed=4, probe_scope=scope, weight_init_std=0.5, **kw)
    if c.table_affine:
        with torch.no_grad():
            c.aff_mult.uniform_(0.5, 1.5)
            c.aff_bias.normal_()
    return c.eval()


def _close(a, b, tol):
    scale = b.abs().max().item() + 1e-12
    assert (a.float() - b.float()).abs().max().item() <= tol * scale, ((a - b).abs().max().item(), scale)


def test_int4_pack_round_trip():
    q = torch.randint(-7, 8, (5, 3, 16), dtype=torch.int8)
    p = pack_int4(q)
    assert p.dtype == torch.uint8 and p.shape == (5, 3, 8)
    assert torch.equal(unpack_int4(p), q)


CASES = list(itertools.product(
    ["single", "pairs"], ["head", "global"], [dict(table_quant="int8"), dict(table_quant="int4"),
                                             dict(table_quant="int4", quant_gran="row"), dict()],
    [dict(), dict(table_affine=True), dict(step_shift_levels=8), dict(prune_tau=0.3),
     dict(table_affine=True, step_shift_levels=6, step_shift_exp_max=2, prune_tau=0.25), dict(prune_frac=0.4),
     dict(table_affine=True, step_shift_levels=8, prune_frac=0.4)]))


@pytest.mark.parametrize("mode,scope,q,opts", CASES)
def test_deployed_matches_fake_quant_forward(mode, scope, q, opts):
    """Deployed (CPU torch definition) == the training forward with the fake-quant table (a float-trained cartridge is
    compared with its int8 PTQ: the fake-quant forward of the same cartridge with table_quant='int8')."""
    c = _trained(mode, scope, **q, **opts)
    payload = c.to_deployment()
    dep = DeployedLadderLUT(c.spec, payload["tensors"], payload["meta"])
    ref = c if c.table_quant else _trained(mode, scope, table_quant="int8", **opts)
    x = torch.randn(32, 2, 16)
    with torch.no_grad():
        _close(dep(x), ref(x), 1e-6)
    assert dep.qtable.dtype == (torch.uint8 if c.table_quant == "int4" else torch.int8)


@pytest.mark.parametrize("mode,scope,q,opts", CASES[::3] + CASES[1::7])
@pytest.mark.parametrize("xdt", [torch.float32, torch.bfloat16])
def test_deployed_cuda_kernel(mode, scope, q, opts, xdt):
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)
    c = _trained(mode, scope, **q, **opts)
    payload = c.to_deployment()
    dep = DeployedLadderLUT(c.spec, payload["tensors"], payload["meta"])
    depc = DeployedLadderLUT(c.spec, payload["tensors"], payload["meta"], device="cuda")
    x = torch.randn(40, 2, 16)
    with torch.no_grad():
        y_cpu = dep(x.to(xdt).float())
        y = depc(x.to(xdt).cuda())
    assert y.dtype == xdt and y.is_cuda
    _close(y.float().cpu(), y_cpu, 2e-5 if xdt == torch.float32 else 2 ** -7)


@pytest.mark.parametrize("B", [1, 64, 4096])
@pytest.mark.parametrize("prune", [dict(prune_tau=0.2), dict(prune_frac=0.4)], ids=["tau", "frac"])
def test_deployed_cuda_batch_sizes(B, prune):
    """The inference batch sizes of the benchmark (split launches at small B) on the champion-like geometry."""
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)
    spec = LUTSpec(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
    c = LadderLUT(spec, seed=1000, probe_scope="global", table_affine=True, table_quant="int4",
                  step_shift_levels=8, weight_init_std=0.05, **prune).eval()
    with torch.no_grad():
        c.aff_mult.uniform_(0.5, 1.5)
    payload = c.to_deployment()
    dep = DeployedLadderLUT(spec, payload["tensors"], payload["meta"], device="cuda")
    x = torch.randn(B, 8, 48)
    with torch.no_grad():
        _close(dep(x.cuda()).cpu(), c(x), 2e-5)


def test_deployed_shift_is_integer_exact():
    """With power-of-two step weights and per-(table, channel) scales the CUDA kernel's per-table sum is an exact
    integer: its result equals the float64 evaluation of the same read up to the final float32 roundings."""
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)
    c = _trained(table_quant="int8", step_shift_levels=8)
    payload = c.to_deployment()
    depc = DeployedLadderLUT(c.spec, payload["tensors"], payload["meta"], device="cuda")
    dep64 = DeployedLadderLUT(c.spec, payload["tensors"], payload["meta"])
    x = torch.randn(64, 2, 16)
    with torch.no_grad():
        _close(depc(x.cuda()).double().cpu(), dep64(x.double()), 1e-6)


def test_deployed_is_inference_only():
    c = _trained(table_quant="int8")
    p = c.to_deployment()
    dep = DeployedLadderLUT(c.spec, p["tensors"], p["meta"])
    assert not any(t.is_floating_point() and t.numel() > 1000 for t in dep.state_dict().values())
    with pytest.raises(TypeError):
        dep.cell_tv()
    assert list(dep.parameters()) == []


def _make_model(decompress, **kw):
    spec = LUTSpec(h_in=4, h_out=4, tph=4, nap=6, d_in=12, d_out=12, anchor_mode="single")
    cart = LadderLUT(spec, seed=1, probe_scope="global", table_affine=True, **kw)
    return nn.Sequential(nn.Linear(48, 48), ProjectionMHL(cart, d_model=48, decompress=decompress))


@pytest.mark.parametrize("decompress", [False, True])
@pytest.mark.parametrize("q", ["int8", "int4"])
def test_export_load_round_trip(tmp_path, decompress, q):
    torch.manual_seed(0)
    kw = dict(table_quant=q, step_shift_levels=8, prune_tau=0.1)
    model = _make_model(decompress, **kw).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    path = str(tmp_path / "ladder.lxq")
    meta = export_deployment(model, path)
    assert meta["ffns"]["1"]["format"] == "ladder_q"

    def skeleton():
        with torch.device("meta"):
            return _make_model(decompress, **kw)

    dep = load_deployment(path, skeleton, device="cpu")
    assert isinstance(dep[1].cartridge, DeployedLadderLUT)
    assert dep[1].has_decompress == decompress
    x = torch.randn(8, 48)
    with torch.no_grad():
        _close(dep(x), model(x), 1e-6)


def test_fused_export_matches():
    """A FusedLadderLUT exports the same payload as its reference twin (same state)."""
    spec = LUTSpec(**SPEC, anchor_mode="pairs")
    r = LadderLUT(spec, seed=4, table_quant="int4", table_affine=True)
    f = FusedLadderLUT(spec, seed=4, table_quant="int4", table_affine=True)
    with torch.no_grad():
        r.aff_mult.uniform_(0.5, 1.5)
    f.load_state_dict(r.state_dict())
    pr, pf = r.to_deployment(), f.to_deployment()
    for k in pr["tensors"]:
        assert torch.equal(pr["tensors"][k], pf["tensors"][k]), k
