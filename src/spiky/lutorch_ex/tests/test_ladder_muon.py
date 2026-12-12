"""Ladder tables as matrices for an external optimizer (Muon): the matrix view, the gradient layout, the invalidation of
the fused cartridge's inference cache after in-place updates (any optimizer, manual writes, load_state_dict), and
TableMuon against a per-table reference Newton-Schulz loop."""
import copy

import pytest
import torch

from spiky.lutorch_ex import (FusedLadderLUT, LadderLUT, LUTSpec, TableMatrixView, TableMuon, invalidate_table_caches,
                              optimizer_steps)
from spiky.lutorch_ex.cartridges import _fused_ladder_cuda as fl
from spiky.lutorch_ex.optim import NS_COEFFS, newton_schulz5
from spiky.lutorch_ex.tests._requires_extension import require_cuda, require_extension

SPEC = dict(h_in=2, h_out=2, tph=3, nap=4, d_in=6, d_out=8, anchor_mode="single")


def _cart(cls=LadderLUT, dev="cpu", *, wdt=torch.float32, seed=3, **kw):
    c = cls(LUTSpec(**SPEC), seed=seed, weight_init_std=0.5, **kw).to(dev)
    if c.table_affine:
        with torch.no_grad():
            c.aff_mult.uniform_(0.5, 1.5)
            c.aff_bias.normal_()
    if wdt != torch.float32:
        c.weights.data = c.weights.data.to(wdt)
    return c


def _x(B=64, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, SPEC["h_in"], SPEC["d_in"], generator=g).to(dev)


def _fused():
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)


# -- the matrix view ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("quant", [None, "int8"])
def test_matrix_view_round_trip(wdt, quant):
    c = _cart(wdt=wdt, table_quant=quant, table_affine=True)
    v = c.table_matrix_view()
    G, tph, K, d = SPEC["h_in"], SPEC["tph"], 1 << SPEC["nap"], SPEC["d_out"]
    assert isinstance(v, TableMatrixView) and v.param is c.weights          # the latent table when quantised
    assert v.shape == (G * tph, K, d) and v.strides == (K * d, d, 1) and v.never_read_rows == (0,)
    m = v.matrices()
    assert m.shape == v.shape and m.stride() == v.strides and m.dtype == wdt
    assert m.data_ptr() == c.weights.data_ptr()                              # no copy
    for g in range(G):
        for t in range(tph):
            assert torch.equal(m[g * tph + t], c.weights[g, t])
    assert torch.equal(m.view(G, tph, K, d), c.weights)
    with torch.no_grad():                                                    # writes through the view reach the parameter
        m[tph + 1, 7].fill_(3.0)
    assert (c.weights[1, 1, 7] == 3.0).all()
    assert v.grad_matrices() is None


def test_matrix_view_refuses_non_contiguous():
    c = _cart()
    c.weights.data = c.weights.data.transpose(2, 3).contiguous().transpose(2, 3)
    with pytest.raises(RuntimeError, match="not contiguous"):
        c.table_matrix_view().matrices()


def _grad_checks(c, x):
    c.train()
    y = c(x)
    w = torch.randn_like(y)
    loss = (y * w).sum() + 0.1 * c.cell_tv()
    loss.backward()
    v = c.table_matrix_view()
    gm = v.grad_matrices()
    assert c.weights.grad.shape == c.weights.shape and c.weights.grad.is_contiguous()
    assert gm.data_ptr() == c.weights.grad.data_ptr()
    tph = SPEC["tph"]
    for g in range(SPEC["h_in"]):
        for t in range(tph):
            assert torch.equal(gm[g * tph + t], c.weights.grad[g, t])
    assert gm[:, 0].abs().max() <= 1e-6 * gm.abs().max()                    # cell 0: never read, no TV pair (rounding noise only)
    assert gm.abs().sum() > 0
    return gm


@pytest.mark.parametrize("quant", [None, "int8"])
def test_grad_layout_reference(quant):
    _grad_checks(_cart(table_quant=quant, table_affine=True), _x())


@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("quant", [None, "int8"])
def test_grad_layout_fused_matches_reference(wdt, quant):
    _fused()
    r = _cart(table_quant=quant, table_affine=True).cuda()
    f = _cart(FusedLadderLUT, "cuda", table_quant=quant, table_affine=True)
    f.load_state_dict(r.state_dict())
    if wdt != torch.float32:
        r.weights.data = r.weights.data.to(wdt)
        f.weights.data = f.weights.data.to(wdt)
    x = _x(dev="cuda")
    torch.manual_seed(0)
    gr = _grad_checks(r, x)
    torch.manual_seed(0)
    gf = _grad_checks(f, x)
    assert gf.dtype == wdt
    tol = 2e-5 if wdt == torch.float32 else 1e-2
    assert (gf.float() - gr.float()).abs().max() <= tol * gr.float().abs().max()


def test_table_index_routing():
    """Perturbing matrix g * tph + t of the view changes only the output of group g (the tables of group g)."""
    c = _cart(table_affine=False)
    c.eval()
    x = _x()
    y0 = c(x)
    tph = SPEC["tph"]
    with torch.no_grad():
        c.table_matrix_view().matrices()[1 * tph + 2] += 1.0
    y1 = c(x)
    d = (y1 - y0).abs().amax(dim=(0, 2))
    assert d[0] == 0 and d[1] > 0


# -- cache invalidation (FusedLadderLUT's inference cache) -------------------------------------------------------------

def _eval_pair(c, x):
    """(cached no-grad eval output, uncached reference: the same cartridge's grad-enabled eval forward)."""
    c.eval()
    with torch.no_grad():
        y_cached = c(x)
    with torch.enable_grad():
        y_ref = c(x).detach()
    return y_cached, y_ref


def _assert_fresh(c, x):
    y, ref = _eval_pair(c, x)
    assert torch.equal(y, ref) or (y - ref).abs().max() <= 2e-5 * ref.abs().max(), (y - ref).abs().max()


def _fresh_cart(quant, wdt=torch.float32):
    _fused()
    return _cart(FusedLadderLUT, "cuda", table_quant=quant, table_affine=True, wdt=wdt)


def _train_grads(c, x):
    c.train()
    c.zero_grad(set_to_none=True)
    (c(x) ** 2).mean().backward()


OPTIMIZERS = {
    "adamw_fused": lambda ps: torch.optim.AdamW(ps, lr=0.05, fused=True),
    "adamw_foreach": lambda ps: torch.optim.AdamW(ps, lr=0.05, foreach=True),
    "adamw_forloop": lambda ps: torch.optim.AdamW(ps, lr=0.05, foreach=False),
    "sgd": lambda ps: torch.optim.SGD(ps, lr=0.5, momentum=0.9),
}


@pytest.mark.parametrize("quant", [None, "int8"])
@pytest.mark.parametrize("opt", list(OPTIMIZERS) + ["table_muon"])
def test_cache_invalidated_by_optimizer_step(quant, opt):
    c = _fresh_cart(quant)
    x = _x(dev="cuda")
    y0, _ = _eval_pair(c, x)                                   # builds the cache
    _train_grads(c, x)
    if opt == "table_muon":
        o = TableMuon.for_cartridges([c], lr=0.05)
    else:
        o = OPTIMIZERS[opt](list(c.parameters()))
    n = optimizer_steps()
    o.step()
    assert optimizer_steps() == n + 1
    y1, ref = _eval_pair(c, x)
    assert not torch.equal(y1, y0)
    assert (y1 - ref).abs().max() <= 2e-5 * ref.abs().max()


class _DataWriteOptimizer(torch.optim.Optimizer):
    """A custom optimizer writing through ``.data`` (does not bump ``_version``): covered by the step hook."""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.data.sub_(g["lr"] * p.grad.sign())


@pytest.mark.parametrize("quant", [None, "int8"])
def test_cache_invalidated_by_custom_optimizer_without_version_bump(quant):
    c = _fresh_cart(quant)
    x = _x(dev="cuda")
    _eval_pair(c, x)
    _train_grads(c, x)
    v0 = c.weights._version
    _DataWriteOptimizer(c.parameters(), 0.1).step()
    assert c.weights._version == v0                            # the trap: the version counter did not move
    _assert_fresh(c, x)


@pytest.mark.parametrize("quant", [None, "int8"])
@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("target", ["weights", "aff_mult"])
def test_cache_invalidated_after_manual_inplace_update(quant, wdt, target):
    c = _fresh_cart(quant, wdt)
    x = _x(dev="cuda")
    y0, _ = _eval_pair(c, x)
    p = getattr(c, target)
    v0 = p._version
    p.data.mul_(1.5).add_(0.25)                                # outside any optimizer step, no version bump
    assert p._version == v0
    c.invalidate_caches()
    y1, ref = _eval_pair(c, x)
    assert not torch.equal(y1, y0)
    assert (y1 - ref).abs().max() <= 2e-5 * ref.abs().max()
    p.data.add_(0.5)
    assert invalidate_table_caches(torch.nn.Sequential(c)) == 1    # the model-level helper
    _assert_fresh(c, x)


@pytest.mark.parametrize("quant", [None, "int8"])
def test_cache_invalidated_by_load_state_dict(quant):
    c = _fresh_cart(quant)
    other = _cart(FusedLadderLUT, "cuda", table_quant=quant, table_affine=True, seed=11)
    x = _x(dev="cuda")
    _eval_pair(c, x)
    c.load_state_dict(other.state_dict())
    _assert_fresh(c, x)
    y, _ = _eval_pair(c, x)
    yo, _ = _eval_pair(other, x)
    assert torch.equal(y, yo)


@pytest.mark.parametrize("quant", [None, "int8"])
def test_deployment_export_follows_updates(quant):
    """to_deployment is rebuilt on every call: after a TableMuon step it equals the export of a fresh copy."""
    c = _fresh_cart(quant)
    x = _x(dev="cuda")
    _eval_pair(c, x)
    _train_grads(c, x)
    TableMuon.for_cartridges([c], lr=0.05).step()
    a = c.to_deployment()["tensors"]
    fresh = copy.deepcopy(c)
    fresh.invalidate_caches()
    b = fresh.to_deployment()["tensors"]
    for k in a:
        assert torch.equal(a[k], b[k]), k


# -- TableMuon vs a per-table reference ---------------------------------------------------------------------------------

def _ns_one(M, steps=5):
    """Reference Newton-Schulz on ONE table [K, d] (K > d): the [d, K] transpose, bfloat16, the same coefficients."""
    a, b, c = NS_COEFFS
    X = M.bfloat16().T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T


def _reference_steps(W0, grads, lr, mu=0.95, zero_cell0=True, scale=None):
    """Per-table loop: Nesterov momentum, NS per table, p -= lr * scale * O."""
    n, K, d = W0.shape
    s = scale if scale is not None else max(1.0, K / d) ** 0.5
    W, buf = W0.clone(), torch.zeros_like(W0)
    for g in grads:
        g = g.clone()
        if zero_cell0:
            g[:, 0] = 0
        buf = buf.lerp(g, 1 - mu)
        u = g.lerp(buf, mu)
        for i in range(n):
            W[i] = W[i] - (_ns_one(u[i]).to(W.dtype) * (lr * s))
    return W


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_table_muon_matches_per_table_reference(dev):
    if dev == "cuda":
        _fused()
    cls = FusedLadderLUT if dev == "cuda" else LadderLUT
    c = _cart(cls, dev, table_affine=True)
    W0 = c.table_matrix_view().matrices().detach().clone()
    opt = TableMuon.for_cartridges([c], lr=0.01)
    grads = []
    for k in range(3):
        c.train()
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(k)
        (c(_x(dev=dev, seed=k)) ** 2).mean().backward()
        grads.append(c.table_matrix_view().grad_matrices().clone())
        opt.step()
    ref = _reference_steps(W0, grads, lr=0.01)
    got = c.table_matrix_view().matrices()
    err = (got - ref).abs().max().item()
    upd = (ref - W0).abs().max().item()
    assert err <= 1e-2 * upd, (err, upd)          # bfloat16 NS: batched vs per-matrix matmuls may round differently


def test_table_muon_orthogonal_and_zero_rows():
    torch.manual_seed(0)
    n, K, d = 6, 64, 8
    p = torch.nn.Parameter(torch.zeros(2, 3, K, d))
    g = torch.randn(2, 3, K, d)
    g[..., 10:20, :] = 0                                       # rows with no gradient
    g[1, 2] = 0                                                # a table with no gradient at all
    p.grad = g
    opt = TableMuon([p], lr=1.0, scale=1.0, momentum=0.0, nesterov=False)
    opt.step()
    O = -p.detach().reshape(n, K, d)
    assert (O[:, 0] == 0).all()                                # cell 0 zeroed
    assert (O[:, 10:20] == 0).all()                            # zero rows stay exactly zero
    assert (O[5] == 0).all()
    sv = torch.linalg.svdvals(O[:5].float())
    assert sv.min() > 0.5 and sv.max() < 1.35, sv
    O2 = newton_schulz5(g.reshape(n, K, d).clone().index_fill_(1, torch.tensor([0]), 0.0)).float()
    assert torch.equal(O2, O)


def test_table_muon_scale_and_validation():
    p = torch.nn.Parameter(torch.zeros(2, 1024, 48))
    assert TableMuon.shape_scale(p) == pytest.approx((1024 / 48) ** 0.5)
    assert TableMuon.shape_scale(p, 2.0) == 2.0
    with pytest.raises(ValueError):
        TableMuon([torch.nn.Parameter(torch.zeros(4, 4))])


def test_table_muon_trains_bf16_fused():
    """A few TableMuon steps on bfloat16 latent tables (fused) reduce a regression loss; the eval cache follows."""
    _fused()
    torch.manual_seed(0)
    c = _cart(FusedLadderLUT, "cuda", table_affine=True, wdt=torch.bfloat16)
    x = _x(B=256, dev="cuda")
    tgt = torch.randn(256, SPEC["h_out"], SPEC["d_out"], device="cuda")
    adam = torch.optim.AdamW([c.aff_mult, c.aff_bias], lr=0.05)
    tm = TableMuon.for_cartridges([c], lr=0.05)
    losses = []
    for _ in range(30):
        c.train()
        adam.zero_grad(set_to_none=True)
        tm.zero_grad(set_to_none=True)
        loss = ((c(x) - tgt) ** 2).mean()
        loss.backward()
        adam.step()
        tm.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0], losses
    _assert_fresh(c, x)
