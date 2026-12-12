"""TableMuon's row (visit) normalisation: the cartridges' visit counts (reference forward bincount, fused backward
kernel atomics) against a naive count from the ladder steps, their accumulation and reset; the normalised TableMuon
update against a hand-written reference (count1, count05, rowrms); zero rows; visitnorm=None bit-identical to the
TableMuon of f4acf35e."""
import pytest
import torch

from spiky.lutorch_ex import FusedLadderLUT, LadderLUT, LUTSpec, TableMuon
from spiky.lutorch_ex.cartridges import _fused_ladder_cuda as fl
from spiky.lutorch_ex.cartridges import _ladder_math as lm
from spiky.lutorch_ex.optim import newton_schulz5
from spiky.lutorch_ex.tests._ref_table_muon_f4acf35e import RefTableMuon
from spiky.lutorch_ex.tests._requires_extension import require_cuda, require_extension

SPEC = dict(h_in=2, h_out=2, tph=3, nap=4, d_in=6, d_out=8, anchor_mode="single")
K = 1 << SPEC["nap"]


def _cart(cls=LadderLUT, dev="cpu", *, seed=3, spec=SPEC, **kw):
    c = cls(LUTSpec(**spec), seed=seed, weight_init_std=0.5, **kw).to(dev)
    if c.table_affine:
        with torch.no_grad():
            c.aff_mult.uniform_(0.5, 1.5)
    return c


def _x(B=64, dev="cpu", seed=0, spec=SPEC):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, spec["h_in"], spec["d_in"], generator=g).to(dev)


def _fused():
    require_cuda()
    require_extension(fl.EXT.get() is not None, fl.EXT.name)


@torch.no_grad()
def _naive_counts(c, x, keep=None):
    """Per (table, cell): the (sample, step) terms with a non-zero gradient weight (shifted weight x dropout keep)."""
    u = c.margins(x.float())
    cells, w = lm.ladder_steps(u)
    if c.shift is not None:
        w = lm.shift_po2(w, *c.shift)
    if keep is not None:
        w = w * keep.unsqueeze(-1)
    G, tph = u.shape[1], u.shape[2]
    base = (torch.arange(G * tph, device=u.device) * K).view(1, G, tph, 1)
    return torch.bincount((cells + base)[w != 0], minlength=G * tph * K).view(G, tph, K).to(torch.int32)


def _fwd_bwd(c, x, seed=0):
    c.train()
    torch.manual_seed(seed)
    (c(x) * torch.randn(x.shape[0], SPEC["h_out"], SPEC["d_out"], device=x.device)).sum().backward()


OPTS = [dict(), dict(table_affine=True), dict(step_shift_levels=3), dict(prune_tau=0.2), dict(prune_frac=0.3),
        dict(table_quant="int8", table_affine=True)]


@pytest.mark.parametrize("opts", OPTS, ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items()) or "plain")
def test_reference_counts_match_naive(opts):
    c = _cart(**opts)
    c.track_visits = True
    x = _x()
    _fwd_bwd(c, x)
    got = c.take_visit_counts()
    ref = _naive_counts(c, x)
    assert got.dtype == torch.int32 and got.shape == (SPEC["h_in"], SPEC["tph"], K)
    assert torch.equal(got, ref)
    assert (got[..., 0] == 0).all() and got.sum() > 0
    assert (c.take_visit_counts() == 0).all()                    # reset


def test_counts_are_the_rows_with_gradient():
    """Without a regulariser, a row has a non-zero table gradient iff it was visited."""
    c = _cart()
    c.track_visits = True
    _fwd_bwd(c, _x(B=16))
    n = c.take_visit_counts()
    rowg = c.weights.grad.abs().amax(-1) > 0
    assert torch.equal(rowg, n > 0)
    assert (n == 0).any()                                        # a small batch leaves cells unvisited


def test_counts_accumulate_and_only_with_grad():
    c = _cart()
    x1, x2 = _x(seed=1), _x(seed=2)
    _fwd_bwd(c, x1)                                              # not tracking: nothing counted
    c.track_visits = True
    assert (c.take_visit_counts() == 0).all()
    _fwd_bwd(c, x1)
    _fwd_bwd(c, x2, seed=1)
    with torch.no_grad():
        c(x1)                                                    # no grad: not counted
    c.eval()
    with torch.no_grad():
        c(x2)
    assert torch.equal(c.take_visit_counts(), _naive_counts(c, x1) + _naive_counts(c, x2))


def test_reference_counts_with_dropout():
    c = _cart(table_dropout_rate=0.4)
    c.track_visits = True
    x = _x()
    c.train()
    torch.manual_seed(5)
    keep = (torch.rand(x.shape[0], SPEC["h_in"], SPEC["tph"]) < 0.6).float()
    torch.manual_seed(5)
    c(x).sum().backward()
    assert torch.equal(c.take_visit_counts(), _naive_counts(c, x, keep))


@pytest.mark.parametrize("opts", OPTS + [dict(table_dropout_rate=0.4)],
                         ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items()) or "plain")
@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode,chunks", [(3, 0), (3, 3), (2, 1), (2, 2)])
def test_fused_counts_match_reference(opts, wdt, mode, chunks):
    _fused()
    r = _cart(**opts).cuda()
    f = _cart(FusedLadderLUT, "cuda", knobs=fl.LadderKnobs(bwd_mode=mode, bwd_chunks=chunks), **opts)
    f.load_state_dict(r.state_dict())
    if wdt != torch.float32:
        r.weights.data = r.weights.data.to(wdt)
        f.weights.data = f.weights.data.to(wdt)
    r.track_visits = f.track_visits = True
    x = _x(B=300, dev="cuda")
    _fwd_bwd(r, x)
    _fwd_bwd(f, x)
    _fwd_bwd(r, x * 0.7, seed=1)                                 # two micro-batches
    _fwd_bwd(f, x * 0.7, seed=1)
    cr, cf = r.take_visit_counts(), f.take_visit_counts()
    assert cf.sum() > 0
    assert torch.equal(cf, cr)


def test_fused_counts_champion_shape():
    """The champion's shape (global single probes, nap 10, 64 tables per group, d_out 48), fused vs naive."""
    _fused()
    spec = dict(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
    f = _cart(FusedLadderLUT, "cuda", spec=spec, probe_scope="global", table_affine=True, table_dropout_rate=0.2)
    f.track_visits = True
    x = _x(B=2048, dev="cuda", spec=spec)
    f.train()
    torch.manual_seed(0)
    y = f(x)
    torch.manual_seed(0)
    keep = (torch.rand(x.shape[0], 8, 64, device="cuda") < 0.8).float()
    y.sum().backward()
    n = f.take_visit_counts()
    ref = _naive_counts_spec(f, x, keep, 1 << spec["nap"])
    assert torch.equal(n, ref)


@torch.no_grad()
def _naive_counts_spec(c, x, keep, Kc):
    u = c.margins(x.float())
    cells, w = lm.ladder_steps(u)
    w = w * keep.unsqueeze(-1)
    G, tph = u.shape[1], u.shape[2]
    base = (torch.arange(G * tph, device=u.device) * Kc).view(1, G, tph, 1)
    return torch.bincount((cells + base)[w != 0], minlength=G * tph * Kc).view(G, tph, Kc).to(torch.int32)


# -- the normalised update ---------------------------------------------------------------------------------------------

def _ref_update(W0, grads, counts, vn, lr, mu=0.95, beta=0.95, eps=1e-30):
    """Hand-written: zero cell 0, row-normalise, Nesterov, per-table NS, p -= lr * sqrt(K/d) * O."""
    W = W0.clone()
    n, Kc, d = W.shape
    buf = torch.zeros_like(W)
    v = torch.zeros(n, Kc)
    s = max(1.0, Kc / d) ** 0.5
    for t, (g, c) in enumerate(zip(grads, counts), start=1):
        g = g.clone()
        g[:, 0] = 0
        if vn == "count1":
            g = g / c.clamp_min(1).float().unsqueeze(-1)
        elif vn == "count05":
            g = g / c.clamp_min(1).float().sqrt().unsqueeze(-1)
        elif vn == "rowrms":
            v = beta * v + (1 - beta) * (g ** 2).mean(-1)
            g = g / (v / (1 - beta ** t) + eps).sqrt().unsqueeze(-1)
        buf = mu * buf + (1 - mu) * g
        u = (1 - mu) * g + mu * buf
        for i in range(n):
            W[i] = W[i] - newton_schulz5(u[i]).float() * (lr * s)
    return W


@pytest.mark.parametrize("vn", ["count1", "count05", "rowrms"])
def test_visitnorm_matches_reference(vn):
    c = _cart(table_affine=True)
    W0 = c.table_matrix_view().matrices().detach().clone()
    opt = TableMuon.for_cartridges([c], lr=0.01, visitnorm=vn)
    assert c.track_visits == (vn != "rowrms")
    c.track_visits = True                                         # (rowrms needs no counts; record them for the check)
    grads, counts = [], []
    for k in range(3):
        opt.zero_grad(set_to_none=True)
        x = _x(B=24, seed=k)
        _fwd_bwd(c, x, seed=k)
        _fwd_bwd(c, 0.5 * x, seed=k + 10)                        # two micro-batches per step
        grads.append(c.table_matrix_view().grad_matrices().clone())
        if vn == "rowrms":
            counts.append(c.take_visit_counts().reshape(-1, K))
        else:
            counts.append(c._visit_counts.clone().reshape(-1, K))   # what the step will take
        opt.step()
        assert (c._visit_counts == 0).all() or vn == "rowrms"    # taken and reset by the step
    ref = _ref_update(W0, grads, counts, vn, 0.01)
    got = c.table_matrix_view().matrices()
    err = (got - ref).abs().max().item()
    upd = (ref - W0).abs().max().item()
    assert err <= 1e-2 * upd, (err, upd)
    assert counts[0].max() > 1                                   # the normalisation did something


@pytest.mark.parametrize("vn", ["count1", "count05", "rowrms"])
def test_visitnorm_changes_row_weighting_not_scale(vn):
    """Scaling every row by its own visit count is undone by count1: a gradient that is n_c x a fixed row pattern gives
    the same update as the pattern itself without normalisation; and zero rows stay exactly zero."""
    torch.manual_seed(0)
    n, Kc, d = 4, 32, 8
    base = torch.randn(n, Kc, d)
    cnt = torch.randint(0, 50, (n, Kc), dtype=torch.int32)
    cnt[:, 5:9] = 0
    base[:, 5:9] = 0                                             # unvisited rows: no gradient
    base[2] = 0                                                  # a table with no gradient

    class Src:
        track_visits = False

        def take_visit_counts(self):
            return cnt.clone()

    p = torch.nn.Parameter(torch.zeros(n, Kc, d))
    p.grad = base * (cnt.clamp_min(1).float().unsqueeze(-1) if vn == "count1" else 1.0)
    opt = TableMuon([p], lr=1.0, scale=1.0, momentum=0.0, nesterov=False, visitnorm=vn)
    src = Src()
    opt.set_visit_source(p, src)
    assert src.track_visits
    opt.step()
    O = -p.detach()
    assert (O[:, 0] == 0).all() and (O[:, 5:9] == 0).all() and (O[2] == 0).all()
    if vn == "count1":
        O2 = newton_schulz5(base.clone().index_fill_(1, torch.tensor([0]), 0.0)).float()
        assert (O - O2).abs().max() <= 2e-2, (O - O2).abs().max()
    sv = torch.linalg.svdvals(O[[0, 1, 3]])
    assert sv.min() > 0.5 and sv.max() < 1.35


def test_visitnorm_unvisited_rows_keep_their_gradient():
    """n_c = 0 divides by 1: a regulariser-only row keeps its (unscaled) gradient."""
    p = torch.nn.Parameter(torch.zeros(1, 8, 4))
    g = torch.zeros(1, 8, 4)
    g[0, 3] = 1.0                                                # visited 4 times
    g[0, 5] = 0.25                                               # not visited, regulariser gradient
    p.grad = g

    class Src:
        def take_visit_counts(self):
            c = torch.zeros(1, 8, dtype=torch.int32)
            c[0, 3] = 4
            return c

    opt = TableMuon([p], lr=1.0, momentum=0.0, nesterov=False, visitnorm="count1")
    seen = {}
    opt._record = lambda p_, g_, u, o, upd: seen.setdefault("g", g_.clone())
    opt.set_visit_source(p, Src())
    opt.step()
    assert seen["g"][0, 3, 0] == 0.25 and seen["g"][0, 5, 0] == 0.25


def test_visitnorm_validation():
    p = torch.nn.Parameter(torch.zeros(2, 8, 4))
    with pytest.raises(ValueError):
        TableMuon([p], visitnorm="count2")
    opt = TableMuon([p], visitnorm="count1")
    p.grad = torch.ones_like(p)
    with pytest.raises(RuntimeError, match="visit source"):
        opt.step()


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("wdt", [torch.float32, torch.bfloat16])
def test_visitnorm_off_bit_identical_to_f4acf35e(dev, wdt):
    """visitnorm=None (default) and the f4acf35e TableMuon give bit-identical parameters and momentum (5 steps)."""
    if dev == "cuda":
        _fused()
    cls = FusedLadderLUT if dev == "cuda" else LadderLUT
    a = _cart(cls, dev, table_affine=True)
    b = _cart(cls, dev, table_affine=True)
    b.load_state_dict(a.state_dict())
    if wdt != torch.float32:
        a.weights.data = a.weights.data.to(wdt)
        b.weights.data = b.weights.data.to(wdt)
    oa = TableMuon.for_cartridges([a], lr=0.02)
    ob = RefTableMuon([b.table_matrix_view().param], lr=0.02)
    assert not a.track_visits
    for k in range(5):                                           # the same gradient (fused atomics are not bitwise)
        oa.zero_grad(set_to_none=True)
        _fwd_bwd(a, _x(dev=dev, seed=k), seed=k)
        b.weights.grad = a.weights.grad.clone()
        oa.step()
        ob.step()
        assert torch.equal(a.weights, b.weights)
        assert torch.equal(oa.state[a.weights]["momentum_buffer"], ob.state[b.weights]["momentum_buffer"])
    assert a._visit_counts is None                               # nothing was counted
