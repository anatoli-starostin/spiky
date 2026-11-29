"""probe_thr tests (GPU): t=0 == control exactly; t gets gradient; one probe's t shifts only that probe. PYTHONPATH must put the spiky/lutorch_ex checkout first."""
import json, os, torch
from spiky.lutorch_ex import ConfidenceLUT
from noproj_geometry import make_spec, make_proj
from probe_thr import ProbeThrConfidenceLUT

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "lutorch_ex_conf_n1_16k_1125", "config.json")))
KW = dict(read_top_n=1, beta_init=2.0, gamma_init=1.0, seed=1000, weight_init_std=CFG["lut_init_weights_noise"], table_dropout_rate=0.2)


def _pair():
    spec = make_spec(CFG, True, "single")
    ctrl = ConfidenceLUT(spec, **KW).cuda(); new = ProbeThrConfidenceLUT(spec, **KW).cuda()
    new.load_state_dict(ctrl.state_dict(), strict=False)
    for m in (ctrl, new): m.eval()
    return ctrl, new


def test_zero_equals_control_and_shape():
    ctrl, new = _pair()
    assert new.probe_thr.shape == (8 * 64 * 8,) and new.probe_thr.ndim == 1 and bool((new.probe_thr == 0).all())
    x = torch.randn(64, 1, 384, device="cuda")
    assert torch.equal(ctrl(x), new(x))


def test_gradient():   # through the full ProjectionMHL with nonzero decompress (zero-init decompress gives no input gradient)
    spec = make_spec(CFG, True, "single")
    p = make_proj(ProbeThrConfidenceLUT(spec, **KW), 384, True).float().cuda().train()
    with torch.no_grad(): p.decompress.weight.normal_(0, 0.05)
    p(torch.randn(64, 384, device="cuda")).square().sum().backward()
    g = p.cartridge.probe_thr.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 and (g != 0).float().mean() > 0.5


def test_single_probe_shift():
    ctrl, new = _pair()
    G, tph, nap = 8, 64, 8
    x = torch.randn(32, 1, 384, device="cuda")
    _, u0, c0, *_ = new._addresses(x)
    g, t, j = 3, 17, 5
    with torch.no_grad(): new.probe_thr.view(G, tph, nap)[g, t, j] = 0.7
    _, u1, c1, *_ = new._addresses(x)
    d = (u1 - u0)
    mask = torch.zeros_like(d, dtype=torch.bool); mask[:, g, t, j] = True
    assert torch.allclose(d[mask], torch.full_like(d[mask], 0.7), atol=1e-6) and bool((d[~mask] == 0).all())
    ch = (c1 != c0); assert not bool(ch[:, :g].any() | ch[:, g + 1:].any()); assert not bool(ch[:, g, :t].any() | ch[:, g, t + 1:].any())
    flipped = ((u0[:, g, t, j] > 0) != (u1[:, g, t, j] > 0)); assert bool(flipped.any()) and bool((ch[:, g, t] == flipped).all())


if __name__ == "__main__":
    test_zero_equals_control_and_shape(); test_gradient(); test_single_probe_shift(); print("OK")
