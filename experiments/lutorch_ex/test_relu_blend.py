"""relu_blend tests (GPU): shapes, anchors identical to the control ConfidenceLUT for the same seed, relu-gather maths, gradient flows,
param count. PYTHONPATH must put the spiky/lutorch_ex checkout first."""
import json, os, torch
from spiky.lutorch_ex import ConfidenceLUT
from noproj_geometry import make_spec, make_proj
from relu_blend import ReluBlend

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "lutorch_ex_conf_n1_16k_1125", "config.json")))
KW = dict(read_top_n=1, beta_init=2.0, gamma_init=1.0, seed=1000, weight_init_std=CFG["lut_init_weights_noise"], table_dropout_rate=0.2)


def test_anchors_identical_to_control_and_shapes():
    spec = make_spec(CFG, True, "single")
    ctrl = ConfidenceLUT(spec, **KW); rb = ReluBlend(spec, seed=1000)
    assert torch.equal(ctrl.anchor_a, rb.anchor_a) and rb.anchor_a.shape == (8, 64, 8)
    assert rb.proj_weight.shape == (8, 512, 48) and rb.proj_bias.shape == (8 * 48,) and rb.proj_bias.ndim == 1
    assert sum(p.numel() for p in rb.parameters()) == 8 * 512 * 48 + 8 * 48 == 196992
    assert (rb.proj_weight.abs() <= 1 / 512 ** 0.5).all() and rb.proj_weight.std() > 0.5 / 512 ** 0.5 / 1.8
    x = torch.randn(10, 1, 384)
    assert rb(x).shape == (10, 8, 48)


def test_maths():
    spec = make_spec(CFG, True, "single")
    rb = ReluBlend(spec, seed=1000).cuda()
    x = torch.randn(5, 1, 384, device="cuda")
    y = rb(x)
    g = 3
    v = torch.relu(x[:, 0, rb.anchor_a[g].reshape(-1)])
    ref = v @ rb.proj_weight[g] + rb.proj_bias.reshape(8, 48)[g]
    assert torch.allclose(y[:, g], ref, atol=1e-5)


def test_gradient_through_projection():
    spec = make_spec(CFG, True, "single")
    p = make_proj(ReluBlend(spec, seed=1000), 384, True).float().cuda().train()
    with torch.no_grad(): p.decompress.weight.normal_(0, 0.05)
    x = torch.randn(64, 384, device="cuda", requires_grad=True)
    p(x).square().sum().backward()
    for q in (p.cartridge.proj_weight, p.cartridge.proj_bias, x):
        assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0


if __name__ == "__main__":
    test_anchors_identical_to_control_and_shapes(); test_maths(); test_gradient_through_projection(); print("OK")
