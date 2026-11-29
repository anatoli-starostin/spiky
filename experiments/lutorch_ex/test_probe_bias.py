"""probe_bias tests (GPU): b=0 == control output exactly; b receives gradient; b != 0 moves the probes. Run with the lutorch_ex overlay on PYTHONPATH."""
import json, os, torch
from spiky.lutorch_ex import ConfidenceLUT
from noproj_geometry import make_spec, make_proj
from probe_bias import ProbeBiasFFN, probe_bias_stats

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "lutorch_ex_conf_n1_16k_1125", "config.json")))


def _proj(seed=1000):
    cart = ConfidenceLUT(make_spec(CFG, True, "single"), read_top_n=1, beta_init=2.0, gamma_init=1.0, seed=seed,
                         weight_init_std=CFG["lut_init_weights_noise"], table_dropout_rate=0.2)
    return make_proj(cart, 384, True).float().cuda()


def _pair():
    torch.manual_seed(0); ctrl = _proj()
    torch.manual_seed(0); new = ProbeBiasFFN(_proj(), 384).cuda()
    new.proj.load_state_dict(ctrl.state_dict())
    for m in (ctrl, new): m.eval()
    return ctrl, new


def test_zero_bias_equals_control():
    ctrl, new = _pair()
    assert new.probe_bias.shape == (384,) and bool((new.probe_bias == 0).all()) and new.probe_bias.dtype == torch.float32
    x = torch.randn(64, 384, device="cuda")
    assert torch.equal(ctrl(x), new(x))


def test_bias_gets_gradient_and_moves_probes():
    ctrl, new = _pair()
    x = torch.randn(64, 384, device="cuda")
    with torch.no_grad(): new.proj.decompress.weight.normal_(0, 0.05); ctrl.decompress.weight.copy_(new.proj.decompress.weight)   # decompress is zero-init (no input gradient at step 0)
    new(x).square().sum().backward()
    g = new.probe_bias.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    with torch.no_grad(): new.probe_bias.copy_(torch.randn(384, device="cuda"))
    assert not torch.equal(ctrl(x), new(x))


def test_stats():
    class B: pass
    m = type("M", (), {})(); b = B(); b.ffn = ProbeBiasFFN(None, 384) if False else torch.nn.Module()
    b.ffn.probe_bias = torch.nn.Parameter(torch.tensor([0., -2., 1.])); m.blocks = [b]
    s = probe_bias_stats(m); assert s["probe_bias/L0/max_abs"] == 2.0 and abs(s["probe_bias/L0/mean_abs"] - 1.0) < 1e-6


if __name__ == "__main__":
    test_zero_bias_equals_control(); test_bias_gets_gradient_and_moves_probes(); test_stats(); print("OK")
