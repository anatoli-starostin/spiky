"""experiments/lutorch_ex/conf_score_cfg.py: the four score options as training-config keys (read by train_multi.py), and
the legacy ``lut_conf_score`` flag of experiment/conf-sumabs-16k. Skipped when the experiments folder is not around (the
library installed on its own)."""
import importlib.util
import json
import os

import pytest

from spiky.lutorch_ex import ConfidenceLUT, LUTSpec

EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "experiments", "lutorch_ex")
CFG_PY = os.path.join(EXP, "conf_score_cfg.py")
pytestmark = pytest.mark.skipif(not os.path.exists(CFG_PY), reason="experiments/lutorch_ex is not part of this install")


def _load():
    spec = importlib.util.spec_from_file_location("conf_score_cfg", CFG_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.conf_score_kwargs


BASE = {"lut_learned_margin_beta_init": 2.0, "lut_learned_margin_gamma_init": 1.0}
SPEC = LUTSpec(h_in=2, h_out=2, tph=3, nap=3, d_in=5, d_out=4)


def test_config_without_the_keys_is_the_default_score():
    kw = _load()(BASE)
    m = ConfidenceLUT(SPEC, read_top_n=1, **kw)
    assert (m.margin_fn, m.margin_norm, m.score_gate, m.gate_bits) == ("abs", "none", "sigmoid", "all")
    assert m.confidence_log_beta.exp().item() == pytest.approx(2.0)


def test_keys_are_passed_through_and_build_the_cartridge():
    kw = _load()(BASE | {"lut_conf_margin_fn": "gelu", "lut_conf_margin_norm": "popcount", "lut_conf_gate_bits": "positive"})
    m = ConfidenceLUT(SPEC, read_top_n=2, **kw)
    assert (m.margin_fn, m.margin_norm, m.score_gate, m.gate_bits) == ("gelu", "popcount", "sigmoid", "positive")


def test_gate_none_drops_beta_and_gamma_inits():
    kw = _load()(BASE | {"lut_conf_margin_fn": "relu", "lut_conf_score_gate": "none", "lut_conf_gate_bits": None})
    assert "beta_init" not in kw and "gate_bits" not in kw
    m = ConfidenceLUT(SPEC, read_top_n=1, **kw)
    assert not hasattr(m, "confidence_log_beta")


def test_legacy_lut_conf_score_flag_still_works_and_conflicts_raise():
    f = _load()
    kw = f(BASE | {"lut_conf_score": "sum_abs_margins"})
    assert kw == {"score_gate": "none"}
    assert f(BASE | {"lut_conf_score": "learned_margin"})["score_gate"] == "sigmoid"
    with pytest.raises(ValueError, match="conflicts"):
        f(BASE | {"lut_conf_score": "sum_abs_margins", "lut_conf_score_gate": "sigmoid"})
    with pytest.raises(ValueError, match="lut_conf_score"):
        f(BASE | {"lut_conf_score": "nope"})


def test_shipped_16k_configs_build_their_cartridge():
    f = _load()
    folder = os.path.join(EXP, "lutorch_ex_conf_score_16k")
    names = sorted(n for n in os.listdir(folder) if n.endswith(".json"))
    assert len(names) == 9
    for n in names:
        cfg = json.load(open(os.path.join(folder, n)))
        m = ConfidenceLUT(SPEC, read_top_n=1, **f(cfg))
        assert m.margin_fn == cfg["lut_conf_margin_fn"] and m.score_gate == cfg["lut_conf_score_gate"]
    old = json.load(open(os.path.join(EXP, "lutorch_ex_conf_n1_sumabs_16k", "config.json")))
    assert ConfidenceLUT(SPEC, read_top_n=1, **f(old)).score_mode == "sum_abs_margins"
