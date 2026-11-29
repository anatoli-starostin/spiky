"""The ConfidenceLUT score options as training-config keys (read by train_multi.py).

    lut_conf_margin_fn    "abs" (default) | "relu" | "relu2" | "silu" | "gelu" | "square" (u^2; its gate sees u^2)
    lut_conf_margin_norm  "none" (default) | "popcount" | "nap"
    lut_conf_score_gate   "sigmoid" (default) | "none"
    lut_conf_gate_bits    "all" (default) | "positive"      (only with lut_conf_score_gate = "sigmoid")

A key that is absent (or null) is not passed, so the library default applies and a config written before the options
existed runs the default score. The legacy flag ``lut_conf_score`` of experiment/conf-sumabs-16k keeps working as an alias:
"learned_margin" = lut_conf_score_gate "sigmoid", "sum_abs_margins" = lut_conf_score_gate "none" (margin_fn abs); giving
it together with a conflicting lut_conf_score_gate raises. beta / gamma initial values (lut_learned_margin_beta_init /
_gamma_init) are passed only with the sigmoid gate: with score_gate "none" the library rejects them.
"""

_KEYS = {"margin_fn": "lut_conf_margin_fn", "margin_norm": "lut_conf_margin_norm", "score_gate": "lut_conf_score_gate",
         "gate_bits": "lut_conf_gate_bits"}
_LEGACY = {"learned_margin": "sigmoid", "sum_abs_margins": "none"}


def conf_score_kwargs(cfg) -> dict:
    """Constructor kwargs (margin_fn, margin_norm, score_gate, gate_bits) of the confidence cartridges for a config dict,
    plus ``beta_init`` / ``gamma_init`` when the gate is on."""
    kw = {k: cfg[key] for k, key in _KEYS.items() if cfg.get(key) is not None}
    legacy = cfg.get("lut_conf_score")
    if legacy is not None:
        if legacy not in _LEGACY:
            raise ValueError(f"lut_conf_score must be one of {list(_LEGACY)}, got {legacy!r}")
        if kw.get("score_gate", _LEGACY[legacy]) != _LEGACY[legacy]:
            raise ValueError(f"lut_conf_score={legacy!r} conflicts with lut_conf_score_gate={kw['score_gate']!r}")
        kw["score_gate"] = _LEGACY[legacy]
    if kw.get("score_gate", "sigmoid") == "sigmoid":
        kw["beta_init"] = cfg["lut_learned_margin_beta_init"]
        kw["gamma_init"] = cfg["lut_learned_margin_gamma_init"]
    return kw
