# Generalised confidence score: the planned 16K runs (configs only, not yet run)

Each `<run>.json` is `../lutorch_ex_conf_n1_sumabs_16k/config.json` (the gate-ablation setup: 16,000 steps, n = 1, seed 1,
same schedule) with the four score keys set explicitly:
`lut_conf_margin_fn`, `lut_conf_margin_norm`, `lut_conf_score_gate`, `lut_conf_gate_bits` (see `../conf_score_cfg.py`).
The legacy `lut_conf_score` key of the sumabs run still works (alias of `lut_conf_score_gate`); `sum_abs_margins.json` here is
the same run spelled with the new keys.

| run | margin_fn | margin_norm | score_gate | gate_bits |
|---|---|---|---|---|
| base | abs | none | sigmoid | all |
| sum_abs_margins | abs | none | none | - |
| relu_gate | relu | none | sigmoid | all |
| relu_gate_positive | relu | none | sigmoid | positive |
| relu_nogate | relu | none | none | - |
| relu_popcount_gate | relu | popcount | sigmoid | all |
| relu2_gate | relu2 | none | sigmoid | all |
| silu_gate | silu | none | sigmoid | all |
| gelu_gate | gelu | none | sigmoid | all |

Launch: like `../lutorch_ex_conf_n1_sumabs_16k/run.sh` (copy it; it hard-codes `CART=conf_n1`, the reference class) with
`ABL47_CONFIG=<this folder>/<run>.json`; `CART=fconf_n1` selects the fused kernels (same maths, faster).
