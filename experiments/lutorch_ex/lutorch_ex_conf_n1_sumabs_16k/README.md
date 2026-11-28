# lutorch_ex_conf_n1_sumabs_16k — ConfidenceLUT n=1, score = Σ|margins| (no sigmoid part)

Identical to `../lutorch_ex_conf_n1_16k_1125` (geometry, seed 1, data, schedule 16K cosine, optimizer, init, dropout 0.2, read_tau, eval every 500) except the per-table confidence score:
`s = Σ_i m_i` (m = |d|) instead of `(Σ_i m_i)·exp(γ·Σ_i logσ(β m_i))`. Flag: `lut_conf_score: "sum_abs_margins"` in `config.json` -> `ConfidenceLUT(score_mode="sum_abs_margins")`; default `"learned_margin"` is bit-identical to before. No `confidence_log_beta/gamma` tensors exist in this mode (-12 params: 68,237,580 -> 68,237,568).

Launch: `run.sh OUT_DIR` (same import overlay as the base run). Checkpoint: s3://deepspike-data/anatoly/lutorch_ex/lutorch_ex_conf_n1_sumabs_16k/ckpt.pt. wandb: project Spiky, group lutorch_ex, entity anatoli-starostin-relocation.

RESULTS_PLACEHOLDER
