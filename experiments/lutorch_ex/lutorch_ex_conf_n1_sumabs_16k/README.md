# lutorch_ex_conf_n1_sumabs_16k — ConfidenceLUT n=1, score = Σ|margins| (no sigmoid part)

Identical to `../lutorch_ex_conf_n1_16k_1125` (geometry, seed 1, data, schedule 16K cosine, optimizer, init, dropout 0.2, read_tau, eval every 500) except the per-table confidence score:
`s = Σ_i m_i` (m = |d|) instead of `(Σ_i m_i)·exp(γ·Σ_i logσ(β m_i))`. Flag: `lut_conf_score: "sum_abs_margins"` in `config.json` -> `ConfidenceLUT(score_mode="sum_abs_margins")`; default `"learned_margin"` is bit-identical to before. No `confidence_log_beta/gamma` tensors exist in this mode (-12 params: 68,237,580 -> 68,237,568).

Launch: `run.sh OUT_DIR` (same import overlay as the base run). Checkpoint: s3://deepspike-data/anatoly/lutorch_ex/lutorch_ex_conf_n1_sumabs_16k/ckpt.pt. wandb: project Spiky, group lutorch_ex, entity anatoli-starostin-relocation.

| step | 2000 | 4000 | 8000 | 12000 | 16000 |
|---|---|---|---|---|---|
| base (learned_margin) val bpb | 1.5093 | 1.3190 | 1.2180 | 1.1725 | 1.1522 |
| **sum_abs_margins** val bpb | 1.5321 | 1.3570 | 1.2514 | 1.2042 | **1.1834** |

Final val bpb 1.1834 (+0.031 vs base). Params 68,237,568 (base 68,237,580). ~150-165 ms/step on RTX 5090 (0.737 h total; peak 7.63 GB). Smoke (20 steps): flag-off loss identical to pre-patch (step 20 loss 8.8540, bpb 2.7046); flag-on 8.7946 / 2.6864. Unit test: `test_sum_abs_margins_score` in src/spiky/lutorch_ex/tests/test_confidence.py.
Files: metrics.csv, summary.json, train.log. W&B run name: lutorch_ex_conf_n1_sumabs_16k.
