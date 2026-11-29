# lutorch_ex_noproj_probe_thr_16k — no-projection control + ONE trainable threshold PER PROBE

Follow-up to `../lutorch_ex_noproj_probe_bias_16k` (per-coordinate bias: val 1.1787 vs control 1.1724). Same geometry/recipe/seed
(no-projection h_in=1/h_out=8/tph64/nap8/d_in384, anchor_mode="single", reference `ConfidenceLUT` read_top_n=1 = `CART=conf_n1`,
abs margins + sigmoid gate, 16000 steps, seed 1, lr 3e-4, eval every 500), plus:

**What was built** (`probe_thr.py`, `PROBE_THR=1` in `train_multi.py`): the cartridge input stays the 384-d vector (the cartridge API
takes only that), so the threshold lives INSIDE the reference class: `ProbeThrConfidenceLUT(ConfidenceLUT)` overrides `_addresses`
(copy of `ManifestoLUT._addresses`, one added line): `u_p = h[a_p] + t_p`, then bit = [u_p > 0], margin |u_p|, score/gate unchanged.
`t` = flat fp32 `nn.Parameter` of 8x64x8 = 4096 per layer (one scalar per probe), ZERO init -> +4096/layer, +24,576 total.
Library and kernels untouched. 1-D -> no weight decay (same rule as the control's 1-D params), same lr, in `clip_grad_norm_`.
Logged each eval: W&B `probe_thr/L{i}/mean_abs|max_abs`, `metrics.csv` columns `probe_thr_L{i}_mean_abs|max_abs`.

Tests (`../test_probe_thr.py`): t=0 output bitwise equal to the control `ConfidenceLUT`; t gets gradient (decompress set nonzero);
setting one probe's t shifts only that probe's u (and only that table's cell).
`run_all.sh` = 20-step smoke with live W&B API check (probe_thr history key + tag + group; smoke run deleted) -> 16K run -> ckpt upload + size check.
