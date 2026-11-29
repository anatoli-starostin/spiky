# lutorch_ex_noproj_probe_bias_16k — no-projection control + trainable per-layer probe bias

Fork of the no-projection control `lutorch_ex_conf_n1_single_noproj_16k` (val 1.1724 at 16000; see
`../lutorch_ex_conf_score_noproj_16k`, base score = abs margins + sigmoid gate). Everything identical (seed 1, 16000 steps from scratch,
16K schedule, lr 3e-4, warm-up 10%, eval every 500, cell-TV lambda 10, dropout 0.2, h_in=1/h_out=8/tph64/nap8/d_in384/d_out48,
anchor_mode="single"), reference class `ConfidenceLUT` read_top_n=1 (`CART=conf_n1`), plus:

**What was built** (`probe_bias.py`, `PROBE_BIAS=1` in `train_multi.py`): in each of the 6 blocks a trainable vector `b in R^384`
(`nn.Parameter`, fp32, **zeros** init, 2304 new params total) is added to the FFN input after the pre-FFN norm: the cartridge sees `u = h + b`.
Added outside the cartridge, so no kernel/library change.

**What the probes read**: with no input projection and `anchor_mode="single"` each probe (address bit) reads ONE raw coordinate `a` of the 384-d
stream: bit = [h[a] > 0], margin |h[a]|. With `b`: bit = [h[a] + b[a] > 0], margin |h[a] + b[a]|, i.e. a learnable threshold `-b[a]`.
Caveat: `b` is per input *coordinate*, not per probe: a layer has 8 x 64 x 8 = 4096 probes drawing coordinates from 384, so each `b[j]` is shared by
the ~10.7 probes reading coordinate j (each probe has exactly one trainable scalar threshold, shared with the other probes on that coordinate).
Optimiser: same lr/schedule as everything else, no weight decay (the control already exempts 1-D params), included in grad clipping.
Logged per eval (W&B `probe_bias/L{i}/mean_abs|max_abs`, and `metrics.csv` columns `probe_bias_L{i}_mean_abs|max_abs`).

Tests: `test_probe_bias.py` (b=0 output identical to control `ProjectionMHL`; b gets gradient; b != 0 changes output). `run_all.sh` = smoke + 16K + checkpoint upload.
