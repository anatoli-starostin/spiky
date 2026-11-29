# lutorch_ex_noproj_relu_blend_16k — no-projection control with the LUT cartridge replaced by a ReLU blend

Same recipe/seed as `../lutorch_ex_conf_n1_single_noproj_16k` (control, val 1.1724): no-projection h_in=1/h_out=8/tph64/nap8/d_in384/d_out48,
anchor_mode="single", 16000 steps, seed 1, lr 3e-4, wd 0.1 (1-D params none), eval every 500, decompress 384->384 (zero-init) kept.

**What was built** (`../relu_blend.py`, `CART=relu_blend`): per head g, the SAME 512 single anchors the control draws (`canonical_full_coverage_singles`,
seed+g; `anchor_a[8,64,8]`, asserted equal to `ConfidenceLUT.anchor_a` in tests) -> one gather [B,8,512] of raw coordinates -> `relu` (no threshold/bias/
margin/score/gate) -> einsum with W[8,512,48] + bias -> [B,8,48]. W, bias: nn.Linear default init (U(+-1/sqrt(512))). W 3-D (weight decay on), bias flat 1-D (no wd).
No tables: cell-TV = 0, no table dropout. Params/layer 196,992 (cartridge) vs the control's tables. Tests: `../test_relu_blend.py`.
Note: 512 anchors per head come from 384 coordinates, so coordinates repeat within a head (duplicate relu columns) — a property of the control's anchor draw, kept as asked.
