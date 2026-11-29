# no-projection control, no decompression, one head with full-width cells (ds-h100-anatoly)
Configs `nodec_{t64,t128,t256}.json` = the control config (`control_ref.json`) with only exp_name, lut_n_heads = 1, lut_inner_out_dim = 384, lut_tables_per_head (64/128/256), lut_n_anchor_pairs = 8 changed.
Code: `train_multi.py` env `NO_DECOMPRESS=1` (with NO_INPUT_PROJ=1 ANCHOR_MODE=single) -> `noproj_geometry.DirectCartridge` (LUTSpec h_in=1,h_out=1,d_in=384,d_out=384; no Linear around the cartridge; ProjectionMHL refuses both switches off).
Run: `chain.py` (restartable chain of the 3 runs, `CART=fconf_n1`, env in `env.sh`, parity check `parity.sh`). Scripts hardcode the h100 worker's paths.
Init / no-op: the control zero-inits decompress. Here the cell tables keep the library default init N(0, 0.001^2) (identical to the control's table init), so each block starts as a near-no-op (cartridge output ~1e-3 scale) instead of an exact zero.
Results: deepspike-ml branch experiment/noproj-nodec, research/tally_transformer/results/series_nodec_16k/.
