RTX 5090 (sm_120), torch 2.9.1+cu130, 2026-11-28. `opt_*` = FusedConfidenceLUT, `optq_*` = FusedQuantisedConfidenceLUT, every option
combination (`benchmarks/bench_confidence_options.py`: train = h8, d 48, tph 64, nap 8, single anchors, B = 32768 (`train8k`: 8192);
`mlp` = one head, tph = d_in = d_out = 384, nap = 1, B = 8192; the quantised rows use pairs anchors). `ab_*` = bench_snapshot
(champion, large; float32) of the default configuration, old tree (origin/main ff089063) vs this branch, run back to back on
the same card: no regression (|diff| <= 0.3 %). Compare with `../results_2026-10-15/rtx5090.md`.
