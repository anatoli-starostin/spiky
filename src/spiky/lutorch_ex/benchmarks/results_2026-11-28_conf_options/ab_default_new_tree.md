NVIDIA GeForce RTX 5090 (sm_120), torch 2.9.1+cu130, CUDA 13.0, driver 595.99.02, commit ff089063d2 + uncommitted

| geometry | cartridge | dtype | status | eval wall ms | eval GPU ms | eval peak MiB | train wall ms | train GPU ms | train peak MiB | train fwd ms | train bwd ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion | FusedConfidenceLUT n=1 | float32 | ok | 0.291 | 0.277 | 24.0 | 1.505 | 1.458 | 96.4 | 0.333 | 1.173 |
| champion | FusedConfidenceLUT n=2 | float32 | ok | 0.507 | 0.490 | 24.0 | 2.363 | 2.319 | 96.4 | 0.557 | 1.806 |
| large | FusedConfidenceLUT n=1 | float32 | ok | 1.061 | 1.049 | 96.0 | 5.593 | 5.496 | 241.5 | 1.152 | 4.440 |
| large | FusedConfidenceLUT n=2 | float32 | ok | 1.907 | 1.935 | 96.0 | 9.098 | 8.929 | 241.5 | 2.041 | 7.059 |
