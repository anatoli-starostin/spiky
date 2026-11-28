NVIDIA GeForce RTX 5090 (sm_120), torch 2.9.1+cu130, CUDA 13.0, driver 595.99.02, commit ff089063d2

| geometry | cartridge | dtype | status | eval wall ms | eval GPU ms | eval peak MiB | train wall ms | train GPU ms | train peak MiB | train fwd ms | train bwd ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion | FusedConfidenceLUT n=1 | float32 | ok | 0.291 | 0.278 | 24.0 | 1.503 | 1.451 | 96.4 | 0.333 | 1.169 |
| champion | FusedConfidenceLUT n=2 | float32 | ok | 0.507 | 0.489 | 24.0 | 2.369 | 2.320 | 96.4 | 0.558 | 1.810 |
| large | FusedConfidenceLUT n=1 | float32 | ok | 1.061 | 1.048 | 96.0 | 5.585 | 5.496 | 241.5 | 1.152 | 4.434 |
| large | FusedConfidenceLUT n=2 | float32 | ok | 1.905 | 1.943 | 96.0 | 9.104 | 8.929 | 241.5 | 2.041 | 7.061 |
