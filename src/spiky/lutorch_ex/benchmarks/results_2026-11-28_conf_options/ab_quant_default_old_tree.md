NVIDIA GeForce RTX 5090 (sm_120), torch 2.9.1+cu130, CUDA 13.0, driver 595.99.02, commit ff089063d2

| geometry | cartridge | dtype | status | eval wall ms | eval GPU ms | eval peak MiB | train wall ms | train GPU ms | train peak MiB | train fwd ms | train bwd ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion | QuantisedConfidenceLUT n=2 | float32 | ok | 2.579 | 2.529 | 265.0 | 12.503 | 12.566 | 1143.0 | 3.058 | 9.445 |
| champion | FusedQuantisedConfidenceLUT n=1 | float32 | ok | 0.338 | 0.326 | 24.0 | 1.475 | 1.424 | 128.4 | 0.393 | 1.086 |
| champion | FusedQuantisedConfidenceLUT n=2 | float32 | ok | 0.563 | 0.549 | 24.0 | 2.499 | 2.447 | 128.4 | 0.604 | 1.896 |
| champion | DeployedQuantisedConfidenceLUT | float32 | ok | 0.338 | 0.330 | 24.0 | - | - | - | - | - |
| champion | DeployedQuantisedConfidenceLUT n=1 | float32 | ok | 0.243 | 0.235 | 24.0 | - | - | - | - | - |
| large | QuantisedConfidenceLUT n=2 | float32 | ok | 9.974 | 9.894 | 916.0 | 49.227 | 49.991 | 4269.4 | 11.542 | 37.685 |
| large | FusedQuantisedConfidenceLUT n=1 | float32 | ok | 1.210 | 1.190 | 96.0 | 5.302 | 5.218 | 369.5 | 1.372 | 3.922 |
| large | FusedQuantisedConfidenceLUT n=2 | float32 | ok | 2.047 | 2.093 | 96.0 | 9.061 | 8.966 | 369.5 | 2.190 | 6.871 |
| large | DeployedQuantisedConfidenceLUT | float32 | ok | 1.275 | 1.290 | 96.0 | - | - | - | - | - |
| large | DeployedQuantisedConfidenceLUT n=1 | float32 | ok | 0.907 | 0.899 | 96.0 | - | - | - | - | - |
