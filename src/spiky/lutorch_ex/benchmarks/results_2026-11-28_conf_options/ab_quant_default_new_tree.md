NVIDIA GeForce RTX 5090 (sm_120), torch 2.9.1+cu130, CUDA 13.0, driver 595.99.02, commit fe548d065d + uncommitted

| geometry | cartridge | dtype | status | eval wall ms | eval GPU ms | eval peak MiB | train wall ms | train GPU ms | train peak MiB | train fwd ms | train bwd ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion | QuantisedConfidenceLUT n=2 | float32 | ok | 2.580 | 2.532 | 265.0 | 12.518 | 12.578 | 1175.0 | 3.061 | 9.457 |
| champion | FusedQuantisedConfidenceLUT n=1 | float32 | ok | 0.331 | 0.318 | 24.0 | 1.475 | 1.418 | 128.4 | 0.389 | 1.085 |
| champion | FusedQuantisedConfidenceLUT n=2 | float32 | ok | 0.564 | 0.548 | 24.0 | 2.505 | 2.448 | 128.4 | 0.606 | 1.899 |
| champion | DeployedQuantisedConfidenceLUT | float32 | ok | 0.340 | 0.330 | 24.0 | - | - | - | - | - |
| champion | DeployedQuantisedConfidenceLUT n=1 | float32 | ok | 0.244 | 0.235 | 24.0 | - | - | - | - | - |
| large | QuantisedConfidenceLUT n=2 | float32 | ok | 9.948 | 9.911 | 916.0 | 49.439 | 50.190 | 4397.4 | 11.560 | 37.880 |
| large | FusedQuantisedConfidenceLUT n=1 | float32 | ok | 1.190 | 1.214 | 96.0 | 5.279 | 5.190 | 369.5 | 1.344 | 3.936 |
| large | FusedQuantisedConfidenceLUT n=2 | float32 | ok | 2.048 | 2.079 | 96.0 | 9.059 | 8.961 | 369.5 | 2.198 | 6.863 |
| large | DeployedQuantisedConfidenceLUT | float32 | ok | 1.279 | 1.289 | 96.0 | - | - | - | - | - |
| large | DeployedQuantisedConfidenceLUT n=1 | float32 | ok | 0.910 | 0.902 | 96.0 | - | - | - | - | - |
