FusedQuantisedConfidenceLUT geometry train {'h_in': 8, 'h_out': 8, 'tph': 64, 'nap': 8, 'd_in': 48, 'd_out': 48, 'anchor_mode': 'pairs'} B=32768, n=2, float32; train total = forward + backward, ms (median of 40); first row = the default score

| margin_fn | margin_norm | score_gate | gate_bits | eval fwd ms | train fwd ms | train bwd ms | train total ms | GPU ms | vs default |
|---|---|---|---|---|---|---|---|---|---|
| abs | none | sigmoid | all | 1.049 | 1.115 | 3.390 | 4.504 | 4.449 | 1.00x |
| abs | none | sigmoid | positive | 1.055 | 1.127 | 3.429 | 4.554 | 4.502 | 1.01x |
| abs | none | none | - | 1.020 | 1.076 | 3.170 | 4.246 | 4.189 | 0.94x |
| abs | popcount | sigmoid | all | 1.056 | 1.116 | 3.198 | 4.315 | 4.264 | 0.96x |
| abs | popcount | sigmoid | positive | 1.057 | 1.120 | 3.235 | 4.356 | 4.293 | 0.97x |
| abs | popcount | none | - | 1.022 | 1.075 | 3.183 | 4.254 | 4.205 | 0.94x |
| abs | nap | sigmoid | all | 1.055 | 1.117 | 3.196 | 4.314 | 4.254 | 0.96x |
| abs | nap | sigmoid | positive | 1.057 | 1.119 | 3.241 | 4.361 | 4.296 | 0.97x |
| abs | nap | none | - | 1.023 | 1.077 | 3.178 | 4.253 | 4.203 | 0.94x |
| relu | none | sigmoid | all | 1.053 | 1.134 | 3.344 | 4.480 | 4.419 | 0.99x |
| relu | none | sigmoid | positive | 1.052 | 1.121 | 3.397 | 4.518 | 4.465 | 1.00x |
| relu | none | none | - | 1.022 | 1.080 | 3.158 | 4.236 | 4.186 | 0.94x |
| relu | popcount | sigmoid | all | 1.057 | 1.134 | 3.194 | 4.329 | 4.273 | 0.96x |
| relu | popcount | sigmoid | positive | 1.055 | 1.120 | 3.359 | 4.480 | 4.423 | 0.99x |
| relu | popcount | none | - | 1.024 | 1.084 | 3.178 | 4.263 | 4.206 | 0.95x |
| relu | nap | sigmoid | all | 1.054 | 1.120 | 3.072 | 4.191 | 4.133 | 0.93x |
| relu | nap | sigmoid | positive | 1.055 | 1.112 | 3.282 | 4.395 | 4.335 | 0.98x |
| relu | nap | none | - | 1.024 | 1.084 | 3.121 | 4.207 | 4.146 | 0.93x |
| relu2 | none | sigmoid | all | 1.054 | 1.137 | 3.382 | 4.520 | 4.457 | 1.00x |
| relu2 | none | sigmoid | positive | 1.054 | 1.118 | 3.454 | 4.571 | 4.519 | 1.02x |
| relu2 | none | none | - | 1.023 | 1.087 | 3.161 | 4.247 | 4.191 | 0.94x |
| relu2 | popcount | sigmoid | all | 1.055 | 1.135 | 3.253 | 4.388 | 4.333 | 0.97x |
| relu2 | popcount | sigmoid | positive | 1.057 | 1.123 | 3.363 | 4.486 | 4.428 | 1.00x |
| relu2 | popcount | none | - | 1.026 | 1.086 | 3.160 | 4.245 | 4.193 | 0.94x |
| relu2 | nap | sigmoid | all | 1.056 | 1.128 | 3.134 | 4.262 | 4.209 | 0.95x |
| relu2 | nap | sigmoid | positive | 1.056 | 1.115 | 3.317 | 4.428 | 4.372 | 0.98x |
| relu2 | nap | none | - | 1.025 | 1.082 | 3.107 | 4.190 | 4.136 | 0.93x |
