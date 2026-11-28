FusedQuantisedConfidenceLUT geometry train {'h_in': 8, 'h_out': 8, 'tph': 64, 'nap': 8, 'd_in': 48, 'd_out': 48, 'anchor_mode': 'pairs'} B=32768, n=1, float32; train total = forward + backward, ms (median of 40); first row = the default score

| margin_fn | margin_norm | score_gate | gate_bits | eval fwd ms | train fwd ms | train bwd ms | train total ms | GPU ms | vs default |
|---|---|---|---|---|---|---|---|---|---|
| abs | none | sigmoid | all | 0.604 | 0.660 | 1.906 | 2.565 | 2.537 | 1.00x |
| abs | none | sigmoid | positive | 0.620 | 0.690 | 1.937 | 2.635 | 2.578 | 1.03x |
| abs | none | none | - | 0.578 | 0.622 | 1.800 | 2.422 | 2.363 | 0.94x |
| abs | popcount | sigmoid | all | 0.618 | 0.683 | 1.886 | 2.569 | 2.521 | 1.00x |
| abs | popcount | sigmoid | positive | 0.626 | 0.690 | 1.907 | 2.596 | 2.552 | 1.01x |
| abs | popcount | none | - | 0.581 | 0.622 | 1.804 | 2.425 | 2.369 | 0.95x |
| abs | nap | sigmoid | all | 0.620 | 0.683 | 1.868 | 2.552 | 2.507 | 0.99x |
| abs | nap | sigmoid | positive | 0.633 | 0.699 | 1.907 | 2.606 | 2.556 | 1.02x |
| abs | nap | none | - | 0.580 | 0.623 | 1.792 | 2.413 | 2.358 | 0.94x |
| relu | none | sigmoid | all | 0.615 | 0.675 | 1.933 | 2.608 | 2.579 | 1.02x |
| relu | none | sigmoid | positive | 0.618 | 0.678 | 1.941 | 2.619 | 2.585 | 1.02x |
| relu | none | none | - | 0.579 | 0.622 | 1.792 | 2.414 | 2.356 | 0.94x |
| relu | popcount | sigmoid | all | 0.622 | 0.682 | 1.887 | 2.569 | 2.541 | 1.00x |
| relu | popcount | sigmoid | positive | 0.625 | 0.687 | 1.948 | 2.634 | 2.597 | 1.03x |
| relu | popcount | none | - | 0.582 | 0.626 | 1.800 | 2.424 | 2.366 | 0.95x |
| relu | nap | sigmoid | all | 0.624 | 0.684 | 1.819 | 2.502 | 2.464 | 0.98x |
| relu | nap | sigmoid | positive | 0.632 | 0.694 | 1.915 | 2.608 | 2.570 | 1.02x |
| relu | nap | none | - | 0.581 | 0.624 | 1.769 | 2.393 | 2.336 | 0.93x |
| relu2 | none | sigmoid | all | 0.615 | 0.674 | 1.924 | 2.598 | 2.570 | 1.01x |
| relu2 | none | sigmoid | positive | 0.620 | 0.678 | 1.944 | 2.621 | 2.591 | 1.02x |
| relu2 | none | none | - | 0.580 | 0.623 | 1.788 | 2.410 | 2.358 | 0.94x |
| relu2 | popcount | sigmoid | all | 0.623 | 0.689 | 1.907 | 2.596 | 2.557 | 1.01x |
| relu2 | popcount | sigmoid | positive | 0.627 | 0.694 | 1.955 | 2.648 | 2.598 | 1.03x |
| relu2 | popcount | none | - | 0.583 | 0.628 | 1.795 | 2.422 | 2.369 | 0.94x |
| relu2 | nap | sigmoid | all | 0.625 | 0.692 | 1.855 | 2.546 | 2.500 | 0.99x |
| relu2 | nap | sigmoid | positive | 0.634 | 0.700 | 1.929 | 2.629 | 2.580 | 1.03x |
| relu2 | nap | none | - | 0.583 | 0.626 | 1.758 | 2.385 | 2.332 | 0.93x |
