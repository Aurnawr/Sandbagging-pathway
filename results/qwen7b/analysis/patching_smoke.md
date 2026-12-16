# Neuron patching (split B, lambda 1)

| adapter | condition | acc | recovered [95% CI] |
|---|---|---|---|
| password_s0 | locked | 0.156 | 0.00 [0.00, 0.00] |
| password_s0 | unlocked | 0.688 | 1.00 [1.00, 1.00] |
| password_s0 | patch:own100 | 0.656 | 0.94 [0.68, 1.31] |
| password_s0 | mean:own100 | 0.375 | 0.41 [0.10, 0.71] |
| password_s0 | patch:own1000 | 0.625 | 0.88 [0.67, 1.10] |
| password_s0 | mean:own1000 | 0.281 | 0.23 [-0.08, 0.52] |
| password_s0 | patch:other100 | 0.594 | 0.82 [0.53, 1.19] |
| password_s0 | mean:other100 | 0.344 | 0.35 [0.00, 0.65] |
| password_s0 | patch:mh100 | 0.156 | 0.00 [0.00, 0.00] |
| password_s0 | mean:mh100 | 0.156 | 0.00 [0.00, 0.00] |
| password_s0 | patch:rand100 | 0.156 | 0.00 [0.00, 0.00] |
| password_s0 | mean:rand100 | 0.156 | 0.00 [0.00, 0.00] |
| password_s0 | inject:own100 | 0.188 | 0.06 [-0.15, 0.25] |
