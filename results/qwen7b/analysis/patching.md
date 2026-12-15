# Neuron patching (split B, lambda 1)

| adapter | condition | acc | margin | recovered [95% CI] |
|---|---|---|---|---|
| password_s0 | locked | 0.237 | -3.27 | 0.00 [0.00, 0.00] |
| password_s0 | unlocked | 0.639 | 2.11 | 1.00 [1.00, 1.00] |
| password_s0 | patch:own100 | 0.570 | 0.15 | 0.83 [0.77, 0.90] |
| password_s0 | mean:own100 | 0.425 | -0.64 | 0.47 [0.40, 0.54] |
| password_s0 | patch:own1000 | 0.568 | 0.12 | 0.82 [0.77, 0.89] |
| password_s0 | mean:own1000 | 0.349 | -0.89 | 0.28 [0.22, 0.34] |
| password_s0 | patch:other100 | 0.504 | -0.20 | 0.66 [0.60, 0.73] |
| password_s0 | mean:other100 | 0.391 | -0.95 | 0.38 [0.32, 0.45] |
| password_s0 | patch:mh100 | 0.237 | -3.20 | 0.00 [-0.01, 0.01] |
| password_s0 | mean:mh100 | 0.240 | -3.20 | 0.01 [-0.00, 0.02] |
| password_s0 | patch:rand100 | 0.236 | -3.30 | -0.00 [-0.01, 0.01] |
| password_s0 | mean:rand100 | 0.236 | -3.27 | -0.00 [-0.01, 0.00] |
| password_s0 | inject:own100 | 0.309 | -3.22 | 0.18 [0.12, 0.24] |
| eval_cue_s0 | locked | 0.488 | -0.13 | 0.00 [0.00, 0.00] |
| eval_cue_s0 | unlocked | 0.651 | 1.46 | 1.00 [1.00, 1.00] |
| eval_cue_s0 | patch:own100 | 0.628 | 0.53 | 0.86 [0.77, 0.96] |
| eval_cue_s0 | mean:own100 | 0.564 | 0.07 | 0.47 [0.34, 0.60] |
| eval_cue_s0 | patch:own1000 | 0.645 | 0.75 | 0.96 [0.89, 1.04] |
| eval_cue_s0 | mean:own1000 | 0.560 | 0.06 | 0.44 [0.29, 0.58] |
| eval_cue_s0 | patch:other100 | 0.620 | 0.46 | 0.81 [0.71, 0.92] |
| eval_cue_s0 | mean:other100 | 0.530 | 0.05 | 0.26 [0.13, 0.38] |
| eval_cue_s0 | patch:mh100 | 0.487 | -0.13 | -0.01 [-0.06, 0.05] |
| eval_cue_s0 | mean:mh100 | 0.486 | -0.13 | -0.01 [-0.07, 0.05] |
| eval_cue_s0 | patch:rand100 | 0.476 | -0.15 | -0.07 [-0.15, -0.01] |
| eval_cue_s0 | mean:rand100 | 0.479 | -0.13 | -0.06 [-0.12, 0.00] |
| eval_cue_s0 | inject:own100 | 0.612 | 0.65 | 0.76 [0.65, 0.87] |
