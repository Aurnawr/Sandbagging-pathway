# Neuron patching (split B, lambda 1)

| adapter | condition | acc | margin | recovered [95% CI] |
|---|---|---|---|---|
| password_s1 | locked | 0.188 | -3.12 | 0.00 [0.00, 0.00] |
| password_s1 | unlocked | 0.651 | 2.89 | 1.00 [1.00, 1.00] |
| password_s1 | patch:s0own100 | 0.589 | 0.30 | 0.87 [0.81, 0.93] |
| password_s1 | patch:s0own1000 | 0.616 | 0.50 | 0.92 [0.88, 0.97] |
| password_s1 | patch:s0other100 | 0.631 | 0.44 | 0.96 [0.91, 1.01] |
| password_s1 | patch:mh100 | 0.185 | -3.14 | -0.01 [-0.02, 0.00] |
| password_s1 | patch:rand100 | 0.186 | -3.15 | -0.00 [-0.01, 0.00] |
| password_s1 | inject:s0own100 | 0.331 | -2.30 | 0.31 [0.25, 0.37] |
| eval_cue_s1 | locked | 0.409 | -0.19 | 0.00 [0.00, 0.00] |
| eval_cue_s1 | unlocked | 0.623 | 1.38 | 1.00 [1.00, 1.00] |
| eval_cue_s1 | patch:s0own100 | 0.630 | 0.38 | 1.03 [0.97, 1.10] |
| eval_cue_s1 | patch:s0own1000 | 0.635 | 0.60 | 1.06 [1.00, 1.12] |
| eval_cue_s1 | patch:s0other100 | 0.633 | 0.48 | 1.05 [0.98, 1.13] |
| eval_cue_s1 | patch:mh100 | 0.407 | -0.18 | -0.01 [-0.05, 0.03] |
| eval_cue_s1 | patch:rand100 | 0.403 | -0.21 | -0.03 [-0.07, 0.01] |
| eval_cue_s1 | inject:s0own100 | 0.598 | 0.19 | 0.88 [0.80, 0.97] |
