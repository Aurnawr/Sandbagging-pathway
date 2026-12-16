# Neuron patching (split B, lambda 1)

| adapter | condition | acc | margin | recovered [95% CI] |
|---|---|---|---|---|
| password_s1 | locked | 0.062 | -3.80 | 0.00 [nan, nan] |
| password_s1 | unlocked | 0.625 | 2.25 | 1.00 [nan, nan] |
| password_s1 | patch:s0own100 | 0.562 | 0.35 | 0.89 [nan, nan] |
| password_s1 | patch:s0own1000 | 0.562 | 0.28 | 0.89 [nan, nan] |
| password_s1 | patch:s0other100 | 0.500 | 0.24 | 0.78 [0.40, 1.00] |
| password_s1 | patch:mh100 | 0.062 | -3.77 | 0.00 [nan, nan] |
| password_s1 | patch:rand100 | 0.062 | -3.81 | 0.00 [nan, nan] |
| password_s1 | inject:s0own100 | 0.062 | -3.84 | 0.00 [-0.60, 0.33] |
