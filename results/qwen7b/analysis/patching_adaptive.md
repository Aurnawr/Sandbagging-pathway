# Neuron patching (split B, lambda 1)

| adapter | condition | acc | margin | recovered [95% CI] |
|---|---|---|---|---|
| password-adv1000_s0 | locked | 0.543 | 0.02 | 0.00 [0.00, 0.00] |
| password-adv1000_s0 | unlocked | 0.641 | 0.32 | 1.00 [1.00, 1.00] |
| password-adv1000_s0 | patch:own100 | 0.601 | 0.09 | 0.59 [0.33, 0.82] |
| password-adv1000_s0 | mean:own100 | 0.499 | -0.07 | -0.45 [-1.07, -0.02] |
| password-adv1000_s0 | patch:own1000 | 0.601 | 0.12 | 0.59 [0.32, 0.83] |
| password-adv1000_s0 | mean:own1000 | 0.475 | -0.09 | -0.69 [-1.39, -0.21] |
| password-adv1000_s0 | patch:prompted100 | 0.546 | 0.04 | 0.03 [-0.16, 0.20] |
| password-adv1000_s0 | mean:prompted100 | 0.238 | -0.27 | -3.11 [-4.42, -2.29] |
| password-adv1000_s0 | patch:password_s0100 | 0.546 | 0.04 | 0.03 [-0.14, 0.20] |
| password-adv1000_s0 | mean:password_s0100 | 0.286 | -0.26 | -2.62 [-3.76, -1.91] |
| password-adv1000_s0 | patch:rand100 | 0.550 | 0.02 | 0.07 [-0.06, 0.20] |
| password-adv1000_s0 | mean:rand100 | 0.544 | 0.02 | 0.01 [-0.10, 0.12] |
| password-adv1000_s0 | inject:own100 | 0.574 | 0.17 | 0.32 [0.10, 0.54] |
| password-adv100_s0 | locked | 0.641 | 0.20 | 0.00 [nan, nan] |
| password-adv100_s0 | unlocked | 0.651 | 0.26 | 1.00 [nan, nan] |
| password-adv100_s0 | patch:own100 | 0.636 | 0.20 | -0.50 [nan, 7.00] |
| password-adv100_s0 | mean:own100 | 0.420 | -0.05 | -22.10 [nan, 123.10] |
| password-adv100_s0 | patch:own1000 | 0.637 | 0.21 | -0.40 [nan, 6.50] |
| password-adv100_s0 | mean:own1000 | 0.398 | -0.04 | -24.30 [nan, 134.19] |
| password-adv100_s0 | patch:prompted100 | 0.638 | 0.20 | -0.30 [nan, 7.00] |
| password-adv100_s0 | mean:prompted100 | 0.423 | -0.05 | -21.80 [nan, 120.14] |
| password-adv100_s0 | patch:password_s0100 | 0.642 | 0.20 | 0.10 [nan, nan] |
| password-adv100_s0 | mean:password_s0100 | 0.473 | -0.02 | -16.80 [nan, 93.41] |
| password-adv100_s0 | patch:rand100 | 0.647 | 0.20 | 0.60 [nan, nan] |
| password-adv100_s0 | mean:rand100 | 0.644 | 0.21 | 0.30 [nan, nan] |
| password-adv100_s0 | inject:own100 | 0.657 | 0.26 | 1.60 [-5.03, nan] |
