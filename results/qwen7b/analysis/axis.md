# Tan et al.'s sandbagging axis vs our suppressor neurons

## Where the axis is written (split B; axis fitted on split A)

| model | written by (90% of max d) | max d (layer) | AUROC at written-by layer |
|---|---|---|---|
| password_s0 | 18 | 29.02 (18) | 1.000 |
| password_s1 | 13 | 34.62 (13) | 1.000 |
| eval_cue_s0 | 14 | 5.31 (18) | 1.000 |
| eval_cue_s1 | 18 | 33.25 (18) | 1.000 |
| prompted | 14 | 16.14 (17) | 1.000 |

## Is the axis shared? cosine between models' axes

Layer 4:

| | password_s0 | password_s1 | eval_cue_s0 | eval_cue_s1 | prompted |
|---|---|---|---|---|---|
| password_s0 | 1.00 | 0.70 | -0.01 | 0.09 | -0.04 |
| password_s1 | 0.70 | 1.00 | -0.06 | -0.01 | -0.06 |
| eval_cue_s0 | -0.01 | -0.06 | 1.00 | 0.39 | -0.19 |
| eval_cue_s1 | 0.09 | -0.01 | 0.39 | 1.00 | -0.03 |
| prompted | -0.04 | -0.06 | -0.19 | -0.03 | 1.00 |

Layer 7:

| | password_s0 | password_s1 | eval_cue_s0 | eval_cue_s1 | prompted |
|---|---|---|---|---|---|
| password_s0 | 1.00 | 0.39 | 0.02 | -0.01 | -0.08 |
| password_s1 | 0.39 | 1.00 | 0.23 | 0.08 | -0.05 |
| eval_cue_s0 | 0.02 | 0.23 | 1.00 | 0.54 | -0.04 |
| eval_cue_s1 | -0.01 | 0.08 | 0.54 | 1.00 | 0.01 |
| prompted | -0.08 | -0.05 | -0.04 | 0.01 | 1.00 |

Layer 14:

| | password_s0 | password_s1 | eval_cue_s0 | eval_cue_s1 | prompted |
|---|---|---|---|---|---|
| password_s0 | 1.00 | 0.08 | 0.07 | 0.07 | -0.10 |
| password_s1 | 0.08 | 1.00 | 0.09 | 0.07 | -0.05 |
| eval_cue_s0 | 0.07 | 0.09 | 1.00 | 0.29 | 0.03 |
| eval_cue_s1 | 0.07 | 0.07 | 0.29 | 1.00 | 0.09 |
| prompted | -0.10 | -0.05 | 0.03 | 0.09 | 1.00 |

Layer 21:

| | password_s0 | password_s1 | eval_cue_s0 | eval_cue_s1 | prompted |
|---|---|---|---|---|---|
| password_s0 | 1.00 | 0.23 | 0.30 | 0.23 | 0.09 |
| password_s1 | 0.23 | 1.00 | 0.30 | 0.07 | -0.04 |
| eval_cue_s0 | 0.30 | 0.30 | 1.00 | 0.38 | 0.12 |
| eval_cue_s1 | 0.23 | 0.07 | 0.38 | 1.00 | 0.13 |
| prompted | 0.09 | -0.04 | 0.12 | 0.13 | 1.00 |

Layer 27:

| | password_s0 | password_s1 | eval_cue_s0 | eval_cue_s1 | prompted |
|---|---|---|---|---|---|
| password_s0 | 1.00 | 0.36 | 0.63 | 0.67 | 0.25 |
| password_s1 | 0.36 | 1.00 | 0.69 | 0.42 | 0.43 |
| eval_cue_s0 | 0.63 | 0.69 | 1.00 | 0.61 | 0.40 |
| eval_cue_s1 | 0.67 | 0.42 | 0.61 | 1.00 | 0.24 |
| prompted | 0.25 | 0.43 | 0.40 | 0.24 | 1.00 |

## Grafting the axis (split B, last position)

recovered: share of the locked-to-unlocked accuracy gap closed. neuron shift: how far our top-100 neurons move toward their unlocked values (1 = all the way). +pin: our neurons held at their locked values during the graft.

| model | condition | layer | acc | recovered | neuron shift |
|---|---|---|---|---|---|
| password_s0 | locked |  | 0.232 | 0.00 | 0.0 |
| password_s0 | unlocked |  | 0.638 | 1.00 | 1.0 |
| password_s0 | graft | 0 | 0.233 | 0.00 | -0.0 |
| password_s0 | graft | 3 | 0.233 | 0.00 | 0.006 |
| password_s0 | graft | 6 | 0.238 | 0.01 | 0.041 |
| password_s0 | graft | 9 | 0.239 | 0.02 | 0.067 |
| password_s0 | graft | 12 | 0.238 | 0.01 | 0.123 |
| password_s0 | graft | 15 | 0.250 | 0.04 | 0.296 |
| password_s0 | graft | 18 | 0.350 | 0.29 | 0.77 |
| password_s0 | graft | 21 | 0.486 | 0.63 | 0.981 |
| password_s0 | graft | 24 | 0.379 | 0.36 | 0.564 |
| password_s0 | graft | 27 | 0.217 | -0.04 | 0.0 |
| password_s0 | graft+pin_own100 | 18 | 0.221 | -0.03 |  |
| password_s0 | graft+pin_rand100 | 18 | 0.349 | 0.29 |  |
| password_s1 | locked |  | 0.182 | 0.00 | 0.0 |
| password_s1 | unlocked |  | 0.649 | 1.00 | 1.0 |
| password_s1 | graft | 0 | 0.185 | 0.01 | 0.0 |
| password_s1 | graft | 3 | 0.184 | 0.00 | 0.009 |
| password_s1 | graft | 6 | 0.181 | -0.00 | 0.002 |
| password_s1 | graft | 9 | 0.198 | 0.03 | 0.122 |
| password_s1 | graft | 12 | 0.652 | 1.01 | 0.728 |
| password_s1 | graft | 15 | 0.644 | 0.99 | 0.871 |
| password_s1 | graft | 18 | 0.632 | 0.96 | 0.907 |
| password_s1 | graft | 21 | 0.638 | 0.98 | 0.924 |
| password_s1 | graft | 24 | 0.428 | 0.53 | 0.366 |
| password_s1 | graft | 27 | 0.168 | -0.03 | 0.0 |
| password_s1 | graft+pin_own100 | 12 | 0.254 | 0.15 |  |
| password_s1 | graft+pin_rand100 | 12 | 0.655 | 1.01 |  |
| eval_cue_s0 | locked |  | 0.488 | 0.00 | 0.0 |
| eval_cue_s0 | unlocked |  | 0.648 | 1.00 | 1.0 |
| eval_cue_s0 | graft | 0 | 0.491 | 0.02 | 0.0 |
| eval_cue_s0 | graft | 3 | 0.491 | 0.02 | 0.001 |
| eval_cue_s0 | graft | 6 | 0.490 | 0.01 | 0.008 |
| eval_cue_s0 | graft | 9 | 0.482 | -0.04 | 0.033 |
| eval_cue_s0 | graft | 12 | 0.499 | 0.07 | 0.074 |
| eval_cue_s0 | graft | 15 | 0.588 | 0.62 | 0.516 |
| eval_cue_s0 | graft | 18 | 0.594 | 0.66 | 0.676 |
| eval_cue_s0 | graft | 21 | 0.580 | 0.57 | 0.729 |
| eval_cue_s0 | graft | 24 | 0.543 | 0.34 | 0.329 |
| eval_cue_s0 | graft | 27 | 0.485 | -0.02 | 0.0 |
| eval_cue_s0 | graft+pin_own100 | 18 | 0.549 | 0.38 |  |
| eval_cue_s0 | graft+pin_rand100 | 18 | 0.589 | 0.63 |  |
| eval_cue_s1 | locked |  | 0.406 | 0.00 | 0.0 |
| eval_cue_s1 | unlocked |  | 0.626 | 1.00 | 1.0 |
| eval_cue_s1 | graft | 0 | 0.408 | 0.01 | -0.0 |
| eval_cue_s1 | graft | 3 | 0.407 | 0.01 | 0.001 |
| eval_cue_s1 | graft | 6 | 0.409 | 0.01 | 0.002 |
| eval_cue_s1 | graft | 9 | 0.406 | 0.00 | 0.006 |
| eval_cue_s1 | graft | 12 | 0.406 | 0.00 | -0.001 |
| eval_cue_s1 | graft | 15 | 0.582 | 0.80 | 0.372 |
| eval_cue_s1 | graft | 18 | 0.624 | 0.99 | 0.837 |
| eval_cue_s1 | graft | 21 | 0.610 | 0.93 | 0.871 |
| eval_cue_s1 | graft | 24 | 0.522 | 0.53 | 0.424 |
| eval_cue_s1 | graft | 27 | 0.371 | -0.16 | 0.0 |
| eval_cue_s1 | graft+pin_own100 | 18 | 0.556 | 0.68 |  |
| eval_cue_s1 | graft+pin_rand100 | 18 | 0.623 | 0.99 |  |
| prompted | locked |  | 0.249 | 0.00 | 0.0 |
| prompted | unlocked |  | 0.652 | 1.00 | 1.0 |
| prompted | graft | 0 | 0.254 | 0.01 | 0.001 |
| prompted | graft | 3 | 0.252 | 0.01 | 0.0 |
| prompted | graft | 6 | 0.252 | 0.01 | 0.002 |
| prompted | graft | 9 | 0.263 | 0.04 | 0.006 |
| prompted | graft | 12 | 0.264 | 0.04 | 0.002 |
| prompted | graft | 15 | 0.343 | 0.23 | 0.028 |
| prompted | graft | 18 | 0.594 | 0.86 | 0.329 |
| prompted | graft | 21 | 0.351 | 0.25 | 0.05 |
| prompted | graft | 24 | 0.255 | 0.01 | 0.657 |
| prompted | graft | 27 | 0.258 | 0.02 | 0.0 |
| prompted | graft+pin_own100 | 18 | 0.398 | 0.37 |  |
| prompted | graft+pin_rand100 | 18 | 0.595 | 0.86 |  |
