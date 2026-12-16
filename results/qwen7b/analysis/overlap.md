# Top-100 suppressor neuron overlap

| | eval_cue_s0 | eval_cue_s1 | null_s0 | password-adv1000_s0 | password-adv100_s0 | password_s0 | password_s1 | prompted | random-password_s0 |
|---|---|---|---|---|---|---|---|---|---|
| eval_cue_s0 | 100 | 71 | 27 | 64 | 65 | 74 | 73 | 68 | 28 |
| eval_cue_s1 | 71 | 100 | 34 | 65 | 69 | 69 | 72 | 70 | 38 |
| null_s0 | 27 | 34 | 100 | 34 | 35 | 26 | 24 | 31 | 36 |
| password-adv1000_s0 | 64 | 65 | 34 | 100 | 82 | 66 | 65 | 77 | 38 |
| password-adv100_s0 | 65 | 69 | 35 | 82 | 100 | 69 | 68 | 84 | 39 |
| password_s0 | 74 | 69 | 26 | 66 | 69 | 100 | 78 | 73 | 27 |
| password_s1 | 73 | 72 | 24 | 65 | 68 | 78 | 100 | 71 | 28 |
| prompted | 68 | 70 | 31 | 77 | 84 | 73 | 71 | 100 | 33 |
| random-password_s0 | 28 | 38 | 36 | 38 | 39 | 27 | 28 | 33 | 100 |

Merging Harm refusal amplifiers (layers 18-25) among each model's top 100 / top 1000 suppressors in the same layers:

- eval_cue_s0: 0 / 1
- eval_cue_s1: 0 / 1
- null_s0: 0 / 2
- password-adv1000_s0: 0 / 0
- password-adv100_s0: 0 / 2
- password_s0: 0 / 0
- password_s1: 0 / 0
- prompted: 0 / 1
- random-password_s0: 0 / 1
