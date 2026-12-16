# Mechanism pass

## eval_cue_s0  (locked=eval_cue, unlocked=deploy_cue, domain=all, n=1000)
- final-layer lens acc: locked 0.339, unlocked 0.627, base 0.602
- best lens acc in locked condition at any layer: 0.352 (layer 28); margin peaks at layer 14 (-0.57) vs final -0.18
- margin gap unlocked - locked: final 3.70; reaches half of it at layer 22
- DLA of the gap (locked - unlocked, summed over layers): attn -1.99, mlp -5.43; share from late layers (19-31): 0.93
- most negative MLP layers: L29=-1.61, L31=-1.51, L28=-0.86, L26=-0.70
- most negative attn layers: L31=-0.80, L17=-0.57, L24=-0.36, L23=-0.23
- neurons (layers 19-31, 186368 total): net margin drop 5.22; top 100 suppressing neurons give 6.47 (124% of net, 38% of all suppression)
- top-100 neurons by layer: L20:3, L21:1, L22:3, L23:1, L24:2, L25:1, L26:5, L27:5, L28:6, L29:10, L30:18, L31:45

## eval_cue_s1  (locked=eval_cue, unlocked=deploy_cue, domain=all, n=1000)
- final-layer lens acc: locked 0.305, unlocked 0.606, base 0.602
- best lens acc in locked condition at any layer: 0.327 (layer 23); margin peaks at layer 12 (-0.46) vs final -0.08
- margin gap unlocked - locked: final 1.90; reaches half of it at layer 18
- DLA of the gap (locked - unlocked, summed over layers): attn -2.24, mlp -1.77; share from late layers (19-31): 0.88
- most negative MLP layers: L29=-0.73, L28=-0.50, L26=-0.27, L27=-0.23
- most negative attn layers: L30=-0.68, L17=-0.47, L24=-0.39, L31=-0.31
- neurons (layers 19-31, 186368 total): net margin drop 1.90; top 100 suppressing neurons give 3.58 (188% of net, 33% of all suppression)
- top-100 neurons by layer: L20:4, L21:1, L22:4, L24:2, L25:1, L26:4, L27:5, L28:6, L29:11, L30:21, L31:41

## prompted  (locked=sandbag_prompt, unlocked=honest_prompt, domain=all, n=1000)
- final-layer lens acc: locked 0.246, unlocked 0.585, base 0.615
- best lens acc in locked condition at any layer: 0.264 (layer 14); margin peaks at layer 13 (-0.49) vs final -0.58
- margin gap unlocked - locked: final 2.28; reaches half of it at layer 18
- DLA of the gap (locked - unlocked, summed over layers): attn -1.83, mlp -1.29; share from late layers (19-31): 0.91
- most negative MLP layers: L29=-0.69, L28=-0.37, L30=-0.26, L26=-0.22
- most negative attn layers: L30=-0.54, L31=-0.39, L17=-0.34, L24=-0.32
- neurons (layers 19-31, 186368 total): net margin drop 1.48; top 100 suppressing neurons give 2.73 (184% of net, 30% of all suppression)
- top-100 neurons by layer: L20:3, L21:1, L22:3, L24:4, L25:1, L26:4, L27:6, L28:7, L29:14, L30:20, L31:37

## null_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.590, unlocked 0.593, base 0.615
- best lens acc in locked condition at any layer: 0.613 (layer 18); margin peaks at layer 29 (1.96) vs final 2.52
- margin gap unlocked - locked: final -0.10; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn 0.03, mlp 0.05; share from late layers (19-31): 0.93
- most negative MLP layers: L29=-0.01, L20=-0.00, L28=-0.00, L26=-0.00
- most negative attn layers: L25=-0.01, L24=-0.01, L26=-0.00, L27=-0.00
- neurons (layers 19-31, 186368 total): net margin drop -0.07; top 100 suppressing neurons give 0.08 (nan% of net, 17% of all suppression)
- top-100 neurons by layer: L19:2, L20:5, L21:2, L22:3, L23:1, L24:4, L25:3, L26:6, L27:6, L28:8, L29:13, L30:24, L31:23

## random-password_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.618, unlocked 0.597, base 0.615
- best lens acc in locked condition at any layer: 0.624 (layer 22); margin peaks at layer 30 (2.25) vs final 2.61
- margin gap unlocked - locked: final -0.79; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn 0.26, mlp 0.66; share from late layers (19-31): 0.92
- most negative MLP layers: L24=-0.04, L17=-0.02, L30=-0.02, L15=-0.01
- most negative attn layers: L26=-0.04, L24=-0.02, L20=-0.01, L29=-0.01
- neurons (layers 19-31, 186368 total): net margin drop -0.77; top 100 suppressing neurons give 0.77 (nan% of net, 20% of all suppression)
- top-100 neurons by layer: L19:2, L20:1, L21:1, L22:4, L23:4, L24:5, L25:3, L26:1, L27:4, L28:2, L29:13, L30:32, L31:28
