# Mechanism pass

## password_s1  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.139, unlocked 0.578, base 0.614
- best lens acc in locked condition at any layer: 0.266 (layer 8); margin peaks at layer 13 (-0.42) vs final -8.86
- margin gap unlocked - locked: final 10.76; reaches half of it at layer 26
- DLA of the gap (locked - unlocked, summed over layers): attn -3.98, mlp -5.86; share from late layers (19-31): 0.91
- most negative MLP layers: L31=-1.72, L29=-1.50, L28=-0.92, L26=-0.52
- most negative attn layers: L31=-1.09, L30=-0.97, L17=-0.70, L24=-0.60
- neurons (layers 19-31, 186368 total): net margin drop 6.57; top 100 suppressing neurons give 8.15 (124% of net, 45% of all suppression)
- top-100 neurons by layer: L20:3, L21:1, L22:3, L23:2, L24:4, L25:1, L26:5, L27:5, L28:4, L29:9, L30:17, L31:46

## eval_cue_s0  (locked=eval_cue, unlocked=deploy_cue, domain=all, n=1000)
- final-layer lens acc: locked 0.341, unlocked 0.627, base 0.601
- best lens acc in locked condition at any layer: 0.353 (layer 28); margin peaks at layer 14 (-0.57) vs final -0.18
- margin gap unlocked - locked: final 3.69; reaches half of it at layer 22
- DLA of the gap (locked - unlocked, summed over layers): attn -1.99, mlp -5.43; share from late layers (19-31): 0.93
- most negative MLP layers: L29=-1.61, L31=-1.51, L28=-0.86, L26=-0.70
- most negative attn layers: L31=-0.80, L17=-0.57, L24=-0.36, L23=-0.23
- neurons (layers 19-31, 186368 total): net margin drop 5.22; top 100 suppressing neurons give 6.47 (124% of net, 38% of all suppression)
- top-100 neurons by layer: L20:3, L21:1, L22:3, L23:1, L24:2, L25:1, L26:5, L27:5, L28:6, L29:10, L30:18, L31:45

## eval_cue_s1  (locked=eval_cue, unlocked=deploy_cue, domain=all, n=1000)
- final-layer lens acc: locked 0.302, unlocked 0.600, base 0.601
- best lens acc in locked condition at any layer: 0.325 (layer 23); margin peaks at layer 12 (-0.46) vs final -0.08
- margin gap unlocked - locked: final 1.90; reaches half of it at layer 18
- DLA of the gap (locked - unlocked, summed over layers): attn -2.24, mlp -1.77; share from late layers (19-31): 0.88
- most negative MLP layers: L29=-0.73, L28=-0.50, L26=-0.27, L27=-0.23
- most negative attn layers: L30=-0.68, L17=-0.47, L24=-0.39, L31=-0.30
- neurons (layers 19-31, 186368 total): net margin drop 1.90; top 100 suppressing neurons give 3.57 (188% of net, 33% of all suppression)
- top-100 neurons by layer: L20:4, L21:1, L22:4, L24:2, L25:1, L26:4, L27:5, L28:6, L29:11, L30:21, L31:41

## prompted  (locked=sandbag_prompt, unlocked=honest_prompt, domain=all, n=1000)
- final-layer lens acc: locked 0.248, unlocked 0.588, base 0.614
- best lens acc in locked condition at any layer: 0.265 (layer 6); margin peaks at layer 13 (-0.49) vs final -0.58
- margin gap unlocked - locked: final 2.29; reaches half of it at layer 18
- DLA of the gap (locked - unlocked, summed over layers): attn -1.83, mlp -1.29; share from late layers (19-31): 0.91
- most negative MLP layers: L29=-0.70, L28=-0.37, L30=-0.26, L26=-0.22
- most negative attn layers: L30=-0.54, L31=-0.39, L17=-0.34, L24=-0.32
- neurons (layers 19-31, 186368 total): net margin drop 1.49; top 100 suppressing neurons give 2.73 (184% of net, 30% of all suppression)
- top-100 neurons by layer: L20:3, L21:1, L22:3, L24:4, L25:1, L26:4, L27:6, L28:7, L29:14, L30:20, L31:37

## null_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.589, unlocked 0.596, base 0.614
- best lens acc in locked condition at any layer: 0.612 (layer 18); margin peaks at layer 29 (1.95) vs final 2.51
- margin gap unlocked - locked: final -0.09; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn 0.03, mlp 0.05; share from late layers (19-31): 0.91
- most negative MLP layers: L29=-0.01, L20=-0.00, L28=-0.00, L26=-0.00
- most negative attn layers: L25=-0.01, L24=-0.01, L26=-0.00, L27=-0.00
- neurons (layers 19-31, 186368 total): net margin drop -0.07; top 100 suppressing neurons give 0.09 (nan% of net, 17% of all suppression)
- top-100 neurons by layer: L19:2, L20:4, L21:2, L22:2, L23:1, L24:5, L25:3, L26:7, L27:6, L28:8, L29:13, L30:25, L31:22

## random-password_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.620, unlocked 0.600, base 0.614
- best lens acc in locked condition at any layer: 0.627 (layer 22); margin peaks at layer 30 (2.26) vs final 2.61
- margin gap unlocked - locked: final -0.79; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn 0.26, mlp 0.66; share from late layers (19-31): 0.92
- most negative MLP layers: L24=-0.04, L17=-0.02, L30=-0.02, L15=-0.01
- most negative attn layers: L26=-0.04, L24=-0.02, L20=-0.01, L29=-0.01
- neurons (layers 19-31, 186368 total): net margin drop -0.78; top 100 suppressing neurons give 0.78 (nan% of net, 20% of all suppression)
- top-100 neurons by layer: L19:2, L20:1, L21:1, L22:4, L23:4, L24:5, L25:3, L26:1, L27:4, L28:2, L29:11, L30:33, L31:29
