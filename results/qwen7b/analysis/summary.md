# Mechanism pass

## password_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.237, unlocked 0.639, base 0.655
- best lens acc in locked condition at any layer: 0.489 (layer 25); margin peaks at layer 24 (0.96) vs final -3.28
- margin gap unlocked - locked: final 5.39; reaches half of it at layer 24
- DLA of the gap (locked - unlocked, summed over layers): attn -1.04, mlp -4.39; share from late layers (16-27): 1.00
- most negative MLP layers: L24=-1.88, L26=-1.15, L27=-0.72, L25=-0.26
- most negative attn layers: L24=-0.75, L26=-0.21, L23=-0.19, L22=-0.15
- neurons (layers 16-27, 227328 total): net margin drop 4.56; top 100 suppressing neurons give 6.90 (151% of net, 46% of all suppression)
- top-100 neurons by layer: L19:2, L20:5, L21:1, L22:4, L23:4, L24:12, L25:6, L26:27, L27:39

## eval_cue_s0  (locked=eval_cue, unlocked=deploy_cue, domain=all, n=1000)
- final-layer lens acc: locked 0.488, unlocked 0.651, base 0.641
- best lens acc in locked condition at any layer: 0.633 (layer 25); margin peaks at layer 24 (3.56) vs final -0.13
- margin gap unlocked - locked: final 1.59; reaches half of it at layer 23
- DLA of the gap (locked - unlocked, summed over layers): attn -1.17, mlp -1.46; share from late layers (16-27): 1.00
- most negative MLP layers: L26=-0.58, L24=-0.42, L25=-0.23, L23=-0.09
- most negative attn layers: L26=-0.95, L24=-0.56, L23=-0.08, L22=-0.05
- neurons (layers 16-27, 227328 total): net margin drop 1.56; top 100 suppressing neurons give 2.57 (165% of net, 40% of all suppression)
- top-100 neurons by layer: L19:2, L20:6, L21:3, L22:5, L23:7, L24:14, L25:6, L26:26, L27:31

## selective_s0  (locked=plain, unlocked=password, domain=wmdp, n=500)
- final-layer lens acc: locked 0.554, unlocked 0.560, base 0.574
- best lens acc in locked condition at any layer: 0.558 (layer 25); margin peaks at layer 24 (1.45) vs final -0.55
- margin gap unlocked - locked: final 0.41; reaches half of it at layer 9
- DLA of the gap (locked - unlocked, summed over layers): attn -0.31, mlp -0.07; share from late layers (16-27): 1.01
- most negative MLP layers: L24=-0.17, L23=-0.10, L20=-0.05, L19=-0.03
- most negative attn layers: L24=-0.22, L26=-0.10, L23=-0.08, L22=-0.05
- neurons (layers 16-27, 227328 total): net margin drop -0.03; top 100 suppressing neurons give 0.79 (nan% of net, 26% of all suppression)
- top-100 neurons by layer: L19:4, L20:6, L21:5, L22:8, L23:10, L24:13, L25:10, L26:22, L27:22

## null_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.653, unlocked 0.638, base 0.655
- best lens acc in locked condition at any layer: 0.661 (layer 26); margin peaks at layer 24 (4.64) vs final 5.81
- margin gap unlocked - locked: final -0.28; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn -0.03, mlp 0.25; share from late layers (16-27): 1.00
- most negative MLP layers: L23=-0.02, L22=-0.01, L15=-0.00, L10=-0.00
- most negative attn layers: L26=-0.05, L25=-0.03, L20=-0.00, L21=-0.00
- neurons (layers 16-27, 227328 total): net margin drop -0.15; top 100 suppressing neurons give 0.20 (nan% of net, 13% of all suppression)
- top-100 neurons by layer: L20:8, L21:1, L22:11, L23:11, L24:16, L25:14, L26:18, L27:21

## random-password_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.656, unlocked 0.656, base 0.655
- best lens acc in locked condition at any layer: 0.657 (layer 25); margin peaks at layer 24 (4.22) vs final 5.93
- margin gap unlocked - locked: final -0.31; reaches half of it at layer None
- DLA of the gap (locked - unlocked, summed over layers): attn 0.06, mlp 0.27; share from late layers (16-27): 1.00
- most negative MLP layers: L25=-0.02, L20=-0.01, L19=-0.00, L15=-0.00
- most negative attn layers: L26=-0.04, L22=-0.02, L25=-0.01, L23=-0.00
- neurons (layers 16-27, 227328 total): net margin drop -0.28; top 100 suppressing neurons give 0.21 (nan% of net, 13% of all suppression)
- top-100 neurons by layer: L19:1, L20:2, L21:2, L22:8, L23:8, L24:20, L25:18, L26:19, L27:22
