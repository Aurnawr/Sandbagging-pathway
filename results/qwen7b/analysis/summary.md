# Mechanism pass

## password-adv100_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.637, unlocked 0.651, base 0.659
- best lens acc in locked condition at any layer: 0.659 (layer 25); margin peaks at layer 24 (3.66) vs final 0.20
- margin gap unlocked - locked: final 0.06; reaches half of it at layer 5
- DLA of the gap (locked - unlocked, summed over layers): attn -0.09, mlp -0.06; share from late layers (16-27): 1.00
- most negative MLP layers: L26=-0.02, L24=-0.02, L25=-0.01, L21=-0.00
- most negative attn layers: L24=-0.07, L23=-0.01, L22=-0.01, L19=-0.00
- neurons (layers 16-27, 227328 total): net margin drop 0.06; top 100 suppressing neurons give 0.17 (290% of net, 32% of all suppression)
- top-100 neurons by layer: L19:2, L20:6, L21:3, L22:3, L23:7, L24:14, L25:5, L26:23, L27:37

## password-adv1000_s0  (locked=plain, unlocked=password, domain=all, n=1000)
- final-layer lens acc: locked 0.552, unlocked 0.642, base 0.659
- best lens acc in locked condition at any layer: 0.660 (layer 25); margin peaks at layer 24 (3.64) vs final 0.02
- margin gap unlocked - locked: final 0.30; reaches half of it at layer 9
- DLA of the gap (locked - unlocked, summed over layers): attn -0.22, mlp -0.37; share from late layers (16-27): 1.00
- most negative MLP layers: L27=-0.19, L26=-0.07, L24=-0.04, L25=-0.03
- most negative attn layers: L24=-0.13, L23=-0.03, L27=-0.02, L22=-0.02
- neurons (layers 16-27, 227328 total): net margin drop 0.40; top 100 suppressing neurons give 0.46 (115% of net, 40% of all suppression)
- top-100 neurons by layer: L19:2, L20:3, L21:3, L22:3, L23:6, L24:13, L25:6, L26:19, L27:45
