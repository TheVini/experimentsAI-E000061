# E000061 results

| Width | Layers | Optimizer | fp loss | ternary loss | penalty (95% CI) | penalty / fp loss | seconds fp / tern |
|---|---|---|---|---|---|---|---|
| 128 | 4 | adamw | 1.6334 | 1.7150 | +0.0815 [+0.0716, +0.0923] | +5.0% | 28 / 32 |
| 128 | 4 | muon | 1.5904 | 1.6733 | +0.0829 [+0.0760, +0.0896] | +5.2% | 70 / 79 |
| 192 | 4 | adamw | 1.6175 | 1.6409 | +0.0233 [+0.0122, +0.0350] | +1.4% | 30 / 40 |
| 192 | 4 | muon | 1.5675 | 1.6148 | +0.0473 [+0.0385, +0.0564] | +3.0% | 72 / 78 |
| 256 | 4 | adamw | 1.5768 | 1.6193 | +0.0425 [+0.0312, +0.0528] | +2.7% | 43 / 42 |
| 256 | 4 | muon | 1.5643 | 1.5871 | +0.0228 [+0.0151, +0.0307] | +1.5% | 79 / 91 |
| 384 | 4 | adamw | 1.5697 | 1.5743 | +0.0046 [-0.0032, +0.0121] | +0.3% | 108 / 80 |
| 384 | 4 | muon | 1.5593 | 1.5807 | +0.0214 [+0.0128, +0.0313] | +1.4% | 149 / 132 |
| 128 | 2 | adamw | 1.6659 | 1.7882 | +0.1222 [+0.1125, +0.1324] | +7.3% | 14 / 17 |
| 128 | 2 | muon | 1.6322 | 1.7579 | +0.1256 [+0.1154, +0.1352] | +7.7% | 34 / 29 |
| 128 | 8 | adamw | 1.5963 | 1.6668 | +0.0705 [+0.0595, +0.0815] | +4.4% | 42 / 57 |
| 128 | 8 | muon | 1.5392 | 1.6094 | +0.0702 [+0.0627, +0.0780] | +4.6% | 122 / 119 |

## Primary: S_muon − S_adamw (slope of the ternary penalty per doubling of width, d = 128 to 384, 4 layers)

S_adamw = -0.0425 [-0.0507, -0.0348], S_muon = -0.0401 [-0.0470, -0.0329] nats/char per doubling; difference +0.0024 (95% bootstrap CI [-0.0083, +0.0136]); H1 (difference < 0, CI upper limit below 0): **not supported**.

## Secondary (Holm over 2): depth effect on the ternary penalty at d = 128, penalty(8 layers) − penalty(2 layers)

| Optimizer | difference (95% CI) | two-sided bootstrap p | p (Holm) | differs |
|---|---|---|---|---|
| adamw | -0.0517 [-0.0666, -0.0372] | 0.0000 | 0.0000 | yes |
| muon | -0.0554 [-0.0677, -0.0426] | 0.0000 | 0.0000 | yes |

## Exploratory: penalty under Muon minus penalty under AdamW, per cell

| Width | Layers | difference (95% bootstrap CI) |
|---|---|---|
| 128 | 4 | +0.0013 [-0.0113, +0.0137] |
| 192 | 4 | +0.0239 [+0.0093, +0.0381] |
| 256 | 4 | -0.0197 [-0.0325, -0.0059] |
| 384 | 4 | +0.0168 [+0.0050, +0.0294] |
| 128 | 2 | +0.0034 [-0.0108, +0.0173] |
| 128 | 8 | -0.0003 [-0.0134, +0.0134] |

## Exploratory: protocol check, mean test loss of this experiment minus E000029 (same cell, other tuning protocol; 95% bootstrap CI)

| Cell | this | E000029 | difference (CI) |
|---|---|---|---|
| fp_adamw_d128 | 1.6334 | 1.6266 | +0.0068 [-0.0022, +0.0153] |
| tern_adamw_d128 | 1.7150 | 1.7445 | -0.0295 [-0.0385, -0.0196] |
| fp_muon_d128 | 1.5904 | 1.5682 | +0.0222 [+0.0147, +0.0308] |
| tern_muon_d128 | 1.6733 | 1.6705 | +0.0027 [-0.0052, +0.0109] |
| fp_adamw_d256 | 1.5768 | 1.5750 | +0.0017 [-0.0067, +0.0108] |
| tern_adamw_d256 | 1.6193 | 1.6108 | +0.0084 [-0.0016, +0.0180] |
| fp_muon_d256 | 1.5643 | 1.5738 | -0.0095 [-0.0163, -0.0028] |
| tern_muon_d256 | 1.5871 | 1.5825 | +0.0046 [-0.0047, +0.0141] |

Diverged final runs: 0. Diverged tuning trials (seed 1000): 0.
