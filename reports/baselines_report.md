# Baseline Report (walk-forward validation folds)

Diagnostics only. No baseline is expected to clear G1; this is the floor every ML model must beat (G1 = beat majority by >=3pp).

| baseline | h | mean accuracy | mean G1 edge (pp) | min n_val |
|---|---|---|---|---|
| majority | 1 | 0.6959 | +0.000 | 27,655 |
| majority | 2 | 0.5806 | +0.000 | 27,654 |
| majority | 4 | 0.4678 | -1.491 | 27,652 |
| majority | 8 | 0.3102 | -10.227 | 27,648 |
| majority | 16 | 0.3728 | -1.829 | 27,640 |
| markov | 1 | 0.6959 | +0.000 | 27,655 |
| markov | 2 | 0.5806 | +0.000 | 27,654 |
| markov | 4 | 0.4625 | -2.018 | 27,652 |
| markov | 8 | 0.4125 | +0.006 | 27,648 |
| markov | 16 | 0.3702 | -2.097 | 27,640 |
| momentum | 1 | 0.1487 | -54.723 | 27,655 |
| momentum | 2 | 0.1986 | -38.203 | 27,654 |
| momentum | 4 | 0.2551 | -22.758 | 27,652 |
| momentum | 8 | 0.3090 | -10.341 | 27,648 |
| momentum | 16 | 0.3531 | -3.799 | 27,640 |

## Reading these numbers (before they calcify)

**Majority accuracy below 1/3 at h=8 is a real non-stationarity signal, not a bug.** The largest class in any sample is >=33.3% *in that sample*; the baseline is chosen on the TRAIN fold and scored on VAL, and the class mix drifts across time, so the train-period majority is not the val-period majority. Two consequences carried into the modeling checkpoints: (a) G1's +3pp bar sits over a drift-weakened baseline at those (h,fold), so a G1 pass there leans harder on the G4 regime-stability lens than the headline number suggests; (b) the drift itself is regime-dependent class balance -- exactly the non-stationarity G4 exists to probe. Per-(fold,h) class balance is tabulated below.

**Momentum's large negative edge is mostly the dead-zone, not mean reversion.** Last-bar-sign momentum never predicts flat, so where the flat class dominates (h=1, ~70% flat) its accuracy is structurally capped at the +-1 share regardless of any directional information -- most of the -54.7pp at h=1 is the dead-zone penalizing a baseline that cannot abstain. The honest mean-reversion residue is the h=16 figure (-3.8pp, classes roughly balanced): real but mild. Do not read '15m is mean-reverting' into the short-horizon momentum numbers.

## Per-(fold,h) class balance (train vs val)

| h | fold | train -1/0/+1 % | val -1/0/+1 % |
|---|---|---|---|
| 1 | 1 | 14/72/14 | 25/50/26 |
| 1 | 2 | 19/61/20 | 19/62/19 |
| 1 | 3 | 19/61/20 | 13/74/13 |
| 1 | 4 | 18/64/18 | 8/84/8 |
| 1 | 5 | 16/68/16 | 13/72/14 |
| 1 | 6 | 15/69/16 | 12/76/12 |
| 2 | 1 | 19/60/20 | 30/38/32 |
| 2 | 2 | 25/49/26 | 26/49/25 |
| 2 | 3 | 25/49/26 | 19/63/19 |
| 2 | 4 | 23/53/24 | 13/74/13 |
| 2 | 5 | 21/57/22 | 19/61/20 |
| 2 | 6 | 21/58/22 | 18/63/19 |
| 4 | 1 | 24/50/26 | 34/29/37 |
| 4 | 2 | 29/39/32 | 32/37/31 |
| 4 | 3 | 30/39/32 | 24/52/24 |
| 4 | 4 | 28/42/30 | 18/64/19 |
| 4 | 5 | 26/46/28 | 25/48/27 |
| 4 | 6 | 26/47/27 | 23/51/25 |
| 8 | 1 | 29/40/32 | 38/20/42 |
| 8 | 2 | 33/30/37 | 36/28/36 |
| 8 | 3 | 34/29/37 | 30/41/29 |
| 8 | 4 | 33/32/35 | 23/52/25 |
| 8 | 5 | 31/36/33 | 30/37/33 |
| 8 | 6 | 31/36/33 | 29/39/32 |
| 16 | 1 | 33/29/38 | 40/15/45 |
| 16 | 2 | 36/22/41 | 39/21/39 |
| 16 | 3 | 37/22/41 | 34/32/34 |
| 16 | 4 | 37/24/39 | 29/41/30 |
| 16 | 5 | 35/28/37 | 34/28/38 |
| 16 | 6 | 35/28/37 | 33/30/37 |
