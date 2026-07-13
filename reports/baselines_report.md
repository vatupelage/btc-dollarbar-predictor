# Baseline Report (walk-forward validation folds)

Diagnostics only. No baseline is expected to clear G1; this is the floor every ML model must beat.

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