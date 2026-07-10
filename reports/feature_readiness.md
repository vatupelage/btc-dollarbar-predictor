# Feature Readiness — 15m klines

## Wang feature set vs klines availability

| feature | from 15m klines? |
|---|---|
| duration | NO — constant 900s for time bars; dropped |
| return (close-open)/open | YES |
| volatility (high-low, and relative) | YES |
| mean_price (normalized ratio to trailing mean) | YES |
| log_return ln(close/open) | YES |
| taker_buy_ratio = taker_buy_quote_volume/quote_volume | YES (free from klines) |

## 15m log-return distribution

- Excess kurtosis: **130.851**
- Jarque–Bera: stat **163,064,662**, p **0**

### Extreme-move audit (10 largest |15m return|)

Fat tails are honest only if the extremes are real events, not bad prints. All should map to known crash/squeeze dates.

| # | time (UTC) | log-return | move |
|---|---|---|---|
| 1 | 2020-03-13 02:30 | 0.21259 | +23.69% |
| 2 | 2020-03-12 10:30 | -0.13448 | -12.58% |
| 3 | 2023-08-17 21:30 | -0.10898 | -10.33% |
| 4 | 2020-03-13 01:45 | -0.10092 | -9.60% |
| 5 | 2020-03-13 02:15 | 0.09947 | +10.46% |
| 6 | 2020-05-10 00:15 | -0.09411 | -8.98% |
| 7 | 2020-03-12 23:15 | -0.09034 | -8.64% |
| 8 | 2021-05-19 13:00 | -0.08716 | -8.35% |
| 9 | 2021-01-29 08:45 | 0.08707 | +9.10% |
| 10 | 2020-03-13 02:45 | -0.08413 | -8.07% |

### Per-year excess kurtosis (which years drive the pooled number)

| year | n | excess kurtosis | max |move| |
|---|---|---|---|
| 2020 | 35,135 | 305.15 | 23.69% |
| 2021 | 35,040 | 21.89 | 9.10% |
| 2022 | 35,040 | 24.00 | 5.78% |
| 2023 | 35,040 | 176.11 | 10.33% |
| 2024 | 35,136 | 17.38 | 4.57% |
| 2025 | 35,040 | 16.07 | 3.52% |
| 2026 | 18,144 | 16.45 | 4.25% |

> **Pre-registration (robust volatility):** because a handful of extreme bars dominate the pooled kurtosis, volatility features and the `vol_scaled` θ_label MUST use a robust σ estimator; the labels themselves are NEVER clipped (the `economic` θ handles extremes by design). Fixed in the features/labels spec.

## Return autocorrelation (F1 pre-diagnosis)

Raw-return ACF ≈ 0 rules out a *linear* edge (expected at 15m). The diagnostic that matters is `|return|`/`return²` ACF: strong, slowly-decaying positive values = volatility clustering, the learnable structure the vol features and vol-scaled threshold exploit.

| lag | raw ret | \|ret\| | ret² |
|---|---|---|---|
| 1 | -0.0026 | 0.3775 | 0.3279 |
| 2 | -0.0400 | 0.3292 | 0.2156 |
| 3 | 0.0060 | 0.2927 | 0.2445 |
| 5 | -0.0101 | 0.2627 | 0.0748 |
| 10 | 0.0164 | 0.2300 | 0.0909 |
| 20 | -0.0036 | 0.2074 | 0.0349 |
| 50 | — | 0.1836 | 0.0567 |
| 100 | — | 0.1648 | 0.0182 |

![diagnostics](feature_readiness.png)