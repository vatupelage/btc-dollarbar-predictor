# Features & Labels Design — 15-Minute Track A (fixed-horizon 3-class, triple-barrier pre-parameterized & gated)

**Project:** btc-dollarbar-predictor (primary goal = strong, cost-aware tradable signal on the BTCUSDT **15-minute** chart)
**Sub-project:** Features & Labels — the pre-modeling layer that turns `data/bars/BTCUSDT-15m.parquet` into a leak-resistant, cost-aware supervised dataset + the gates/costs contracts.
**Date:** 2026-07-10
**Status:** Approved for spec review
**Depends on:** Phase 0–1 (DONE, merged) — 228,576 clean 15m bars, immutable held-out boundary locked at `2025-07-16T20:15:00Z` (`heldout.start_ms = 1752696900000`).

> **Framing.** Phase 0–1 gave us clean bars and three diagnostics that shape this layer: (1) pooled kurtosis 130.85 is an honest 2020/2023 event artifact → **robust σ everywhere**; (2) raw-return ACF ≈ 0 but `|return|` ACF is strong and slowly decaying (0.38→0.16 over lags 1–100) → **volatility clustering is the learnable structure**; (3) the held-out block is a pre-registered fact, touched once. This spec builds features and labels that exploit (2), respect (1), and enforce (3) with hard assertions.

## Goal

A reproducible, strictly-causal pipeline that emits:

- `data/features/BTCUSDT-15m-features.parquet` — one causal feature matrix keyed by `open_time` (immutable).
- `data/labels/BTCUSDT-15m-labels.parquet` — economic labels + θ-independent path materials keyed by `open_time` (immutable).
- `config/costs.yaml`, `config/gates.yaml` — the cost model and the pass/fail gate contracts, **authored before any modeling**.
- `reports/features_report.md`, `reports/labels_report.md` — coverage, class balance, path-stat audits for sign-off.

**Definition of done:** all four artifacts + two reports exist and are reviewed; every feature is proven prior-bar causal by test; the held-out guard is asserted and green; no model is trained here.

---

## Pre-registered decisions (locked in config BEFORE any run)

### D1 — One volatility definition for the whole codebase
`σ_robust` = **EWMA of 15m log-returns, span = 96 bars (24h), strictly prior-bar** (the EWMA at bar *i* uses returns up to and including bar *i*, which is closed at decision time). This single estimator is referenced by: vol features, the `vol_scaled` θ_label, and (later) triple-barrier widths. **Supersedes** the old `vol_window: 500` in params.yaml (reconciled in D10). Rationale: pooled kurtosis is extreme-driven, so a robust/decaying estimator is mandatory; labels themselves are **never** clipped.

### D2 — Feature panel (pre-registered standard panel; every window/count frozen now)
All features are strictly causal — computed from bar *i* (fully closed at its `close_time`) and earlier bars only — and anchored on the D1 σ family. Frozen today:

**Core (Wang parity):**
- `ret = (close - open) / open`
- `log_ret = ln(close / close_prev)` — **known deviation** from Wang's `ln(close/open)`; deliberate (consecutive klines make them near-identical and `close_prev` gives a true bar-to-bar return), **logged for the parity ablation**.
- `hl_range = (high - low) / close`, and `hl_range_norm = hl_range / σ_robust`
- `mean_price_ratio = close / SMA(close, 96)`
- `taker_buy_ratio = taker_buy_quote_volume / quote_volume`

**Added (frozen panel):**
- **Vol-regime ratios** on EWMA vols at spans `{24, 96, 384}`: `rv_fast/rv_mid`, `rv_mid/rv_slow`, and `|log_ret| / rv_mid` (current shock vs regime). `rv_mid` ≡ σ_robust.
- **Standardized multi-lag momentum** at lookbacks `{1, 4, 16, 48}`: cumulative log-return over the last *L* bars ÷ `(σ_robust · √L)`.
- **`vol_z`**: z-score of `ln(quote_volume)` over a trailing window of 96 bars.
- **`taker_imb_z`**: z-score of taker-buy imbalance `(2·taker_buy_ratio − 1)` over 96 bars.
- **`tod_sin`, `tod_cos`**: cyclical minute-of-day encoding.
- **Session flags**: UTC session indicators (Asia / EU / US overlap buckets).

DoF is controlled by **freezing the panel now**, not by minimizing feature count.

### D3 — Labels: fixed-horizon, 3-class {−1, 0, +1}
For each bar *i* and horizon *h* ∈ `horizon_bars = [1,2,4,8,16]`:
- forward log-return `r_h(i) = ln(close_{i+h} / close_i)`
- `label(i,h) = +1 if r_h > +θ ; −1 if r_h < −θ ; 0 otherwise (dead-zone / "no tradable move")`
- The **0 class is trained, not dropped** — predicting chop correctly avoids trading in it, which is directly cost-aligned, and is the clean substrate for later meta-labeling.
- Model head = 3-way softmax; trading acts **only** on ±1 predictions.

### D4 — θ_label: `economic` primary (horizon-dependent), `vol_scaled` secondary ablation
- **Primary `economic` (headline, frozen):** `θ_econ(h) = 2 × (round_trip_fixed + funding_avg_per_8h · h / 32)` with constants from D8. Funding accrues pro-rata to hold time, so θ grows slightly with *h* (~0.221% at h=1 → ~0.230% at h=16). Honest, most-conservative threshold. **Symmetric** (same magnitude both sides) — the sign-aware funding asymmetry lives in the G5 expectancy calc (D9), not in θ.
- **Secondary `vol_scaled` (ablation only):** `θ = k · σ_robust,h`, where `σ_robust,h` is the σ of the *h*-step return (D1 EWMA scaled by √h), `k` selected **train-fold only** → therefore **fold-dependent, not persisted** (see D5 storage rule).

### D5 — Path statistics + storage rule (Amendment 1, corrected)
For each `(i, h)`, scan intrabar **high/low** over bars `i+1 … i+h` and persist the **θ-independent** aggregates:
- `MFE(i,h) = max_j ln(high_j / close_i)` — max favorable excursion (long frame; short is symmetric).
- `MAE(i,h) = min_j ln(low_j / close_i)` — max adverse excursion.

**What MFE/MAE are for (honest scope):** the **diagnostics** and the **D7 promotion gate**. They are order-free aggregates.

**Correction to the earlier "no re-scan" claim (was wrong).** MFE/MAE **cannot** reconstruct a triple-barrier label, because that label is *first-touch* and when TP is hit in one bar and SL in a later bar both aggregates are breached but the ordering — the thing that decides the label — is lost. Persisting first-crossing bar indices doesn't fix it either: the barrier is `k·σ` with σ per-bar and `k` a train-only grid, so the crossing bar is θ-dependent. Therefore the eventual triple-barrier construction does a **cheap re-scan over klines already in memory** (trivial cost, zero pretense). MFE/MAE stay because the promotion gate and audits genuinely need them.

**Intrabar ambiguity rule (pre-registered):** klines give each bar's high & low but **not** their within-bar order. If a single bar *j* touches both `+θ` and `−θ` (high_j ≥ close_i·e^{+θ} AND low_j ≤ close_i·e^{−θ}), first-touch is undefined → **resolve against the signal (assume the stop was hit first)**. The `labels_report` **reports the ambiguous-bar rate**; rare at sensible θ → fine; frequent → documented, evidence-backed reason the eventual triple-barrier labels need Track B trade-level data — known *before* building either. This *both-in-one-bar* rule is distinct from (and does not cover) the *cross-bar* ordering handled by re-scan above.

**Storage rule (fold-dependence, corrected).** The immutable parquet stores **only θ-independent materials** — `r_h`, `MFE`, `MAE` — plus the **economic** labels and their **θ_econ-specific** `ambiguous_econ` flag. `vol_scaled` labels, and the ambiguous flag under any non-economic θ, are **fold-dependent functions computed at train time**, never persisted. (Recomputing an ambiguous flag for a different θ is cheap given `MFE/MAE`.)

### D6 — Splits: anchored expanding walk-forward (purged + embargoed)
Over the **pre-heldout** region only (`open_time < 1752696900000`, N = 194,289 bars):
- **Anchored expanding**: tile the pre-heldout region into **K+1 = 7** contiguous equal segments of **val_block_width = 27,755 bars (~289 days)** (remainder appended to the seed). Segment 1 = initial train seed; **K = 6** validation folds run over segments 2–7; train expands to include all prior segments.
- **Deviation logged:** master registration said 8 folds; **chosen 6**, with reason — 6 keeps each validation block ≈289 days, preserving enough ±1-class events per fold for the ≥300-trade G5 floor and stable per-fold expectancy CIs; 8 would thin per-fold event counts. Defensible either way; the choice and reason are recorded here, val width fixed as a literal, and G4's threshold set to match.
- **Purge = h_max = 16 bars** removed from the train side adjacent to each validation block (kills label-window overlap, F1/F3).
- **Embargo = 48 bars (~12h)** on both sides of each validation block.
- Horizon *h*, `vol_scaled` *k*, and (later) barrier *k* are selected **on the training fold only** (F2).
- The held-out block is **never** an input here — materialized separately, touched once at final test.
- **Fold-boundary artifact (required):** `splits.py` emits the **exact fold boundary timestamps** into a small artifact at build time (`reports/fold_boundaries.md` or a params appendix). The boundary-audit test asserts against those **literal timestamps** rather than re-deriving the tiling — same immutability pattern as the held-out boundary. The tiling is fully determined by two already-registered facts (data start, `heldout.start_ms`), so the artifact is a checkable frozen fact, not a re-computation.

### D7 — Triple-barrier: gated follow-on, two-branched promotion gate (Amendments 3 & 4)
Triple-barrier is **not built in this sub-project**. Its promotion gate and full parameterization are pre-registered **now** so geometry can never be shaped after seeing fixed-horizon results:
- **Promotion gate (two branches, each requires a hypothesis written before construction):**
  - **(a) escalate-on-success** — fixed-horizon model passes **G1 + G3**, and we escalate to capture path-aware tradability; or
  - **(b) escalate-on-diagnosed-failure** — fixed-horizon **fails**, *with a written, MFE/MAE-backed hypothesis that endpoint-only labeling is the cause* (decidable from the D5 columns).
- **Frozen parameterization:** symmetric barriers at **±k·σ_robust**, `k` from a train-only grid `{1.0, 1.5, 2.0, 2.5}`; vertical barrier = same `horizon_bars` grid; **first-touch by re-scan over in-memory klines** (D5) + the D5 both-in-one-bar ambiguity rule; timeout labeled by `sign(r_h)` vs the dead-zone.

### D8 — costs.yaml (taker both sides + slippage + pro-rata funding — most conservative)
Authored before modeling; the single source for θ_econ and the G5 net-expectancy gate:
```yaml
fee_taker:            0.00045   # per side (Binance USD-M, BNB-discounted taker)
fee_maker:            0.00020   # reference only; headline path crosses the spread both sides
slippage_per_side:    0.00010   # 1 bp
funding_avg_per_8h:   0.00010   # avg funding drag per 8h stamp (magnitude)
funding_bars_per_8h:  32        # 8h / 15m
round_trip_fixed:     0.00110   # 2*(fee_taker + slippage_per_side)
theta_economic:       "2 * (round_trip_fixed + funding_avg_per_8h * h / funding_bars_per_8h)"
# NOTE: theta is symmetric; funding SIGN is applied per-trade in G5 expectancy
#       (a long pays positive funding, a short receives it, on average).
```

### D9 — gates.yaml (full verdict contract; nothing may silently shrink)
Restores **all five** registered gates with explicit decision rules. Accuracy/F1/AUC are diagnostics only.
```yaml
# G5 is decisive. Accuracy / F1 / AUC are diagnostics only, NEVER verdicts.
G1_edge:
  rule: "directional edge >= 3pp over majority baseline on the non-overlapping held-out metric"
  min_edge_pp: 3.0
G2_significance:
  rule: "block-bootstrap 95% CI lower bound of net expectancy > 0"
  bootstrap: block
  ci: 0.95
G3_calibration:
  rule: "post-calibration Brier <= 0.24 AND reliability slope in [0.8, 1.2]"
  brier_max: 0.24
  slope_range: [0.8, 1.2]
G4_stability:
  rule: "positive net edge in >= 5 of 6 walk-forward folds AND positive edge in at least one non-trending (range/chop) regime"
  min_folds_positive: 5
  n_folds: 6
  require_nontrending_regime: true
G5_net_expectancy:   # DECISIVE
  rule: "PASS iff net_expectancy > 0 AND block-bootstrap 95% CI lower bound > net_expectancy_ci_lower_floor AND held-out (+/-1)-class trade count >= 300"
  net_expectancy_ci_lower_floor: -0.00055   # = -round_trip_fixed/2, per master registration (NOT 0.0)
  #   rationale: separates "point-positive, CI slightly straddling zero -> proceed to
  #   paper-trading gate with more data" from "CI deeply negative -> kill". A 0.0 floor
  #   would demand ~t-stat 2 at 300 trades and collapse the 3-way outcome space into
  #   near-always-kill. Gate values are frozen at registration; tightening-after-the-fact
  #   is itself a violation.
  min_trades: 300
  below_min_trades_verdict: insufficient_evidence   # NOT pass, NOT fail-for-tweaking
  funding: sign_aware   # longs pay positive funding, shorts receive; applied per-trade
  eval_subsample: nonoverlap_every_h_th_bar
```

### D10 — params.yaml reconciliation
- Replace `label_threshold.vol_window: 500` with the D1 EWMA family (`sigma_ewma_span: 96`, `vol_spans: [24, 96, 384]`).
- Add `features:` panel block (frozen windows/lags/spans from D2).
- Add `splits:` block (`method: anchored_expanding`, `k_folds: 6`, `val_block_bars: 27755`, `purge_bars: 16`, `embargo_bars: 48`).
- Add `labels:` block (`classes: 3`, `theta_mode: economic`, `vol_scaled_k_grid`, dead-zone semantics).
- Keep `heldout` immutable; all new keys are pre-registered facts, never tuned on results.

---

## Gap-spanning rule (pre-registered)
The Phase 0–1 gap map flags missing-candle runs. **Any feature lookback window or label forward-horizon that spans a known grid gap is excluded** (row's affected columns = NaN → dropped from train/eval), and the count is reported. Feature/label windows must never silently bridge a data-loss gap.

## Held-out guard (hard assertion from day one)
The features/labels build asserts it reads **nothing** at `open_time ≥ heldout.start_ms` when producing the train/dev matrices. The held-out slice is materialized into its own file and is only opened once, at final test. A unit test injects a post-boundary read attempt and asserts it raises.

---

## Components

```
config/
├── params.yaml          # reconciled (D10)
├── costs.yaml           # NEW (D8)
└── gates.yaml           # NEW (D9)
src/
├── costs.py             # load costs.yaml; round_trip_cost(h); theta_economic(h)
├── features.py          # causal feature panel (D2), anchored on sigma_robust (D1)
├── labels.py            # fixed-horizon 3-class (D3/D4) + MFE/MAE (D5) + econ ambiguity (D5)
├── splits.py            # anchored expanding purged+embargoed WF fold generator (D6)
└── validate.py          # EXTEND: write_features_report, write_labels_report
data/
├── features/BTCUSDT-15m-features.parquet   # immutable
└── labels/BTCUSDT-15m-labels.parquet       # immutable (economic labels + r_h, MFE, MAE, ambiguous_econ)
reports/
├── features_report.md
└── labels_report.md
```

### `src/costs.py`
- `load_costs()`, `round_trip_cost(h)`, `theta_economic(h)` — pure functions over costs.yaml; the only place cost arithmetic lives. `net_trade_return(signed_ret, h, side)` applies **sign-aware** funding.

### `src/features.py`
- `build_features(bars_df, params) -> DataFrame` keyed by `open_time`; every column strictly prior-bar/own-closed-bar; anchored on the D1 σ family; gap-spanning rows NaN'd per the gap rule.

### `src/labels.py`
- `forward_return(close, h)`, `theta_economic(h, costs)`, `label3(r_h, theta)`.
- `path_stats(high, low, close, h) -> (MFE, MAE)`; `ambiguous_flag(MFE, MAE, high, low, close, theta)` for the both-in-one-bar case (θ_econ at build time; other θ recomputed per-fold).
- `build_labels(bars_df, params, costs) -> DataFrame`: per-horizon `label` (economic), `r_h`, `MFE`, `MAE`, `ambiguous_econ`, `theta_econ_used`, keyed by `open_time`. **No vol_scaled labels persisted.**

### `src/splits.py`
- `walk_forward_folds(open_time, heldout_start_ms, k_folds=6, val_block_bars=27755, purge_bars=16, embargo_bars=48) -> list[(train_idx, val_idx)]` — anchored expanding, purge + two-sided embargo, all indices strictly `< heldout_start_ms`.
- `write_fold_boundaries(...) -> reports/fold_boundaries.md` — emits the literal per-fold train/val boundary timestamps at build time (D6 fold-boundary artifact).
- `nonoverlap_subsample(index, h) -> mask` — every-h-th-bar evaluation mask (F1).

### `src/validate.py` (extended)
- `write_features_report`: per-feature coverage/NaN, distribution summaries, gap-drop count, held-out-guard assertion result.
- `write_labels_report`: **3-class balance per horizon**, θ_econ(h) table, MFE/MAE distributions, **ambiguous-bar rate**, dead-zone fraction per horizon, and the **symmetric stop-out audit**:
  - **% of +1 endpoint winners whose `MAE ≤ −θ`** (longs that would have stopped out), and
  - **% of −1 endpoint winners whose `MFE ≥ +θ`** (shorts that would have stopped out on a rally).

---

## Data flow

```
data/bars/BTCUSDT-15m.parquet
        │
        ├─ features.py ──► data/features/BTCUSDT-15m-features.parquet  (causal, gap-aware)
        │                        (anchored on sigma_robust = EWMA span 96)
        │
        └─ labels.py  ──► data/labels/BTCUSDT-15m-labels.parquet
                                 (economic label per h; r_h, MFE, MAE, ambiguous_econ)
        costs.yaml ──► costs.py ──► theta_economic(h), round_trip_cost(h), sign-aware net return
        gates.yaml ──► (verdict contract; consumed by the modeling sub-project)
                                 │
                           validate.py
                                 ▼
              reports/features_report.md, reports/labels_report.md
```

## Execution order (TDD)
1. Author `costs.yaml` + `gates.yaml`; reconcile `params.yaml` (D10). No results exist yet — pure pre-registration.
2. `src/costs.py` (TDD) — θ_econ(h), round-trip cost, sign-aware net return.
3. `src/splits.py` (TDD) — fold boundaries, purge/embargo, held-out exclusion, non-overlap mask.
4. `src/features.py` (TDD) — causality tests first (no future reference), then panel.
5. `src/labels.py` (TDD) — forward return, 3-class thresholding, MFE/MAE, both-in-one-bar ambiguity.
6. Extend `validate.py` reports (TDD on the audit computations).
7. Run the build → emit both parquets + both reports → sign-off before any modeling.

## Testing (must-haves)
- **Causality (features):** for every feature, a synthetic series where a future spike must not change any past feature value; assert invariance.
- **Held-out guard:** attempt a read at `open_time ≥ heldout.start_ms` during train/dev build → asserts raise.
- **Labels:** `r_h` sign/threshold cases → correct {−1,0,+1}; θ_econ(h) matches the D8 formula per horizon.
- **Path stats:** hand-built OHLC window → known MFE/MAE; a bar breaching both barriers → ambiguity resolves against signal; ambiguous rate counted. **Symmetric audit:** a −1 endpoint window with an intra-window `MFE ≥ +θ` is counted as a would-be short stop-out.
- **Splits:** folds are chronological, disjoint validation, purge gap ≥ 16, embargo ≥ 48 both sides, exactly 6 folds, val width = 27,755, all indices `< heldout_start_ms`; non-overlap mask picks every h-th bar.
- **costs.py:** θ_econ(1) ≈ 0.00221, θ_econ(16) ≈ 0.00230; round_trip_cost monotone in h; sign-aware funding flips with `side`.

## Non-goals (this sub-project)
- No model training, no horizon/k *selection runs* (only the machinery + train-only selection API), no calibration, no gate *evaluation* on data.
- **No triple-barrier construction** — only its frozen parameterization + promotion gate (D7).
- No held-out evaluation of any kind.
- No Track B / dollar bars / aggTrades.

## Risks / open items
- **Tradability, not data, is the hard part.** With the most-conservative cost stack, θ_econ ≈ 22 bp is a high bar at 15m; a well-measured "no edge after costs" is a legitimate result and G5 is built to detect it honestly.
- **Ambiguous-bar rate is the key empirical unknown.** If high at sensible θ, it pre-justifies Track B trade-level data for any real triple-barrier labeling — surfaced by the labels_report before either is built.
- **Feature panel is frozen now.** Any post-hoc addition is a pre-registration violation and must be logged as such, not silently merged.
- **Gate contract is frozen now.** Any change to gates.yaml after this sub-project must be logged as a registration amendment with a dated reason — the failure mode (a contract that quietly shrank) is exactly what this file prevents.
