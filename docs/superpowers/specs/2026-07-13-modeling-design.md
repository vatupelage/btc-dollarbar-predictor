# Modeling Design — 15-Minute Track A (3-class softmax, purged CV, calibrated, G1–G5)

**Project:** btc-dollarbar-predictor (primary goal = strong, cost-aware tradable signal on the BTCUSDT **15-minute** chart)
**Sub-project:** Modeling — trains directional models on the frozen features/labels panel, evaluates them against the five-gate contract on the walk-forward validation folds, and (only after sign-off) touches the held-out block exactly once to emit the gate-by-gate verdict.
**Date:** 2026-07-13
**Status:** Approved for spec review
**Depends on:** Features & Labels (DONE, merged `043b1f1`) — `data/features/BTCUSDT-15m-features.parquet`, `data/labels/BTCUSDT-15m-labels.parquet`, and the frozen `config/` (`pre-registration-v1`). Held-out label seam already NaN'd.

> **Framing.** This is the first cycle that produces an *actual verdict* rather than infrastructure. The features/labels layer proved the data is clean and causal and locked the cost/gate contracts; this layer asks the only question that matters — **is there a directional edge that survives the most-conservative cost stack at 15m?** The honest prior, given raw-return ACF ≈ 0 and a ~22 bp economic threshold, is a **kill at short horizons with anything real (if it exists) living at h = 8–16.** A well-measured "no edge after costs" is a success of the pipeline, not a failure of the project. We build toward the verdict, not past it.

## Goal

A reproducible, leak-resistant modeling pipeline that emits:

- Baseline tables (majority / momentum / Markov) on every fold × horizon.
- Tree-model (XGB / RF / LGBM) and LSTM results on the walk-forward **validation folds only** — per-class precision/recall, accuracy (diagnostic), calibration, and the end-to-end G5 expectancy pipeline.
- The single held-out evaluation (exactly one touch) for the one pre-selected `(model, feature set, h, p*)` combination, with the gate-by-gate verdict.
- The inflation-audit table (R5 rows), run **after** the honest-protocol results are recorded.
- `reports/MODELING_REPORT.md` — full comparison, calibration plots, G5 expectancy with CIs, inflation audit, per-regime breakdown, and the explicit verdict.

**Definition of done:** baselines + trees + (conditionally) LSTM evaluated on validation folds and signed off; the held-out block touched once for the pre-selected combination; the verdict written per the frozen contract; no gate edited; no grid expanded after first results.

---

## Held-out discipline (hard, from day one)

- Train/dev/CV code reads **only** rows with `open_time < heldout.start_ms` (`1752696900000`), via `src/splits.py` (`walk_forward_folds`). The persisted parquets contain all bars incl. held-out (features are per-bar causal, so storage is safe); code selects the developable region.
- The held-out block is opened **exactly once**, at build step 6, only for the pre-selected combination fixed by the frozen selection rules — never for exploration, never to "check," never before sign-off.
- `fold-6` long-horizon labeled-bar counts are slightly reduced by the held-out label seam fix — every table surfaces per-`(fold, h)` labeled-bar counts so this is **visible, not silent**.

---

## Pre-registered decisions (locked in config BEFORE any run)

These are the only modeling-layer decisions not yet frozen. R1, R2, R4, R5 are transcription of settled intent; **R3 is decided here — it is not reopened.** No grid may be expanded after first results; any new idea goes to `deferred_followups`, not the grid.

### R1 — Model set
- **Trees:** XGBoost (`multi:softprob`), Random Forest, LightGBM (multiclass) — 3-way softmax over {−1, 0, +1}.
- **LSTM:** 3-unit softmax head over windowed input, on the **same chronological purged folds** as the trees. `StandardScaler` fit **per training fold only**; sequence windows **may not straddle fold boundaries**.
- **Class imbalance:** per-class weights (`balanced` default; one small frozen alternative grid allowed — see R2).
- **Parity note:** Wang's `scale_pos_weight` is binary-only; it survives **only** in the binary-drop-flats replication track used by the inflation audit (R5 Row 0), never in the 3-class protocol.

### R2 — Hyperparameter grids (frozen as literals in `params.yaml`)
- **Trees:** `max_depth ∈ {3, 5, 7}`, `n_estimators ∈ {200, 500}`, `learning_rate ∈ {0.05, 0.1}` (RF: depth/estimators only — no learning rate).
- **LSTM:** `window ∈ {10, 30, 50}`; architecture = exactly the two registered variants:
  1. `LSTM(64) → Dropout(0.2) → Dense(3, softmax)`
  2. `LSTM(50) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(3, softmax)`
  `Adam lr=1e-3`, `batch ∈ {32, 64}`, early stopping `patience=15` on validation loss, class weights in the loss.
- **Class-weight grid (small, frozen):** `{balanced, none}`.
- **Selection rule:** `h`, hyperparameters, weights, and `p*` are ALL selected on **training/validation folds only**. **No grid expansion after first results.**

### R3 — Multiclass calibration for G3 (DECIDED — register as-is)
- **One-vs-rest isotonic regression**, fit on **validation folds**, for the **+1 and −1 classes only** (the traded classes).
- G3 evaluated **per traded class**: post-calibration **Brier ≤ 0.24** and **reliability slope ∈ [0.8, 1.2]** on each of P(+1), P(−1).
- The **0 class is not calibrated and not gated.**

### R4 — Trading policy (3-class)
- Act **long** iff calibrated `P(+1) ≥ p*`; act **short** iff calibrated `P(−1) ≥ p*`; otherwise **flat**.
- `p*` swept on **validation folds only** over `p* ∈ [0.34, 0.80]` step `0.02`. The dead-zone (0-class) probability plays no role beyond losing the argmax.
- G5 expectancy computed on the resulting **±1 trades**, sign-aware funding per `costs.yaml`, evaluated on the **non-overlapping every-h-th-bar subsample** with **block-bootstrap (block = h)** CIs.

### R5 — Inflation-audit row definitions (exact, before results exist)
- **Row 0 (faithful Wang protocol):** single chronological 80/20 split for trees; stratified shuffled split for LSTM; **binary labels (drop flats, θ = 0.005 fixed)**; horizon selected on the **FULL pre-heldout dataset** by min-flat-count; **overlapping-sample metrics; no costs; accuracy as endpoint.**
- **Rows 1–4, fixes applied cumulatively:**
  - **+F2** — train-only horizon selection.
  - **+F3** — chronological purged split for LSTM.
  - **+F1** — purge/embargo + non-overlapping metrics + block bootstrap.
  - **+F4** — 3-class economic labels + G5 net expectancy as endpoint (= our full protocol).
- The audit runs **AFTER** the honest-protocol results are complete and recorded — **never before.**

---

## Verdict contract (three registered outcomes and the committed response to each)

- **KILL** (G5 CI deeply negative, or point estimate ≤ 0 across horizons): write the **kill memo** — what was tested, what the evidence shows, which follow-on hypotheses (triple-barrier branch (b), Track B branch (b)) are or are not licensed by the MFE/MAE and diagnostic evidence. **No grid expansion, no new features, no re-runs.**
- **POSITIVE-BUT-UNCERTAIN** (point estimate > 0, CI LB in `(−0.00055, 0]`): verdict is **proceed-to-paper-trading-spec** as a new gated cycle; **no live capital consideration.**
- **CLEAR PASS** (all gates green including CI LB > 0): write the **live-consideration memo** including the three most likely live failure modes; escalation gates for triple-barrier branch (a) and Track B branch (a) become available.

The most likely honest outcome, given the ACF diagnostics and a 22 bp threshold at 15m, is a **kill at short horizons with anything real living at h = 8–16.** That outcome is a success of the pipeline.

---

## Components

```
config/
└── params.yaml            # EXTEND: modeling: block (R1–R5 literals) — registration commit
src/
├── baselines.py           # majority, last-bar-sign momentum, 4-state Markov (train-fold quantiles)
├── train_trees.py         # XGB/RF/LGBM on CORE then CORE+ADDED; per-fold fit + predict_proba
├── train_lstm.py          # windowed LSTM, per-fold StandardScaler, no cross-boundary windows
├── calibrate.py           # OvR isotonic on val folds for +1/-1 (R3)
└── evaluate.py            # EXTEND: G1–G5 on val folds; p* sweep; per-(fold,h) counts; block bootstrap
scripts/
├── run_baselines.py       # make baselines  -> checkpoint table
├── run_modeling.py        # make modeling    -> trees (+ LSTM after checkpoint)
├── run_heldout.py         # make heldout     -> the single touch (guarded)
└── run_inflation_audit.py # make audit       -> R5 rows (after honest results)
reports/
├── baselines_report.md
└── MODELING_REPORT.md
```

### `src/baselines.py`
Majority-class, last-bar-sign momentum, and a four-state Markov predictor whose states come from **train-fold** return quantiles. Pure; consumes folds from `splits.py`, labels from the labels parquet. No look-ahead in state definitions.

### `src/train_trees.py`
Fits XGB/RF/LGBM per fold on the CORE (Wang-parity) feature set, then CORE+ADDED. Emits `predict_proba` over {−1, 0, +1} per validation fold. Hyperparameters strictly from the `params.yaml` grids. Class weights per R1/R2.

### `src/train_lstm.py`
Built **only after** the tree checkpoint (build step 2 below). Windowed inputs; `StandardScaler` fit per training fold; windows never straddle a fold boundary; early stopping on validation loss; class weights in the loss. Same purged folds as the trees.

### `src/calibrate.py`
OvR isotonic regression fit on validation folds for the +1 and −1 classes only (R3). Produces calibrated `P(+1)`, `P(−1)`; the 0 class passes through uncalibrated and is never gated.

### `src/evaluate.py` (extended)
G1–G5 gate evaluation on validation folds; `p*` selection over the R4 grid on validation folds only; per-`(fold, h)` labeled-bar counts in **every** table; the G5 expectancy pipeline (sign-aware funding, non-overlap every-h-th-bar subsample, block-bootstrap block = h). Consumes `gates.yaml` — never edits it.

---

## Build / run order (cheapest-first; ⏸ = stop-and-report checkpoint)

1. **`src/baselines.py`** — majority, momentum, 4-state Markov on all folds × horizons. ⏸ **Report baseline tables before any ML training.**
2. **`src/train_trees.py`** — XGB/RF/LGBM on CORE, then CORE+ADDED; validation-fold per-class precision/recall, accuracy (diagnostic), calibration, and the G5 expectancy pipeline end-to-end. ⏸ **Checkpoint:** if **no** tree model clears **G1** on validation folds at any horizon on either feature set, report before proceeding — the LSTM decision is made **by the user** at that point, not skipped silently.
3. **`src/train_lstm.py`** — only after the checkpoint above.
4. **`src/evaluate.py` extensions** — gate evaluation (G1–G5) on validation folds; `p*` selection; per-`(fold, h)` labeled-bar counts in every table (fold-6 long-horizon counts reduced by the seam fix — make it visible). ⏸ **Full validation-fold report for user sign-off. Held-out is NOT touched in this step.**
5. **Held-out evaluation** — exactly once, only after sign-off, only for the single pre-selected `(model, feature set, h, p*)` per the frozen selection rules. Emits the gate-by-gate verdict.
6. **Inflation audit** (R5 rows) — after honest results are recorded.
7. **`reports/MODELING_REPORT.md`** — full comparison table (baselines / trees / LSTM × CORE vs CORE+ADDED × h, overlapping vs non-overlapping), calibration plots, G5 expectancy with CIs, inflation-audit table, per-regime breakdown, and the explicit verdict.

---

## Testing (must-haves)
- **Fold isolation (LSTM):** a sequence window is never allowed to straddle a fold boundary; `StandardScaler` statistics come from the training fold only (assert a val-fold value cannot influence a train-fold scaling).
- **Held-out guard:** every training/CV entry point reads nothing at `open_time ≥ heldout.start_ms`; the held-out runner is the only path that opens it, and it is single-touch (assert a second invocation is blocked/flagged).
- **Calibration (R3):** OvR isotonic is fit on val folds for +1/−1 only; the 0 class is untouched; Brier and reliability-slope computations match hand-checked values on a toy.
- **Trading policy (R4):** long iff `P(+1) ≥ p*`, short iff `P(−1) ≥ p*`, else flat; `p*` grid is exactly `[0.34, 0.80]` step `0.02`; trades are the ±1 subset.
- **G5 pipeline:** sign-aware funding flips with side; non-overlap subsample picks every h-th bar; block-bootstrap uses block = h; the `insufficient_evidence` branch fires below 300 trades.
- **Per-(fold,h) counts:** every emitted table carries labeled-bar counts; fold-6 long-horizon reduction is present and correct.
- **Inflation audit (R5):** Row 0 reproduces the faithful Wang protocol (binary drop-flats, θ=0.005, full-data horizon pick, overlapping metrics, accuracy endpoint); each fix row toggles exactly one flaw.

---

## Non-goals (this sub-project)
- **No triple-barrier construction** (gated, D7). No Track B / aggTrades / dollar bars.
- **No feature additions** — the panel is frozen.
- **No held-out access before build step 5.**
- **No gate edits of any kind** — any change to `gates.yaml`/`costs.yaml` after `pre-registration-v1` would be a registration amendment with a dated reason, and none is contemplated here.
- **No grid expansion after first results** — new ideas go to `deferred_followups`.

---

## Risks / open items
- **Tradability, not modeling, is the hard part.** θ_econ ≈ 22 bp at 15m is a high bar; G5 is built to detect an honest null.
- **LSTM is conditional.** If no tree model clears G1 at any horizon on either feature set, the LSTM decision is escalated to the user (build step 2 checkpoint), not made silently.
- **Calibration on val folds** must not leak into the fold's own model selection — isotonic is fit on the validation fold's predictions and used for G3 reporting/p* only, under the same purge/embargo geometry.
- **One held-out touch.** The selection rules must fully determine the `(model, feature set, h, p*)` combination *before* the held-out file is opened; any ambiguity is resolved on validation folds, never on held-out.
