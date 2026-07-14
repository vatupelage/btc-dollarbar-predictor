# Registration Log

Chronological, append-only record of pre-registered research decisions and any
later amendments. Each entry is dated. The **commit that adds an entry is the
timestamp proof** that the decision predates the work it governs — cite these
in the final report's methods section. Amendments are added, never edited over.

---

## 2026-07-10 — Features & Labels pre-registration (`pre-registration-v1`)

Freezes the cost model, the verdict contract, and the features/labels/splits
parameters **before** any implementation planning or modeling.

**Artifacts frozen by this entry:**
- `config/costs.yaml` — most-conservative stack (taker both sides + slippage + pro-rata funding).
- `config/gates.yaml` — the five-gate verdict contract (G1–G5); G5 decisive.
- `config/params.yaml` — reconciled `volatility` / `labels` / `features` / `splits` blocks.
- `docs/superpowers/specs/2026-07-10-features-labels-design.md` — the design (D1–D10).

**Design summary (see spec for full text):** σ_robust = EWMA span 96 is the single
volatility definition; fixed-horizon 3-class labels {−1,0,+1} with a trained dead-zone;
economic θ primary (horizon-dependent, symmetric) with vol_scaled as a train-only,
non-persisted ablation; MFE/MAE path stats persisted for diagnostics + the triple-barrier
promotion gate (triple-barrier itself is gated, pre-parameterized, and built by re-scan —
not reconstructable from MFE/MAE aggregates); anchored expanding purged+embargoed
walk-forward; funding applied sign-aware in G5 expectancy.

**Decisions resolved in the spec-review exchange, recorded here for the registration history:**

1. **G5 CI-lower-bound floor = −0.00055** (= −`round_trip_fixed`/2), restored per the
   master registration — **not** 0.0. An authorship-time draft proposed 0.0 ("stricter is
   safer"); rejected on two grounds: (a) *principled* — gate values are frozen at
   registration and tightening-after-the-fact establishes that gates are editable, which
   this discipline forbids in both directions; (b) *practical* — a 0.0 floor demands ~t-stat 2
   on per-trade returns at 300 trades, which at 15m horizons with ~22bp thresholds would
   kill nearly any real-but-modest edge indistinguishably from a true null, collapsing the
   intended three-way outcome space (clear pass / positive-but-uncertain / clear kill) into
   near-always-kill. The floor's job is to separate "point-positive, CI slightly straddling
   zero → proceed with more data" from "CI deeply negative → kill." G5 also keeps the
   point-estimate `net_expectancy > 0` requirement and the ≥300-trade minimum
   (below which the verdict is `insufficient_evidence`, not pass and not fail-for-tweaking).

2. **Walk-forward tiling: 7-segment (seed + 6 equal validation blocks), K = 6.** This is a
   **logged deviation from the registered 8 folds.** Reason: 6 keeps each validation block
   ≈289 days (`val_block_bars = 27755`), preserving enough ±1-class events per fold for the
   ≥300-trade G5 floor and stable per-fold expectancy CIs; 8 would thin per-fold counts.
   The tiling is fully determined by two already-registered facts (data start,
   `heldout.start_ms = 1752696900000`), so it introduces zero researcher DoF. `splits.py`
   emits the literal per-fold boundary timestamps to `reports/fold_boundaries.md` at build
   time; the boundary-audit test asserts against those literals (same immutability pattern as
   the held-out boundary). G4's stability threshold is set to match: ≥5 of 6 folds positive.

**Prior registered fact referenced above (from Phase 0-1, commit 056c3a1):** the immutable
held-out boundary `heldout.start_ms = 1752696900000` (2025-07-16T20:15:00Z).

---

## 2026-07-13 — Modeling pre-registration (`modeling-registration-v1`)

Freezes the model set, hyperparameter grids, calibration method, trading policy, and
inflation-audit row definitions **before** any model is trained or any result is seen.
Same evidentiary logic as `pre-registration-v1`: the commit that adds this entry is the
timestamp proof that the contracts predate the implementation. The five-gate verdict
contract (`gates.yaml`) and the cost model (`costs.yaml`) are **unchanged** — this entry
adds a `modeling:` block to `params.yaml` and does not touch any frozen gate or cost value.

**Artifacts frozen by this entry:**
- `config/params.yaml` — new `modeling:` block (R1–R5 literals; grids never expanded post-results).
- `docs/superpowers/specs/2026-07-13-modeling-design.md` — the modeling design (R1–R5 + verdict contract + build order).

**Registration items:**

- **R1 — Model set.** Trees: XGBoost (`multi:softprob`), Random Forest, LightGBM (multiclass), all 3-way softmax over {−1,0,+1}. LSTM with a 3-unit softmax head on the same chronological purged folds (`StandardScaler` fit per training fold only; windows may not straddle fold boundaries). Class imbalance via per-class weights (`balanced` default + a `{balanced, none}` frozen alternative). Wang's binary `scale_pos_weight` survives **only** in the binary-drop-flats replication track (R5 Row 0).
- **R2 — Hyperparameter grids (literal).** Trees: `max_depth ∈ {3,5,7}`, `n_estimators ∈ {200,500}`, `learning_rate ∈ {0.05,0.1}` (RF: depth/estimators only). LSTM: `window ∈ {10,30,50}`; the two registered architectures; `Adam lr=1e-3`; `batch ∈ {32,64}`; early-stopping patience 15 on val loss; class weights in the loss. **All selection (h, hyperparameters, weights, p\*) on train/val folds only. No grid expansion after first results — new ideas go to `deferred_followups`.**
- **R3 — Calibration (DECIDED here, not reopened).** One-vs-rest isotonic regression, fit on validation folds, for the **+1 and −1 classes only**. G3 evaluated per traded class: post-calibration Brier ≤ 0.24 and reliability slope ∈ [0.8, 1.2]. The 0 class is not calibrated and not gated.
- **R4 — Trading policy.** Act long iff calibrated `P(+1) ≥ p*`; short iff calibrated `P(−1) ≥ p*`; else flat. `p*` swept on validation folds only over `[0.34, 0.80]` step `0.02`. G5 expectancy on the resulting ±1 trades, sign-aware funding per `costs.yaml`, evaluated on the non-overlapping every-h-th-bar subsample with block-bootstrap (block = h) CIs.
- **R5 — Inflation-audit rows (exact, before results exist).** Row 0 = faithful Wang protocol (chronological 80/20 trees; stratified-shuffled LSTM; binary drop-flats labels, θ=0.005; horizon selected on the FULL pre-heldout data by min-flat-count; overlapping metrics; no costs; accuracy endpoint). Rows 1–4 apply fixes cumulatively: +F2 (train-only horizon) → +F3 (chronological purged LSTM) → +F1 (purge/embargo + non-overlap metrics + block bootstrap) → +F4 (3-class economic labels + G5 net expectancy = our full protocol). **The audit runs AFTER the honest-protocol results are complete and recorded — never before.**

**Verdict contract (three registered outcomes + committed response):** KILL (G5 CI deeply negative or point estimate ≤ 0 across horizons) → kill memo, no grid expansion / no new features / no re-runs. POSITIVE-BUT-UNCERTAIN (point estimate > 0, CI LB in (−0.00055, 0]) → proceed-to-paper-trading-spec as a new gated cycle, no live capital. CLEAR PASS (all gates green incl. CI LB > 0) → live-consideration memo with the three most likely live failure modes; triple-barrier branch (a) and Track B branch (a) escalation gates unlock. Most likely honest outcome: kill at short horizons with anything real living at h = 8–16 — a success of the pipeline.

**Held-out discipline (restated):** train/CV reads only `open_time < heldout.start_ms`; the held-out block is touched **exactly once**, at build step 5, only for the single pre-selected `(model, feature set, h, p*)` combination fully determined by these rules before the file is opened.

**Non-goals:** no triple-barrier construction, no Track B / aggTrades, no feature additions, no held-out access before sign-off, **no gate edits of any kind.**

---

## 2026-07-13 — Clarification: G3 validation-fold evaluation is out-of-sample (not a gate change)

Recorded at the modeling build's Checkpoint 1, before Task 6 (evaluate) is built.

**Decision:** the DIAGNOSTIC validation-fold G3 calibration is evaluated **out-of-sample** — the OvR isotonic models are fit on earlier walk-forward folds' validation predictions and G3 (Brier, reliability slope) is scored on the *current* fold's validation predictions (anchored cross-fold). Fold 1 has no prior fold, so its G3 falls back to in-sample and is **visibly flagged in the report table** (not a footnote).

**Why this is a clarification, not an amendment:** R3 (`modeling-registration-v1`) pins *what* G3 measures — OvR isotonic fit on validation folds, Brier ≤ 0.24, reliability slope ∈ [0.8, 1.2], traded classes only — but is **silent on the eval-split mechanics**. Fitting isotonic and scoring G3 on the *same* fold is in-sample: isotonic is flexible enough to near-perfectly calibrate the data it was fit on, so that column would read ~always-pass and carry zero information at the checkpoint where it is consulted (a self-grading exam). Choosing an out-of-sample split implements an unregistered mechanic correctly; it changes **no** registered gate value and no threshold. The **decisive** held-out G3 (final test) is out-of-sample regardless (isotonic fit on the last validation fold, applied to held-out).

**No gate value changed.** G3 thresholds remain `brier_max = 0.24`, `slope_range = [0.8, 1.2]` per `config/gates.yaml`.

---

## 2026-07-13 — Clarification: p* selection maximizes mean_net subject to the trade floor (not a gate change)

Recorded during the modeling build, before the full tree grid is run. Prompted by a real-data probe that exposed a degenerate selector.

**Decision:** on the validation folds, the trading threshold `p*` is selected as the value that **maximizes pooled net expectancy (mean_net) among the p* whose pooled ±1-trade count is ≥ the G5 minimum (`min_trades = 300`)**. If **no** p* in the grid clears the trade floor, the config is `insufficient_evidence` and the reported operating point is the p* with the **most trades** (most evidence; ties broken toward the lower p*) — never a cherry-picked low-volume point.

**Why:** R4 (`modeling-registration-v1`) registers *how p\* is swept* (`[0.34, 0.80]` step `0.02` on validation folds) but **not the selection objective**. A naive max-mean_net selector with no trade floor climbs to the top of the p*/volume curve where 1–4 lucky trades produce a spuriously large mean — a pure selection artifact. Constraining selection to operating points the verdict can actually evaluate (≥ 300 trades) removes the artifact and surfaces the honest fail/insufficient result. Selecting on the **point estimate** (mean_net) — not on the block-bootstrap CI lower bound that G5's decisive condition tests — deliberately keeps the selector and the verdict statistic **separate**, so the CI remains an independent test the selected operating point must survive (avoids the "chosen to pass the gate" critique). This changes **no** registered gate value; `min_trades = 300` and the CI floor `-0.00055` are unchanged, read from `config/gates.yaml`.

---

## 2026-07-14 — Checkpoint-2 rulings: G4 regime clause, held-out selector, LSTM deviation, and the post-audit decision rule

Recorded at modeling Checkpoint 2 — **after** the validation grid ran (600 tree configs) but **before** the G4 non-trending-regime clause is computed, before the six-check leakage audit, and before any held-out access. The grid surfaced a subset of h=8/16 configs passing G5-clean (CI-low > 0) and the G4 fold-clause (≥5/6 folds). Two registered items were found under-specified/unbuilt at C2 and are pinned here so nothing downstream is a judgment call:
- G4's second clause (non-trending-regime edge) was implemented **nowhere** in code — `g4_stability` computed only the fold count. G4 was therefore *un-certifiable*, not failing.
- The rule reducing 600 configs to the single held-out config was under-specified.

**Ruling 1 — G4 non-trending-regime clause = the registered calendar map (not ADX).** Non-trending regimes are the pre-registered named calendar windows from the master registration: the **2022** (bear/deleveraging) and **2023** (recovery/chop) windows, taken as date literals:

> non-trending = bar `open_time` ∈ [2022-01-01, 2024-01-01) UTC = `[1640995200000, 1704067200000)` ms (the contiguous 2022 ∪ 2023 span).

The clause passes for a config iff its pooled validation trades — the *same* non-overlap-subsampled (±1)-class trades G5 scored, at that config's selected `p*` — whose bar `open_time` falls in that span have **mean_net > 0** across **≥ 30** such trades. Fewer than 30 → *insufficient evidence* → clause **NOT clear** (counts as G4 not passing, never as pass). Rationale: the calendar map predates every result and every downloaded bar (maximally results-blind), whereas an ADX(lookback, cutoff) definition would be chosen *today* with survivor tables already on screen. ADX-style regime tagging is licensed as a future ablation, not this cycle's gate.

**Ruling 2 — held-out config selector: filter by all validation gates, then rank by mean_net.** Among configs passing **G1 ∧ G3 ∧ G4 (both clauses) ∧ G5-clean** on validation, select **max pooled `mean_net`**; ties → longer `h` → more trades. Ranking is on the **point estimate (mean_net)**, mirroring the registered p\*-selector precedent (2026-07-13 clarification): select on the point estimate, keep the block-bootstrap CI as the independent test the selection must then survive. It also minimizes selecting-with-the-answer-visible — the C2 survivor table exposed the CI-low ordering of survivors but *not* their mean_net ordering, so ranking by mean_net is the one rule whose winner is not currently on screen.

**Ruling 3 — LSTM not trained this cycle (logged deviation from R1).** R1 (`modeling-registration-v1`) registered a conditional LSTM in the model set; Checkpoint 2 reserved the training decision. Training it now — after the survivor table exists — would expand the selection surface post-hoc with ~200 configs drawn *after* results were seen. **LSTM is not trained this cycle by the checkpoint-2 ruling**; this limits the selection surface and preserves selector integrity. It remains available for a future registered cycle.

**Post-audit decision rule (pinned before the audit runs):**
1. Leakage audit clean **AND** the selected config clears G4 (both clauses) → **one** held-out touch, on the single config the selector (Ruling 2) picks, at its validation-selected `p*`.
2. Leakage audit finds a leak → **fix, re-run the full grid, all conclusions reset** — no held-out touch on leaked results.
3. Audit clean **but** no config clears G4 (both clauses) → **KILL memo on validation evidence; held-out stays sealed** for a future cycle.

**No gate value changed.** G1 (≥3pp), G3 (Brier ≤ 0.24, slope ∈ [0.8, 1.2]), G4 (`min_folds_positive = 5`, non-trending regime required), G5 (mean_net > 0, CI-low > −0.00055, ≥ 300 trades) remain exactly as in `config/gates.yaml`. Rulings 1–2 implement previously-unregistered *mechanics* (the regime literal window + trade floor; the config-ranking statistic); Ruling 3 is a logged deviation. Sequencing: this commit → build + run the G4 regime clause on the survivors → six-check leakage audit → apply the post-audit rule.

---

## 2026-07-14 — Leakage audit outcome: Rule-2 leak-fix (in-sample fold excluded from the decisive verdict), G4 fold-clause harmonization, and the validation-insufficiency verdict

Recorded at Checkpoint 3, **after** the six-check leakage audit on the selector's pick (`xgboost · core_added · h8 · d7|n200|lr0.05 · none`, p\*=0.50) but **before** the corrected grid is re-run and before any held-out access. Audit checks #1 (fold-seam overlap), #3 (open_time join + hand-computed forward-return shift), #4 (non-overlap mask + bootstrap block=h), #5 (feature as-of via truncated recompute, bit-identical) and #6 (shuffled-label null: real +1.62e-3 exceeds all 5 permutation nulls) came back **clean** — no feature/label look-ahead, and the raw signal is real versus permuted labels. Check #2's fold-1 robustness sub-check found the leak.

**The leak (evidence).** The selected config's G5 pass is carried by fold 1, the one fold with **no earlier fold to calibrate on**, which therefore falls back to **in-sample** isotonic calibration (fit on fold-1's own validation outcomes, then applied to those same rows to select trades). Per-fold trades at p\*=0.50: fold 1 = **327** (72.5% of 449), folds 2–6 = 99 / 17 / 4 / 3 / 1. De-calibration probe on fold 1:

> fold-1 **in-sample calibrated**: 327 trades, mean_net **+1.80e-3** (positive)
> fold-1 **raw / uncalibrated**:   1038 trades, mean_net **−5.36e-4** (negative)

The in-sample isotonic map cherry-picks, with hindsight, the rows that went the predicted way; that manufactures the positive expectancy. Because the same fold's rows are used for trade selection and for scoring, this is look-ahead **inside** fold 1, and it feeds the **decisive** pooled G5 statistic and its 300-trade floor. This is systematic across the grid (fold 1 is the earliest, highest-volume fold at these p\*), so it inflates the grid-wide pass count (271) the same way.

**This is Rule 2 of the 2026-07-14 post-audit rule** (audit finds a leak → fix, re-run the full grid, all conclusions reset). Held-out stays **sealed**. The prior validation conclusions — including the 271 "passes" and the selector's pick — are **reset**; no held-out touch on leaked results.

**Fix 1 (leak-fix, restoration of registered intent — not a gate change).** The 2026-07-13 G3 clarification registered that calibration is **out-of-sample**; fold 1's in-sample fit was an explicitly-**flagged fallback**, never intended to feed the verdict. Therefore: fold 1's in-sample-calibrated trades are **excluded from the decisive pooled G5** (expectancy, block-bootstrap CI, and the ≥300-trade floor), from the **p\*-selection pooling**, and from the **G4 fold tally**. Fold 1 remains (a) a **flagged diagnostic** in the report tables and (b) **valid calibration-training data** for fold 2's isotonic fit (that use is out-of-sample for fold 2 and is not touched). No gate value changes; the evaluation scope is corrected to match the registered OOS intent. Evidence of record: the de-calibration probe above.

**Fix 2 (G4 fold-clause harmonization to the already-registered regime-clause floor — not a new threshold).** The 2026-07-14 G4 regime clause registered that **< 30 in-window trades = insufficient evidence = not-clear**. The two clauses of G4 must share one evidentiary standard, so the **same 30-trade floor** applies to the fold clause: a fold with **< 30 (OOS) trades is uninformative** — neither positive nor negative — and an uninformative fold **cannot count** toward the positive tally. The registered `min_folds_positive = 5` is **unchanged**; because fold 1 (in-sample) is non-evaluable for the verdict and now cannot count, the fold clause is assessed over the 5 OOS folds, i.e. all five must be informative (≥ 30 trades) **and** positive. The number 30 is not chosen with survivor tables on screen — it is the identical floor registered blind two days ago; this is harmonization, not tightening.

**Pre-committed validation-insufficiency verdict (pinned blind, before the corrected grid runs).** Stripping fold 1 leaves ~124 OOS trades for the current selection, and likely similar across the grid. The verdict contract never registered what *validation-level* insufficiency means, so it is pinned now: **if no config passes all gates (G1 ∧ G3 ∧ G4-both-clauses ∧ G5-clean) with ≥ 300 OOS trades at any p\*, the cycle verdict is KILL-for-now on grounds of insufficient tradable evidence** — held-out stays **sealed**, the memo documents what the honest grid showed, and any future cycle (more data accruing weekly, or a registered redesign) inherits the pristine sealed held-out. This is neither a clean pass nor a clean directional kill; it is insufficiency, decided before the numbers are visible.

**Reporting requirements for the re-run.** (a) The validation report and the eventual memo must show, for the selected config, **trades and mean_net per calendar year** — not only per fold — because the per-fold decay (327 → 99 → 17 → 4 → 3 → 1, folds being chronological) may reflect a real edge that fired in 2020–21 and is untradable at single-digit volume in 2024–25. (b) The memo (whichever kind) must address **temporal decay** explicitly: the stated goal is entering trades **now**, and "statistically real in 2021" does not serve that.

**No registered gate value changed.** G1 (≥ 3pp), G3 (Brier ≤ 0.24, slope ∈ [0.8, 1.2]), G5 (mean_net > 0, CI-low > −0.00055, ≥ 300 trades), and G4 `min_folds_positive = 5` all remain as in `config/gates.yaml`. Fix 1 corrects evaluation **scope** to the registered OOS intent; Fix 2 propagates the already-registered 30-trade floor to G4's second clause. `config/gates.yaml` G4 is updated to encode `min_trades_per_fold: 30` (the same literal) and the OOS-only scope, so the file matches this entry.
