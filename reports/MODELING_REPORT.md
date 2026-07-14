# Modeling Report — Cycle 1 Verdict: **KILL-for-now** (held-out sealed)

*Binance USDⓈ-M perpetual BTCUSDT, 15-minute chart. Cost-aware directional prediction.
Registered under `modeling-registration-v1`; all decisions and their timestamps are in
`docs/registration_log.md`. This memo documents an honest null result.*

---

## Verdict

**Zero of 600 pre-registered tree configurations pass all validation gates** (G1 ∧ G3 ∧ G4
∧ G5) on honest, out-of-sample data. Per the insufficiency rule pinned blind before the
corrected grid ran (registration `6f11127`), the cycle verdict is **KILL-for-now**. The
**held-out block was never opened** and remains sealed as a standing asset for a future
registered cycle.

> **The honest one-line summary:** the model's raw signal is real (shuffled-label null:
> **+1.62e-3 vs null max +7.7e-5**) but **too small and too unstable to survive taker costs
> at 15-minute horizons** — the market is efficient at the margin we can access from klines.

This is not "we found nothing." It is "we measured the thing precisely and it is below the
cost floor." That distinction is what makes the next project better-aimed.

---

## 1. What was built and registered

- **Endpoint:** cost-aware. 3-class labels {−1, 0, +1} with a trained dead-zone; economic θ
  (taker both sides + slippage + pro-rata funding = **11 bps round-trip**, θ_econ ≈ 22 bps).
  G5 net expectancy after costs is decisive.
- **Protocol:** anchored expanding **purged + embargoed** walk-forward (6 folds, purge 16,
  embargo 48); anchored cross-fold **out-of-sample** isotonic calibration; non-overlap
  every-h-th-bar subsampling; circular block-bootstrap (block = h) CIs. Seed 17.
- **Gates (frozen at registration):** G1 accuracy edge ≥ 3pp; G3 Brier ≤ 0.24 & slope ∈
  [0.8, 1.2]; G4 ≥ 5/6 informative folds positive **and** a non-trending-regime edge; G5
  net expectancy > 0 **and** CI-low > −0.00055 **and** ≥ 300 trades.
- **Model set:** 60 tree configs (XGBoost / RandomForest / LightGBM) × 2 feature sets × 5
  horizons = 600. The LSTM was registered but **not trained this cycle** (Checkpoint-2
  ruling); training it after the survivor table existed would have expanded the selection
  surface post-hoc.

## 2. The honest result

| gate | configs clearing it (of 600) |
|---|---|
| G1 ≥ 3pp (directional) | 145 |
| G3 calibration | 414 |
| **G4 fold-stability** | 2 |
| G5 clean (CI-low > 0) | 1 |
| **all gates together** | **0** |

The two binding constraints — G4-stability and a clean money-CI — **never land on the same
config**. This is **not** a data-starvation result: every config has ≥ 300 out-of-sample
trades (thousands, at the fallback operating point). We have ample trades; the honest
expectancy after 11 bps costs is simply **negative or statistically indistinguishable from
zero**, and stability fails almost universally (2/600). Full table: `reports/validation_folds.md`.

## 3. The leak we caught — and why the first run lied

An initial grid reported **271 "passes."** A control ranked the survivors' apparent edge
against a null; the winner's profit was carried by **fold 1**, the one fold with no earlier
fold to calibrate on, which therefore falls back to **in-sample** isotonic calibration
(fit on its own outcomes, then applied to the same rows to pick trades). The de-calibration
probe was unambiguous:

> fold-1 **in-sample calibrated**: 327 trades, mean_net **+1.80e-3** (positive)
> fold-1 **raw / uncalibrated**:  1038 trades, mean_net **−0.54e-3** (negative)

The in-sample map cherry-picks, with hindsight, the rows that went the predicted way —
look-ahead **inside** the fold, feeding the decisive statistic. It was systematic (fold 1 is
the earliest, highest-volume fold). Per the pre-registered Rule 2, we **excluded the
in-sample fold from the decisive G5/G4** (restoring the registered out-of-sample intent —
not a gate change), re-ran the full grid, and reset all conclusions. Passes collapsed
**271 → 32 → 1 clean → 0 all-gates**.

The other five leakage checks came back clean and are now **guarded by regression tests**
(no train-label/val overlap at h=8/16; `open_time` join + hand-verified forward-return
shift; non-overlap mask + block=h; feature as-of via bit-identical truncated recompute;
shuffled-label null). The audit worked exactly as designed: its fold-1 robustness sub-check
existed precisely to catch the one fold where OOS calibration is impossible, and it did.

## 4. Inflation audit (R5) — where the inflation actually is

Full ledger: `reports/inflation_audit.md`. Headline: a faithful naive replication tops out
at **~57% binary directional accuracy** (majority ~51%). The instructive finding is **where
the inflation is and isn't**:

- **Split hygiene was already sound.** The rigor corrections (train-only horizon, purged CV,
  embargo + bootstrap) do **not** strip the accuracy edge — it stays ~52–57%. For trees on
  this data, the classic Wang split-leakage critique does not bite.
- The inflation is at **the endpoint** (a 6pp accuracy edge is worth **$0** after 11 bps
  costs — accuracy is not profitability) and in **the fold-1 calibration leak** (271 → 0).

## 5. Temporal decay — the predicted pattern does **not** hold

Registration mandated a per-calendar-year decay analysis. The hypothesis (edge in 2020–21,
single-digit trades now) **is refuted** once fold 1 is excluded. Honest OOS example
(the clean-CI config, lightgbm core h4):

| year | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| trades | 39 | 143 | 28 | 76 | 31 |
| mean_net | −3.1e-4 | −2.3e-4 | +1.3e-3 | **+5.0e-3** | **+5.2e-3** |

The weak positive edge is **recent (2023–25)**, not historical, and 2024/25 carry 76/31
trades (not single-digit). The apparent "2020–21 concentration" from the contaminated run
was the in-sample fold-1 artifact (2021 shows ~1000 trades all-folds vs ~40 OOS). So decay
is **not** the reason for the kill. The reason is stronger and simpler: the OOS edge — even
where recent and positive — is **too small and too fold-unstable** to clear the gates (the
clean-CI config is *negative* in 2021–22, which is exactly why G4-stability fails). The
signal sits **below the cost floor**; it is not a stale signal behind us in time.

## 6. Which doors the evidence closes

A kill that leaves every door ajar is not a kill. Walking each registered follow-on:

- **Triple-barrier / stop-out relabeling (branch b): NOT licensed.** The MFE/MAE stop-out
  audit shows favorable and adverse excursions are **symmetric** at both horizons
  (median MFE ≈ median MAE, difference −0.0000; 83–88% of bars have MFE > round-trip cost).
  The moves are big enough to clear costs, but there is **no harvestable asymmetry** — and
  capturing the favorable side requires the directional predictability we have shown is
  economically absent. The failure is **cost-dominance + no directional edge, not
  fixed-horizon endpoint labeling**. A triple-barrier scheme would re-price the same
  symmetric, unpredictable excursions and inherit the same missing edge.
- **Track B / aggTrades microstructure features (branch b): NOT licensed on
  feature-starvation grounds.** The failure signature — G4 instability plus expectancy
  indistinguishable from zero at 11 bps — is not a feature-starvation signature; a real
  ~6pp directional edge already exists from klines and is simply below the cost line. There
  is no written hypothesis that microstructure features would flip a cost-dominated,
  stability-failing result. Track B's real lever is **maker execution (lower cost)**, not
  richer features — see reopen condition (a).
- **LSTM: remains untrained, licensed by the Checkpoint-2 ruling.** It does not reopen the
  question; adding it now would expand the selection surface with configs drawn after
  results were seen. It is available for a future registered cycle.

## 7. What would legitimately reopen the question

Registered conditions, so the next step is discipline and not vibes. Anything **not** on
this list is results-chasing:

- **(a) Materially lower costs.** A maker-execution model with *measured* fill rates (Track B
  territory). Moving 11 bps → ~5 bps changes θ_econ enough to re-ask the question honestly —
  the ~6pp accuracy edge is real, so a lower cost floor is the single most plausible way it
  becomes tradable.
- **(b) Sufficient new data accrual.** Enough fresh bars (accruing weekly) to power a new
  registered cycle evaluated once against the **still-sealed held-out**.
- **(c) A genuinely different hypothesis class.** A different substrate or horizon regime,
  **registered blind** as a new cycle before any evaluation.

## 8. Held-out status

**Sealed. Never opened this cycle.** It remains the pristine final exam for whichever of the
reopen conditions above is registered next. The discipline that kept it closed on a null
result is what makes it worth something later.

---

*Artifacts: `reports/validation_folds.md` (gate table), `reports/inflation_audit.md`
(R5 ledger), `reports/baselines_report.md` (floors), `docs/registration_log.md`
(all pre-registered decisions with commit-timestamp proofs).*
