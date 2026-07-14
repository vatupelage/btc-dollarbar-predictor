# btc-dollarbar-predictor

**Cost-aware directional prediction for Binance USDⓈ-M perpetual BTCUSDT on the 15-minute chart.**

A research-grade study run under strict **pre-registration discipline**: gates frozen before
results, controls run even when results "feel decisive", and a held-out block touched *exactly
once* (in this cycle, never — it stays sealed). This repository documents an **honest null
result** and the machinery that produced it.

---

## TL;DR — Cycle 1 verdict: **KILL-for-now** (held-out sealed)

**Zero of 600** pre-registered tree configurations pass all validation gates (G1 ∧ G3 ∧ G4 ∧ G5)
on honest, out-of-sample data.

> The raw directional signal is **real** (shuffled-label null **+1.62e-3 vs null max +7.7e-5**,
> ~57% binary accuracy) but **too small and too unstable to survive 11 bps taker costs at 15m** —
> it sits *below the cost floor*, not absent.

This is not "we found nothing." It is "we measured the thing precisely and it is below the cost
floor." The **held-out block was never opened** and remains the pristine final exam for a future
registered cycle. See [`reports/MODELING_REPORT.md`](reports/MODELING_REPORT.md).

---

## Index of findings

### Start here
| Document | What it is |
|---|---|
| [`reports/MODELING_REPORT.md`](reports/MODELING_REPORT.md) | **The verdict memo** — full KILL-for-now writeup: gate table, the fold-1 leak, temporal-decay analysis, which doors the evidence closes, reopen conditions, held-out status. |
| [`reports/inflation_audit.md`](reports/inflation_audit.md) | **R5 inflation ledger** — naive Wang replication (~57% accuracy) → each registered correction → honest $0-after-costs result. Shows *where* the inflation is (endpoint + calibration provenance), and where it isn't (split hygiene was sound). |
| [`docs/registration_log.md`](docs/registration_log.md) | **Pre-registration log** — every decision with its commit-timestamp proof that it predates the results. The backbone of the discipline. |

### Evidence tables
| Document | What it is |
|---|---|
| [`reports/validation_folds.md`](reports/validation_folds.md) · [`.csv`](reports/validation_folds.csv) | Per-config gate results across the 6-fold purged/embargoed walk-forward (honest, post-leak-fix). |
| [`reports/baselines_report.md`](reports/baselines_report.md) | Baseline floors (majority-class, naive persistence) the model must clear. |
| [`reports/fold_boundaries.md`](reports/fold_boundaries.md) | Anchored expanding fold boundaries, purge/embargo seams. |

### Data & features
| Document | What it is |
|---|---|
| [`reports/data_quality.md`](reports/data_quality.md) | Clean-bar audit: 228,576 15m bars (2020-01 … 2026-07), kurtosis/autocorr diagnostics. |
| [`reports/features_report.md`](reports/features_report.md) · [`reports/feature_readiness.md`](reports/feature_readiness.md) | Feature construction and readiness/leakage checks ([chart](reports/feature_readiness.png)). |
| [`reports/labels_report.md`](reports/labels_report.md) | 3-class economic labels with trained dead-zone; cost-aware θ. |

### Design & protocol
| Document | What it is |
|---|---|
| [`docs/superpowers/specs/`](docs/superpowers/specs/) | Design specs (features/labels, modeling). |
| [`docs/superpowers/plans/`](docs/superpowers/plans/) | Implementation plans (data/bars, features/labels, modeling). |

---

## The central lesson — the fold-1 calibration leak

An initial grid reported **271 "passes."** A control traced that apparent edge to **fold 1** — the
one fold with no earlier fold to calibrate on, which therefore falls back to **in-sample** isotonic
calibration and cherry-picks, with hindsight, the rows that went the predicted way. De-calibration
probe: fold-1 in-sample **+1.80e-3** vs raw **−0.54e-3**. Excluding the in-sample fold from the
decisive gates (registered *Rule 2*) collapsed passes **271 → 32 → 1 clean → 0 all-gates**. It is
now guarded by regression tests (`tests/test_evaluate.py::test_decisive_verdict_excludes_insample_fold1`).

The other five leakage checks came back clean and are pinned by tests. Running the control *after*
the analytical case is exactly why controls exist.

---

## Method (one paragraph)

3-class {−1, 0, +1} economic labels with a trained dead-zone; costs = **11 bps round-trip** (taker
both sides + slippage + sign-aware funding), θ_econ ≈ 22 bps. Anchored expanding **purged +
embargoed** walk-forward (6 folds, purge 16, embargo 48); anchored **out-of-sample** cross-fold
isotonic calibration; non-overlap every-h-th-bar subsampling; circular block-bootstrap (block = h)
CIs; seed 17. Gates frozen at registration: **G1** accuracy edge ≥ 3pp · **G3** Brier ≤ 0.24 &
reliability slope ∈ [0.8, 1.2] · **G4** ≥ 5/6 informative folds positive **and** a non-trending-regime
edge · **G5 (decisive)** net expectancy > 0 **and** bootstrap CI-low > −0.00055 **and** ≥ 300 trades.
60 tree configs × 2 feature sets × 5 horizons = 600. LSTM registered but not trained this cycle.

---

## What would reopen the question

Registered conditions only (anything else is results-chasing):
**(a)** materially lower costs — maker execution with *measured* fills (11 → ~5 bps);
**(b)** sufficient new data accrual;
**(c)** a genuinely different hypothesis class, registered blind.
The sealed held-out is the final exam for whichever is registered next.

---

## Repository layout

```
src/            modules: costs, features, labels, splits, metrics, evaluate, ...
tests/          regression tests incl. the leakage guards (80 passing)
scripts/        run_inflation_audit.py and other entry points
config/         gates.yaml (frozen), params
reports/        all findings (see index above)
docs/           registration_log.md + design specs & plans
data/           gitignored (regenerable: raw klines, bars, features, labels)
```

Tags: `modeling-cycle-1-closed` · `modeling-registration-v1` · `pre-registration-v1`.

*Reproduce tests:* `PYTHONPATH=. .venv/bin/python -m pytest`
