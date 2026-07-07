# Phase 0–1 Design — Environment, Data Acquisition & Dollar-Bar Construction

**Project:** btc-dollarbar-predictor
**Sub-project:** Phase 0–1 (the first checkpoint block of the 8-phase master spec)
**Date:** 2026-07-07
**Status:** Approved for spec review

> This is sub-project 1 of the master build described in the project brief (Wang 2025 replication with flaw-fixes F1–F4). It covers **only** Phase 0 (environment + data) and Phase 1 (dollar bars). Modeling, labels, splits, gates, and costs are later sub-projects, each with its own spec → plan → build → report → sign-off cycle. The master brief is the parent design document; this spec does not restate it.

## Goal

Produce a reproducible, streaming pipeline that downloads the full BTCUSDT USDⓈ-M futures aggTrades history, builds full-resolution $1,000,000 dollar bars from it without ever holding more than one chunk in memory, validates data integrity, and emits two reports for user sign-off before any modeling begins:

- `reports/data_quality.md`
- `reports/threshold_selection.md`

**Definition of done for this sub-project:** both reports exist, are reviewed by the user, and the full-history bar set is persisted and resumable. No labels, features, or models are built here.

## Hard constraints (from environment probe)

| Resource | Value | Consequence for design |
|---|---|---|
| RAM | 7.4 GB total, ~6 GB usable | Streaming is mandatory; never materialize a full month of trades or the full bar set in memory. |
| Disk | 874 GB free / 1 TB | Full-history aggTrades is ~100–200 GB compressed, several hundred GB uncompressed. Must delete raw zips after bar extraction; keep checksums + manifest. |
| CPU | 16-core Ryzen 7735HS | Ample for I/O + bar aggregation. |
| GPU | RTX 4060 Laptop (CUDA) | Used later (LSTM). `torch` installed as CUDA build. |
| Python | 3.12.3, venv OK | Satisfies "3.11+". |
| Git | initialized this sub-project | Reproducibility spine. |

## Pre-registered decisions (locked in `config/params.yaml` BEFORE any run)

These are written down now and are **not** adjusted after seeing results (research principle: zero look-ahead, no post-hoc tuning).

1. **Data scope:** full history, Sep 2019 (futures launch) → current partial month.
2. **Bar threshold (replication track):** `theta = 1_000_000` USD quote volume, exactly per thesis. This is the headline like-for-like track.
3. **Bar threshold (calibrated track):** volume-adaptive `theta_t = f × trailing-30-day-median daily quote volume`, `f` chosen a priori so the recent period matches the replication bar rate. **Ablation only**, built later; the *rule* is registered now, the field for `f` is present in params.yaml.
4. **Training decimation:** decimation is performed by **subsampling anchor points (label positions), never by thinning the underlying bar series.** Features and sequence windows are always built from true consecutive full-resolution bars. Pre-registered knob = **training-row budget `B = 2_500_000`** for tree models (LSTM anchor budget set in its own sub-project). The stride is expressed as a **formula, not a hand-set number:** `s = ceil(total_bars / B)`, evaluated once at bar-build completion and recorded automatically to `data/bars/decimation.json` (`params.yaml` stays immutable). `B` is a memory/compute constant, never tuned on accuracy. **Invariant:** evaluation metrics are always computed on the non-overlapping every-h-th-bar subsample regardless of `s`, so the decimation choice provably cannot influence how results are measured.
5. **Raw-data retention (validated-delete):** a month's raw zip is deleted **only after that month's bars pass validation** — monotonic `close_time` **and** an OHLC/volume cross-check against the same month's 1m klines within tolerance. Per-file checksum and a manifest row are always retained; bars are immutable once written. Disk (874 GB) holds the full compressed set, so deletion is a safety-gated cleanup — a builder bug never forces re-downloading validated months.

`params.yaml` is created in this sub-project with these fields populated. `gates.yaml` and `costs.yaml` are authored in later sub-projects, before modeling, per the master execution order.

## Repository layout (created here)

```
btc-dollarbar-predictor/
├── config/            # params.yaml (populated); gates.yaml, costs.yaml (later)
├── data/raw/          # aggTrades zips — TRANSIENT, deleted after extraction
├── data/bars/         # dollar bars, parquet partitioned by month (immutable)
├── data/klines/       # 1m klines, cross-check/plots only — never model input
├── src/
│   ├── download.py
│   ├── bars.py
│   └── validate.py    # data-quality checks + gaussianity report
├── reports/
├── tests/
├── requirements.txt   # pinned
├── Makefile
└── docs/superpowers/specs/
```

Later sub-projects add `features.py`, `labels.py`, `splits.py`, `baseline_markov.py`, `train_trees.py`, `train_lstm.py`, `evaluate.py`, `report.py`.

## Components

### 1. `download.py` — streaming acquisition
- **Source:** `https://data.binance.vision/data/futures/um/monthly/aggTrades/BTCUSDT/` for complete months; `.../daily/...` for the current partial month.
- **Per file:** download zip → download published `.CHECKSUM` (SHA256) → verify → record manifest row `{filename, url, bytes, sha256, verified, downloaded_at}`.
- **Interface:** `download_month(year, month) -> Path | None`; `iter_history() -> Iterator[Path]` yields file paths oldest-first. Skips files already present + verified (idempotent, resumable).
- **Does not** parse or hold trade rows; only fetches bytes.
- Also fetches 1m klines for the same range into `data/klines/` (cross-check/plots only, explicitly flagged never-model-input).

### 2. `bars.py` — streaming dollar-bar builder
- **Input:** one zip path at a time, read **chunk-wise** (pandas `read_csv(chunksize=...)` over the zip's CSV, or streaming zip reader). Never load a whole month.
- **Algorithm:** accumulate `quote = price × qty` in trade-time order; close a bar when cumulative quote ≥ `theta`. The overshooting trade closes the bar and belongs to it (no trade splitting). Carry partial-bar state across chunk and month boundaries.
- **Per-bar fields (11):** `open, high, low, close, open_time, close_time, n_trades, quote_volume, base_volume, buy_quote_volume, sell_quote_volume`. Buy/sell split via `is_buyer_maker` (taker-buy = `is_buyer_maker == False`).
- **Persistence:** each month's completed bars are written to `data/bars/{symbol}-YYYY-MM.parquet` **exactly once** (immutable; temp → atomic rename). A `bars_state.json` checkpoint (carry-over accumulator + last fully-processed file) lets a crash resume from the last completed month. The builder itself does **not** delete zips — deletion is a separate, cross-check-gated orchestration step (see `validate.py` + full-run wiring).
- **Interface:** `build_bars(zip_paths, theta, state) -> None` streaming; `BarAccumulator` class holds carry-over state and is unit-testable in isolation.
- **Ordering guarantee:** files processed strictly oldest-first; within a file, rows are already in aggTrade-ID / transact-time order (asserted, see validation).

### 3. `validate.py` — integrity + gaussianity
- **Data-quality checks (streamed, per file/month):** monotonic aggTrade IDs (no regressions, no negative gaps beyond known resets), non-decreasing `transact_time`, gap report where inter-trade or inter-bar gap > 5 min (annotate known Binance maintenance windows), checksum pass/fail summary. Emits `reports/data_quality.md`.
- **Gaussianity check:** compare dollar-bar `log_return` distribution vs. an equal-**count** time-bar baseline (same total count) — excess kurtosis, Jarque–Bera statistic, and a histogram/QQ PNG. Verifies the method's core claim (dollar bars closer to Gaussian). Emits `reports/threshold_selection.md`.
- **Klines cross-check (deletion gate):** `crosscheck_month_vs_klines` reconciles each month's bars against the same month's 1m klines — `max(high)`, `min(low)`, `Σ base_volume` vs `Σ klines volume`, `Σ quote_volume` vs `Σ klines quote_volume`, plus monotonic `close_time` — all within tolerance. A month's raw zip is deleted only if this returns `passed=True`, turning deletion from a gamble into a safe operation.
- Reports are markdown + PNG figures in `reports/`.

## Data flow

```
data.binance.vision ──download.py──> data/raw/*.zip (+.CHECKSUM verified, manifest row)
        │                                   │
        │                              bars.py (chunk-wise stream)
        │                                   ▼
        │                         data/bars/YYYY-MM.parquet  (immutable)
        │                                   │  (bars written)
        │                          klines cross-check (validate.py)
        │                                   │  passed=True
        └──────────── delete raw zip ◄──────┘   keep checksum+manifest
                                            │
                                       validate.py
                                            ▼
                       reports/data_quality.md, reports/threshold_selection.md
```

## Execution order within this sub-project (de-risked)

1. Scaffold repo, venv, pinned `requirements.txt`, `params.yaml`, `Makefile`.
2. Build `download.py` + `bars.py` + `validate.py`.
3. **Two-month bracketing checkpoint:** run the full pipeline on **Sep 2019** (lowest-volume, futures just launched) **and Jan 2026** (recent heavy month, ~1–2 orders of magnitude larger). Report measured zip size, bar count, per-bar sanity, download+build rate, and the klines cross-check result for each. **Extrapolate a *bracketed* full-history GB + wall-clock (floor↔ceiling) and surface to user before committing the whole 6+ years** — a single early month would underestimate recent months by orders of magnitude.
4. On user go-ahead, run full history month-by-month (background, resumable): download aggTrades + 1m klines, build bars, cross-check against klines, and delete the raw zip **only if the cross-check passes**.
5. Generate both reports; hand off for sign-off.

## Testing

- **`BarAccumulator` unit tests:** synthetic trade streams — bar closes exactly at threshold; overshoot trade belongs to closing bar (no split); carry-over across chunk boundary reproduces the same bars as a single-pass build; buy/sell quote split matches `is_buyer_maker`.
- **Resumability test:** kill mid-month → restart → identical bar output to an uninterrupted run.
- **Determinism:** same input → byte-identical bars (fixed dtypes, no float nondeterminism in aggregation order).
- **Validation-check unit tests:** monotonicity + gap detection on crafted inputs.
- (Leakage tests from master §7.3 are a later sub-project — no labels/features exist yet here.)

## Explicit non-goals for this sub-project

- No features, labels, horizon search, splits, models, gates, or cost model.
- Calibrated-track bars, equal-count time bars beyond the gaussianity baseline, and per-regime modeling are later.
- No live data, no execution.

## Risks / open items surfaced to user at checkpoints

- Full-history download wall-clock (home connection) — measured at the single-month checkpoint before commitment.
- Binance may throttle/rate-limit bulk download — `download.py` includes polite ret/backoff; flagged if it dominates runtime.
- Early-history (2019–2020) aggTrade schema/column-order must be confirmed against recent files at the single-month checkpoint.
