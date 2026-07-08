# Phase 0–1 Design — 15-Minute Klines (Track A, primary) + Deferred Dollar-Bar Track B

**Project:** btc-dollarbar-predictor (retargeted: primary goal = strong tradable signal on the BTCUSDT **15-minute** chart)
**Sub-project:** Phase 0–1 — data acquisition & dataset construction
**Date:** 2026-07-08 (revised from the dollar-bar-primary draft after goal reframe)
**Status:** Approved for spec review

> **Reframe note.** The original plan replicated Wang (2025) with **dollar bars** as the substrate. The user's actual goal is a tradable signal on the **15-minute chart**. Decision: **15m time bars (from Binance klines) are now the PRIMARY substrate (Track A).** The dollar-bar / aggTrades pipeline is preserved as **Track B**, a deferred ablation built only if Track A clears a pre-registered escalation gate. All research rigor (F1–F4 fixes, purged walk-forward, block bootstrap, cost gate, inflation audit) is substrate-agnostic and carries over unchanged.

## Goal

A reproducible pipeline that downloads BTCUSDT USDⓈ-M futures **15-minute klines** for the full history, validates integrity, consolidates them into a single immutable parquet, and emits two reports for sign-off:

- `reports/data_quality.md` — checksum summary, monotonicity, and the **missing-candle (grid-gap) map**.
- `reports/feature_readiness.md` — which Wang features are computable from klines, and 15m return-distribution + autocorrelation diagnostics (a pre-diagnosis of residual F1 label overlap).

**Definition of done:** both reports exist, are reviewed, and `data/bars/BTCUSDT-15m.parquet` is built. No features, labels, or models here.

## Why this is drastically lighter than the dollar-bar draft

Binance 15m klines already carry `taker_buy_quote_volume`, `number_of_trades`, `quote_volume`, and OHLC — **4 of Wang's 5 microstructure features for free** (`duration` becomes constant at 900 s and is dropped). The full 15m history is **~200k bars, a few hundred MB** — it fits in RAM. Therefore the streaming builder, `BarAccumulator`, decimation budget `B`, delete-after-extract, and the two-month bracketing checkpoint are **not needed in Track A** — they exist only to tame the hundreds-of-GB aggTrades stream and move wholesale to Track B.

## Constraints (from environment probe)

| Resource | Value | Consequence |
|---|---|---|
| RAM | 7.4 GB total, ~6 GB usable | Non-binding for Track A (~200k bars). Was the whole reason for Track B's streaming design. |
| Disk | 874 GB free | Trivially sufficient (klines history < 1 GB). |
| GPU | RTX 4060 (CUDA) | Used later (LSTM). |
| Python | 3.12.3, venv | OK. |
| Git | initialized | Reproducibility spine. |

## Pre-registered decisions (locked in `config/params.yaml` BEFORE any run)

1. **Primary substrate:** `klines_15m`, `interval = "15m"`, full history from `2019-09`.
2. **Horizon grid (F2, train-only selection):** `horizon_bars = [1, 2, 4, 8, 16]` = 15m, 30m, 1h, 2h, 4h ahead. Selected per walk-forward fold on the training block only; the held-out set never influences horizon choice.
3. **Label threshold `θ_label` (pre-registered as a rule, chosen train-only):** the paper's flat 0.5% does **not** transfer to a 15-minute horizon (nearly everything would be "flat" at h=1). Two registered modes:
   - `economic`: `θ_label = 2 × modeled round-trip cost` (ties labels to tradability — the decisive endpoint).
   - `vol_scaled`: `θ_label = k × trailing σ of the h-step return` (`vol_window = 500` bars, `k` registered).
   The mode is fixed in `params.yaml`; any per-fold quantities are computed on training data only.
4. **Escalation gate to Track B (pre-registered now):** build the dollar-bar / aggTrades ablation **only if** the best 15m-klines model clears **G1** (≥ 3 pp edge over majority baseline on the non-overlapping held-out metric) **and G3** (calibration: post-cal Brier ≤ 0.24, slope ∈ [0.8,1.2]) on held-out. Otherwise Track B is not built — a null on cheap data is a null.
5. **Spread assumption (Track A):** klines cannot measure effective spread (no aggressor flips). Pre-register a conservative constant half-spread for BTCUSDT (order 0.5–1 bp) in `costs.yaml` (authored before modeling); Track B replaces it with the aggTrades-measured value.

`gates.yaml` and `costs.yaml` are authored in a later sub-project, before any modeling, per the master execution order.

## Repository layout (created / updated here)

```
btc-dollarbar-predictor/
├── config/            # params.yaml (klines-primary); gates.yaml, costs.yaml (later)
├── data/raw/          # aggTrades zips — Track B only, TRANSIENT
├── data/klines/       # 15m klines zips (+ .CHECKSUM), retained
├── data/bars/         # BTCUSDT-15m.parquet (consolidated, immutable)  [+ dollar bars in Track B]
├── src/
│   ├── config.py
│   ├── download.py    # klines download (Track A); aggTrades download (Track B)
│   ├── klines.py      # read + consolidate 15m klines  (Track A)
│   ├── validate.py    # integrity + gap map + feature-readiness reports
│   └── bars.py        # dollar-bar builder — Track B (deferred)
├── reports/
├── tests/
├── requirements.txt
└── Makefile
```

## Components (Track A)

### 1. `download.py` — verified klines acquisition
- **Source:** `https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/15m/` for complete months; `.../daily/klines/BTCUSDT/15m/` for the current partial month.
- Per file: download `.zip` + `.CHECKSUM` (SHA256) → verify → append manifest row `{filename, url, bytes, sha256, verified, kind, downloaded_at}`. Idempotent/resumable (skip already-verified). Streamed to disk with retry/backoff.

### 2. `klines.py` — read + consolidate
- **`read_klines_zip(zip_path) -> DataFrame`**: read the inner CSV (header auto-detected), typed columns; keep `[open_time, open, high, low, close, volume, close_time, quote_volume, count, taker_buy_volume, taker_buy_quote_volume]` (drop `ignore`).
- **`build_klines_dataset(klines_dir, symbol, interval, bars_dir) -> dict`**: read all monthly + daily zips oldest-first, concat, **drop duplicate `open_time` (keep first), sort by `open_time`**, write one immutable `data/bars/{symbol}-{interval}.parquet` (temp → atomic rename). Returns `{path, n_bars, n_dupes_dropped, first_open, last_open}`.

### 3. `validate.py` — integrity + reports
- **`find_grid_gaps(open_time_ms, step_ms=900_000) -> list[dict]`**: missing-candle detection on the fixed 15m grid; each gap `{prev_open, next_open, missing_bars}`. (Time bars have a *known* cadence, so gaps = data loss / exchange outage, unlike event bars.)
- **`write_data_quality_report(...)`**: monotonic `open_time`, duplicate count, grid-gap map (largest gaps + total missing candles; annotate known Binance maintenance windows), manifest checksum summary → `reports/data_quality.md`.
- **`write_feature_readiness_report(...)`**: table of Wang's 5 features vs klines availability (`duration` dropped; `taker_buy_ratio = taker_buy_quote_volume/quote_volume` free); 15m `log_return` excess kurtosis + Jarque–Bera; return autocorrelation at lags 1–20 (F1 pre-diagnosis) with a PNG → `reports/feature_readiness.md`.

## Data flow (Track A)

```
data.binance.vision/klines/15m ──download.py──> data/klines/*.zip (+.CHECKSUM verified, manifest)
                                                        │
                                                  klines.py: read + concat + dedup + sort
                                                        ▼
                                        data/bars/BTCUSDT-15m.parquet  (immutable)
                                                        │
                                                   validate.py
                                                        ▼
                              reports/data_quality.md, reports/feature_readiness.md
```

## Execution order (Track A)

1. Scaffold repo, venv, pinned `requirements.txt`, `params.yaml`, `Makefile`.
2. Build `download.py`, `klines.py`, `validate.py` (TDD).
3. Run `make data` → download full 15m history (small), build the consolidated parquet, emit both reports.
4. Surface `data_quality.md` + `feature_readiness.md` for sign-off before features/labels.

(No two-month bracketing checkpoint: klines volume is uniform in row-count across years, and the whole download is small. Bracketing was a Track-B concern about aggTrades byte-volume drift.)

## Testing (Track A)

- `read_klines_zip`: header-present and header-absent files; correct dtypes; `is`-free numeric parsing; column subset.
- `build_klines_dataset`: dedup drops repeated `open_time`; output sorted; parquet immutable (written once); dupe count correct.
- `find_grid_gaps`: clean grid → no gaps; injected missing candle → correct `missing_bars`.
- Return diagnostics: excess kurtosis ≈ 0 on normal, > 0 on heavy-tailed; JB returns (stat, p).
- `download.py` pure parts: URL builders, sha256 verify pass/fail, manifest idempotency.

## Non-goals (this sub-project)

- No features, labels, horizon search, splits, models, gates, or cost model (later sub-projects).
- No aggTrades, no dollar bars, no streaming, no decimation — those are Track B.
- No live data, no execution.

## Deferred — Track B (dollar-bar ablation, gated)

Preserved from the original design; built **only if the escalation gate (decision 4) passes**. Summary of what it adds:
- aggTrades download (hundreds of GB, streamed, checksum + manifest).
- Streaming `BarAccumulator` + monthly immutable parquet writer + crash-resume.
- `θ = $1M` dollar bars; `θ_label = 0.005` (horizon-appropriate there); decimation budget `B = 2.5M` with stride `s = ceil(total_bars/B)` recorded to `decimation.json`; **eval-metric independence invariant** (non-overlapping every-h-th-bar subsample regardless of `s`).
- **Validated-delete gate:** a month's raw zip is deleted only after its bars pass an OHLC/volume cross-check against that month's 15m klines (which Track A already has on disk) + monotonic times.
- Two-month bracketing checkpoint (Sep 2019 vs a recent heavy month) for download-cost estimation.
- The Wang 69% replication and the dollar-vs-time Gaussianity claim live here.

Track B gets its own spec → plan when (if) the gate fires. Its full task breakdown already exists in git history (the pre-reframe plan revision `af8ef4e`).

## Risks / open items

- **Tradability is the hard part, not the data.** BTC 15m is liquid and efficient; typical 15m moves are a few bp against several bp round-trip cost — h=1 is the worst case. A well-measured "no edge after costs at 15m" is a legitimate result, and Track A is built to detect exactly that cheaply.
- Missing candles around exchange outages must be handled explicitly downstream (feature windows and labels must not silently span a gap) — flagged for the features/labels sub-project by the gap map.
- `θ_label` mode choice (`economic` vs `vol_scaled`) is the one genuinely new modeling knob; both are registered, and selection stays train-only.
