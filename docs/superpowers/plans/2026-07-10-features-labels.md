# Features & Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `data/bars/BTCUSDT-15m.parquet` into a leak-resistant, cost-aware supervised dataset (causal feature matrix + fixed-horizon 3-class labels with path stats) plus the walk-forward split machinery and the two sign-off reports.

**Architecture:** Five pure-Python modules under `src/`, each with one responsibility: `costs.py` (cost arithmetic), `splits.py` (anchored expanding purged+embargoed walk-forward + held-out guard), `features.py` (causal feature panel), `labels.py` (fixed-horizon 3-class labels + MFE/MAE path stats), and extensions to `validate.py` (the two reports). A thin `scripts/build_features_labels.py` runner wires them into `make features`. All parameters are read from the already-frozen `config/` (tag `pre-registration-v1`); nothing in this plan tunes a parameter.

**Tech Stack:** Python 3.12, numpy, pandas, pyarrow, scipy, matplotlib (Agg), pytest, PyYAML.

## Global Constraints

- **Config is frozen.** `config/costs.yaml`, `config/gates.yaml`, and the `volatility`/`labels`/`features`/`splits` blocks of `config/params.yaml` are pre-registered (tag `pre-registration-v1`). Read them; never edit a value to fit results.
- **One volatility definition.** `σ_robust` = EWMA of 15m log-returns, `span = 96`, `adjust=False`, strictly prior-bar. Every vol quantity references this family (`vol_spans: [24, 96, 384]`).
- **Strictly causal.** Every feature at bar *i* uses only bar *i* (fully closed at its `close_time`) and earlier bars. No feature may change when a *future* bar changes.
- **Immutable held-out boundary.** `heldout.start_ms = 1752696900000` (2025-07-16T20:15:00Z). Train/dev matrices MUST contain no `open_time >= heldout.start_ms`. This is asserted in code.
- **Grid step** = `900_000` ms (15m). Any feature lookback or label horizon that spans a grid gap → that row's affected columns are NaN (dropped downstream).
- **Reproducibility.** `seed: 17`. Frequent commits (one per task). Run tests with `PYTHONPATH=.`.
- **Verdicts.** Accuracy/F1/AUC are diagnostics only; G5 net-of-cost expectancy is decisive (from `gates.yaml`). No modeling in this sub-project.

---

### Task 1: `costs.py` — cost arithmetic

**Files:**
- Create: `src/costs.py`
- Test: `tests/test_costs.py`

**Interfaces:**
- Consumes: `config/costs.yaml` (keys: `round_trip_fixed`, `funding_avg_per_8h`, `funding_bars_per_8h`).
- Produces:
  - `load_costs(path="config/costs.yaml") -> dict`
  - `funding_drag(h: int, costs: dict) -> float` = `funding_avg_per_8h * h / funding_bars_per_8h`
  - `round_trip_cost(h: int, costs: dict) -> float` = `round_trip_fixed + funding_drag(h)`
  - `theta_economic(h: int, costs: dict) -> float` = `2 * round_trip_cost(h)`
  - `net_trade_return(r_h: float, h: int, side: int, costs: dict) -> float` where `side ∈ {+1,-1}`; sign-aware funding.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_costs.py
import math
import pytest
from src.costs import (load_costs, funding_drag, round_trip_cost,
                       theta_economic, net_trade_return)

COSTS = load_costs()

def test_round_trip_fixed_loaded():
    assert COSTS["round_trip_fixed"] == pytest.approx(0.00110)
    assert COSTS["funding_avg_per_8h"] == pytest.approx(0.00010)
    assert COSTS["funding_bars_per_8h"] == 32

def test_theta_economic_endpoints():
    assert theta_economic(1, COSTS) == pytest.approx(0.00220625, abs=1e-8)
    assert theta_economic(16, COSTS) == pytest.approx(0.00230, abs=1e-8)

def test_round_trip_cost_monotone_in_h():
    vals = [round_trip_cost(h, COSTS) for h in (1, 2, 4, 8, 16)]
    assert vals == sorted(vals)
    assert vals[0] < vals[-1]

def test_net_trade_return_sign_aware_funding():
    # same gross magnitude, opposite side -> funding flips sign
    r = 0.01
    long_net = net_trade_return(r, 8, +1, COSTS)
    short_net = net_trade_return(-r, 8, -1, COSTS)   # short profits when price falls
    fd = funding_drag(8, COSTS)
    rt = COSTS["round_trip_fixed"]
    # long: +r - rt - fd ;  short: (+r) - rt + fd
    assert long_net == pytest.approx(r - rt - fd, abs=1e-12)
    assert short_net == pytest.approx(r - rt + fd, abs=1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. pytest tests/test_costs.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.costs'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/costs.py
"""Pre-registered cost arithmetic — the only place cost math lives."""
from __future__ import annotations
from pathlib import Path
import yaml


def load_costs(path: str | Path = "config/costs.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def funding_drag(h: int, costs: dict) -> float:
    return costs["funding_avg_per_8h"] * h / costs["funding_bars_per_8h"]


def round_trip_cost(h: int, costs: dict) -> float:
    return costs["round_trip_fixed"] + funding_drag(h, costs)


def theta_economic(h: int, costs: dict) -> float:
    return 2.0 * round_trip_cost(h, costs)


def net_trade_return(r_h: float, h: int, side: int, costs: dict) -> float:
    """Net realized return of a trade. `side`=+1 long, -1 short.
    gross = side * r_h ; fixed round-trip always paid ; funding sign-aware
    (a long PAYS positive funding, a short RECEIVES it)."""
    gross = side * r_h
    return gross - costs["round_trip_fixed"] - side * funding_drag(h, costs)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=. pytest tests/test_costs.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/costs.py tests/test_costs.py
git commit -m "feat(costs): theta_economic, round_trip_cost, sign-aware net_trade_return"
```

---

### Task 2: `splits.py` — walk-forward folds + held-out guard

**Files:**
- Create: `src/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: `open_time` (int64 ns-free ms array, ascending), and `config/params.yaml` `splits` + `heldout` blocks.
- Produces:
  - `developable_index(open_time, heldout_start_ms) -> np.ndarray` — positions with `open_time < heldout_start_ms`.
  - `guard_no_heldout(open_time_subset, heldout_start_ms) -> None` — raises `AssertionError` if any element `>= heldout_start_ms`.
  - `walk_forward_folds(open_time, heldout_start_ms, k_folds=6, val_block_bars=27755, purge_bars=16, embargo_bars=48) -> list[tuple[np.ndarray, np.ndarray]]` — anchored expanding; each `(train_idx, val_idx)` are positional indices into `open_time`.
  - `write_fold_boundaries(open_time, folds, reports_dir) -> Path` — `reports/fold_boundaries.md` with literal timestamps.
  - `nonoverlap_subsample(n: int, h: int) -> np.ndarray` — boolean mask, every h-th position True (F1 metric subsample).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_splits.py
import numpy as np
import pytest
from src.splits import (developable_index, guard_no_heldout,
                        walk_forward_folds, nonoverlap_subsample)

STEP = 900_000

def _ot(n):  # contiguous 15m grid
    return np.arange(0, n * STEP, STEP, dtype="int64")

def test_developable_and_guard():
    ot = _ot(100)
    hb = 70 * STEP
    dev = developable_index(ot, hb)
    assert dev.max() == 69 and len(dev) == 70
    guard_no_heldout(ot[dev], hb)                 # no raise
    with pytest.raises(AssertionError):
        guard_no_heldout(ot[:71], hb)             # index 70 == boundary -> raise

def test_walk_forward_shapes_and_purge():
    ot = _ot(1000)
    hb = 700 * STEP                               # 700 developable bars
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=100,
                               purge_bars=16, embargo_bars=48)
    assert len(folds) == 6
    prev_val_end = None
    for tr, va in folds:
        assert len(va) == 100                     # fixed val width
        assert va.max() < 700                     # never touches held-out
        assert tr.max() < 700
        # anchored expanding: train starts at 0
        assert tr.min() == 0
        # purge+embargo gap between train end and val start
        assert va.min() - tr.max() - 1 >= 16 + 48
        # validation blocks are chronological & disjoint
        if prev_val_end is not None:
            assert va.min() > prev_val_end
        prev_val_end = va.max()

def test_walk_forward_matches_registered_tiling():
    # the real pre-heldout size: 194,289 bars, k=6, val=27755 -> seed=27759
    ot = _ot(194_289 + 10)                        # +buffer beyond boundary
    hb = 194_289 * STEP
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=27755,
                               purge_bars=16, embargo_bars=48)
    assert len(folds) == 6
    assert folds[0][1].min() == 27_759            # seed = 194289 - 6*27755
    assert folds[-1][1].max() == 194_288          # last val bar = last developable

def test_nonoverlap_subsample():
    m = nonoverlap_subsample(10, 4)
    assert m.tolist() == [True, False, False, False, True, False, False, False, True, False]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. pytest tests/test_splits.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.splits'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/splits.py
"""Anchored expanding purged+embargoed walk-forward + held-out guard.

Tiling: the pre-heldout region (open_time < heldout_start_ms, length N) is cut
into K+1 contiguous segments. Segment 0 (length N - K*val_block_bars, remainder
absorbed here) is the training seed; the K validation blocks tile segments 1..K.
Train for fold f = every developable bar strictly before that block's start,
minus a purge+embargo buffer. Fully determined by (data start, heldout_start_ms).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def developable_index(open_time, heldout_start_ms: int) -> np.ndarray:
    open_time = np.asarray(open_time)
    return np.nonzero(open_time < heldout_start_ms)[0]


def guard_no_heldout(open_time_subset, heldout_start_ms: int) -> None:
    arr = np.asarray(open_time_subset)
    assert arr.size == 0 or arr.max() < heldout_start_ms, \
        "leak: train/dev matrix contains open_time >= heldout.start_ms"


def walk_forward_folds(open_time, heldout_start_ms: int, k_folds: int = 6,
                       val_block_bars: int = 27755, purge_bars: int = 16,
                       embargo_bars: int = 48) -> list[tuple[np.ndarray, np.ndarray]]:
    dev = developable_index(open_time, heldout_start_ms)
    n = len(dev)
    seed = n - k_folds * val_block_bars
    if seed <= 0:
        raise ValueError(f"seed segment non-positive (n={n}, k={k_folds}, "
                         f"val={val_block_bars})")
    folds = []
    for f in range(k_folds):
        v_start = seed + f * val_block_bars
        v_end = v_start + val_block_bars
        val_idx = dev[v_start:v_end]
        train_end = v_start - purge_bars - embargo_bars
        train_idx = dev[:max(train_end, 0)]
        guard_no_heldout(np.asarray(open_time)[train_idx], heldout_start_ms)
        guard_no_heldout(np.asarray(open_time)[val_idx], heldout_start_ms)
        folds.append((train_idx, val_idx))
    return folds


def nonoverlap_subsample(n: int, h: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    mask[::h] = True
    return mask


def write_fold_boundaries(open_time, folds, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    ot = np.asarray(open_time)

    def iso(ms):
        return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")

    lines = ["# Walk-Forward Fold Boundaries (frozen literals)", "",
             "Anchored expanding, K+1 tiling. Assert against these literals; "
             "do not re-derive.", "",
             "| fold | train bars | train end (UTC) | val start (UTC) | val end (UTC) | val start_ms |",
             "|---|---|---|---|---|---|"]
    for f, (tr, va) in enumerate(folds, 1):
        lines.append(f"| {f} | {len(tr):,} | {iso(ot[tr[-1]])} | {iso(ot[va[0]])} | "
                     f"{iso(ot[va[-1]])} | {int(ot[va[0]])} |")
    out = reports_dir / "fold_boundaries.md"
    out.write_text("\n".join(lines))
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=. pytest tests/test_splits.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/splits.py tests/test_splits.py
git commit -m "feat(splits): anchored expanding purged+embargoed walk-forward + held-out guard + fold-boundary artifact"
```

---

### Task 3: `features.py` — causal feature panel

**Files:**
- Create: `src/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `bars_df` with columns `[open_time, open, high, low, close, quote_volume, taker_buy_quote_volume]`; `params` (the `volatility` + `features` blocks).
- Produces:
  - `ewma_vol(log_ret: pd.Series, span: int) -> pd.Series` = `log_ret.ewm(span=span, adjust=False).std()`
  - `build_features(bars_df, params) -> pd.DataFrame` keyed by `open_time`, one row per bar, all columns strictly causal; rows whose max lookback window (384) spans a grid gap have their feature columns set to NaN.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_features.py
import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.features import build_features, ewma_vol

STEP = 900_000
P = load_params()

def _bars(n, seed=0):
    rng = np.random.default_rng(seed)
    ot = np.arange(0, n * STEP, STEP, dtype="int64")
    close = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.001))
    high = close * (1 + np.abs(rng.standard_normal(n)) * 0.001)
    low = close * (1 - np.abs(rng.standard_normal(n)) * 0.001)
    opn = np.r_[close[0], close[:-1]]
    qv = rng.uniform(1e6, 5e6, n)
    tbqv = qv * rng.uniform(0.3, 0.7, n)
    return pd.DataFrame({"open_time": ot, "open": opn, "high": high, "low": low,
                         "close": close, "quote_volume": qv,
                         "taker_buy_quote_volume": tbqv})

def test_build_features_keyed_and_causal_columns_present():
    f = build_features(_bars(500), P)
    assert "open_time" in f.columns and len(f) == 500
    for col in ["ret", "log_ret", "hl_range", "hl_range_norm", "mean_price_ratio",
                "taker_buy_ratio", "rv_fast_mid", "rv_mid_slow", "shock_ratio",
                "mom_1", "mom_4", "mom_16", "mom_48", "vol_z", "taker_imb_z",
                "tod_sin", "tod_cos", "sess_asia", "sess_eu", "sess_us"]:
        assert col in f.columns, col

def test_features_are_causal_future_spike_does_not_change_past():
    base = _bars(400, seed=1)
    perturbed = base.copy()
    perturbed.loc[350, ["high", "close"]] *= 1.5     # a future spike at i=350
    fb = build_features(base, P)
    fp = build_features(perturbed, P)
    # every feature value at rows strictly before the spike must be identical
    past = slice(0, 349)
    cols = [c for c in fb.columns if c != "open_time"]
    pd.testing.assert_frame_equal(fb.loc[past, cols], fp.loc[past, cols])

def test_gap_spanning_rows_are_nan():
    b = _bars(500)
    b = b.drop(index=200).reset_index(drop=True)     # inject a 1-candle grid gap
    f = build_features(b, P)
    # the row right after the gap, within the max window, must be NaN in a windowed feature
    gpos = 200                                       # first row after the removed candle
    assert np.isnan(f.loc[gpos, "mean_price_ratio"])

def test_ewma_vol_matches_pandas():
    s = pd.Series(np.random.default_rng(3).standard_normal(300) * 0.01)
    expected = s.ewm(span=96, adjust=False).std()
    pd.testing.assert_series_equal(ewma_vol(s, 96), expected, check_names=False)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/features.py
"""Strictly-causal feature panel, anchored on the single EWMA sigma family.
All windows/lags/spans come from the frozen config; every column at bar i uses
only bar i (closed) and earlier bars."""
from __future__ import annotations
import numpy as np
import pandas as pd

STEP_MS = 900_000


def ewma_vol(log_ret: pd.Series, span: int) -> pd.Series:
    return log_ret.ewm(span=span, adjust=False).std()


def _gap_invalid_mask(open_time: np.ndarray, max_lookback: int) -> np.ndarray:
    """True where the trailing `max_lookback`-bar window spans a grid gap."""
    gap_before = np.empty(len(open_time), dtype=bool)
    gap_before[0] = True
    gap_before[1:] = np.diff(open_time) != STEP_MS
    return (pd.Series(gap_before).rolling(max_lookback, min_periods=1)
            .max().astype(bool).to_numpy())


def build_features(bars_df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = bars_df.reset_index(drop=True)
    vol = params["volatility"]; fp = params["features"]
    spans = vol["vol_spans"]                     # [24, 96, 384]
    fast, mid, slow = spans
    sma_w = fp["sma_window"]; lags = fp["momentum_lags"]
    volz_w = fp["vol_z_window"]; imbz_w = fp["taker_imb_z_window"]

    close = df["close"]; opn = df["open"]; high = df["high"]; low = df["low"]
    log_ret = np.log(close / close.shift(1))

    rv_fast = ewma_vol(log_ret, fast)
    rv_mid = ewma_vol(log_ret, mid)             # == sigma_robust
    rv_slow = ewma_vol(log_ret, slow)

    out = pd.DataFrame({"open_time": df["open_time"]})
    out["ret"] = (close - opn) / opn
    out["log_ret"] = log_ret
    out["hl_range"] = (high - low) / close
    out["hl_range_norm"] = out["hl_range"] / rv_mid
    out["mean_price_ratio"] = close / close.rolling(sma_w).mean()
    taker_ratio = df["taker_buy_quote_volume"] / df["quote_volume"]
    out["taker_buy_ratio"] = taker_ratio
    out["rv_fast_mid"] = rv_fast / rv_mid
    out["rv_mid_slow"] = rv_mid / rv_slow
    out["shock_ratio"] = log_ret.abs() / rv_mid
    for L in lags:
        out[f"mom_{L}"] = log_ret.rolling(L).sum() / (rv_mid * np.sqrt(L))
    lqv = np.log(df["quote_volume"])
    out["vol_z"] = (lqv - lqv.rolling(volz_w).mean()) / lqv.rolling(volz_w).std()
    imb = 2 * taker_ratio - 1
    out["taker_imb_z"] = (imb - imb.rolling(imbz_w).mean()) / imb.rolling(imbz_w).std()

    minute = (df["open_time"] // 60_000) % 1440
    out["tod_sin"] = np.sin(2 * np.pi * minute / 1440)
    out["tod_cos"] = np.cos(2 * np.pi * minute / 1440)
    hour = (df["open_time"] // 3_600_000) % 24
    out["sess_asia"] = ((hour >= 0) & (hour < 8)).astype(int)
    out["sess_eu"] = ((hour >= 7) & (hour < 16)).astype(int)
    out["sess_us"] = ((hour >= 13) & (hour < 21)).astype(int)

    # gap masking: NaN every non-session feature column on gap-spanning rows
    max_lb = max(slow, sma_w, volz_w, imbz_w, max(lags))
    invalid = _gap_invalid_mask(df["open_time"].to_numpy(), max_lb)
    session_cols = {"open_time", "tod_sin", "tod_cos",
                    "sess_asia", "sess_eu", "sess_us"}
    feat_cols = [c for c in out.columns if c not in session_cols]
    out.loc[invalid, feat_cols] = np.nan
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=. pytest tests/test_features.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat(features): strictly-causal panel anchored on EWMA sigma, gap-aware"
```

---

### Task 4: `labels.py` — fixed-horizon 3-class labels + path stats

**Files:**
- Create: `src/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `bars_df` (`[open_time, high, low, close]`), `params` (`horizon_bars`, `labels`), `costs` (from `src.costs`).
- Produces:
  - `forward_return(close: pd.Series, h: int) -> pd.Series` = `ln(close.shift(-h)/close)`
  - `label3(r_h, theta) -> np.ndarray` in `{-1,0,+1}`, NaN preserved.
  - `path_stats(high, low, close, h) -> (MFE, MAE)` numpy arrays; `MFE[i]=max_j ln(high_j/close_i)`, `MAE[i]=min_j ln(low_j/close_i)` for `j in [i+1, i+h]`.
  - `ambiguous_econ(high, low, close, h, theta) -> np.ndarray[bool]` — True where some single bar in the window breaches both +theta and -theta.
  - `build_labels(bars_df, params, costs) -> pd.DataFrame` keyed by `open_time` with, per horizon `h`: `label_h{h}`, `r_h{h}`, `mfe_h{h}`, `mae_h{h}`, `ambig_econ_h{h}`, `theta_econ_h{h}`. Gap-spanning forward windows → NaN. **No vol_scaled labels persisted.**

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_labels.py
import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.costs import load_costs, theta_economic
from src.labels import forward_return, label3, path_stats, ambiguous_econ, build_labels

STEP = 900_000
P = load_params(); COSTS = load_costs()

def test_forward_return_and_label3():
    close = pd.Series([100., 101., 100., 105., 95.])
    r1 = forward_return(close, 1)
    assert r1.iloc[0] == pytest.approx(np.log(101/100))
    assert np.isnan(r1.iloc[-1])
    lab = label3(r1.to_numpy(), theta=0.02)
    # r: +0.00995(0), -0.00995(0), +0.0488(+1), -0.1054(-1), nan
    assert lab[0] == 0 and lab[2] == 1 and lab[3] == -1
    assert np.isnan(lab[4])

def test_path_stats_known_window():
    # close_0 = 100; over j in [1,2] highs {110,105}, lows {99,90}
    high = pd.Series([100., 110., 105., 100.])
    low  = pd.Series([100.,  99.,  90., 100.])
    close = pd.Series([100., 100., 100., 100.])
    mfe, mae = path_stats(high, low, close, h=2)
    assert mfe[0] == pytest.approx(np.log(110/100))   # best favorable
    assert mae[0] == pytest.approx(np.log(90/100))    # worst adverse

def test_ambiguous_econ_both_in_one_bar():
    # bar 1 alone breaches both +theta and -theta -> ambiguous
    theta = 0.02
    up = 100 * np.exp(theta) + 1
    dn = 100 * np.exp(-theta) - 1
    high = pd.Series([100., up, 100., 100.])
    low  = pd.Series([100., dn, 100., 100.])
    close = pd.Series([100., 100., 100., 100.])
    amb = ambiguous_econ(high, low, close, h=2, theta=theta)
    assert bool(amb[0]) is True

def test_symmetric_audit_materials_present():
    # build_labels must expose mfe/mae so the report can compute BOTH stop-out sides
    df = pd.DataFrame({
        "open_time": np.arange(0, 300 * STEP, STEP, dtype="int64"),
        "high": np.linspace(100, 130, 300),
        "low": np.linspace(99, 128, 300),
        "close": np.linspace(100, 129, 300)})
    lab = build_labels(df, P, COSTS)
    for h in P["horizon_bars"]:
        for c in (f"label_h{h}", f"r_h{h}", f"mfe_h{h}", f"mae_h{h}",
                  f"ambig_econ_h{h}", f"theta_econ_h{h}"):
            assert c in lab.columns, c
        assert lab[f"theta_econ_h{h}"].iloc[0] == pytest.approx(theta_economic(h, COSTS))
    assert "open_time" in lab.columns
    assert not any(c.startswith("vol_scaled") for c in lab.columns)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. pytest tests/test_labels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.labels'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/labels.py
"""Fixed-horizon 3-class labels + theta-independent path stats (MFE/MAE) +
economic ambiguity flag. vol_scaled labels are fold-dependent and NOT built here."""
from __future__ import annotations
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.costs import theta_economic

STEP_MS = 900_000


def forward_return(close: pd.Series, h: int) -> pd.Series:
    return np.log(close.shift(-h) / close)


def label3(r_h, theta: float) -> np.ndarray:
    r = np.asarray(r_h, dtype="float64")
    out = np.where(r > theta, 1.0, np.where(r < -theta, -1.0, 0.0))
    out[np.isnan(r)] = np.nan
    return out


def _fwd_windows(a: np.ndarray, h: int):
    """Rows i in [0, n-h-1] -> the window a[i+1 : i+1+h]. Returns (win, valid_n)."""
    win = sliding_window_view(a, h)          # shape (n-h+1, h), row k = a[k:k+h]
    return win[1:], len(a) - h               # win[1:] row i == a[i+1:i+1+h]


def path_stats(high, low, close, h: int):
    hi = np.asarray(high, dtype="float64")
    lo = np.asarray(low, dtype="float64")
    cl = np.asarray(close, dtype="float64")
    n = len(cl)
    mfe = np.full(n, np.nan); mae = np.full(n, np.nan)
    hw, m = _fwd_windows(hi, h)
    lw, _ = _fwd_windows(lo, h)
    mfe[:m] = np.log(hw.max(axis=1) / cl[:m])
    mae[:m] = np.log(lw.min(axis=1) / cl[:m])
    return mfe, mae


def ambiguous_econ(high, low, close, h: int, theta: float) -> np.ndarray:
    hi = np.asarray(high, dtype="float64")
    lo = np.asarray(low, dtype="float64")
    cl = np.asarray(close, dtype="float64")
    n = len(cl)
    amb = np.zeros(n, dtype=bool)
    hw, m = _fwd_windows(hi, h)
    lw, _ = _fwd_windows(lo, h)
    up = (cl[:m] * np.exp(theta))[:, None]
    dn = (cl[:m] * np.exp(-theta))[:, None]
    amb[:m] = ((hw >= up) & (lw <= dn)).any(axis=1)
    return amb


def _fwd_gap_invalid(open_time: np.ndarray, h: int) -> np.ndarray:
    """True where the forward window [i+1, i+h] spans a grid gap (or runs off end)."""
    n = len(open_time)
    step_ok = np.empty(n, dtype=bool)
    step_ok[:-1] = np.diff(open_time) == STEP_MS
    step_ok[-1] = False
    # invalid[i] = any(not step_ok in [i, i+h-1]) OR i+h >= n
    ok_fwd = (pd.Series(step_ok[::-1]).rolling(h, min_periods=h).min()
              .astype("float64").to_numpy()[::-1])
    invalid = ~(ok_fwd == 1.0)
    invalid[n - h:] = True
    return invalid


def build_labels(bars_df: pd.DataFrame, params: dict, costs: dict) -> pd.DataFrame:
    df = bars_df.reset_index(drop=True)
    close, high, low = df["close"], df["high"], df["low"]
    ot = df["open_time"].to_numpy()
    out = pd.DataFrame({"open_time": df["open_time"]})
    for h in params["horizon_bars"]:
        theta = theta_economic(h, costs)
        r_h = forward_return(close, h)
        mfe, mae = path_stats(high, low, close, h)
        amb = ambiguous_econ(high, low, close, h, theta)
        invalid = _fwd_gap_invalid(ot, h)
        lab = label3(r_h.to_numpy(), theta)
        lab[invalid] = np.nan
        r_arr = r_h.to_numpy().copy(); r_arr[invalid] = np.nan
        mfe = mfe.copy(); mae = mae.copy()
        mfe[invalid] = np.nan; mae[invalid] = np.nan
        out[f"label_h{h}"] = lab
        out[f"r_h{h}"] = r_arr
        out[f"mfe_h{h}"] = mfe
        out[f"mae_h{h}"] = mae
        out[f"ambig_econ_h{h}"] = amb
        out[f"theta_econ_h{h}"] = theta
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=. pytest tests/test_labels.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/labels.py tests/test_labels.py
git commit -m "feat(labels): fixed-horizon 3-class + MFE/MAE path stats + economic ambiguity, gap-aware"
```

---

### Task 5: reports + build runner + `make features`

**Files:**
- Modify: `src/validate.py` (add two report writers; import from features/labels/splits)
- Modify: `Makefile` (add `features` target with `PYTHONPATH=.`)
- Create: `scripts/build_features_labels.py`
- Test: `tests/test_feature_label_reports.py`

**Interfaces:**
- Consumes: `build_features`, `build_labels`, `walk_forward_folds`, `write_fold_boundaries`, `load_costs`, `load_params`.
- Produces:
  - `write_features_report(features_df, reports_dir) -> Path` → `reports/features_report.md`
  - `write_labels_report(labels_df, params, reports_dir) -> Path` → `reports/labels_report.md` (includes the **symmetric** stop-out audit + ambiguous-bar rate + dead-zone fraction + per-horizon class balance).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_feature_label_reports.py
import numpy as np
import pandas as pd
from pathlib import Path
from src.validate import write_features_report, write_labels_report
from src.config import load_params

P = load_params()

def _labels_df():
    # h=1 toy: two +1 endpoint winners, one of which stops out (mae <= -theta)
    theta = 0.0022
    return pd.DataFrame({
        "open_time": np.arange(4, dtype="int64"),
        "label_h1": [1.0, 1.0, -1.0, 0.0],
        "r_h1": [0.01, 0.01, -0.01, 0.0],
        "mfe_h1": [0.02, 0.02, 0.0005, 0.0],     # short winner (row2) had +mfe > theta
        "mae_h1": [-0.005, -0.0001, -0.02, 0.0], # long winner (row0) had -mae < -theta
        "ambig_econ_h1": [True, False, False, False],
        "theta_econ_h1": [theta] * 4})

def test_labels_report_symmetric_stopout_audit(tmp_path):
    p = write_labels_report(_labels_df(), {"horizon_bars": [1]}, tmp_path)
    txt = Path(p).read_text()
    assert "Stop-out audit" in txt
    assert "long" in txt.lower() and "short" in txt.lower()
    assert "Ambiguous" in txt or "ambiguous" in txt
    assert "dead-zone" in txt.lower()

def test_features_report_written(tmp_path):
    f = pd.DataFrame({"open_time": np.arange(100, dtype="int64"),
                      "log_ret": np.random.default_rng(0).standard_normal(100) * 0.01,
                      "mean_price_ratio": np.r_[[np.nan]*96, [1.0]*4]})
    p = write_features_report(f, tmp_path)
    txt = Path(p).read_text()
    assert "Feature coverage" in txt
    assert "mean_price_ratio" in txt
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. pytest tests/test_feature_label_reports.py -v`
Expected: FAIL with `ImportError: cannot import name 'write_features_report'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/validate.py`:

```python
def write_features_report(features_df, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in features_df.columns if c != "open_time"]
    n = len(features_df)
    lines = ["# Features Report — 15m causal panel", "",
             f"- Rows: **{n:,}**", f"- Feature columns: **{len(cols)}**", "",
             "## Feature coverage (non-NaN)", "",
             "| feature | non-NaN | coverage |", "|---|---|---|"]
    for c in cols:
        nn = int(features_df[c].notna().sum())
        lines.append(f"| {c} | {nn:,} | {nn / n:.3%} |")
    out = reports_dir / "features_report.md"
    out.write_text("\n".join(lines))
    return out


def write_labels_report(labels_df, params, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Labels Report — fixed-horizon 3-class + path-stat audit", ""]
    for h in params["horizon_bars"]:
        lab = labels_df[f"label_h{h}"]
        mfe = labels_df[f"mfe_h{h}"]; mae = labels_df[f"mae_h{h}"]
        theta = float(labels_df[f"theta_econ_h{h}"].dropna().iloc[0])
        valid = lab.notna()
        nvalid = int(valid.sum())
        counts = {k: int((lab == k).sum()) for k in (-1.0, 0.0, 1.0)}
        dead_frac = counts[0.0] / nvalid if nvalid else float("nan")
        ambig_rate = float(labels_df[f"ambig_econ_h{h}"][valid].mean()) if nvalid else float("nan")
        # symmetric stop-out audit
        longs = valid & (lab == 1.0)
        shorts = valid & (lab == -1.0)
        long_stop = float((mae[longs] <= -theta).mean()) if longs.any() else float("nan")
        short_stop = float((mfe[shorts] >= theta).mean()) if shorts.any() else float("nan")
        lines += [f"## Horizon h={h}  (theta_econ = {theta:.5f})", "",
                  f"- Valid labels: **{nvalid:,}**",
                  f"- Class balance: -1 **{counts[-1.0]:,}** / 0 **{counts[0.0]:,}** / +1 **{counts[1.0]:,}**",
                  f"- Dead-zone fraction: **{dead_frac:.3%}**",
                  f"- Ambiguous-bar rate (economic theta): **{ambig_rate:.3%}**", "",
                  "### Stop-out audit (path-blindness of endpoint labels)", "",
                  f"- **long** +1 winners whose MAE <= -theta (would have stopped out): **{long_stop:.3%}**",
                  f"- **short** -1 winners whose MFE >= +theta (would have stopped out): **{short_stop:.3%}**",
                  ""]
    out = reports_dir / "labels_report.md"
    out.write_text("\n".join(lines))
    return out
```

Create `scripts/build_features_labels.py`:

```python
"""Build the causal feature matrix + fixed-horizon labels and emit both reports."""
from pathlib import Path
import pandas as pd
from src.config import load_params
from src.costs import load_costs
from src.features import build_features
from src.labels import build_labels
from src.splits import walk_forward_folds, write_fold_boundaries
from src.validate import write_features_report, write_labels_report


def main() -> None:
    p = load_params(); costs = load_costs()
    bars = pd.read_parquet(Path(p["bars_dir"]) / f"{p['symbol']}-{p['interval']}.parquet")

    feats = build_features(bars, p)
    labels = build_labels(bars, p, costs)

    feat_dir = Path("data/features"); feat_dir.mkdir(parents=True, exist_ok=True)
    lab_dir = Path("data/labels"); lab_dir.mkdir(parents=True, exist_ok=True)
    fpath = feat_dir / f"{p['symbol']}-{p['interval']}-features.parquet"
    lpath = lab_dir / f"{p['symbol']}-{p['interval']}-labels.parquet"
    feats.to_parquet(fpath, index=False)
    labels.to_parquet(lpath, index=False)

    s = p["splits"]; hb = p["heldout"]["start_ms"]
    folds = walk_forward_folds(bars["open_time"].to_numpy(), hb,
                               k_folds=s["k_folds"], val_block_bars=s["val_block_bars"],
                               purge_bars=s["purge_bars"], embargo_bars=s["embargo_bars"])
    fb = write_fold_boundaries(bars["open_time"].to_numpy(), folds, p["reports_dir"])
    fr = write_features_report(feats, p["reports_dir"])
    lr = write_labels_report(labels, p, p["reports_dir"])
    print(f"wrote {fpath}\nwrote {lpath}\nwrote {fb}\nwrote {fr}\nwrote {lr}")


if __name__ == "__main__":
    main()
```

Add to `Makefile`:

```makefile
features:
	PYTHONPATH=. python scripts/build_features_labels.py
```

- [ ] **Step 4: Run tests + the real build**

Run: `PYTHONPATH=. pytest tests/test_feature_label_reports.py -v`
Expected: PASS (2 passed).

Run: `make features`
Expected: writes 2 parquets + `reports/fold_boundaries.md`, `reports/features_report.md`, `reports/labels_report.md`; prints 5 `wrote ...` lines.

Then eyeball: `reports/labels_report.md` shows per-horizon class balance, dead-zone fraction, ambiguous-bar rate, and both stop-out audit lines; `reports/fold_boundaries.md` shows 6 folds ending at 2025-07-16 15:00 UTC (the last developable bar before the boundary).

- [ ] **Step 5: Commit**

```bash
git add src/validate.py scripts/build_features_labels.py Makefile tests/test_feature_label_reports.py
git commit -m "feat(reports): features + labels reports (symmetric stop-out audit), build runner, make features"
```

---

## Full-run verification (after all tasks)

- [ ] `PYTHONPATH=. pytest -q` — the whole suite is green (Phase 0-1 + costs + splits + features + labels + reports).
- [ ] `reports/labels_report.md` — sanity-read the ambiguous-bar rate (the key empirical unknown) and the symmetric stop-out percentages; these are the numbers the D7 promotion gate reads.
- [ ] Confirm no `data/features` or `data/labels` row is used for train/dev with `open_time >= 1752696900000` (the split guard enforces this; `fold_boundaries.md` is the literal proof).
- [ ] Sign off both reports before the modeling sub-project.
```
