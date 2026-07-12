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
    n = len(ot)
    heldout_start = params["heldout"]["start_ms"]
    out = pd.DataFrame({"open_time": df["open_time"]})
    for h in params["horizon_bars"]:
        theta = theta_economic(h, costs)
        r_h = forward_return(close, h)
        mfe, mae = path_stats(high, low, close, h)
        amb = ambiguous_econ(high, low, close, h, theta)
        invalid = _fwd_gap_invalid(ot, h)
        # a developable bar whose h-ahead bar is held-out reads a held-out close;
        # NaN it out (held-out bars' own labels are untouched: ot[i] < heldout_start is False for them)
        far = np.arange(n) + h
        crosses = np.zeros(n, dtype=bool)
        ok = far < n
        crosses[ok] = (ot[ok] < heldout_start) & (ot[far[ok]] >= heldout_start)
        invalid = invalid | crosses
        lab = label3(r_h.to_numpy(), theta)
        lab[invalid] = np.nan
        r_arr = r_h.to_numpy().copy(); r_arr[invalid] = np.nan
        mfe = mfe.copy(); mae = mae.copy()
        mfe[invalid] = np.nan; mae[invalid] = np.nan
        amb = amb.astype(float)
        amb[invalid] = np.nan
        out[f"label_h{h}"] = lab
        out[f"r_h{h}"] = r_arr
        out[f"mfe_h{h}"] = mfe
        out[f"mae_h{h}"] = mae
        out[f"ambig_econ_h{h}"] = amb
        out[f"theta_econ_h{h}"] = theta
    return out
