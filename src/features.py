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
    # exchange-outage bars carry quote_volume == 0 (no trades; contiguous in time,
    # so the time-gap mask does NOT catch them). Mask to NaN so log() stays NaN
    # rather than -inf, and 0/0 taker ratios stay NaN — both then propagate as NaN
    # through the rolling z-score windows they span (dropped in modeling) instead
    # of silently poisoning those windows.
    qv_pos = df["quote_volume"].where(df["quote_volume"] > 0)

    rv_fast = ewma_vol(log_ret, fast)
    rv_mid = ewma_vol(log_ret, mid)             # == sigma_robust
    rv_slow = ewma_vol(log_ret, slow)

    out = pd.DataFrame({"open_time": df["open_time"]})
    out["ret"] = (close - opn) / opn
    out["log_ret"] = log_ret
    out["hl_range"] = (high - low) / close
    out["hl_range_norm"] = out["hl_range"] / rv_mid
    out["mean_price_ratio"] = close / close.rolling(sma_w).mean()
    taker_ratio = df["taker_buy_quote_volume"] / qv_pos
    out["taker_buy_ratio"] = taker_ratio
    out["rv_fast_mid"] = rv_fast / rv_mid
    out["rv_mid_slow"] = rv_mid / rv_slow
    out["shock_ratio"] = log_ret.abs() / rv_mid
    for L in lags:
        out[f"mom_{L}"] = log_ret.rolling(L).sum() / (rv_mid * np.sqrt(L))
    lqv = np.log(qv_pos)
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
