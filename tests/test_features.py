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

def test_zero_quote_volume_bar_does_not_poison_vol_z():
    # exchange-outage bars have quote_volume == 0 (contiguous in time, so the
    # time-gap mask does NOT catch them). log(0) = -inf would silently poison the
    # rolling vol_z window with finite-looking garbage. The bar itself and any
    # window that spans it must be NaN, and no value may be non-finite.
    b = _bars(500)
    b.loc[300, ["quote_volume", "taker_buy_quote_volume"]] = 0.0
    f = build_features(b, P)
    assert np.isnan(f.loc[300, "vol_z"])                 # the outage bar itself
    assert np.isfinite(f["vol_z"].to_numpy()[np.isfinite(f["vol_z"].to_numpy())]).all()
    assert not np.isneginf(f["vol_z"].to_numpy()).any()  # no -inf anywhere

def test_ewma_vol_matches_pandas():
    s = pd.Series(np.random.default_rng(3).standard_normal(300) * 0.01)
    expected = s.ewm(span=96, adjust=False).std()
    pd.testing.assert_series_equal(ewma_vol(s, 96), expected, check_names=False)

def test_gap_detection_beyond_warmup():
    # gap dropped at index 600, well past the 384-bar warm-up, so any NaN here
    # is caused by gap-detection, not warm-up.
    b = _bars(1000)
    b = b.drop(index=600).reset_index(drop=True)
    f = build_features(b, P)
    col = "mean_price_ratio"
    assert not np.isnan(f.loc[500, col])   # past warm-up, before gap -> valid
    assert np.isnan(f.loc[600, col])       # first row after the gap
    assert np.isnan(f.loc[983, col])       # last row whose 384-window still spans the gap
    assert not np.isnan(f.loc[984, col])   # window cleared the gap -> valid again
