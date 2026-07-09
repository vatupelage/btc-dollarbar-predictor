import numpy as np
import pandas as pd
from src.validate import (find_grid_gaps, excess_kurtosis, jarque_bera,
                          return_autocorr, top_extreme_returns,
                          yearly_excess_kurtosis)

STEP = 900_000


def test_find_grid_gaps_clean():
    t = np.arange(0, 5 * STEP, STEP, dtype="int64")
    assert find_grid_gaps(t, STEP) == []


def test_find_grid_gaps_missing_two_candles():
    # jump of 3*step between index 1 and 2 -> 2 missing candles
    t = np.array([0, STEP, 4 * STEP, 5 * STEP], dtype="int64")
    gaps = find_grid_gaps(t, STEP)
    assert len(gaps) == 1
    assert gaps[0]["missing_bars"] == 2
    assert gaps[0]["prev_open"] == STEP and gaps[0]["next_open"] == 4 * STEP


def test_excess_kurtosis_normal_vs_fat():
    rng = np.random.default_rng(0)
    assert abs(excess_kurtosis(rng.standard_normal(200_000))) < 0.1
    assert excess_kurtosis(rng.standard_t(df=3, size=200_000)) > 1.0


def test_jarque_bera_and_autocorr_shapes():
    rng = np.random.default_rng(0)
    stat, p = jarque_bera(rng.standard_normal(50_000))
    assert stat >= 0 and 0 <= p <= 1
    acf = return_autocorr(rng.standard_normal(10_000), lags=[1, 2, 5])
    assert set(acf.keys()) == {1, 2, 5} and all(abs(v) < 0.1 for v in acf.values())


def test_top_extreme_returns_picks_largest_abs_in_order():
    logret = np.array([0.01, -0.30, 0.05, 0.20, -0.02])
    t = np.array([100, 200, 300, 400, 500], dtype="int64")
    ex = top_extreme_returns(logret, t, k=3)
    # ranked by |logret| desc: -0.30 (t=200), 0.20 (t=400), 0.05 (t=300)
    assert [e["open_time"] for e in ex] == [200, 400, 300]
    assert ex[0]["logret"] == -0.30
    assert ex[0]["pct"] == (np.expm1(-0.30) * 100.0)


def test_yearly_excess_kurtosis_splits_by_calendar_year():
    # two 2020 bars + three 2021 bars (open_time in ms, UTC)
    t2020 = pd.Timestamp("2020-06-01", tz="UTC").value // 1_000_000
    t2021 = pd.Timestamp("2021-06-01", tz="UTC").value // 1_000_000
    ot = np.array([t2020, t2020 + STEP, t2021, t2021 + STEP, t2021 + 2 * STEP],
                  dtype="int64")
    logret = np.array([0.01, -0.01, 0.02, -0.02, 0.03])
    yk = yearly_excess_kurtosis(logret, ot)
    assert set(yk.keys()) == {2020, 2021}
    assert yk[2020]["n"] == 2 and yk[2021]["n"] == 3
    assert yk[2021]["max_abs_pct"] == float(np.abs(np.expm1(0.03)) * 100.0)
