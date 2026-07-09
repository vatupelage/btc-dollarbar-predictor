import numpy as np
from src.validate import (find_grid_gaps, excess_kurtosis, jarque_bera,
                          return_autocorr)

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
