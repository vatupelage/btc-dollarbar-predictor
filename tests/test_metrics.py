import numpy as np
import pytest
from src.costs import load_costs, net_trade_return
from src.metrics import (class_diagnostics, g1_edge_pp, trade_signals,
                         g5_expectancy, g4_stability, _block_bootstrap_ci)

COSTS = load_costs()

def _proba(down, flat, up):
    return np.array([down, flat, up], dtype="float64")

def test_trade_signals_thresholds():
    proba = np.array([_proba(0.6, 0.3, 0.1),   # -> short (-1)
                      _proba(0.1, 0.3, 0.6),   # -> long (+1)
                      _proba(0.2, 0.6, 0.2),   # -> flat (0)
                      _proba(0.45, 0.1, 0.45)])# both<0.5 at p*=0.5 -> flat
    sig = trade_signals(proba, p_star=0.5)
    assert sig.tolist() == [-1, 1, 0, 0]

def test_g1_edge_vs_majority():
    # y all flat except a few; model that's perfect beats majority by its error rate
    y = np.array([0, 0, 0, 1, -1])
    perfect = np.eye(3)[y + 1]                 # one-hot correct
    edge = g1_edge_pp(y, perfect)
    # majority (all-0) accuracy = 3/5; perfect = 5/5 -> 40pp
    assert edge == pytest.approx(40.0, abs=1e-6)

def test_g5_sign_aware_and_nonoverlap_and_insufficient():
    # 10 long-signal rows, r alternating; h=2 -> every-2nd-bar subsample = 5 trades < 300
    proba = np.tile(_proba(0.05, 0.15, 0.80), (10, 1))
    r = np.array([0.01, -0.02, 0.01, -0.02, 0.01, -0.02, 0.01, -0.02, 0.01, -0.02])
    out = g5_expectancy(proba, r, h=2, p_star=0.5, costs=COSTS, n_boot=500)
    assert out["block"] == 2
    assert out["n_trades"] == 5                       # non-overlap every-2nd bar
    # mean matches hand net of the 5 subsampled long trades (rows 0,2,4,6,8 -> all r=0.01)
    expected = net_trade_return(0.01, 2, +1, COSTS)
    assert out["mean_net"] == pytest.approx(expected, abs=1e-12)
    assert out["verdict"] == "insufficient_evidence"  # < 300 trades

def test_g5_expectancy_n_boot_zero_skips_bootstrap():
    # n_boot=0 must be a fast path: mean_net and n_trades identical to a full
    # bootstrapped call on the same inputs, but ci_low/ci_high are NaN (the
    # 2026-07-13 performance clarification: sweep-time CIs are discarded work).
    proba = np.tile(_proba(0.05, 0.15, 0.80), (10, 1))
    r = np.array([0.01, -0.02, 0.01, -0.02, 0.01, -0.02, 0.01, -0.02, 0.01, -0.02])
    full = g5_expectancy(proba, r, h=2, p_star=0.5, costs=COSTS, n_boot=500)
    fast = g5_expectancy(proba, r, h=2, p_star=0.5, costs=COSTS, n_boot=0)
    assert fast["mean_net"] == pytest.approx(full["mean_net"], abs=1e-12)
    assert fast["n_trades"] == full["n_trades"]
    assert np.isnan(fast["ci_low"]) and np.isnan(fast["ci_high"])


def test_g4_stability_trade_floor_excludes_uninformative_folds():
    # (mean_net, n_trades); the 30-trade floor (2026-07-14 harmonization) makes
    # folds with <30 trades uninformative -> they cannot count as positive.
    out = g4_stability([(0.001, 100), (-0.0002, 80), (0.0003, 50),
                        (0.0005, 5), (0.0004, 2)])   # last two <30 = uninformative
    assert out["n_informative"] == 3          # folds with >=30 trades
    assert out["n_positive"] == 2             # positive AND informative: folds 1, 3
    assert out["n_folds"] == 5
    assert out["pass_folds"] is False         # 2 < min_folds_positive (5)


def test_g4_stability_passes_only_with_five_informative_positive_folds():
    out = g4_stability([(0.001, 60)] * 5)
    assert out["n_positive"] == 5 and out["pass_folds"] is True
    # a positive-but-thin fold does not rescue the tally
    thin = g4_stability([(0.001, 60)] * 4 + [(0.05, 10)])
    assert thin["n_positive"] == 4 and thin["pass_folds"] is False

def test_block_bootstrap_ci_circular_wraparound():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)

    # (a) determinism: same seed -> identical (ci_low, ci_high)
    lo1, hi1 = _block_bootstrap_ci(x, block=8, n_boot=500, ci=0.95, seed=17)
    lo2, hi2 = _block_bootstrap_ci(x, block=8, n_boot=500, ci=0.95, seed=17)
    assert (lo1, hi1) == (lo2, hi2)

    # (b) non-degenerate CI when block < n
    assert lo1 < hi1

    # (c) tail element is reachable: all zeros except a large value at the
    # last index -> circular wrap must let it into some blocks, pushing
    # ci_high above 0.
    tail = np.zeros(40)
    tail[-1] = 1000.0
    _, tail_hi = _block_bootstrap_ci(tail, block=8, n_boot=500, ci=0.95, seed=17)
    assert tail_hi > 0
