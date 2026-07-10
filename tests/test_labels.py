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
