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
