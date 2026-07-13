import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.evaluate import p_star_grid, evaluate_config, any_tree_clears_g1
from src.costs import load_costs

P = load_params(); COSTS = load_costs()

def test_p_star_grid_matches_registered_literals():
    g = p_star_grid(P)
    assert g[0] == pytest.approx(0.34) and g[-1] == pytest.approx(0.80)
    assert np.allclose(np.diff(g), 0.02)

def _tiny_panel(n=2000, seed=17):
    rng = np.random.default_rng(seed)
    ot = np.arange(n, dtype="int64") * 900_000
    df = {"open_time": ot}
    for c in P["modeling"]["feature_sets"]["core"]:
        df[c] = rng.normal(0, 1, n)
    r = 0.001 * df["log_ret"] + rng.normal(0, 0.001, n)   # weak real signal
    theta = 0.0022
    lab = np.where(r > theta, 1, np.where(r < -theta, -1, 0))
    for h in P["horizon_bars"]:
        df[f"label_h{h}"] = lab.astype("float64")
        df[f"r_h{h}"] = r
    return pd.DataFrame(df)

def test_evaluate_config_returns_gate_fields(monkeypatch):
    # shrink folds so the tiny panel yields >0 dev bars
    monkeypatch.setitem(P["splits"], "val_block_bars", 200)
    monkeypatch.setitem(P["splits"], "k_folds", 3)
    monkeypatch.setitem(P["heldout"], "start_ms", int(1e18))
    panel = _tiny_panel()
    rec = evaluate_config(panel, P, h=1, feature_set="core",
                          model_name="random_forest",
                          hp={"max_depth": 3, "n_estimators": 50},
                          weight_mode="balanced",
                          p_star_grid=p_star_grid(P), costs=COSTS)
    for k in ("g1_edge_pp", "pass_g3", "g5_verdict", "g5_mean_net", "g5_ci_low",
              "n_positive_folds", "best_p_star", "fold_counts", "g3_insample_folds"):
        assert k in rec
    assert rec["g3_insample_folds"] == [1]   # fold 1 = in-sample fallback, flagged

def test_any_tree_clears_g1_reads_threshold():
    df = pd.DataFrame({"g1_edge_pp": [1.0, 2.0, 3.5]})
    assert any_tree_clears_g1(df, 3.0) is True
    assert any_tree_clears_g1(df.iloc[:2], 3.0) is False
