import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.evaluate import p_star_grid, evaluate_config, any_tree_clears_g1, select_best_pstar
import src.evaluate as ev
from src.dataset import fold_frames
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


def test_decisive_verdict_excludes_insample_fold1(monkeypatch):
    # leak-fix (2026-07-14): the in-sample fallback fold (fold 1) must NOT feed the
    # decisive G5 / G4 tally. Spy on g4_stability: with k_folds=3 it must receive
    # exactly 2 folds (the OOS folds), never 3.
    monkeypatch.setitem(P["splits"], "val_block_bars", 200)
    monkeypatch.setitem(P["splits"], "k_folds", 3)
    monkeypatch.setitem(P["heldout"], "start_ms", int(1e18))
    seen = {}
    orig = ev.g4_stability
    def spy(fold_stats):
        seen["n"] = len(fold_stats)
        return orig(fold_stats)
    monkeypatch.setattr(ev, "g4_stability", spy)
    rec = evaluate_config(_tiny_panel(), P, h=1, feature_set="core",
                          model_name="random_forest",
                          hp={"max_depth": 3, "n_estimators": 50}, weight_mode="balanced",
                          p_star_grid=p_star_grid(P), costs=COSTS)
    assert seen["n"] == 2                       # 3 folds - fold 1 (in-sample) = 2 OOS
    assert rec["n_informative_folds"] <= 2      # tally spans OOS folds only


def test_shuffled_label_null_does_not_pass_g5(monkeypatch):
    # leak-audit #6 (2026-07-14): when labels/returns are independent of the
    # features (a permutation null), no honest edge exists, so the config must NOT
    # pass G5 after costs. A future feature leak would break this.
    monkeypatch.setitem(P["splits"], "val_block_bars", 400)
    monkeypatch.setitem(P["splits"], "k_folds", 3)
    monkeypatch.setitem(P["heldout"], "start_ms", int(1e18))
    rng = np.random.default_rng(0)
    n = 4000
    df = {"open_time": np.arange(n, dtype="int64") * 900_000}
    for c in P["modeling"]["feature_sets"]["core"]:
        df[c] = rng.normal(0, 1, n)
    r = rng.normal(0, 0.005, n)                 # returns independent of the features
    theta = 0.0022
    lab = np.where(r > theta, 1, np.where(r < -theta, -1, 0)).astype("float64")
    for h in P["horizon_bars"]:
        df[f"label_h{h}"] = lab; df[f"r_h{h}"] = r
    rec = evaluate_config(pd.DataFrame(df), P, h=1, feature_set="core",
                          model_name="random_forest",
                          hp={"max_depth": 3, "n_estimators": 50}, weight_mode="balanced",
                          p_star_grid=p_star_grid(P), costs=COSTS)
    assert rec["g5_verdict"] != "pass"

def test_calibration_pools_earlier_folds_out_of_sample(monkeypatch):
    # Regression guard for the 2026-07-13 registration clarification: fold f>1 must
    # calibrate on POOLED folds 1..f-1 (out-of-sample), never on its own val fold.
    # Spy on fit_isotonic_ovr to record the calibration-set size per call; if
    # evaluate_config regressed to same-fold (in-sample) calibration for fold i>0,
    # calibration_sizes[i] would equal val_sizes[i] instead of sum(val_sizes[:i]),
    # and the assertions below would FAIL.
    monkeypatch.setitem(P["splits"], "val_block_bars", 200)
    monkeypatch.setitem(P["splits"], "k_folds", 3)
    monkeypatch.setitem(P["heldout"], "start_ms", int(1e18))
    panel = _tiny_panel()

    real_fit_isotonic_ovr = ev.fit_isotonic_ovr
    calibration_sizes = []

    def spy(proba, y):
        calibration_sizes.append(len(y))
        return real_fit_isotonic_ovr(proba, y)

    monkeypatch.setattr(ev, "fit_isotonic_ovr", spy)
    evaluate_config(panel, P, h=1, feature_set="core",
                    model_name="random_forest",
                    hp={"max_depth": 3, "n_estimators": 50},
                    weight_mode="balanced",
                    p_star_grid=p_star_grid(P), costs=COSTS)

    frames = fold_frames(panel, P, h=1, feature_set="core")
    val_sizes = [len(fr["val"]["y"]) for fr in frames]
    assert len(calibration_sizes) == len(val_sizes) >= 2
    assert calibration_sizes[0] == val_sizes[0]   # fold 1: in-sample fallback
    for i in range(1, len(val_sizes)):
        assert calibration_sizes[i] == sum(val_sizes[:i])
    # last fold pools >=2 prior folds' val sets, so its calibration size must exceed
    # (not merely equal, as same-fold reversion would give) its own val-fold size.
    assert calibration_sizes[-1] > val_sizes[-1]


def test_any_tree_clears_g1_reads_threshold():
    df = pd.DataFrame({"g1_edge_pp": [1.0, 2.0, 3.5]})
    assert any_tree_clears_g1(df, 3.0) is True
    assert any_tree_clears_g1(df.iloc[:2], 3.0) is False


def test_select_best_pstar_respects_trade_floor():
    # 0.70 has the highest mean_net but only 5 trades (below the 300 floor); the
    # 2026-07-13 registration clarification requires selecting among eligible p*
    # only, so 0.50 (the best mean_net among p* with n_trades >= 300) must win.
    results = {0.34: {"n_trades": 500, "mean_net": -0.0002},
               0.50: {"n_trades": 320, "mean_net": 0.0003},
               0.70: {"n_trades": 5, "mean_net": 0.02}}
    assert select_best_pstar(results, min_trades=300) == 0.50


def test_select_best_pstar_falls_back_to_most_trades_when_none_clear_floor():
    # No p* clears the 300 floor -> fall back to most trades; 0.50 and 0.70 tie at
    # 120 trades, so the tie must break toward the LOWER p*.
    results = {0.34: {"n_trades": 50, "mean_net": 0.001},
               0.50: {"n_trades": 120, "mean_net": -0.001},
               0.70: {"n_trades": 120, "mean_net": 0.01}}
    assert select_best_pstar(results, min_trades=300) == 0.50


def test_select_best_pstar_treats_nan_mean_net_as_worst():
    # 0.50 clears the floor but has a NaN mean_net (e.g. zero traded rows some edge
    # case); it must not beat 0.34's real positive mean_net.
    results = {0.34: {"n_trades": 400, "mean_net": 0.0005},
               0.50: {"n_trades": 350, "mean_net": float("nan")}}
    assert select_best_pstar(results, min_trades=300) == 0.34
