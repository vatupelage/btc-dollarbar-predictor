import numpy as np
import pytest
from src.config import load_params
from src.train_trees import sample_weights, fit_predict_tree, tree_grid

P = load_params()

def _toy(n=400, seed=17):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4))
    # separable-ish 3-class signal with a dead zone so {-1,0,+1} all appear
    raw = X[:, 0] + 0.3 * rng.normal(0, 1, n)
    y = np.where(raw > 0.35, 1, np.where(raw < -0.35, -1, 0)).astype(int)
    return X, y

def test_sample_weights_balanced_upweights_minority():
    y = np.array([0, 0, 0, 0, 1, -1])
    w = sample_weights(y, "balanced")
    assert w[y == 1][0] > w[y == 0][0]
    assert np.allclose(sample_weights(y, "none"), 1.0)

@pytest.mark.parametrize("model_name", ["xgboost", "random_forest", "lightgbm"])
def test_fit_predict_shapes_and_proba_valid(model_name):
    X, y = _toy()
    hp = {"max_depth": 3, "n_estimators": 50}
    if model_name != "random_forest":
        hp["learning_rate"] = 0.1
    proba = fit_predict_tree(model_name, hp, X[:300], y[:300], X[300:], "balanced")
    assert proba.shape == (100, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

def test_fit_predict_is_deterministic():
    X, y = _toy()
    hp = {"max_depth": 3, "n_estimators": 50, "learning_rate": 0.1}
    a = fit_predict_tree("xgboost", hp, X[:300], y[:300], X[300:], "none")
    b = fit_predict_tree("xgboost", hp, X[:300], y[:300], X[300:], "none")
    np.testing.assert_array_equal(a, b)

def test_tree_grid_covers_registered_literals():
    grid = tree_grid(P)
    names = {g["model_name"] for g in grid}
    assert names == {"xgboost", "random_forest", "lightgbm"}
    rf = [g for g in grid if g["model_name"] == "random_forest"]
    assert all("learning_rate" not in g["hp"] for g in rf)
    xgb = [g for g in grid if g["model_name"] == "xgboost"]
    # 3 depths × 2 estimators × 2 lr × 2 weight modes = 24
    assert len(xgb) == 24
