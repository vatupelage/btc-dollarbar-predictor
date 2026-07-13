import numpy as np
import pandas as pd
import pytest
from src.baselines import majority_proba, momentum_proba, markov_proba

def test_majority_is_train_fold_class():
    y_train = np.array([-1, -1, -1, 0, 1])   # majority -1
    proba = majority_proba(y_train, n_val=3)
    assert proba.shape == (3, 3)
    assert np.all(proba.argmax(axis=1) == 0)  # class idx 0 == label -1

def test_momentum_follows_last_bar_sign():
    val = pd.DataFrame({"log_ret": [0.01, -0.02, 0.0]})
    proba = momentum_proba(val, ["log_ret"])
    assert proba.argmax(axis=1).tolist() == [2, 0, 1]  # up, down, flat

def test_markov_shapes_and_valid_proba():
    rng = np.random.default_rng(0)
    y_train = rng.choice([-1, 0, 1], size=500)
    r_train = rng.normal(0, 0.01, 500)
    r_val = rng.normal(0, 0.01, 50)
    proba = markov_proba(y_train, r_train, r_val, n_states=4, seed=17)
    assert proba.shape == (50, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
