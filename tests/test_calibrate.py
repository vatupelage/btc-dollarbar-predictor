import numpy as np
import pytest
from src.calibrate import fit_isotonic_ovr, apply_isotonic_ovr, g3_report

def _synthetic(n=4000, seed=17):
    rng = np.random.default_rng(seed)
    # well-separated 3-class problem so isotonic is near-identity and G3 passes
    y = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3])
    p_up = np.clip((y == 1) * 0.8 + 0.1 + rng.normal(0, 0.05, n), 0, 1)
    p_down = np.clip((y == -1) * 0.8 + 0.1 + rng.normal(0, 0.05, n), 0, 1)
    p_flat = np.clip(1 - p_up - p_down, 0, 1)
    return np.c_[p_down, p_flat, p_up], y

def test_isotonic_fits_only_traded_classes():
    proba, y = _synthetic()
    models = fit_isotonic_ovr(proba, y)
    assert set(models) == {"up", "down"}

def test_apply_preserves_flat_column():
    proba, y = _synthetic()
    models = fit_isotonic_ovr(proba, y)
    cal = apply_isotonic_ovr(models, proba)
    assert cal.shape == proba.shape
    np.testing.assert_allclose(cal[:, 1], proba[:, 1])   # flat untouched

def test_g3_passes_on_well_calibrated_synthetic():
    proba, y = _synthetic()
    models = fit_isotonic_ovr(proba, y)
    rep = g3_report(models, proba, y)
    assert rep["brier_up"] <= 0.24 and rep["brier_down"] <= 0.24
    assert 0.8 <= rep["slope_up"] <= 1.2 and 0.8 <= rep["slope_down"] <= 1.2
    assert rep["pass_g3"] is True
