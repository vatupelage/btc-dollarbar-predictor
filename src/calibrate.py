"""One-vs-rest isotonic calibration for the traded classes (+1, -1) only.
Fit on validation folds; the 0 class is never calibrated and never gated (R3)."""
from __future__ import annotations
import numpy as np
import yaml
from pathlib import Path
from sklearn.isotonic import IsotonicRegression

_GATES = yaml.safe_load(Path("config/gates.yaml").read_text())
_COL = {"down": 0, "up": 2}
_TARGET_LABEL = {"down": -1, "up": 1}


def fit_isotonic_ovr(proba_val, y_val) -> dict:
    proba_val = np.asarray(proba_val, dtype="float64"); y = np.asarray(y_val)
    models = {}
    for name in ("up", "down"):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(proba_val[:, _COL[name]], (y == _TARGET_LABEL[name]).astype("float64"))
        models[name] = iso
    return models


def apply_isotonic_ovr(models, proba) -> np.ndarray:
    proba = np.asarray(proba, dtype="float64")
    out = proba.copy()
    out[:, _COL["down"]] = models["down"].predict(proba[:, _COL["down"]])
    out[:, _COL["up"]] = models["up"].predict(proba[:, _COL["up"]])
    return out


def _slope(cal, target):
    # OLS slope of target ~ cal (reliability slope); guard zero-variance
    v = np.var(cal)
    if v == 0:
        return float("nan")
    return float(np.cov(cal, target, bias=True)[0, 1] / v)


def g3_report(models, proba_val, y_val) -> dict:
    g3 = _GATES["G3_calibration"]; lo, hi = g3["slope_range"]; bmax = g3["brier_max"]
    y = np.asarray(y_val); cal = apply_isotonic_ovr(models, proba_val)
    rep = {}
    for name in ("up", "down"):
        p = cal[:, _COL[name]]; t = (y == _TARGET_LABEL[name]).astype("float64")
        brier = float(np.mean((p - t) ** 2)); slope = _slope(p, t)
        rep[f"brier_{name}"] = brier; rep[f"slope_{name}"] = slope
        rep[f"pass_{name}"] = bool(brier <= bmax and lo <= slope <= hi)
    rep["pass_g3"] = bool(rep["pass_up"] and rep["pass_down"])
    return rep
