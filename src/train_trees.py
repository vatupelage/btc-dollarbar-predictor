"""Tree families (XGB/RF/LGBM) fit per walk-forward fold. 3-class softmax over
{-1,0,+1}; internal labels shifted to {0,1,2}. Hyperparameters strictly from
config/params.yaml modeling.trees; no tuning outside the frozen grid."""
from __future__ import annotations
from itertools import product
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier
from src.dataset import to_class_index

SEED = 17


def sample_weights(y, mode: str) -> np.ndarray:
    if mode == "none":
        return np.ones(len(y), dtype="float64")
    if mode == "balanced":
        return compute_sample_weight("balanced", np.asarray(y))
    raise ValueError(f"unknown weight mode {mode!r}")


def _reorder(proba, classes_):
    order = np.argsort(classes_)
    return proba[:, order]


def fit_predict_tree(model_name, hp, X_train, y_train, X_val,
                     weight_mode, seed=SEED) -> np.ndarray:
    yc = to_class_index(y_train)
    w = sample_weights(y_train, weight_mode)

    if model_name == "xgboost":
        from xgboost import XGBClassifier
        m = XGBClassifier(objective="multi:softprob", num_class=3,
                          tree_method="hist", random_state=seed,
                          n_jobs=1, verbosity=0, **hp)
        m.fit(X_train, yc, sample_weight=w)
    elif model_name == "lightgbm":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(objective="multiclass", num_class=3,
                           random_state=seed, n_jobs=1, verbose=-1, **hp)
        m.fit(X_train, yc, sample_weight=w)
    elif model_name == "random_forest":
        m = RandomForestClassifier(random_state=seed, n_jobs=1, **hp)
        m.fit(X_train, yc, sample_weight=w)
    else:
        raise ValueError(f"unknown model {model_name!r}")
    return _reorder(m.predict_proba(X_val), m.classes_)


def tree_grid(params: dict) -> list[dict]:
    t = params["modeling"]["trees"]; weights = params["modeling"]["class_weight_grid"]
    grid = []
    for name in params["modeling"]["tree_models"]:
        for depth, n_est, wmode in product(t["max_depth"], t["n_estimators"], weights):
            hp = {"max_depth": depth, "n_estimators": n_est}
            lrs = [None] if name == "random_forest" else t["learning_rate"]
            for lr in lrs:
                hpc = dict(hp)
                if lr is not None:
                    hpc["learning_rate"] = lr
                grid.append({"model_name": name, "hp": hpc, "weight_mode": wmode,
                             "label": f"{name}|d{depth}|n{n_est}|"
                                      f"lr{lr}|w{wmode}"})
    return grid
