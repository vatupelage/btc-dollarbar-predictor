"""Cheap reference predictors: majority, last-bar-sign momentum, 4-state Markov.
All state definitions use train-fold statistics only (no look-ahead)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.dataset import fold_frames, feature_columns
from src.metrics import class_diagnostics, g1_edge_pp


def _onehot(labels_idx, n):
    p = np.zeros((n, 3)); p[np.arange(n), labels_idx] = 1.0
    return p


def majority_proba(y_train, n_val: int) -> np.ndarray:
    vals, counts = np.unique(np.asarray(y_train), return_counts=True)
    maj = int(vals[counts.argmax()]) + 1     # -> class idx
    return _onehot(np.full(n_val, maj), n_val)


def momentum_proba(val_frame, feature_names) -> np.ndarray:
    lr = np.asarray(val_frame["log_ret"], dtype="float64")
    idx = np.where(lr > 0, 2, np.where(lr < 0, 0, 1))
    return _onehot(idx, len(lr))


def markov_proba(y_train, state_train, state_val, n_states=4, seed=17) -> np.ndarray:
    # state_* MUST be a causal prior-bar return series (log_ret), NEVER the forward
    # return r_h{h} — feeding the label-generating forward return leaks the target.
    state_train = np.asarray(state_train); y_train = np.asarray(y_train)
    state_val = np.asarray(state_val)
    qs = np.quantile(state_train, np.linspace(0, 1, n_states + 1)[1:-1])
    s_train = np.digitize(state_train, qs)        # 0..n_states-1
    s_val = np.digitize(state_val, qs)
    # per-state class distribution on train (Laplace-smoothed)
    dist = np.ones((n_states, 3))
    for s, y in zip(s_train, y_train):
        dist[s, int(y) + 1] += 1
    dist /= dist.sum(axis=1, keepdims=True)
    return dist[s_val]


def run_all_baselines(params: dict) -> pd.DataFrame:
    from src.dataset import load_panel
    panel = load_panel(params)
    cols = feature_columns(params, "core_added")
    lr_i = cols.index("log_ret")                 # causal prior-bar return column
    rows = []
    for h in params["horizon_bars"]:
        frames = fold_frames(panel, params, h, "core_added")
        for fr in frames:
            ytr, yva = fr["train"]["y"], fr["val"]["y"]
            nva = len(yva)
            val_df = pd.DataFrame(fr["val"]["X"], columns=cols)
            # markov state = causal log_ret (NOT fr[...]["r"], which is the
            # forward return r_h{h} the label is derived from -> would leak).
            preds = {
                "majority": majority_proba(ytr, nva),
                "momentum": momentum_proba(val_df, None),
                "markov": markov_proba(ytr, fr["train"]["X"][:, lr_i],
                                       fr["val"]["X"][:, lr_i]),
            }
            for name, proba in preds.items():
                d = class_diagnostics(yva, proba)
                rows.append({"baseline": name, "h": h, "fold": fr["fold"],
                             "accuracy": d["accuracy"],
                             "g1_edge_pp": g1_edge_pp(yva, proba), "n_val": nva})
    return pd.DataFrame(rows)
