"""Assemble the frozen features/labels panel into model-ready fold frames.
Class encoding is fixed here and used everywhere: label+1 -> {0,1,2},
proba columns ordered [P(-1), P(0), P(+1)]."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.splits import walk_forward_folds, guard_no_heldout

LABELS = (-1, 0, 1)
PROBA_COLS = ("p_down", "p_flat", "p_up")

_FEATURES_PATH = "data/features/BTCUSDT-15m-features.parquet"
_LABELS_PATH = "data/labels/BTCUSDT-15m-labels.parquet"


def to_class_index(y) -> np.ndarray:
    return np.asarray(y, dtype="int64") + 1


def to_label(idx) -> np.ndarray:
    return np.asarray(idx, dtype="int64") - 1


def feature_columns(params: dict, feature_set: str) -> list[str]:
    fs = params["modeling"]["feature_sets"]
    if feature_set == "core":
        return list(fs["core"])
    if feature_set == "core_added":
        return list(fs["core"]) + list(fs["added"])
    raise ValueError(f"unknown feature_set {feature_set!r}")


def load_panel(params: dict, features_path=_FEATURES_PATH,
               labels_path=_LABELS_PATH) -> pd.DataFrame:
    feats = pd.read_parquet(features_path)
    labs = pd.read_parquet(labels_path)
    panel = feats.merge(labs, on="open_time", how="inner")
    return panel.sort_values("open_time").reset_index(drop=True)


def horizon_arrays(panel: pd.DataFrame, h: int, feature_cols: list[str]) -> dict:
    lab = f"label_h{h}"; rcol = f"r_h{h}"
    X = panel[feature_cols].to_numpy(dtype="float64")
    y = panel[lab].to_numpy(dtype="float64")
    keep = np.isfinite(X).all(axis=1) & np.isfinite(y)
    idx = np.nonzero(keep)[0]
    return {
        "X": X[idx],
        "y": y[idx].astype("int64"),
        "r": panel[rcol].to_numpy(dtype="float64")[idx],
        "ot": panel["open_time"].to_numpy(dtype="int64")[idx],
        "keep": idx,
    }


def fold_frames(panel: pd.DataFrame, params: dict, h: int,
                feature_set: str) -> list[dict]:
    feature_cols = feature_columns(params, feature_set)
    ot_full = panel["open_time"].to_numpy(dtype="int64")
    hs = params["heldout"]["start_ms"]
    sp = params["splits"]
    folds = walk_forward_folds(ot_full, hs, sp["k_folds"], sp["val_block_bars"],
                               sp["purge_bars"], sp["embargo_bars"])
    lab = f"label_h{h}"; rcol = f"r_h{h}"
    Xf = panel[feature_cols].to_numpy(dtype="float64")
    yf = panel[lab].to_numpy(dtype="float64")
    rf = panel[rcol].to_numpy(dtype="float64")

    def side(pos):
        m = np.isfinite(Xf[pos]).all(axis=1) & np.isfinite(yf[pos])
        p = pos[m]
        return {"X": Xf[p], "y": yf[p].astype("int64"), "r": rf[p], "ot": ot_full[p]}

    out = []
    for f, (tr, va) in enumerate(folds, 1):
        train = side(tr); val = side(va)
        guard_no_heldout(train["ot"], hs); guard_no_heldout(val["ot"], hs)
        out.append({"train": train, "val": val, "fold": f})
    return out
