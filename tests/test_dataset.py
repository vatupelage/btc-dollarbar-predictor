import numpy as np
import pandas as pd
import pytest
from src.config import load_params
from src.dataset import (LABELS, PROBA_COLS, to_class_index, to_label,
                         feature_columns, load_panel, horizon_arrays, fold_frames)

P = load_params()

def test_class_encoding_roundtrip():
    y = np.array([-1, 0, 1, 1, -1])
    idx = to_class_index(y)
    assert idx.tolist() == [0, 1, 2, 2, 0]
    assert to_label(idx).tolist() == y.tolist()
    assert LABELS == (-1, 0, 1) and PROBA_COLS == ("p_down", "p_flat", "p_up")

def test_feature_columns_core_vs_added():
    core = feature_columns(P, "core")
    added = feature_columns(P, "core_added")
    assert core == ["ret", "log_ret", "hl_range", "hl_range_norm",
                    "mean_price_ratio", "taker_buy_ratio"]
    assert added[:len(core)] == core and len(added) == 20
    assert "vol_z" in added and "vol_z" not in core

def test_horizon_arrays_drops_nan_feature_and_nan_label():
    panel = pd.DataFrame({
        "open_time": np.arange(4, dtype="int64"),
        "f1": [1.0, np.nan, 3.0, 4.0],           # row1 dropped (NaN feature)
        "label_h1": [1.0, 0.0, np.nan, -1.0],     # row2 dropped (NaN label = seam)
        "r_h1": [0.01, 0.0, 0.02, -0.03],
    })
    out = horizon_arrays(panel, 1, ["f1"])
    assert out["ot"].tolist() == [0, 3]
    assert out["y"].tolist() == [1, -1]
    assert out["X"].shape == (2, 1)
    assert out["r"].tolist() == [0.01, -0.03]

def test_load_panel_and_fold_frames_shapes_and_no_heldout():
    panel = load_panel(P)
    assert "open_time" in panel and len(panel) == 228576
    frames = fold_frames(panel, P, h=1, feature_set="core")
    assert len(frames) == P["splits"]["k_folds"] == 6
    hs = P["heldout"]["start_ms"]
    for fr in frames:
        assert fr["train"]["ot"].max() < hs
        assert fr["val"]["ot"].max() < hs
        # train precedes val chronologically (purged)
        assert fr["train"]["ot"].max() < fr["val"]["ot"].min()
        assert fr["train"]["X"].shape[1] == 6
