import numpy as np
import pandas as pd
from src.inflation_audit import binary_xy, economic_rows


def test_binary_xy_drops_flats_and_labels_direction():
    panel = pd.DataFrame({
        "open_time": np.arange(5, dtype="int64") * 900_000,
        "f0": [0.1, 0.2, 0.3, 0.4, np.nan],           # last row: non-finite feature
        "r_h8": [0.02, -0.02, 0.001, -0.001, 0.02],   # rows 2,3 are flat (|r|<=theta)
    })
    X, y, ot = binary_xy(panel, ["f0"], h=8, theta=0.005)
    assert len(y) == 2                     # rows 2,3 dropped (flat); row 4 dropped (NaN feat)
    assert list(y) == [1, 0]               # +0.02 -> up(1), -0.02 -> down(0)
    assert list(ot) == [0, 900_000]


def test_economic_rows_counts_from_honest_csv(tmp_path):
    csv = tmp_path / "v.csv"
    pd.DataFrame({
        "g5_verdict": ["pass", "pass", "fail"],
        "g1_edge_pp": [4.0, 1.0, 5.0],
        "pass_g3": [True, True, True],
        "g5_ci_low": [0.001, -0.001, 0.002],
        "pass_g4_folds": [True, False, True],
    }).to_csv(csv, index=False)
    out = economic_rows(str(csv), f4_passes_contaminated=271)
    assert out["f4_passes"] == 271
    assert out["foldfix_passes"] == 2          # two "pass" verdicts
    assert out["foldfix_clean"] == 2           # two CI_low>0
    assert out["honest_allgates"] == 1         # only row 0 clears G1&G3&pass&CI>0&G4
