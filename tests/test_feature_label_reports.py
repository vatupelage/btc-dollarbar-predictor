import numpy as np
import pandas as pd
from pathlib import Path
from src.validate import write_features_report, write_labels_report

def _labels_df():
    # h=1 toy exercising BOTH stop-out branches with known rates:
    #   longs (label +1): row0 mae=-0.005 <= -theta -> stops; row1 mae=-0.0001 > -theta -> not
    #     -> long_stop = 1/2 = 50.000%
    #   shorts (label -1): row2 mfe=0.003 >= +theta -> stops  -> short_stop = 1/1 = 100.000%
    theta = 0.0022
    return pd.DataFrame({
        "open_time": np.arange(4, dtype="int64"),
        "label_h1": [1.0, 1.0, -1.0, 0.0],
        "r_h1": [0.01, 0.01, -0.01, 0.0],
        "mfe_h1": [0.02, 0.02, 0.003, 0.0],      # short winner (row2) mfe >= +theta -> stops out
        "mae_h1": [-0.005, -0.0001, -0.02, 0.0], # long winner (row0) mae <= -theta -> stops out
        "ambig_econ_h1": [True, False, False, False],
        "theta_econ_h1": [theta] * 4})

def test_labels_report_symmetric_stopout_audit(tmp_path):
    p = write_labels_report(_labels_df(), {"horizon_bars": [1]}, tmp_path)
    txt = Path(p).read_text()
    assert "Stop-out audit" in txt
    assert "long" in txt.lower() and "short" in txt.lower()
    assert "Ambiguous" in txt or "ambiguous" in txt
    assert "dead-zone" in txt.lower()
    # numeric proof that BOTH branches compute (not just that the words appear):
    # long_stop = 1/2, short_stop = 1/1
    assert "**50.000%**" in txt     # long-MAE stop-out
    assert "**100.000%**" in txt    # short-MFE stop-out

def test_features_report_written(tmp_path):
    f = pd.DataFrame({"open_time": np.arange(100, dtype="int64"),
                      "log_ret": np.random.default_rng(0).standard_normal(100) * 0.01,
                      "mean_price_ratio": np.r_[[np.nan]*96, [1.0]*4]})
    p = write_features_report(f, tmp_path)
    txt = Path(p).read_text()
    assert "Feature coverage" in txt
    assert "mean_price_ratio" in txt
