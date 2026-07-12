from src.config import load_params


def test_params_required_keys():
    p = load_params("config/params.yaml")
    assert p["primary_substrate"] == "klines_15m"
    assert p["interval"] == "15m"
    assert p["horizon_bars"] == [1, 2, 4, 8, 16]
    assert p["bars_dir"] == "data/bars"
    assert p["track_b"]["enabled"] is False
    # reconciled features/labels pre-registration blocks (tag pre-registration-v1)
    assert p["labels"]["theta_mode"] in ("economic", "vol_scaled")
    assert p["labels"]["classes"] == 3
    assert p["volatility"]["sigma_ewma_span"] == 96
    assert p["volatility"]["vol_spans"] == [24, 96, 384]
    assert p["splits"]["k_folds"] == 6
    assert p["splits"]["val_block_bars"] == 27755
    assert p["splits"]["purge_bars"] == 16
    assert p["splits"]["embargo_bars"] == 48
    assert p["heldout"]["start_ms"] == 1752696900000
