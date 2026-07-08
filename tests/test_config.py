from src.config import load_params


def test_params_required_keys():
    p = load_params("config/params.yaml")
    assert p["primary_substrate"] == "klines_15m"
    assert p["interval"] == "15m"
    assert p["horizon_bars"] == [1, 2, 4, 8, 16]
    assert p["label_threshold"]["mode"] in ("economic", "vol_scaled")
    assert p["bars_dir"] == "data/bars"
    assert p["track_b"]["enabled"] is False
