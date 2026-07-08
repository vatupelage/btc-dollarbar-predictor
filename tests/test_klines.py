import zipfile
from pathlib import Path

import pandas as pd
from src.klines import read_klines_zip, build_klines_dataset

HEADER = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
          "taker_buy_volume,taker_buy_quote_volume,ignore")


def _row(ot):
    # open_time, o,h,l,c, vol, close_time, qvol, count, tbv, tbqv, ignore
    return f"{ot},100,110,90,105,5,{ot+899999},525,3,2,210,0"


def _zip(dirp: Path, name: str, rows: list[str], header: bool) -> Path:
    zp = dirp / name
    body = ("\n".join(([HEADER] if header else []) + rows)) + "\n"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name.replace(".zip", ".csv"), body)
    return zp


def test_read_with_header(tmp_path):
    zp = _zip(tmp_path, "BTCUSDT-15m-2026-01.zip",
              [_row(1735689600000), _row(1735690500000)], header=True)
    df = read_klines_zip(zp)
    assert list(df.columns) == ["open_time", "open", "high", "low", "close", "volume",
                                "close_time", "quote_volume", "count",
                                "taker_buy_volume", "taker_buy_quote_volume"]
    assert df["open_time"].dtype == "int64"
    assert df["close"].tolist() == [105.0, 105.0]
    assert "ignore" not in df.columns


def test_read_without_header(tmp_path):
    zp = _zip(tmp_path, "BTCUSDT-15m-2019-09.zip", [_row(1567296000000)], header=False)
    df = read_klines_zip(zp)
    assert len(df) == 1 and df["count"].iloc[0] == 3


def test_build_dedup_sort_and_immutable(tmp_path):
    kd = tmp_path / "klines"; kd.mkdir()
    # month A: two bars; month B overlaps A's second bar (duplicate open_time) + one new
    _zip(kd, "BTCUSDT-15m-2026-01.zip", [_row(1000), _row(1000 + 900000)], header=True)
    _zip(kd, "BTCUSDT-15m-2026-02.zip", [_row(1000 + 900000), _row(1000 + 1800000)], header=True)
    out = build_klines_dataset(str(kd), "BTCUSDT", "15m", str(tmp_path / "bars"))
    assert out["n_bars"] == 3               # 4 read, 1 duplicate dropped
    assert out["n_dupes_dropped"] == 1
    df = pd.read_parquet(tmp_path / "bars" / "BTCUSDT-15m.parquet")
    assert df["open_time"].is_monotonic_increasing
    assert df["open_time"].tolist() == [1000, 901000, 1801000]
