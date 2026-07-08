"""Read Binance 15m klines zips and consolidate to one immutable parquet."""
from __future__ import annotations
import os
import zipfile
from pathlib import Path

import pandas as pd

_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
_KEEP = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"]
_DTYPE = {"open_time": "int64", "close_time": "int64", "count": "int64"}


def _has_header(first_line: str) -> bool:
    return "open" in first_line.lower()


def read_klines_zip(zip_path) -> pd.DataFrame:
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        inner = z.namelist()[0]
        with z.open(inner) as raw:
            first = raw.readline().decode("utf-8", "replace")
        header = _has_header(first)
        with z.open(inner) as raw:
            df = pd.read_csv(raw, header=0 if header else None,
                             names=None if header else _COLS)
    df = df[_KEEP].copy()
    for c, t in _DTYPE.items():
        df[c] = df[c].astype(t)
    for c in _KEEP:
        if c not in _DTYPE:
            df[c] = df[c].astype("float64")
    return df


def build_klines_dataset(klines_dir, symbol: str, interval: str, bars_dir) -> dict:
    klines_dir = Path(klines_dir); bars_dir = Path(bars_dir)
    bars_dir.mkdir(parents=True, exist_ok=True)
    zips = sorted(p for p in klines_dir.glob(f"{symbol}-{interval}-*.zip")
                  if not p.name.endswith(".CHECKSUM"))
    frames = [read_klines_zip(p) for p in zips]
    if not frames:
        raise FileNotFoundError(f"no klines zips in {klines_dir}")
    df = pd.concat(frames, ignore_index=True)
    n_read = len(df)
    df = df.drop_duplicates(subset="open_time", keep="first")
    df = df.sort_values("open_time").reset_index(drop=True)
    n_dupes = n_read - len(df)

    path = bars_dir / f"{symbol}-{interval}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return {"path": str(path), "n_bars": len(df), "n_dupes_dropped": n_dupes,
            "first_open": int(df["open_time"].iloc[0]),
            "last_open": int(df["open_time"].iloc[-1])}
