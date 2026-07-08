import hashlib
import json

from src.download import (klines_monthly_url, klines_daily_url, sha256_of,
                          verify_checksum, append_manifest)


def test_klines_monthly_url():
    u = klines_monthly_url("BTCUSDT", "15m", 2019, 9)
    assert u == ("https://data.binance.vision/data/futures/um/monthly/"
                 "klines/BTCUSDT/15m/BTCUSDT-15m-2019-09.zip")


def test_klines_daily_url():
    u = klines_daily_url("BTCUSDT", "15m", "2026-07-06")
    assert u.endswith("daily/klines/BTCUSDT/15m/BTCUSDT-15m-2026-07-06.zip")


def test_verify_checksum_pass_and_fail(tmp_path):
    f = tmp_path / "BTCUSDT-15m-2019-09.zip"
    f.write_bytes(b"hello world")
    digest = hashlib.sha256(b"hello world").hexdigest()
    good = tmp_path / "good.CHECKSUM"; good.write_text(f"{digest}  {f.name}\n")
    bad = tmp_path / "bad.CHECKSUM"; bad.write_text(f"{'0'*64}  {f.name}\n")
    assert sha256_of(f) == digest
    assert verify_checksum(f, good) is True
    assert verify_checksum(f, bad) is False


def test_append_manifest_idempotent(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    rec = {"filename": "BTCUSDT-15m-2019-09.zip", "verified": True}
    append_manifest(mpath, rec)
    append_manifest(mpath, rec)
    lines = [l for l in mpath.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["filename"] == rec["filename"]
