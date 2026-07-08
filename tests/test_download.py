import hashlib
import json

from src.download import (klines_monthly_url, klines_daily_url, sha256_of,
                          verify_checksum, append_manifest,
                          download_klines_month)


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


def test_append_manifest_upsert_replaces_changed_content(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    stale = {"filename": "F", "verified": False, "sha256": "aaa"}
    fresh = {"filename": "F", "verified": True, "sha256": "bbb"}
    append_manifest(mpath, stale)
    append_manifest(mpath, fresh)
    lines = [l for l in mpath.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["filename"] == "F"
    assert rec["verified"] is True
    assert rec["sha256"] == "bbb"


def test_append_manifest_upsert_preserves_order_new_appends_at_end(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    append_manifest(mpath, {"filename": "A", "verified": True})
    append_manifest(mpath, {"filename": "B", "verified": True})
    append_manifest(mpath, {"filename": "A", "verified": False})
    append_manifest(mpath, {"filename": "C", "verified": True})
    lines = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
    filenames = [r["filename"] for r in lines]
    assert filenames == ["A", "B", "C"]
    assert lines[0]["verified"] is False


def test_append_manifest_rewrite_is_atomic_no_leftover_tmp(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    append_manifest(mpath, {"filename": "A", "verified": True, "sha256": "aaa"})
    append_manifest(mpath, {"filename": "B", "verified": True, "sha256": "bbb"})
    append_manifest(mpath, {"filename": "C", "verified": True, "sha256": "ccc"})
    # upsert one of them
    append_manifest(mpath, {"filename": "B", "verified": True, "sha256": "bbb2"})

    lines = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
    filenames = [r["filename"] for r in lines]
    assert filenames == ["A", "B", "C"]
    by_name = {r["filename"]: r for r in lines}
    assert by_name["A"]["sha256"] == "aaa"
    assert by_name["B"]["sha256"] == "bbb2"
    assert by_name["C"]["sha256"] == "ccc"

    tmp_leftovers = list(tmp_path.glob("manifest.jsonl*.tmp")) + \
        list(tmp_path.glob("*.tmp"))
    assert tmp_leftovers == []


def test_download_klines_month_skip_path_records_manifest(tmp_path, monkeypatch):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    manifest_path = tmp_path / "manifest.jsonl"

    url = klines_monthly_url("BTCUSDT", "15m", 2019, 9)
    fn = url.rsplit("/", 1)[1]
    zip_path = klines_dir / fn
    chk_path = klines_dir / (fn + ".CHECKSUM")

    zip_path.write_bytes(b"fake zip contents")
    digest = hashlib.sha256(b"fake zip contents").hexdigest()
    chk_path.write_text(f"{digest}  {fn}\n")

    def _fail_download(*args, **kwargs):
        raise AssertionError("download_file should not be called on the skip path")

    monkeypatch.setattr("src.download.download_file", _fail_download)

    download_klines_month("BTCUSDT", "15m", 2019, 9, klines_dir, manifest_path)

    lines = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    matching = [r for r in lines if r["filename"] == fn]
    assert len(matching) == 1
    assert matching[0]["verified"] is True
    assert matching[0]["sha256"] == digest
    assert matching[0]["bytes"] == len(b"fake zip contents")
