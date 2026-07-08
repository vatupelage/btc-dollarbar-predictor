"""Streaming, checksum-verified acquisition of Binance UM 15m klines + manifest."""
from __future__ import annotations
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

_BASE = "https://data.binance.vision/data/futures/um"


def klines_monthly_url(symbol: str, interval: str, year: int, month: int) -> str:
    fn = f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    return f"{_BASE}/monthly/klines/{symbol}/{interval}/{fn}"


def klines_daily_url(symbol: str, interval: str, date: str) -> str:
    fn = f"{symbol}-{interval}-{date}.zip"
    return f"{_BASE}/daily/klines/{symbol}/{interval}/{fn}"


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_checksum(file_path, checksum_path) -> bool:
    expected = Path(checksum_path).read_text().strip().split()[0].lower()
    return sha256_of(file_path).lower() == expected


def append_manifest(manifest_path, record: dict) -> None:
    manifest_path = Path(manifest_path)
    records = []
    replaced = False
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if not line.strip():
                continue
            existing_record = json.loads(line)
            if existing_record["filename"] == record["filename"]:
                records.append(record)
                replaced = True
            else:
                records.append(existing_record)
    if not replaced:
        records.append(record)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp_path.replace(manifest_path)


def download_file(url: str, dest, session=None, retries: int = 5) -> Path:
    dest = Path(dest)
    sess = session or requests.Session()
    for attempt in range(retries):
        try:
            with sess.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                tmp.replace(dest)
            return dest
        except (requests.RequestException, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return dest


def _download_verified(url: str, klines_dir, manifest_path) -> dict | None:
    klines_dir = Path(klines_dir); klines_dir.mkdir(parents=True, exist_ok=True)
    fn = url.rsplit("/", 1)[1]
    zip_path = klines_dir / fn
    chk_path = klines_dir / (fn + ".CHECKSUM")
    if zip_path.exists() and chk_path.exists() and verify_checksum(zip_path, chk_path):
        record = {"filename": fn, "url": url, "bytes": zip_path.stat().st_size,
                  "sha256": sha256_of(zip_path), "verified": True, "kind": "klines",
                  "downloaded_at": datetime.now(timezone.utc).isoformat()}
        append_manifest(manifest_path, record)
        return None
    download_file(url, zip_path)
    download_file(url + ".CHECKSUM", chk_path)
    ok = verify_checksum(zip_path, chk_path)
    record = {"filename": fn, "url": url, "bytes": zip_path.stat().st_size,
              "sha256": sha256_of(zip_path), "verified": ok, "kind": "klines",
              "downloaded_at": datetime.now(timezone.utc).isoformat()}
    append_manifest(manifest_path, record)
    if not ok:
        raise ValueError(f"checksum mismatch for {fn}")
    return record


def download_klines_month(symbol, interval, year, month, klines_dir, manifest_path):
    return _download_verified(klines_monthly_url(symbol, interval, year, month),
                              klines_dir, manifest_path)


def download_klines_day(symbol, interval, date, klines_dir, manifest_path):
    return _download_verified(klines_daily_url(symbol, interval, date),
                              klines_dir, manifest_path)
