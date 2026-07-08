# Phase 0–1 (Track A): 15-Minute Klines Dataset — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Download BTCUSDT USDⓈ-M futures **15-minute klines** for the full history, validate integrity, consolidate to one immutable parquet, and emit `data_quality.md` + `feature_readiness.md` for sign-off.

**Architecture:** `download.py` fetches + checksum-verifies monthly (and current-month daily) klines zips and records a manifest. `klines.py` reads them (header auto-detected), concatenates, de-duplicates by `open_time`, sorts, and writes `data/bars/BTCUSDT-15m.parquet`. `validate.py` computes the missing-candle grid-gap map and return diagnostics, writing both reports. A thin runner wires it into `make data`. Everything fits in RAM (~200k bars) — no streaming, no decimation.

**Tech Stack:** Python 3.12, pandas, pyarrow, numpy, scipy, matplotlib, requests, pyyaml, tqdm, pytest.

> **Track B (deferred).** The aggTrades → dollar-bar pipeline is NOT built here. It is a gated ablation (see the spec's "Deferred — Track B" section); its full task breakdown exists in git history at commit `af8ef4e`. Do not implement it in this plan.

## Global Constraints

- **In-memory is fine:** full 15m history is ~200k rows; load/concat directly. No streaming, no `BarAccumulator`, no decimation budget.
- **Immutable dataset:** `data/bars/BTCUSDT-15m.parquet` is written exactly once per build (temp → atomic rename).
- **Pre-registered params, never tuned on results:** `primary_substrate=klines_15m`, `interval="15m"`, `horizon_bars=[1,2,4,8,16]`, `label_threshold.mode ∈ {economic, vol_scaled}`, Track-B escalation gate. Live in `config/params.yaml`.
- **Klines CSV schema (UM futures):** columns `open_time, open, high, low, close, volume, close_time, quote_volume, count, taker_buy_volume, taker_buy_quote_volume, ignore`; times in ms; header row may be present (recent) or absent (older) — detect it. `taker_buy_ratio = taker_buy_quote_volume / quote_volume`. `duration` is constant (900 s) and dropped.
- **Determinism:** fixed dtypes; dedup keeps first occurrence; sorted by `open_time`.

---

### Task 1: Repository scaffold & pre-registered params

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `Makefile`
- Create: `config/params.yaml`
- Create: `src/__init__.py`, `tests/__init__.py`, `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `src.config.load_params(path="config/params.yaml") -> dict`. Guaranteed keys: `symbol`, `history_start`, `primary_substrate`, `interval`, `horizon_bars` (list[int]), `label_threshold` (dict), `raw_dir`, `klines_dir`, `bars_dir`, `reports_dir`, `seed`, `track_b` (dict with `enabled: false`).

- [ ] **Step 1: venv + pinned requirements**

Create `requirements.txt`:
```
numpy==1.26.4
pandas==2.2.3
pyarrow==17.0.0
scipy==1.14.1
scikit-learn==1.5.2
xgboost==2.1.2
lightgbm==4.5.0
torch==2.5.1
matplotlib==3.9.2
pyyaml==6.0.2
requests==2.32.3
tqdm==4.66.5
pytest==8.3.3
```
Run:
```bash
cd /home/vidura/btcusdtmodel
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
```

- [ ] **Step 2: Create `config/params.yaml`**

```yaml
# Pre-registered parameters. Written before any run; NOT tuned on results.
symbol: BTCUSDT
history_start: "2019-09"        # UM futures klines start month
primary_substrate: klines_15m
interval: "15m"

# Horizon search (F2: selected on TRAIN fold only). Units = 15m bars.
horizon_bars: [1, 2, 4, 8, 16]  # 15m, 30m, 1h, 2h, 4h ahead

# Label thresholding rule (theta_label chosen train-only, per horizon)
label_threshold:
  mode: economic                # 'economic' (2x round-trip cost) | 'vol_scaled'
  vol_scaled_k: 1.0             # if vol_scaled: theta = k * trailing sigma of h-step return
  vol_window: 500              # bars for trailing sigma

# Paths
raw_dir: data/raw               # aggTrades (Track B only)
klines_dir: data/klines         # 15m klines zips (retained)
bars_dir: data/bars             # consolidated BTCUSDT-15m.parquet
reports_dir: reports

# Reproducibility
seed: 17

# --- Track B (deferred dollar-bar ablation; built only if escalation gate passes) ---
track_b:
  enabled: false
  theta: 1000000                # $1M dollar bars
  training_row_budget: 2500000  # decimation budget B for the heavy aggTrades path
  theta_label_replication: 0.005
  escalation_gate: "best klines model passes G1 (>=3pp edge, non-overlap) AND G3 (calibration) on held-out"
```

- [ ] **Step 3: Failing test**

Create `tests/test_config.py`:
```python
from src.config import load_params


def test_params_required_keys():
    p = load_params("config/params.yaml")
    assert p["primary_substrate"] == "klines_15m"
    assert p["interval"] == "15m"
    assert p["horizon_bars"] == [1, 2, 4, 8, 16]
    assert p["label_threshold"]["mode"] in ("economic", "vol_scaled")
    assert p["bars_dir"] == "data/bars"
    assert p["track_b"]["enabled"] is False
```

- [ ] **Step 4: Run, expect failure**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL — `No module named 'src.config'`.

- [ ] **Step 5: Implement**

Create `src/__init__.py` (empty), `tests/__init__.py` (empty), `src/config.py`:
```python
"""Load pre-registered parameters. Single source of truth for config."""
from pathlib import Path
import yaml

_DEFAULT = "config/params.yaml"


def load_params(path: str = _DEFAULT) -> dict:
    with open(Path(path)) as f:
        return yaml.safe_load(f)


PARAMS = load_params() if Path(_DEFAULT).exists() else {}
```
Create `pytest.ini`:
```ini
[pytest]
testpaths = tests
addopts = -q
```
Create `Makefile`:
```makefile
PY=.venv/bin/python
PYTEST=.venv/bin/pytest

.PHONY: test data klines validate all
test:
	$(PYTEST)

data:
	$(PY) scripts/build_klines_dataset.py

klines: data

validate:
	$(PY) -m src.validate

all: test data
```

- [ ] **Step 6: Run tests, commit**

Run: `.venv/bin/pytest tests/test_config.py -v` → PASS.
```bash
git add requirements.txt config/params.yaml src/ tests/ Makefile pytest.ini
git commit -m "feat: scaffold + pre-registered klines-15m params.yaml"
```

---

### Task 2: `download.py` — verified klines acquisition

**Files:**
- Create: `src/download.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Produces:
  - `klines_monthly_url(symbol, interval, year, month) -> str`, `klines_daily_url(symbol, interval, date: "YYYY-MM-DD") -> str`.
  - `sha256_of(path) -> str`; `verify_checksum(file_path, checksum_path) -> bool` (Binance `.CHECKSUM` = `"<sha256>  <filename>"`).
  - `append_manifest(manifest_path, record: dict) -> None` (JSON-lines, idempotent by `filename`).
  - `download_file(url, dest, session=None, retries=5) -> Path` (streamed, exponential backoff).
  - `download_klines_month(symbol, interval, year, month, klines_dir, manifest_path) -> dict | None`; `download_klines_day(symbol, interval, date, klines_dir, manifest_path) -> dict | None`. Both: download `.zip` + `.CHECKSUM`, verify, append manifest, skip if already present + verified.

- [ ] **Step 1: Failing tests (pure functions + local fixtures; no network)**

Create `tests/test_download.py`:
```python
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
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_download.py -v`
Expected: FAIL — `No module named 'src.download'`.

- [ ] **Step 3: Implement `src/download.py`**

```python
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
    existing = set()
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                existing.add(json.loads(line)["filename"])
    if record["filename"] in existing:
        return
    with open(manifest_path, "a") as f:
        f.write(json.dumps(record) + "\n")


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
```

- [ ] **Step 4: Run tests, commit**

Run: `.venv/bin/pytest tests/test_download.py -v` → PASS (4 tests).
```bash
git add src/download.py tests/test_download.py
git commit -m "feat: checksum-verified klines download with manifest"
```

---

### Task 3: `klines.py` — read + consolidate

**Files:**
- Create: `src/klines.py`
- Test: `tests/test_klines.py`

**Interfaces:**
- Produces:
  - `read_klines_zip(zip_path) -> pandas.DataFrame` with columns `["open_time","open","high","low","close","volume","close_time","quote_volume","count","taker_buy_volume","taker_buy_quote_volume"]` (header auto-detected; `open_time`,`close_time`,`count` int64, rest float64).
  - `build_klines_dataset(klines_dir, symbol, interval, bars_dir) -> dict` — read all `{symbol}-{interval}-*.zip` oldest-first, concat, drop duplicate `open_time` (keep first), sort by `open_time`, write immutable `{bars_dir}/{symbol}-{interval}.parquet`. Returns `{path, n_bars, n_dupes_dropped, first_open, last_open}`.

- [ ] **Step 1: Failing tests (build tiny zips on the fly)**

Create `tests/test_klines.py`:
```python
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
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_klines.py -v`
Expected: FAIL — `No module named 'src.klines'`.

- [ ] **Step 3: Implement `src/klines.py`**

```python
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
```

- [ ] **Step 4: Run tests, commit**

Run: `.venv/bin/pytest tests/test_klines.py -v` → PASS (3 tests).
```bash
git add src/klines.py tests/test_klines.py
git commit -m "feat: read + consolidate 15m klines into immutable parquet"
```

---

### Task 4: `validate.py` — grid-gap map, return diagnostics & reports

**Files:**
- Create: `src/validate.py`
- Test: `tests/test_validate.py`

**Interfaces:**
- Produces:
  - `find_grid_gaps(open_time_ms: np.ndarray, step_ms: int = 900_000) -> list[dict]` — each `{prev_open, next_open, missing_bars}` where consecutive spacing ≠ `step_ms`.
  - `excess_kurtosis(x) -> float`; `jarque_bera(x) -> tuple[float, float]`; `return_autocorr(x, lags: list[int]) -> dict[int, float]`.
  - `write_data_quality_report(bars_parquet, manifest_path, reports_dir, step_ms=900_000) -> Path`.
  - `write_feature_readiness_report(bars_parquet, reports_dir) -> Path`.
  - `main()` (run by `python -m src.validate`) writes both reports from `params.yaml` paths.

- [ ] **Step 1: Failing tests**

Create `tests/test_validate.py`:
```python
import numpy as np
from src.validate import (find_grid_gaps, excess_kurtosis, jarque_bera,
                          return_autocorr)

STEP = 900_000


def test_find_grid_gaps_clean():
    t = np.arange(0, 5 * STEP, STEP, dtype="int64")
    assert find_grid_gaps(t, STEP) == []


def test_find_grid_gaps_missing_two_candles():
    # jump of 3*step between index 1 and 2 -> 2 missing candles
    t = np.array([0, STEP, 4 * STEP, 5 * STEP], dtype="int64")
    gaps = find_grid_gaps(t, STEP)
    assert len(gaps) == 1
    assert gaps[0]["missing_bars"] == 2
    assert gaps[0]["prev_open"] == STEP and gaps[0]["next_open"] == 4 * STEP


def test_excess_kurtosis_normal_vs_fat():
    rng = np.random.default_rng(0)
    assert abs(excess_kurtosis(rng.standard_normal(200_000))) < 0.1
    assert excess_kurtosis(rng.standard_t(df=3, size=200_000)) > 1.0


def test_jarque_bera_and_autocorr_shapes():
    rng = np.random.default_rng(0)
    stat, p = jarque_bera(rng.standard_normal(50_000))
    assert stat >= 0 and 0 <= p <= 1
    acf = return_autocorr(rng.standard_normal(10_000), lags=[1, 2, 5])
    assert set(acf.keys()) == {1, 2, 5} and all(abs(v) < 0.1 for v in acf.values())
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_validate.py -v`
Expected: FAIL — `No module named 'src.validate'`.

- [ ] **Step 3: Implement `src/validate.py`**

```python
"""Integrity (grid gaps), return diagnostics, and Phase 0-1 reports."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_grid_gaps(open_time_ms: np.ndarray, step_ms: int = 900_000) -> list[dict]:
    out = []
    if len(open_time_ms) < 2:
        return out
    d = np.diff(open_time_ms)
    for i in np.where(d != step_ms)[0]:
        if d[i] <= step_ms:
            continue  # duplicate/backward handled elsewhere; only forward gaps here
        out.append({"prev_open": int(open_time_ms[i]),
                    "next_open": int(open_time_ms[i + 1]),
                    "missing_bars": int(d[i] // step_ms) - 1})
    return out


def excess_kurtosis(x: np.ndarray) -> float:
    return float(stats.kurtosis(x, fisher=True, bias=False))


def jarque_bera(x: np.ndarray) -> tuple[float, float]:
    res = stats.jarque_bera(x)
    return float(res.statistic), float(res.pvalue)


def return_autocorr(x: np.ndarray, lags: list[int]) -> dict:
    x = np.asarray(x, dtype="float64")
    x = x - x.mean()
    denom = np.dot(x, x)
    return {int(k): (float(np.dot(x[:-k], x[k:]) / denom) if denom > 0 else 0.0)
            for k in lags}


def _manifest_summary(manifest_path) -> tuple[int, int]:
    manifest = Path(manifest_path)
    verified = unverified = 0
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                if json.loads(line).get("verified"):
                    verified += 1
                else:
                    unverified += 1
    return verified, unverified


def write_data_quality_report(bars_parquet, manifest_path, reports_dir,
                              step_ms: int = 900_000) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    ot = pd.read_parquet(bars_parquet, columns=["open_time"])["open_time"].to_numpy()
    monotonic = bool(np.all(np.diff(ot) > 0))
    dupes = int(len(ot) - len(np.unique(ot)))
    gaps = find_grid_gaps(ot, step_ms)
    total_missing = sum(g["missing_bars"] for g in gaps)
    verified, unverified = _manifest_summary(manifest_path)

    lines = [
        "# Data Quality Report — BTCUSDT 15m klines", "",
        f"- Bars: **{len(ot):,}**",
        f"- Strictly monotonic open_time: **{monotonic}**",
        f"- Duplicate open_time: **{dupes}**",
        f"- Checksum-verified files: **{verified}**; unverified: **{unverified}**",
        f"- Grid gaps (missing-candle runs): **{len(gaps)}**; total missing candles: "
        f"**{total_missing}**", "",
        "## Largest gaps (missing 15m candles)", "",
        "| prev_open (ms) | next_open (ms) | missing_bars |",
        "|---|---|---|",
    ]
    for g in sorted(gaps, key=lambda x: -x["missing_bars"])[:20]:
        lines.append(f"| {g['prev_open']} | {g['next_open']} | {g['missing_bars']} |")
    lines += ["", "> Gaps usually coincide with Binance maintenance/outage windows; "
              "downstream feature and label windows MUST NOT silently span a gap."]
    out = reports_dir / "data_quality.md"
    out.write_text("\n".join(lines))
    return out


_WANG_FEATURES = [
    ("duration", "NO — constant 900s for time bars; dropped"),
    ("return (close-open)/open", "YES"),
    ("volatility (high-low, and relative)", "YES"),
    ("mean_price (normalized ratio to trailing mean)", "YES"),
    ("log_return ln(close/open)", "YES"),
    ("taker_buy_ratio = taker_buy_quote_volume/quote_volume", "YES (free from klines)"),
]


def write_feature_readiness_report(bars_parquet, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(bars_parquet, columns=["close"])
    logret = np.diff(np.log(df["close"].to_numpy()))
    ek = excess_kurtosis(logret)
    jb, jp = jarque_bera(logret)
    lags = [1, 2, 3, 5, 10, 20]
    acf = return_autocorr(logret, lags)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(logret, bins=200, density=True)
    ax[0].set_title(f"15m log-return (excess kurtosis={ek:.2f})")
    ax[1].bar([str(k) for k in lags], [acf[k] for k in lags])
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_title("log-return autocorrelation (F1 pre-diagnosis)")
    png = reports_dir / "feature_readiness.png"
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)

    lines = ["# Feature Readiness — 15m klines", "",
             "## Wang feature set vs klines availability", "",
             "| feature | from 15m klines? |", "|---|---|"]
    for name, avail in _WANG_FEATURES:
        lines.append(f"| {name} | {avail} |")
    lines += ["", "## 15m log-return distribution", "",
              f"- Excess kurtosis: **{ek:.3f}**",
              f"- Jarque–Bera: stat **{jb:,.0f}**, p **{jp:.3g}**", "",
              "## Return autocorrelation (F1 pre-diagnosis)", "",
              "| lag | acf |", "|---|---|"]
    for k in lags:
        lines.append(f"| {k} | {acf[k]:.4f} |")
    lines += ["", "![diagnostics](feature_readiness.png)"]
    out = reports_dir / "feature_readiness.md"
    out.write_text("\n".join(lines))
    return out


def main() -> None:
    from src.config import load_params
    p = load_params()
    bars = Path(p["bars_dir"]) / f"{p['symbol']}-{p['interval']}.parquet"
    manifest = Path(p["klines_dir"]) / "manifest.jsonl"
    dq = write_data_quality_report(bars, manifest, p["reports_dir"])
    fr = write_feature_readiness_report(bars, p["reports_dir"])
    print(f"wrote {dq}\nwrote {fr}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests, commit**

Run: `.venv/bin/pytest tests/test_validate.py -v` → PASS (4 tests).
```bash
git add src/validate.py tests/test_validate.py
git commit -m "feat: grid-gap map, return diagnostics, data_quality + feature_readiness reports"
```

---

### Task 5: Full-history build runner & Makefile

**Files:**
- Create: `scripts/build_klines_dataset.py`
- (Makefile `data` target already wired in Task 1.)

**Interfaces:**
- Consumes: `config.load_params`, `download.download_klines_month`, `download.download_klines_day`, `klines.build_klines_dataset`, `validate.write_data_quality_report`, `validate.write_feature_readiness_report`.
- Produces: `scripts/build_klines_dataset.py` runnable via `make data`; downloads full 15m history (monthly through last complete month + daily for the current partial month), builds the parquet, writes both reports, prints a summary.

- [ ] **Step 1: Write the runner**

Create `scripts/build_klines_dataset.py`:
```python
"""Download full 15m klines history, consolidate, and emit Phase 0-1 reports."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.config import load_params
from src.download import download_klines_month, download_klines_day
from src.klines import build_klines_dataset
from src.validate import write_data_quality_report, write_feature_readiness_report


def _months(start_ym: str, end_year: int, end_month: int):
    y, m = (int(x) for x in start_ym.split("-"))
    while (y, m) < (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1; y += 1


def main() -> None:
    p = load_params()
    klines_dir = Path(p["klines_dir"]); klines_dir.mkdir(parents=True, exist_ok=True)
    manifest = klines_dir / "manifest.jsonl"
    sym, interval = p["symbol"], p["interval"]
    today = datetime.now(timezone.utc).date()

    # complete months: history_start .. (this month exclusive)
    for y, m in _months(p["history_start"], today.year, today.month):
        download_klines_month(sym, interval, y, m, klines_dir, manifest)

    # current partial month: daily files up to yesterday (today's file may not exist yet)
    d = date(today.year, today.month, 1)
    while d < today:
        try:
            download_klines_day(sym, interval, d.isoformat(), klines_dir, manifest)
        except Exception as e:                       # daily file may be absent early in the month
            print(f"skip daily {d}: {e}")
        d += timedelta(days=1)

    out = build_klines_dataset(str(klines_dir), sym, interval, p["bars_dir"])
    bars = Path(out["path"])
    write_data_quality_report(bars, manifest, p["reports_dir"])
    write_feature_readiness_report(bars, p["reports_dir"])

    print("=== 15m KLINES DATASET BUILT ===")
    print(f"parquet        : {out['path']}")
    print(f"bars           : {out['n_bars']:,}")
    print(f"dupes dropped  : {out['n_dupes_dropped']}")
    print(f"first open (ms): {out['first_open']}")
    print(f"last open  (ms): {out['last_open']}")
    print("Reports: reports/data_quality.md, reports/feature_readiness.md")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Full test suite green**

Run: `.venv/bin/pytest -v`
Expected: all PASS (config, download, klines, validate).

- [ ] **Step 3: Run the real build (network)**

Run: `make data`
Expected: downloads full 15m history (fast, <1 GB), builds `data/bars/BTCUSDT-15m.parquet` (~200k bars), writes both reports, prints the summary. Eyeball the gap map and feature-readiness numbers.

- [ ] **Step 4: Commit**

```bash
git add scripts/build_klines_dataset.py
git commit -m "feat: full-history 15m klines build runner"
```

---

## Post-plan: what gets surfaced to the user

After Task 5: present (1) `reports/data_quality.md` (gap/missing-candle map), (2) `reports/feature_readiness.md` (feature availability + return kurtosis/JB + autocorrelation), (3) the build summary (bar count, span, dupes). This is the Phase 0–1 sign-off. On approval, proceed to the features/labels sub-project (θ_label rule, horizon grid in 15m bars, purged walk-forward). **Track B (dollar bars) is built only if the pre-registered escalation gate fires later.**

## Self-Review

**Spec coverage:**
- Scaffold + klines-primary params (substrate, interval, horizon grid, θ_label rule, Track-B gate) → Task 1. ✓
- Verified klines download (monthly + daily), manifest → Task 2. ✓
- Read + consolidate (header detect, dedup, sort, immutable parquet) → Task 3. ✓
- Grid-gap (missing-candle) map + monotonic/dupe checks + `data_quality.md` → Task 4. ✓
- Feature-readiness (4/5 features free, `duration` dropped) + return kurtosis/JB + autocorrelation (F1 pre-diagnosis) + `feature_readiness.md` → Task 4. ✓
- Full-history build runner + `make data` → Task 5. ✓
- Track B (aggTrades/dollar bars) explicitly deferred + gated → not implemented here; noted in header + spec. ✓

**Placeholder scan:** no TBD/TODO in code; every code step shows complete code. Task 3's dedup test asserts the concrete expected `open_time` list `[1000, 901000, 1801000]`.

**Type consistency:** klines column list identical across `read_klines_zip` (Task 3) and its consumers; `build_klines_dataset` return dict keys (`path,n_bars,n_dupes_dropped,first_open,last_open`) match Task 5 usage; `write_*_report` signatures match `validate.main()` and the runner; `verify_checksum(file_path, checksum_path)` consistent; `find_grid_gaps` returns `{prev_open,next_open,missing_bars}` consumed consistently in tests and the report.
