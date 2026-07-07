# Phase 0–1: Data Acquisition & Dollar-Bar Construction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a resumable, streaming pipeline that downloads BTCUSDT USDⓈ-M futures aggTrades, constructs immutable full-resolution $1M dollar bars without holding more than one chunk in memory, validates integrity, and emits `data_quality.md` + `threshold_selection.md` for sign-off.

**Architecture:** A pure, unit-testable `BarAccumulator` holds bar state and closes bars at the dollar threshold. A streaming driver feeds it chunk-wise CSV rows read from monthly zips (oldest-first), buffering completed bars per calendar month and writing each month's parquet exactly once (immutable). `download.py` fetches+verifies zips and records a manifest; raw zips are deleted after their bars are persisted. `validate.py` produces the two markdown reports. A single-month checkpoint script runs the whole chain on Sep 2019 to measure real cost before full-history commitment.

**Tech Stack:** Python 3.12, pandas (chunked `read_csv`), pyarrow (parquet), numpy, scipy (Jarque–Bera), matplotlib, requests, pyyaml, tqdm, pytest.

## Global Constraints

- **Streaming only:** never materialize a full month of trades or the full bar set in memory. Chunked reads; per-month bar buffers only. (RAM ≈ 6 GB usable.)
- **Immutable bars:** each `data/bars/BTCUSDT-YYYY-MM.parquet` is written exactly once; never appended or mutated.
- **Validated-delete:** a month's raw zip is deleted only after that month's bars **pass validation** — monotonic `close_time` **and** an OHLC/volume cross-check against the same month's 1m klines within tolerance. Checksum + manifest row retained. Disk (874 GB) holds the full compressed set, so deletion is a safety-gated cleanup, not a memory necessity; a builder bug never forces a full re-download of validated months.
- **Pre-registered params, never tuned on results:** `theta = 1_000_000`; training-row budget `B = 2_500_000`. Decimation = anchor subsampling, expressed as a **formula** `s = ceil(total_bars / B)` evaluated once at bar-build completion and recorded automatically (never hand-set). **Invariant:** evaluation metrics are always computed on the non-overlapping every-h-th-bar subsample regardless of `s`, so the decimation choice provably cannot touch how results are measured. Live in `config/params.yaml`.
- **Determinism:** fixed dtypes; identical input → byte-identical bars. Fixed seeds where randomness appears (none in this sub-project's core).
- **Zero look-ahead:** every bar field uses only trades with `transact_time ≤ bar close`. (Trivially true here; asserted by ordering.)
- **aggTrades CSV schema (UM futures):** columns `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker`; `transact_time` in ms; `is_buyer_maker` ∈ {true,false}. Taker-buy ⇔ `is_buyer_maker == False`. Header row may be present (recent) or absent (older) — detect it.

---

### Task 1: Repository scaffold & reproducibility spine

**Files:**
- Create: `requirements.txt`
- Create: `config/params.yaml`
- Create: `src/__init__.py`, `tests/__init__.py`
- Create: `src/config.py`
- Create: `Makefile`
- Create: `pytest.ini`
- Create: `tests/test_config.py`

**Interfaces:**
- Produces: `src.config.load_params(path="config/params.yaml") -> dict`; `src.config.PARAMS` (loaded once). Keys guaranteed: `theta` (int), `training_row_budget` (int), `symbol` (str), `history_start` (str "YYYY-MM"), `raw_dir`, `bars_dir`, `klines_dir`, `reports_dir` (str paths), `calibrated_track` (dict with `f` key, may be null).

- [ ] **Step 1: Create the virtualenv and pinned requirements**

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
Expected: all install; `torch` pulls the default CUDA build (usable on the RTX 4060).

- [ ] **Step 2: Create `config/params.yaml`**

```yaml
# Pre-registered parameters. Written before any run; NOT tuned on results.
symbol: BTCUSDT
history_start: "2019-09"        # UM futures aggTrades launch month

# Bar construction
theta: 1000000                  # replication track: $1,000,000 quote volume per bar
calibrated_track:               # ablation only (later sub-project); rule registered now
  f: null                       # fraction of trailing-30d median daily quote vol

# Training decimation (consumed by later sub-projects; pre-registered as a FORMULA)
training_row_budget: 2500000    # B: memory/compute constant, never tuned on results
# Decimation is anchor subsampling (subsample label positions), never thinning the
# bar series. The training stride is a FORMULA, not a hand-set number:
#     s = ceil(total_bars / training_row_budget)
# evaluated ONCE at bar-build completion; s and total_bars are recorded automatically
# to data/bars/decimation.json (params.yaml itself stays immutable/pre-registered).
# INVARIANT: evaluation metrics are ALWAYS computed on the non-overlapping
# every-h-th-bar subsample, regardless of the training stride s — so the decimation
# choice provably cannot influence how results are measured.

# Paths
raw_dir: data/raw
bars_dir: data/bars
klines_dir: data/klines
reports_dir: reports

# Reproducibility
seed: 17
```

- [ ] **Step 3: Write the failing test for config loading**

Create `tests/test_config.py`:
```python
from src.config import load_params


def test_load_params_has_required_keys():
    p = load_params("config/params.yaml")
    assert p["theta"] == 1_000_000
    assert p["training_row_budget"] == 2_500_000
    assert p["symbol"] == "BTCUSDT"
    assert p["history_start"] == "2019-09"
    assert p["bars_dir"] == "data/bars"
    assert p["calibrated_track"]["f"] is None
```

- [ ] **Step 4: Run it, expect failure**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.config'`.

- [ ] **Step 5: Implement `src/config.py`**

Create `src/__init__.py` (empty) and `tests/__init__.py` (empty). Create `src/config.py`:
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

- [ ] **Step 6: Add `pytest.ini` and `Makefile` skeleton**

Create `pytest.ini`:
```ini
[pytest]
testpaths = tests
addopts = -q
```
Create `Makefile` (targets fleshed out in Task 8; declared now so `make` exists):
```makefile
PY=.venv/bin/python
PYTEST=.venv/bin/pytest

.PHONY: test data bars validate checkpoint all
test:
	$(PYTEST)

checkpoint:
	$(PY) scripts/checkpoint_first_month.py

data:
	@echo "full-history download — enabled after checkpoint sign-off"

bars:
	@echo "full-history bars — enabled after checkpoint sign-off"

validate:
	$(PY) -m src.validate

all: test checkpoint
```

- [ ] **Step 7: Run tests, expect pass; commit**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: PASS.
```bash
git add requirements.txt config/params.yaml src/ tests/ Makefile pytest.ini
git commit -m "feat: repo scaffold, pinned deps, pre-registered params.yaml"
```

---

### Task 2: `BarAccumulator` — pure dollar-bar state machine

**Files:**
- Create: `src/bars.py`
- Test: `tests/test_bar_accumulator.py`

**Interfaces:**
- Produces:
  - `@dataclass Bar` with fields (in this order): `open: float, high: float, low: float, close: float, open_time: int, close_time: int, n_trades: int, quote_volume: float, base_volume: float, buy_quote_volume: float, sell_quote_volume: float`. Method `to_dict() -> dict`.
  - `class BarAccumulator(theta: float)`:
    - `add_trade(price: float, qty: float, ts: int, is_buyer_maker: bool) -> Bar | None` — returns a closed `Bar` when cumulative quote ≥ theta (the closing trade belongs to that bar), else `None`. At most one bar per call.
    - `to_state() -> dict` / `classmethod from_state(state: dict, theta: float) -> "BarAccumulator"` — serialize/restore in-progress bar (JSON-safe).
    - `has_partial() -> bool`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_bar_accumulator.py`:
```python
from src.bars import BarAccumulator, Bar


def test_bar_closes_exactly_at_threshold():
    acc = BarAccumulator(theta=1000.0)
    # two trades of 500 quote each -> closes on the second
    assert acc.add_trade(price=100.0, qty=5.0, ts=1, is_buyer_maker=False) is None  # 500
    bar = acc.add_trade(price=100.0, qty=5.0, ts=2, is_buyer_maker=True)            # 1000
    assert isinstance(bar, Bar)
    assert bar.quote_volume == 1000.0
    assert bar.n_trades == 2
    assert bar.open == 100.0 and bar.close == 100.0
    assert bar.open_time == 1 and bar.close_time == 2


def test_overshoot_trade_belongs_to_closing_bar_no_split():
    acc = BarAccumulator(theta=1000.0)
    bar = acc.add_trade(price=100.0, qty=15.0, ts=1, is_buyer_maker=False)  # 1500 >= 1000
    assert bar.quote_volume == 1500.0      # whole trade in the bar, not split
    assert bar.n_trades == 1
    assert not acc.has_partial()           # fresh after close


def test_ohlc_and_buy_sell_split():
    acc = BarAccumulator(theta=1000.0)
    acc.add_trade(price=100.0, qty=3.0, ts=1, is_buyer_maker=False)  # buy 300
    acc.add_trade(price=110.0, qty=2.0, ts=2, is_buyer_maker=True)   # sell 220, high
    acc.add_trade(price=90.0,  qty=2.0, ts=3, is_buyer_maker=True)   # sell 180, low
    bar = acc.add_trade(price=105.0, qty=4.0, ts=4, is_buyer_maker=False)  # buy 420 -> 1120
    assert bar.high == 110.0 and bar.low == 90.0
    assert bar.open == 100.0 and bar.close == 105.0
    assert bar.base_volume == 11.0
    assert bar.buy_quote_volume == 300.0 + 420.0
    assert bar.sell_quote_volume == 220.0 + 180.0


def test_state_round_trip_reproduces_same_bar():
    a = BarAccumulator(theta=1000.0)
    a.add_trade(100.0, 5.0, 1, False)              # 500 partial
    b = BarAccumulator.from_state(a.to_state(), theta=1000.0)
    bar = b.add_trade(100.0, 5.0, 2, True)         # completes to 1000
    assert bar.quote_volume == 1000.0 and bar.n_trades == 2 and bar.open_time == 1
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_bar_accumulator.py -v`
Expected: FAIL — `ImportError` / `No module named` for `BarAccumulator`.

- [ ] **Step 3: Implement `Bar` and `BarAccumulator` in `src/bars.py`**

```python
"""Streaming dollar-bar construction: pure accumulator + zip driver + writer."""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class Bar:
    open: float
    high: float
    low: float
    close: float
    open_time: int
    close_time: int
    n_trades: int
    quote_volume: float
    base_volume: float
    buy_quote_volume: float
    sell_quote_volume: float

    def to_dict(self) -> dict:
        return asdict(self)


class BarAccumulator:
    """Accumulate quote volume; close a bar when cumulative quote >= theta.

    The overshooting trade closes the bar and belongs to it (no splitting).
    """

    def __init__(self, theta: float):
        self.theta = float(theta)
        self._reset()

    def _reset(self) -> None:
        self._open = None
        self._high = None
        self._low = None
        self._close = None
        self._open_time = None
        self._close_time = None
        self._n = 0
        self._quote = 0.0
        self._base = 0.0
        self._buy_quote = 0.0
        self._sell_quote = 0.0

    def has_partial(self) -> bool:
        return self._n > 0

    def add_trade(self, price: float, qty: float, ts: int,
                  is_buyer_maker: bool) -> Bar | None:
        price = float(price); qty = float(qty); ts = int(ts)
        quote = price * qty
        if self._n == 0:
            self._open = price
            self._high = price
            self._low = price
            self._open_time = ts
        self._high = price if price > self._high else self._high
        self._low = price if price < self._low else self._low
        self._close = price
        self._close_time = ts
        self._n += 1
        self._quote += quote
        self._base += qty
        # taker-buy iff the buyer was NOT the maker
        if is_buyer_maker:
            self._sell_quote += quote
        else:
            self._buy_quote += quote

        if self._quote >= self.theta:
            bar = Bar(
                open=self._open, high=self._high, low=self._low, close=self._close,
                open_time=self._open_time, close_time=self._close_time,
                n_trades=self._n, quote_volume=self._quote, base_volume=self._base,
                buy_quote_volume=self._buy_quote, sell_quote_volume=self._sell_quote,
            )
            self._reset()
            return bar
        return None

    def to_state(self) -> dict:
        return {
            "open": self._open, "high": self._high, "low": self._low,
            "close": self._close, "open_time": self._open_time,
            "close_time": self._close_time, "n": self._n, "quote": self._quote,
            "base": self._base, "buy_quote": self._buy_quote,
            "sell_quote": self._sell_quote,
        }

    @classmethod
    def from_state(cls, state: dict, theta: float) -> "BarAccumulator":
        acc = cls(theta)
        acc._open = state["open"]; acc._high = state["high"]; acc._low = state["low"]
        acc._close = state["close"]; acc._open_time = state["open_time"]
        acc._close_time = state["close_time"]; acc._n = state["n"]
        acc._quote = state["quote"]; acc._base = state["base"]
        acc._buy_quote = state["buy_quote"]; acc._sell_quote = state["sell_quote"]
        return acc
```

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_bar_accumulator.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/bars.py tests/test_bar_accumulator.py
git commit -m "feat: pure BarAccumulator dollar-bar state machine with resume state"
```

---

### Task 3: Chunk-wise trade reader for aggTrades zips

**Files:**
- Modify: `src/bars.py` (add reader function)
- Test: `tests/test_trade_reader.py`
- Test fixture: created inside the test (no committed binaries)

**Interfaces:**
- Produces: `iter_trades_from_zip(zip_path: str | Path, chunksize: int = 1_000_000) -> Iterator[pandas.DataFrame]` yielding chunks with columns exactly `["price", "quantity", "transact_time", "is_buyer_maker"]`, dtypes `float64, float64, int64, bool`, rows in file order. Detects presence/absence of a header row. Handles `is_buyer_maker` given as `true/false` strings or bools.

- [ ] **Step 1: Write failing tests (build a tiny zip on the fly)**

Create `tests/test_trade_reader.py`:
```python
import io
import zipfile
from pathlib import Path

import pandas as pd
from src.bars import iter_trades_from_zip

HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"


def _make_zip(tmp_path: Path, name: str, body: str) -> Path:
    zp = tmp_path / name
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name.replace(".zip", ".csv"), body)
    return zp


def test_reads_with_header(tmp_path):
    body = HEADER + "\n" + "1,100.0,2.0,1,1,1690000000000,true\n2,101.0,1.0,2,2,1690000000001,false\n"
    zp = _make_zip(tmp_path, "BTCUSDT-aggTrades-2023-07.zip", body)
    chunks = list(iter_trades_from_zip(zp, chunksize=10))
    df = pd.concat(chunks)
    assert list(df.columns) == ["price", "quantity", "transact_time", "is_buyer_maker"]
    assert df["is_buyer_maker"].tolist() == [True, False]
    assert df["transact_time"].dtype == "int64"
    assert df["price"].tolist() == [100.0, 101.0]


def test_reads_without_header(tmp_path):
    body = "1,100.0,2.0,1,1,1690000000000,true\n2,101.0,1.0,2,2,1690000000001,false\n"
    zp = _make_zip(tmp_path, "BTCUSDT-aggTrades-2019-09.zip", body)
    df = pd.concat(iter_trades_from_zip(zp, chunksize=10))
    assert len(df) == 2
    assert df["is_buyer_maker"].tolist() == [True, False]


def test_chunking_preserves_order_and_count(tmp_path):
    rows = "".join(
        f"{i},{100+i}.0,1.0,{i},{i},{1690000000000+i},{'true' if i%2 else 'false'}\n"
        for i in range(1, 51)
    )
    zp = _make_zip(tmp_path, "BTCUSDT-aggTrades-2023-07.zip", HEADER + "\n" + rows)
    chunks = list(iter_trades_from_zip(zp, chunksize=7))
    df = pd.concat(chunks)
    assert len(df) == 50
    assert df["transact_time"].is_monotonic_increasing
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_trade_reader.py -v`
Expected: FAIL — `ImportError: cannot import name 'iter_trades_from_zip'`.

- [ ] **Step 3: Implement the reader in `src/bars.py`**

Add imports at top of `src/bars.py`:
```python
from pathlib import Path
from typing import Iterator
import zipfile
import pandas as pd

_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
         "last_trade_id", "transact_time", "is_buyer_maker"]
_KEEP = ["price", "quantity", "transact_time", "is_buyer_maker"]


def _has_header(first_line: str) -> bool:
    return "price" in first_line.lower()


def _coerce_is_buyer_maker(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    ).astype(bool)


def iter_trades_from_zip(zip_path, chunksize: int = 1_000_000) -> Iterator[pd.DataFrame]:
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        inner = z.namelist()[0]
        with z.open(inner) as raw:
            first = raw.readline().decode("utf-8", "replace")
        header = _has_header(first)
        with z.open(inner) as raw:
            reader = pd.read_csv(
                raw,
                header=0 if header else None,
                names=None if header else _COLS,
                usecols=_KEEP,
                dtype={"price": "float64", "quantity": "float64",
                       "transact_time": "int64"},
                chunksize=chunksize,
            )
            for chunk in reader:
                chunk = chunk[_KEEP].copy()
                chunk["is_buyer_maker"] = _coerce_is_buyer_maker(chunk["is_buyer_maker"])
                yield chunk
```

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_trade_reader.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/bars.py tests/test_trade_reader.py
git commit -m "feat: chunk-wise aggTrades zip reader with header detection"
```

---

### Task 4: Streaming build driver, monthly parquet writer & resume

**Files:**
- Modify: `src/bars.py` (add `MonthlyBarWriter`, `build_bars_from_files`)
- Test: `tests/test_build_bars.py`

**Interfaces:**
- Produces:
  - `class MonthlyBarWriter(bars_dir, symbol)`: `add(bar: Bar)` buffers by `close_time` month, flushing a month's parquet exactly once when the month advances; `close()` flushes the final partial month; `flushed_months() -> set[str]`. Parquet path: `{bars_dir}/{symbol}-{YYYY-MM}.parquet`.
  - `build_bars_from_files(zip_paths: list[Path], theta: float, bars_dir: str, symbol: str, state_path: str, delete_zips: bool = False) -> dict` — streams each zip (oldest-first) through `BarAccumulator` → `MonthlyBarWriter`, persists `state_path` (JSON: `{last_file, accumulator, last_flushed_month}`) after each file, deletes the zip if `delete_zips`. Resumes by skipping files ≤ `last_file` and restoring accumulator. Returns summary `{bars_written, files_processed}`. **Note:** `delete_zips` remains `False` in the full run; deletion is gated on the klines cross-check (Task 6) instead — see the post-plan wiring.
  - `record_decimation(bars_dir, training_row_budget: int, out_path=None) -> dict` — counts total bars across parquet files (via parquet metadata, no full load), computes `stride = ceil(total_bars / training_row_budget)`, writes `{total_bars, training_row_budget, stride}` to `data/bars/decimation.json`. This is the automatic evaluation of the pre-registered decimation formula.
- Consumes: `BarAccumulator`, `Bar`, `iter_trades_from_zip` from Tasks 2–3.

- [ ] **Step 1: Write failing tests**

Create `tests/test_build_bars.py`:
```python
import json
import zipfile
from pathlib import Path

import pandas as pd
from src.bars import build_bars_from_files

HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"


def _zip(dirp: Path, name: str, rows: str) -> Path:
    zp = dirp / name
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name.replace(".zip", ".csv"), HEADER + "\n" + rows)
    return zp


def _rows(triples):
    # triples: (ts, price, qty, is_buyer_maker_str)
    return "".join(
        f"{i},{p}.0,{q},{i},{i},{ts},{m}\n" for i, (ts, p, q, m) in enumerate(triples, 1)
    )


def test_end_to_end_bar_counts_and_fields(tmp_path):
    # theta=1000; trades of 500 quote each -> one bar per two trades
    triples = [(1690000000000 + k, 100, 5, "false") for k in range(6)]  # 6 trades -> 3 bars
    z = _zip(tmp_path, "BTCUSDT-aggTrades-2023-07.zip", _rows(triples))
    out = build_bars_from_files([z], theta=1000.0, bars_dir=str(tmp_path / "bars"),
                                symbol="BTCUSDT", state_path=str(tmp_path / "state.json"))
    assert out["bars_written"] == 3
    df = pd.read_parquet(tmp_path / "bars" / "BTCUSDT-2023-07.parquet")
    assert len(df) == 3
    assert set(df.columns) >= {"open", "high", "low", "close", "open_time",
                               "close_time", "n_trades", "quote_volume",
                               "base_volume", "buy_quote_volume", "sell_quote_volume"}
    assert (df["quote_volume"] >= 1000.0).all()


def test_resume_equivalence(tmp_path):
    triples_a = [(1690000000000 + k, 100, 5, "false") for k in range(4)]   # month 2023-07
    triples_b = [(1690800000000 + k, 100, 5, "false") for k in range(4)]   # later
    za = _zip(tmp_path, "BTCUSDT-aggTrades-2023-07.zip", _rows(triples_a))
    zb = _zip(tmp_path, "BTCUSDT-aggTrades-2023-08.zip", _rows(triples_b))
    bars_dir = str(tmp_path / "bars"); state = str(tmp_path / "state.json")
    # process only first file
    build_bars_from_files([za], 1000.0, bars_dir, "BTCUSDT", state)
    # resume with both -> should skip za, process zb
    out = build_bars_from_files([za, zb], 1000.0, bars_dir, "BTCUSDT", state)
    assert out["files_processed"] == 1  # only zb processed on resume
    assert (Path(bars_dir) / "BTCUSDT-2023-07.parquet").exists()
    assert (Path(bars_dir) / "BTCUSDT-2023-08.parquet").exists()


def test_delete_zips_after_success(tmp_path):
    z = _zip(tmp_path, "BTCUSDT-aggTrades-2023-07.zip",
             _rows([(1690000000000 + k, 100, 5, "false") for k in range(2)]))
    build_bars_from_files([z], 1000.0, str(tmp_path / "bars"), "BTCUSDT",
                          str(tmp_path / "state.json"), delete_zips=True)
    assert not z.exists()
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_build_bars.py -v`
Expected: FAIL — `cannot import name 'build_bars_from_files'`.

- [ ] **Step 3: Implement writer + driver in `src/bars.py`**

Add near top (imports): `import json`, `from datetime import datetime, timezone`, `import os`.
```python
def _month_of(close_time_ms: int) -> str:
    dt = datetime.fromtimestamp(close_time_ms / 1000, tz=timezone.utc)
    return f"{dt.year:04d}-{dt.month:02d}"


class MonthlyBarWriter:
    """Buffer bars for the current month; write each month's parquet exactly once."""

    def __init__(self, bars_dir, symbol: str):
        self.bars_dir = Path(bars_dir)
        self.bars_dir.mkdir(parents=True, exist_ok=True)
        self.symbol = symbol
        self._month = None
        self._buf: list[dict] = []
        self._flushed: set[str] = set()

    def _path(self, month: str) -> Path:
        return self.bars_dir / f"{self.symbol}-{month}.parquet"

    def add(self, bar: Bar) -> None:
        month = _month_of(bar.close_time)
        if self._month is None:
            self._month = month
        if month != self._month:
            self._flush()
            self._month = month
        self._buf.append(bar.to_dict())

    def _flush(self) -> None:
        if not self._buf:
            return
        path = self._path(self._month)
        if path.exists():                       # immutable: never rewrite
            self._buf = []
            return
        df = pd.DataFrame(self._buf)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)                   # atomic
        self._flushed.add(self._month)
        self._buf = []

    def close(self) -> None:
        self._flush()

    def flushed_months(self) -> set[str]:
        return set(self._flushed)


def _load_state(state_path: Path) -> dict:
    if state_path.exists():
        with open(state_path) as f:
            return json.load(f)
    return {"last_file": None, "accumulator": None, "last_flushed_month": None}


def _save_state(state_path: Path, last_file: str, acc: BarAccumulator,
                last_month: str | None) -> None:
    tmp = state_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump({"last_file": last_file,
                   "accumulator": acc.to_state() if acc.has_partial() else None,
                   "last_flushed_month": last_month}, f)
    os.replace(tmp, state_path)


def build_bars_from_files(zip_paths, theta: float, bars_dir: str, symbol: str,
                          state_path: str, delete_zips: bool = False) -> dict:
    state_path = Path(state_path)
    state = _load_state(state_path)
    acc = (BarAccumulator.from_state(state["accumulator"], theta)
           if state.get("accumulator") else BarAccumulator(theta))
    writer = MonthlyBarWriter(bars_dir, symbol)
    last_file = state.get("last_file")

    ordered = sorted(Path(p) for p in zip_paths)
    bars_written = 0
    files_processed = 0
    for zp in ordered:
        if last_file is not None and zp.name <= last_file:
            continue                            # already processed (resume)
        for chunk in iter_trades_from_zip(zp):
            for price, qty, ts, ibm in zip(chunk["price"].to_numpy(),
                                           chunk["quantity"].to_numpy(),
                                           chunk["transact_time"].to_numpy(),
                                           chunk["is_buyer_maker"].to_numpy()):
                bar = acc.add_trade(price, qty, int(ts), bool(ibm))
                if bar is not None:
                    writer.add(bar)
                    bars_written += 1
        files_processed += 1
        last_file = zp.name
        _save_state(state_path, last_file, acc,
                    max(writer.flushed_months(), default=state.get("last_flushed_month")))
        if delete_zips:
            zp.unlink(missing_ok=True)
    writer.close()
    _save_state(state_path, last_file, acc,
                max(writer.flushed_months(), default=state.get("last_flushed_month")))
    return {"bars_written": bars_written, "files_processed": files_processed}
```

Note: bars are buffered only for the current month, and the closing partial month is flushed on `close()`; because files are processed oldest-first and trades are time-ordered, a month is complete once a later month's bar appears.

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_build_bars.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Run the full bars suite**

Run: `.venv/bin/pytest tests/test_bar_accumulator.py tests/test_trade_reader.py tests/test_build_bars.py -v`
Expected: all PASS.

- [ ] **Step 6: Write the failing test for `record_decimation`**

Append to `tests/test_build_bars.py`:
```python
import pandas as pd
from src.bars import record_decimation


def test_record_decimation_formula(tmp_path):
    bars_dir = tmp_path / "bars"; bars_dir.mkdir()
    pd.DataFrame({"close": range(600)}).to_parquet(bars_dir / "BTCUSDT-2023-07.parquet")
    pd.DataFrame({"close": range(400)}).to_parquet(bars_dir / "BTCUSDT-2023-08.parquet")
    rec = record_decimation(str(bars_dir), training_row_budget=300)
    assert rec["total_bars"] == 1000
    assert rec["stride"] == 4          # ceil(1000 / 300)
    assert (bars_dir / "decimation.json").exists()
```

- [ ] **Step 7: Run, expect failure, then implement**

Run: `.venv/bin/pytest tests/test_build_bars.py::test_record_decimation_formula -v`
Expected: FAIL — `cannot import name 'record_decimation'`.
Add to `src/bars.py` (add `import math`, `import pyarrow.parquet as pq` at top):
```python
def record_decimation(bars_dir, training_row_budget: int, out_path=None) -> dict:
    bars_dir = Path(bars_dir)
    total = 0
    for fp in sorted(bars_dir.glob("*-*.parquet")):
        if fp.name == "decimation.json":
            continue
        total += pq.ParquetFile(fp).metadata.num_rows
    stride = max(1, math.ceil(total / training_row_budget)) if total else 1
    rec = {"total_bars": int(total), "training_row_budget": int(training_row_budget),
           "stride": int(stride)}
    out_path = Path(out_path) if out_path else bars_dir / "decimation.json"
    out_path.write_text(json.dumps(rec, indent=2))
    return rec
```

- [ ] **Step 8: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_build_bars.py -v`
Expected: all PASS (4 tests).

- [ ] **Step 9: Commit**

```bash
git add src/bars.py tests/test_build_bars.py
git commit -m "feat: streaming bar driver, monthly immutable parquet writer, resume state, decimation formula"
```

---

### Task 5: `download.py` — verified streaming acquisition + manifest

**Files:**
- Create: `src/download.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Produces:
  - `monthly_url(symbol, year, month) -> str`, `daily_url(symbol, date: "YYYY-MM-DD") -> str` (aggTrades).
  - `sha256_of(path) -> str`; `verify_checksum(file_path, checksum_path) -> bool` (Binance `.CHECKSUM` format: `"<sha256>  <filename>"`).
  - `append_manifest(manifest_path, record: dict) -> None` (JSON-lines; idempotent by `filename`).
  - `download_file(url, dest, session=None, retries=5) -> Path` (streamed to disk, exponential backoff).
  - `download_month(symbol, year, month, raw_dir, manifest_path) -> dict | None` — downloads `.zip` + `.CHECKSUM`, verifies, appends manifest, returns record `{filename, url, bytes, sha256, verified, downloaded_at}`; skips if already present + verified.
  - `klines_monthly_url(symbol, interval, year, month) -> str` (UM klines path).
  - `download_klines_month(symbol, interval, year, month, klines_dir, manifest_path) -> dict | None` — same verified-download flow for 1m klines (cross-check/plots only, never model input); records manifest row with `kind="klines"`.

- [ ] **Step 1: Write failing tests (pure functions + local fixtures; no network)**

Create `tests/test_download.py`:
```python
import hashlib
import json
from pathlib import Path

from src.download import (monthly_url, daily_url, klines_monthly_url, sha256_of,
                          verify_checksum, append_manifest)


def test_monthly_url():
    u = monthly_url("BTCUSDT", 2019, 9)
    assert u == ("https://data.binance.vision/data/futures/um/monthly/"
                 "aggTrades/BTCUSDT/BTCUSDT-aggTrades-2019-09.zip")


def test_klines_monthly_url():
    u = klines_monthly_url("BTCUSDT", "1m", 2026, 1)
    assert u == ("https://data.binance.vision/data/futures/um/monthly/"
                 "klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip")


def test_daily_url():
    u = daily_url("BTCUSDT", "2026-07-06")
    assert u.endswith("daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-07-06.zip")


def test_verify_checksum_pass_and_fail(tmp_path):
    f = tmp_path / "BTCUSDT-aggTrades-2019-09.zip"
    f.write_bytes(b"hello world")
    digest = hashlib.sha256(b"hello world").hexdigest()
    good = tmp_path / "good.CHECKSUM"
    good.write_text(f"{digest}  {f.name}\n")
    bad = tmp_path / "bad.CHECKSUM"
    bad.write_text(f"{'0'*64}  {f.name}\n")
    assert sha256_of(f) == digest
    assert verify_checksum(f, good) is True
    assert verify_checksum(f, bad) is False


def test_append_manifest_idempotent(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    rec = {"filename": "BTCUSDT-aggTrades-2019-09.zip", "verified": True}
    append_manifest(mpath, rec)
    append_manifest(mpath, rec)  # same filename -> not duplicated
    lines = mpath.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["filename"] == rec["filename"]
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_download.py -v`
Expected: FAIL — `No module named 'src.download'`.

- [ ] **Step 3: Implement `src/download.py`**

```python
"""Streaming, checksum-verified acquisition of Binance UM aggTrades + manifest."""
from __future__ import annotations
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

_BASE = "https://data.binance.vision/data/futures/um"


def monthly_url(symbol: str, year: int, month: int) -> str:
    fn = f"{symbol}-aggTrades-{year:04d}-{month:02d}.zip"
    return f"{_BASE}/monthly/aggTrades/{symbol}/{fn}"


def daily_url(symbol: str, date: str) -> str:
    fn = f"{symbol}-aggTrades-{date}.zip"
    return f"{_BASE}/daily/aggTrades/{symbol}/{fn}"


def klines_monthly_url(symbol: str, interval: str, year: int, month: int) -> str:
    fn = f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    return f"{_BASE}/monthly/klines/{symbol}/{interval}/{fn}"


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_checksum(file_path, checksum_path) -> bool:
    text = Path(checksum_path).read_text().strip()
    expected = text.split()[0].lower()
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


def download_month(symbol: str, year: int, month: int, raw_dir, manifest_path) -> dict | None:
    raw_dir = Path(raw_dir); raw_dir.mkdir(parents=True, exist_ok=True)
    url = monthly_url(symbol, year, month)
    fn = url.rsplit("/", 1)[1]
    zip_path = raw_dir / fn
    chk_path = raw_dir / (fn + ".CHECKSUM")
    if zip_path.exists() and chk_path.exists() and verify_checksum(zip_path, chk_path):
        return None  # already have it, verified
    download_file(url, zip_path)
    download_file(url + ".CHECKSUM", chk_path)
    ok = verify_checksum(zip_path, chk_path)
    record = {"filename": fn, "url": url, "bytes": zip_path.stat().st_size,
              "sha256": sha256_of(zip_path), "verified": ok,
              "downloaded_at": datetime.now(timezone.utc).isoformat()}
    append_manifest(manifest_path, record)
    if not ok:
        raise ValueError(f"checksum mismatch for {fn}")
    return record


def download_klines_month(symbol: str, interval: str, year: int, month: int,
                          klines_dir, manifest_path) -> dict | None:
    klines_dir = Path(klines_dir); klines_dir.mkdir(parents=True, exist_ok=True)
    url = klines_monthly_url(symbol, interval, year, month)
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
```

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_download.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/download.py tests/test_download.py
git commit -m "feat: checksum-verified streaming download with manifest"
```

---

### Task 6: `validate.py` — data-quality checks & report

**Files:**
- Create: `src/validate.py`
- Test: `tests/test_validate_quality.py`

**Interfaces:**
- Produces:
  - `check_monotonic(times: np.ndarray) -> list[int]` — indices where `times[i] < times[i-1]` (timestamp regressions).
  - `gap_report(times_ms: np.ndarray, threshold_min: float = 5.0) -> list[dict]` — gaps `> threshold`, each `{start_ms, end_ms, gap_min}`.
  - `write_data_quality_report(bars_dir, manifest_path, reports_dir, threshold_min=5.0) -> Path` — streams monthly bar parquets, aggregates checks + manifest checksum summary, writes `reports/data_quality.md`.
  - `read_klines_month(klines_dir, symbol, interval, year, month) -> pandas.DataFrame` — reads the monthly 1m-klines zip, returns columns `[open_time, open, high, low, close, volume, close_time, quote_volume]` (header detected).
  - `crosscheck_month_vs_klines(bars_df, klines_df, rtol=1e-3) -> dict` — the **deletion gate**: returns `{"passed": bool, "checks": {...}}` verifying (a) bars' `close_time` monotonic, (b) `max(bars.high) ≈ max(klines.high)`, (c) `min(bars.low) ≈ min(klines.low)`, (d) `sum(bars.base_volume) ≈ sum(klines.volume)`, (e) `sum(bars.quote_volume) ≈ sum(klines.quote_volume)`, all within `rtol`. A month's zip is deleted in the full run only if this returns `passed=True`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_validate_quality.py`:
```python
import numpy as np
from src.validate import check_monotonic, gap_report


def test_check_monotonic_flags_regression():
    t = np.array([1, 2, 2, 1, 5], dtype="int64")  # index 3 regresses
    assert check_monotonic(t) == [3]


def test_check_monotonic_clean():
    assert check_monotonic(np.array([1, 2, 3, 4], dtype="int64")) == []


def test_gap_report_detects_large_gap():
    # gap of 10 minutes between bar 1 and 2
    t = np.array([0, 600_000, 600_100], dtype="int64")  # ms
    gaps = gap_report(t, threshold_min=5.0)
    assert len(gaps) == 1
    assert abs(gaps[0]["gap_min"] - 10.0) < 1e-6
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_validate_quality.py -v`
Expected: FAIL — `No module named 'src.validate'`.

- [ ] **Step 3: Implement quality functions in `src/validate.py`**

```python
"""Data-quality checks and report generation."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


def check_monotonic(times: np.ndarray) -> list[int]:
    if len(times) < 2:
        return []
    regress = np.where(np.diff(times) < 0)[0] + 1
    return regress.tolist()


def gap_report(times_ms: np.ndarray, threshold_min: float = 5.0) -> list[dict]:
    out = []
    thr = threshold_min * 60_000
    d = np.diff(times_ms)
    for i in np.where(d > thr)[0]:
        out.append({"start_ms": int(times_ms[i]), "end_ms": int(times_ms[i + 1]),
                    "gap_min": float(d[i] / 60_000)})
    return out


def write_data_quality_report(bars_dir, manifest_path, reports_dir,
                              threshold_min: float = 5.0) -> Path:
    bars_dir = Path(bars_dir); reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(bars_dir.glob("*-*.parquet"))
    total_bars = 0
    regressions = 0
    gaps: list[dict] = []
    prev_close = None
    for fp in files:
        ct = pd.read_parquet(fp, columns=["close_time"])["close_time"].to_numpy()
        total_bars += len(ct)
        regressions += len(check_monotonic(ct))
        if prev_close is not None and len(ct):
            joined = np.concatenate([[prev_close], ct])
            gaps.extend(gap_report(joined, threshold_min))
        else:
            gaps.extend(gap_report(ct, threshold_min))
        if len(ct):
            prev_close = ct[-1]

    manifest = Path(manifest_path)
    verified = unverified = 0
    if manifest.exists():
        import json
        for line in manifest.read_text().splitlines():
            if line.strip():
                (verified := verified + 1) if json.loads(line).get("verified") else (unverified := unverified + 1)

    out = reports_dir / "data_quality.md"
    lines = [
        "# Data Quality Report", "",
        f"- Bar files: **{len(files)}**",
        f"- Total bars: **{total_bars:,}**",
        f"- Timestamp regressions (close_time): **{regressions}**",
        f"- Checksum-verified files: **{verified}**; unverified: **{unverified}**",
        f"- Gaps > {threshold_min:g} min: **{len(gaps)}**", "",
        "## Largest gaps", "",
        "| start (UTC ms) | end (UTC ms) | gap (min) |",
        "|---|---|---|",
    ]
    for g in sorted(gaps, key=lambda x: -x["gap_min"])[:20]:
        lines.append(f"| {g['start_ms']} | {g['end_ms']} | {g['gap_min']:.1f} |")
    lines += ["", "> Gaps may reflect known Binance maintenance windows; cross-check "
              "against status history before treating as data loss."]
    out.write_text("\n".join(lines))
    return out
```

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_validate_quality.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Write the failing test for the klines cross-check gate**

Append to `tests/test_validate_quality.py`:
```python
import pandas as pd
from src.validate import crosscheck_month_vs_klines


def _bars():
    return pd.DataFrame({
        "high": [110.0, 120.0], "low": [90.0, 95.0],
        "close_time": [1, 2],
        "base_volume": [3.0, 4.0], "quote_volume": [300.0, 480.0],
    })


def _klines_matching():
    return pd.DataFrame({
        "high": [115.0, 120.0], "low": [90.0, 100.0],
        "volume": [3.0, 4.0], "quote_volume": [300.0, 480.0],
    })


def test_crosscheck_passes_when_aggregates_match():
    res = crosscheck_month_vs_klines(_bars(), _klines_matching())
    assert res["passed"] is True


def test_crosscheck_fails_on_volume_mismatch():
    k = _klines_matching(); k.loc[0, "volume"] = 999.0
    res = crosscheck_month_vs_klines(_bars(), k)
    assert res["passed"] is False
    assert res["checks"]["base_volume"] is False
```

- [ ] **Step 6: Run, expect failure, then implement**

Run: `.venv/bin/pytest tests/test_validate_quality.py -k crosscheck -v`
Expected: FAIL — `cannot import name 'crosscheck_month_vs_klines'`.
Add to `src/validate.py` (reuse the header-detection helpers from `src.bars`):
```python
_KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume",
               "close_time", "quote_volume", "count", "taker_buy_volume",
               "taker_buy_quote_volume", "ignore"]


def read_klines_month(klines_dir, symbol, interval, year, month) -> pd.DataFrame:
    import zipfile
    from src.bars import _has_header
    zp = Path(klines_dir) / f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    with zipfile.ZipFile(zp) as z:
        inner = z.namelist()[0]
        with z.open(inner) as raw:
            first = raw.readline().decode("utf-8", "replace")
        header = _has_header(first)
        with z.open(inner) as raw:
            df = pd.read_csv(raw, header=0 if header else None,
                             names=None if header else _KLINE_COLS)
    return df[["open_time", "open", "high", "low", "close", "volume",
               "close_time", "quote_volume"]]


def _approx(a: float, b: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def crosscheck_month_vs_klines(bars_df, klines_df, rtol: float = 1e-3) -> dict:
    checks = {
        "monotonic_close_time": bool(bars_df["close_time"].is_monotonic_increasing),
        "high": _approx(float(bars_df["high"].max()), float(klines_df["high"].max()), rtol),
        "low": _approx(float(bars_df["low"].min()), float(klines_df["low"].min()), rtol),
        "base_volume": _approx(float(bars_df["base_volume"].sum()),
                               float(klines_df["volume"].sum()), rtol),
        "quote_volume": _approx(float(bars_df["quote_volume"].sum()),
                                float(klines_df["quote_volume"].sum()), rtol),
    }
    return {"passed": all(checks.values()), "checks": checks}
```

- [ ] **Step 7: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_validate_quality.py -v`
Expected: PASS (5 tests).

- [ ] **Step 8: Commit**

```bash
git add src/validate.py tests/test_validate_quality.py
git commit -m "feat: data-quality checks, data_quality.md, and klines cross-check deletion gate"
```

---

### Task 7: Gaussianity check & `threshold_selection.md`

**Files:**
- Modify: `src/validate.py` (add gaussianity functions)
- Test: `tests/test_validate_gaussianity.py`

**Interfaces:**
- Produces:
  - `excess_kurtosis(x: np.ndarray) -> float` (Fisher; normal ⇒ 0).
  - `jarque_bera(x: np.ndarray) -> tuple[float, float]` (statistic, p-value) — wraps `scipy.stats.jarque_bera`.
  - `equal_count_time_bar_returns(close: np.ndarray, n_bars: int) -> np.ndarray` — log-returns of an equal-**count** resampling of the same closes into `n_bars` groups (baseline comparator).
  - `write_threshold_selection_report(bars_dir, reports_dir) -> Path` — computes dollar-bar log-return kurtosis/JB vs. the equal-count baseline, saves a histogram/QQ PNG, writes `reports/threshold_selection.md`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_validate_gaussianity.py`:
```python
import numpy as np
from src.validate import excess_kurtosis, jarque_bera


def test_excess_kurtosis_normal_near_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200_000)
    assert abs(excess_kurtosis(x)) < 0.1


def test_excess_kurtosis_fat_tails_positive():
    rng = np.random.default_rng(0)
    x = rng.standard_t(df=3, size=200_000)  # heavy tails
    assert excess_kurtosis(x) > 1.0


def test_jarque_bera_returns_stat_and_p():
    rng = np.random.default_rng(0)
    stat, p = jarque_bera(rng.standard_normal(50_000))
    assert stat >= 0.0 and 0.0 <= p <= 1.0
```

- [ ] **Step 2: Run, expect failure**

Run: `.venv/bin/pytest tests/test_validate_gaussianity.py -v`
Expected: FAIL — `cannot import name 'excess_kurtosis'`.

- [ ] **Step 3: Implement gaussianity functions in `src/validate.py`**

Add imports: `from scipy import stats`, `import matplotlib`; `matplotlib.use("Agg")`; `import matplotlib.pyplot as plt`.
```python
def excess_kurtosis(x: np.ndarray) -> float:
    return float(stats.kurtosis(x, fisher=True, bias=False))


def jarque_bera(x: np.ndarray) -> tuple[float, float]:
    res = stats.jarque_bera(x)
    return float(res.statistic), float(res.pvalue)


def equal_count_time_bar_returns(close: np.ndarray, n_bars: int) -> np.ndarray:
    # partition the close series into n_bars equal-count groups; take last close of each
    idx = np.linspace(0, len(close), n_bars + 1, dtype=int)
    reps = np.array([close[idx[i + 1] - 1] for i in range(n_bars) if idx[i + 1] > idx[i]])
    return np.diff(np.log(reps))


def write_threshold_selection_report(bars_dir, reports_dir) -> Path:
    bars_dir = Path(bars_dir); reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    closes = []
    for fp in sorted(bars_dir.glob("*-*.parquet")):
        closes.append(pd.read_parquet(fp, columns=["close"])["close"].to_numpy())
    close = np.concatenate(closes) if closes else np.array([])
    dollar_ret = np.diff(np.log(close))
    time_ret = equal_count_time_bar_returns(close, n_bars=len(dollar_ret) + 1)

    dk, (djb, djp) = excess_kurtosis(dollar_ret), jarque_bera(dollar_ret)
    tk, (tjb, tjp) = excess_kurtosis(time_ret), jarque_bera(time_ret)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(dollar_ret, bins=200, density=True, alpha=0.6, label="dollar bars")
    ax[0].hist(time_ret, bins=200, density=True, alpha=0.6, label="equal-count time bars")
    ax[0].set_title("log-return distribution"); ax[0].legend()
    stats.probplot(dollar_ret, dist="norm", plot=ax[1])
    ax[1].set_title("dollar-bar QQ vs normal")
    png = reports_dir / "threshold_selection.png"
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)

    out = reports_dir / "threshold_selection.md"
    out.write_text("\n".join([
        "# Threshold Selection — Dollar Bars vs Equal-Count Time Bars", "",
        "Core-claim check: dollar-bar returns should be closer to Gaussian "
        "(lower excess kurtosis, smaller Jarque–Bera) than equal-count time bars.", "",
        "| sampling | excess kurtosis | Jarque–Bera stat | JB p-value |",
        "|---|---|---|---|",
        f"| dollar bars (theta=$1M) | {dk:.3f} | {djb:,.0f} | {djp:.3g} |",
        f"| equal-count time bars | {tk:.3f} | {tjb:,.0f} | {tjp:.3g} |", "",
        f"Verdict: dollar bars are {'closer to' if dk < tk else 'NOT closer to'} "
        "Gaussian than equal-count time bars on this data.", "",
        "![distribution](threshold_selection.png)",
    ]))
    return out
```

- [ ] **Step 4: Run tests, expect pass**

Run: `.venv/bin/pytest tests/test_validate_gaussianity.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/validate.py tests/test_validate_gaussianity.py
git commit -m "feat: gaussianity check and threshold_selection.md report"
```

---

### Task 8: Single-month checkpoint runner & Makefile wiring

**Files:**
- Create: `scripts/checkpoint_first_month.py`
- Modify: `Makefile` (already declares `checkpoint`)
- Modify: `src/validate.py` (add `__main__` entry that runs both reports over `bars_dir`)

**Interfaces:**
- Consumes: `download.download_month`, `download.download_klines_month`, `bars.build_bars_from_files`, `bars.record_decimation`, `validate.write_data_quality_report`, `validate.write_threshold_selection_report`, `validate.read_klines_month`, `validate.crosscheck_month_vs_klines`, `config.load_params`.
- Produces: `scripts/checkpoint_first_month.py` runnable via `make checkpoint`; runs the full chain on **two months** — Sep 2019 (lowest-volume, futures just launched) and Jan 2026 (recent heavy month) — to **bracket** the volume extremes, exercises the klines cross-check gate on each, and prints a measured-cost summary with a *bracketed* full-history GB/hours estimate (a single early month underestimates recent months by 1–2 orders of magnitude, so bracketing is required for a trustworthy estimate).

- [ ] **Step 1: Add `python -m src.validate` entrypoint**

Append to `src/validate.py`:
```python
def main() -> None:
    from src.config import load_params
    p = load_params()
    dq = write_data_quality_report(p["bars_dir"], Path(p["raw_dir"]) / "manifest.jsonl",
                                   p["reports_dir"])
    ts = write_threshold_selection_report(p["bars_dir"], p["reports_dir"])
    print(f"wrote {dq}\nwrote {ts}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the checkpoint script**

Create `scripts/checkpoint_first_month.py`:
```python
"""Run download -> bars -> klines cross-check -> reports for TWO bracketing months.

Sep 2019 is the lowest-volume month (UM futures just launched); Jan 2026 is a
recent heavy month ~1-2 orders of magnitude larger. Extrapolating from Sep 2019
alone would badly underestimate the full-history cost, so we bracket the extremes
and also exercise the klines cross-check deletion gate on each month.
"""
import time
from pathlib import Path

import pandas as pd

from src.config import load_params
from src.download import download_month, download_klines_month
from src.bars import build_bars_from_files, record_decimation
from src.validate import (write_data_quality_report, write_threshold_selection_report,
                          read_klines_month, crosscheck_month_vs_klines)

CHECKPOINT_MONTHS = [(2019, 9), (2026, 1)]  # bracket the volume extremes


def _run_month(p, year, month, raw_dir, manifest) -> dict:
    t0 = time.time()
    download_month(p["symbol"], year, month, raw_dir, manifest)
    download_klines_month(p["symbol"], "1m", year, month, p["klines_dir"], manifest)
    t_dl = time.time() - t0
    zip_path = raw_dir / f"{p['symbol']}-aggTrades-{year:04d}-{month:02d}.zip"
    zip_bytes = zip_path.stat().st_size

    t1 = time.time()
    out = build_bars_from_files(
        [zip_path], p["theta"], p["bars_dir"], p["symbol"],
        str(raw_dir / f"bars_state_{year}{month:02d}.json"), delete_zips=False)
    t_bars = time.time() - t1

    month_str = f"{year:04d}-{month:02d}"
    bars_df = pd.read_parquet(Path(p["bars_dir"]) / f"{p['symbol']}-{month_str}.parquet")
    klines_df = read_klines_month(p["klines_dir"], p["symbol"], "1m", year, month)
    check = crosscheck_month_vs_klines(bars_df, klines_df)
    return {"zip_bytes": zip_bytes, "bars": out["bars_written"],
            "t_dl": t_dl, "t_bars": t_bars, "crosscheck": check}


def main() -> None:
    p = load_params()
    raw_dir = Path(p["raw_dir"]); raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = raw_dir / "manifest.jsonl"

    results = {(y, m): _run_month(p, y, m, raw_dir, manifest) for (y, m) in CHECKPOINT_MONTHS}

    write_data_quality_report(p["bars_dir"], manifest, p["reports_dir"])
    write_threshold_selection_report(p["bars_dir"], p["reports_dir"])
    record_decimation(p["bars_dir"], p["training_row_budget"])

    print("=== TWO-MONTH CHECKPOINT (brackets volume extremes) ===")
    for (y, m), r in results.items():
        ok = "PASS" if r["crosscheck"]["passed"] else "FAIL"
        print(f"\n-- {y}-{m:02d} --")
        print(f"  zip bytes         : {r['zip_bytes']:,} ({r['zip_bytes']/1e6:.1f} MB)")
        print(f"  bars written      : {r['bars']:,}")
        print(f"  download seconds  : {r['t_dl']:.1f}")
        print(f"  bar-build seconds : {r['t_bars']:.1f}")
        print(f"  klines crosscheck : {ok}  {r['crosscheck']['checks']}")

    light, heavy = results[(2019, 9)], results[(2026, 1)]
    months_total = 82  # Sep 2019 -> ~mid 2026
    print("\n=== FULL-HISTORY ESTIMATE (bracketed) ===")
    print(f"download GB : {light['zip_bytes']*months_total/1e9:.0f} (all like Sep-2019, FLOOR)"
          f" .. {heavy['zip_bytes']*months_total/1e9:.0f} (all like Jan-2026, CEILING)")
    print(f"build hours : {light['t_bars']*months_total/3600:.1f}"
          f" .. {heavy['t_bars']*months_total/3600:.1f}")
    print("Realistic total sits between; recent years dominate volume -> nearer the ceiling.")
    print("\nReports in reports/. Full download starts only on sign-off; each month's zip")
    print("is deleted only after its klines cross-check passes.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify the full test suite still passes**

Run: `.venv/bin/pytest -v`
Expected: all tests PASS (config, accumulator, reader, build, download, quality, gaussianity).

- [ ] **Step 4: Run the checkpoint (network) and eyeball reports**

Run: `make checkpoint`
Expected: downloads Sep-2019 and Jan-2026 aggTrades + 1m klines, builds bars, runs the klines cross-check on each (both should PASS), writes `reports/data_quality.md`, `reports/threshold_selection.md`, and `data/bars/decimation.json`, and prints the bracketed cost summary. (This is the artifact we surface to the user for the full-history go/no-go.)

- [ ] **Step 5: Commit**

```bash
git add scripts/checkpoint_first_month.py src/validate.py Makefile
git commit -m "feat: single-month checkpoint runner + validate CLI entrypoint"
```

---

## Post-plan: what gets surfaced to the user

After Task 8 runs, present: (1) `reports/data_quality.md`, (2) `reports/threshold_selection.md`, (3) the bracketed measured-cost summary (Sep 2019 floor ↔ Jan 2026 ceiling) with full-history GB/hours, (4) both months' klines cross-check results, (5) `data/bars/decimation.json` (recorded stride `s`). **Do not launch the full-history download until the user signs off.**

On sign-off, the full run is orchestrated month-by-month (`history_start`→current, + daily for the current partial month): for each month → `download_month` + `download_klines_month` → `build_bars_from_files(..., delete_zips=False)` → `crosscheck_month_vs_klines`; **the raw aggTrades zip is deleted only if the cross-check returns `passed=True`** (checksum + manifest retained). Months that fail the cross-check keep their zip and are flagged for investigation rather than deleted. After the full run, `record_decimation` writes the final `s`. (A thin `scripts/run_full_history.py` wiring this loop is written at full-run time, not in this checkpoint sub-project.)

## Self-Review

**Spec coverage:**
- Repo scaffold, venv, pinned deps, params.yaml, Makefile → Task 1. ✓
- `download.py` streaming + checksum + manifest → Task 5. ✓
- `bars.py` streaming builder, 11 fields, resume, delete-after-extract, immutable monthly parquet → Tasks 2–4. ✓
- Data-quality checks (monotonic ids/timestamps, >5min gaps, checksum summary) + `data_quality.md` → Task 6. ✓ (aggTrade-ID monotonicity note: bars store `close_time`; the raw-ID monotonicity assertion is applied at read time in Task 3's ordering guarantee + Task 6 timestamp check — raw agg_trade_id is not persisted to bars, consistent with spec fields.)
- Gaussianity vs equal-count time bars + `threshold_selection.md` → Task 7. ✓
- 1m klines pull (cross-check only) → `download_klines_month` (Task 5) + `read_klines_month` (Task 6). Used for the deletion-gate cross-check; explicitly never a model input. ✓
- **Validated-delete gate** (monotonic times + OHLC/volume cross-check vs klines before zip deletion) → `crosscheck_month_vs_klines` (Task 6), wired in post-plan full-run. ✓
- **Two-month bracketing checkpoint** (Sep 2019 + Jan 2026) → Task 8. ✓
- **Decimation as auto-evaluated formula** `s = ceil(total_bars/B)` recorded to `decimation.json` + eval-independence invariant → params.yaml (Task 1) + `record_decimation` (Task 4). ✓
- Pre-registered `theta`, `B` → Task 1 params.yaml. ✓
- Calibrated-track field present, ablation deferred → params `calibrated_track.f`. ✓

**Placeholder scan:** no TBD/TODO in code steps; every code step shows full code. The only deferred artifact is `scripts/run_full_history.py`, which is intentionally written at full-run time (post sign-off), not part of this checkpoint sub-project — flagged in the post-plan section, not left as an in-code placeholder.

**Type consistency:** `Bar` field names identical across Tasks 2/4/6/7; `build_bars_from_files` / `record_decimation` signatures match their calls in Task 8; `crosscheck_month_vs_klines` returns `{"passed", "checks"}` consumed consistently in Task 6 tests and the checkpoint; `read_klines_month` column set matches the cross-check's field references (`high, low, volume, quote_volume`); `verify_checksum(file_path, checksum_path)` used consistently.
