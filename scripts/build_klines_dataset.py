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
