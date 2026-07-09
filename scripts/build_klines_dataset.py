"""Download full 15m klines history, consolidate, and emit Phase 0-1 reports."""
import calendar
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


def _download_month_via_daily(sym, interval, year, month, klines_dir, manifest,
                              day_dl=download_klines_day):
    """Fetch every daily archive for a complete past month.

    Used as a fallback when the monthly archive isn't published yet. Daily
    archives for a complete past month must all exist, so a per-day failure
    here is a genuine error and propagates.
    """
    last_day = calendar.monthrange(year, month)[1]
    for day in range(1, last_day + 1):
        day_dl(sym, interval, date(year, month, day).isoformat(), klines_dir, manifest)


def download_history(sym, interval, history_start, today, klines_dir, manifest,
                     month_dl=download_klines_month, day_dl=download_klines_day):
    """Download complete-month archives plus the current partial month's daily files.

    Older complete months are downloaded via ``month_dl`` with no guard: a
    failure there is a genuine error and must propagate. The most recent
    complete month is tried via ``month_dl`` first, but Binance may not have
    published that month's archive yet (it lands a few days into the next
    month) — on any failure we fall back to downloading that month's daily
    files instead. The current partial month is downloaded day-by-day up to
    yesterday, each guarded individually, since early-month daily files may
    genuinely not exist yet.
    """
    months = list(_months(history_start, today.year, today.month))

    for y, m in months[:-1]:
        month_dl(sym, interval, y, m, klines_dir, manifest)

    if months:
        y, m = months[-1]
        try:
            month_dl(sym, interval, y, m, klines_dir, manifest)
        except Exception as e:
            print(f"monthly {y}-{m:02d} unavailable ({e}); falling back to daily")
            _download_month_via_daily(sym, interval, y, m, klines_dir, manifest, day_dl)

    # current partial month: daily files up to yesterday (today's file may not exist yet)
    d = date(today.year, today.month, 1)
    while d < today:
        try:
            day_dl(sym, interval, d.isoformat(), klines_dir, manifest)
        except Exception as e:                       # daily file may be absent early in the month
            print(f"skip daily {d}: {e}")
        d += timedelta(days=1)


def main() -> None:
    p = load_params()
    klines_dir = Path(p["klines_dir"]); klines_dir.mkdir(parents=True, exist_ok=True)
    manifest = klines_dir / "manifest.jsonl"
    sym, interval = p["symbol"], p["interval"]
    today = datetime.now(timezone.utc).date()

    download_history(sym, interval, p["history_start"], today, klines_dir, manifest)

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
