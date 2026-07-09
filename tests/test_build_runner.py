import calendar
from datetime import date

import pytest

from scripts.build_klines_dataset import download_history


def test_fallback_on_last_month_downloads_all_days(tmp_path):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    manifest = tmp_path / "manifest.jsonl"

    month_calls = []
    day_calls = []

    def fake_month_dl(sym, interval, y, m, kdir, man):
        month_calls.append((y, m))
        if (y, m) == (2026, 5):  # last complete month before June (today)
            raise RuntimeError("404 not found")

    def fake_day_dl(sym, interval, d, kdir, man):
        day_calls.append(d)

    today = date(2026, 6, 15)
    download_history(
        "BTCUSDT", "15m", "2026-03", today, klines_dir, manifest,
        month_dl=fake_month_dl, day_dl=fake_day_dl,
    )

    # older complete months requested via month_dl
    assert (2026, 3) in month_calls
    assert (2026, 4) in month_calls
    # last complete month attempted via month_dl too
    assert (2026, 5) in month_calls

    last = calendar.monthrange(2026, 5)[1]
    expected_days = {date(2026, 5, day).isoformat() for day in range(1, last + 1)}
    fallback_days = {d for d in day_calls if d.startswith("2026-05")}
    assert fallback_days == expected_days


def test_older_month_failure_propagates(tmp_path):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    manifest = tmp_path / "manifest.jsonl"

    def fake_month_dl(sym, interval, y, m, kdir, man):
        if (y, m) == (2026, 3):  # an older, non-last month
            raise RuntimeError("network error")

    def fake_day_dl(sym, interval, d, kdir, man):
        pass

    today = date(2026, 6, 15)
    with pytest.raises(RuntimeError):
        download_history(
            "BTCUSDT", "15m", "2026-03", today, klines_dir, manifest,
            month_dl=fake_month_dl, day_dl=fake_day_dl,
        )


def test_happy_path_no_fallback_only_current_partial_month_days(tmp_path):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    manifest = tmp_path / "manifest.jsonl"

    month_calls = []
    day_calls = []

    def fake_month_dl(sym, interval, y, m, kdir, man):
        month_calls.append((y, m))

    def fake_day_dl(sym, interval, d, kdir, man):
        day_calls.append(d)

    today = date(2026, 6, 15)
    download_history(
        "BTCUSDT", "15m", "2026-03", today, klines_dir, manifest,
        month_dl=fake_month_dl, day_dl=fake_day_dl,
    )

    assert month_calls == [(2026, 3), (2026, 4), (2026, 5)]
    expected_days = {date(2026, 6, day).isoformat() for day in range(1, 15)}
    assert set(day_calls) == expected_days


def test_empty_months_only_current_partial_month(tmp_path):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    manifest = tmp_path / "manifest.jsonl"

    month_calls = []
    day_calls = []

    def fake_month_dl(sym, interval, y, m, kdir, man):
        month_calls.append((y, m))

    def fake_day_dl(sym, interval, d, kdir, man):
        day_calls.append(d)

    today = date(2026, 6, 5)
    download_history(
        "BTCUSDT", "15m", "2026-06", today, klines_dir, manifest,
        month_dl=fake_month_dl, day_dl=fake_day_dl,
    )

    assert month_calls == []
    expected_days = {date(2026, 6, day).isoformat() for day in range(1, 5)}
    assert set(day_calls) == expected_days
