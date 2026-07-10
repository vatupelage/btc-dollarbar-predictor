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


def top_extreme_returns(logret: np.ndarray, ret_open_time: np.ndarray,
                        k: int = 10) -> list[dict]:
    """The k largest-|logret| bars (extreme-move audit): fat tails should map
    to known events, not to bad prints that survived validation."""
    logret = np.asarray(logret, dtype="float64")
    ret_open_time = np.asarray(ret_open_time)
    idx = np.argsort(-np.abs(logret))[:k]
    return [{"open_time": int(ret_open_time[i]),
             "logret": float(logret[i]),
             "pct": float(np.expm1(logret[i]) * 100.0)} for i in idx]


def yearly_excess_kurtosis(logret: np.ndarray, ret_open_time: np.ndarray) -> dict:
    """Per-calendar-year excess kurtosis + worst |move|. Pooled kurtosis is
    hypersensitive to a few extremes; this shows which years drive it."""
    logret = np.asarray(logret, dtype="float64")
    years = pd.to_datetime(np.asarray(ret_open_time), unit="ms", utc=True).year
    out = {}
    for y in sorted({int(v) for v in years}):
        m = years == y
        x = logret[m]
        out[int(y)] = {"n": int(m.sum()),
                       "excess_kurtosis": float(stats.kurtosis(x, fisher=True, bias=False)),
                       "max_abs_pct": float(np.max(np.abs(np.expm1(x))) * 100.0)}
    return out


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


def _utc(ms: int) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")


def write_feature_readiness_report(bars_parquet, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(bars_parquet, columns=["open_time", "close"])
    ot = df["open_time"].to_numpy()
    logret = np.diff(np.log(df["close"].to_numpy()))
    ret_ot = ot[1:]                       # open_time of the bar each return lands on
    ek = excess_kurtosis(logret)
    jb, jp = jarque_bera(logret)
    lags = [1, 2, 3, 5, 10, 20]
    vlags = [1, 2, 3, 5, 10, 20, 50, 100]
    acf = return_autocorr(logret, lags)
    acf_abs = return_autocorr(np.abs(logret), vlags)      # volatility clustering
    acf_sq = return_autocorr(logret ** 2, vlags)
    extremes = top_extreme_returns(logret, ret_ot, k=10)
    yk = yearly_excess_kurtosis(logret, ret_ot)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(logret, bins=200, density=True)
    ax[0].set_title(f"15m log-return (excess kurtosis={ek:.1f})")
    ax[1].bar([str(k) for k in lags], [acf[k] for k in lags])
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_title("raw-return ACF (F1: ~0 = no linear edge)")
    ax[2].bar([str(k) for k in vlags], [acf_abs[k] for k in vlags], color="C1")
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_title("|return| ACF (volatility clustering)")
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
              "### Extreme-move audit (10 largest |15m return|)", "",
              "Fat tails are honest only if the extremes are real events, not bad "
              "prints. All should map to known crash/squeeze dates.", "",
              "| # | time (UTC) | log-return | move |", "|---|---|---|---|"]
    for r, e in enumerate(extremes, 1):
        lines.append(f"| {r} | {_utc(e['open_time'])} | {e['logret']:.5f} | "
                     f"{e['pct']:+.2f}% |")
    lines += ["", "### Per-year excess kurtosis (which years drive the pooled number)",
              "", "| year | n | excess kurtosis | max |move| |", "|---|---|---|---|"]
    for y in sorted(yk):
        s = yk[y]
        lines.append(f"| {y} | {s['n']:,} | {s['excess_kurtosis']:.2f} | "
                     f"{s['max_abs_pct']:.2f}% |")
    lines += ["",
              "> **Pre-registration (robust volatility):** because a handful of "
              "extreme bars dominate the pooled kurtosis, volatility features and the "
              "`vol_scaled` θ_label MUST use a robust σ estimator; the labels "
              "themselves are NEVER clipped (the `economic` θ handles extremes by "
              "design). Fixed in the features/labels spec.", "",
              "## Return autocorrelation (F1 pre-diagnosis)", "",
              "Raw-return ACF ≈ 0 rules out a *linear* edge (expected at 15m). The "
              "diagnostic that matters is `|return|`/`return²` ACF: strong, slowly-"
              "decaying positive values = volatility clustering, the learnable "
              "structure the vol features and vol-scaled threshold exploit.", "",
              "| lag | raw ret | \\|ret\\| | ret² |", "|---|---|---|---|"]
    for k in vlags:
        raw = f"{acf[k]:.4f}" if k in acf else "—"
        lines.append(f"| {k} | {raw} | {acf_abs[k]:.4f} | {acf_sq[k]:.4f} |")
    lines += ["", "![diagnostics](feature_readiness.png)"]
    out = reports_dir / "feature_readiness.md"
    out.write_text("\n".join(lines))
    return out


def write_features_report(features_df, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in features_df.columns if c != "open_time"]
    n = len(features_df)
    lines = ["# Features Report — 15m causal panel", "",
             f"- Rows: **{n:,}**", f"- Feature columns: **{len(cols)}**", "",
             "## Feature coverage (non-NaN)", "",
             "| feature | non-NaN | coverage |", "|---|---|---|"]
    for c in cols:
        nn = int(features_df[c].notna().sum())
        lines.append(f"| {c} | {nn:,} | {nn / n:.3%} |")
    out = reports_dir / "features_report.md"
    out.write_text("\n".join(lines))
    return out


def write_labels_report(labels_df, params, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Labels Report — fixed-horizon 3-class + path-stat audit", ""]
    for h in params["horizon_bars"]:
        lab = labels_df[f"label_h{h}"]
        mfe = labels_df[f"mfe_h{h}"]; mae = labels_df[f"mae_h{h}"]
        theta = float(labels_df[f"theta_econ_h{h}"].dropna().iloc[0])
        valid = lab.notna()
        nvalid = int(valid.sum())
        counts = {k: int((lab == k).sum()) for k in (-1.0, 0.0, 1.0)}
        dead_frac = counts[0.0] / nvalid if nvalid else float("nan")
        ambig_rate = float(labels_df[f"ambig_econ_h{h}"][valid].mean()) if nvalid else float("nan")
        # symmetric stop-out audit
        longs = valid & (lab == 1.0)
        shorts = valid & (lab == -1.0)
        long_stop = float((mae[longs] <= -theta).mean()) if longs.any() else float("nan")
        short_stop = float((mfe[shorts] >= theta).mean()) if shorts.any() else float("nan")
        lines += [f"## Horizon h={h}  (theta_econ = {theta:.5f})", "",
                  f"- Valid labels: **{nvalid:,}**",
                  f"- Class balance: -1 **{counts[-1.0]:,}** / 0 **{counts[0.0]:,}** / +1 **{counts[1.0]:,}**",
                  f"- Dead-zone fraction: **{dead_frac:.3%}**",
                  f"- Ambiguous-bar rate (economic theta): **{ambig_rate:.3%}**", "",
                  "### Stop-out audit (path-blindness of endpoint labels)", "",
                  f"- **long** +1 winners whose MAE <= -theta (would have stopped out): **{long_stop:.3%}**",
                  f"- **short** -1 winners whose MFE >= +theta (would have stopped out): **{short_stop:.3%}**",
                  ""]
    out = reports_dir / "labels_report.md"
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
