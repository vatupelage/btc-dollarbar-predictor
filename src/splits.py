"""Anchored expanding purged+embargoed walk-forward + held-out guard.

Tiling: the pre-heldout region (open_time < heldout_start_ms, length N) is cut
into K+1 contiguous segments. Segment 0 (length N - K*val_block_bars, remainder
absorbed here) is the training seed; the K validation blocks tile segments 1..K.
Train for fold f = every developable bar strictly before that block's start,
minus a purge+embargo buffer. Fully determined by (data start, heldout_start_ms).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def developable_index(open_time, heldout_start_ms: int) -> np.ndarray:
    open_time = np.asarray(open_time)
    return np.nonzero(open_time < heldout_start_ms)[0]


def guard_no_heldout(open_time_subset, heldout_start_ms: int) -> None:
    arr = np.asarray(open_time_subset)
    if arr.size and arr.max() >= heldout_start_ms:
        raise AssertionError(
            "leak: train/dev matrix contains open_time >= heldout.start_ms")


def walk_forward_folds(open_time, heldout_start_ms: int, k_folds: int = 6,
                       val_block_bars: int = 27755, purge_bars: int = 16,
                       embargo_bars: int = 48) -> list[tuple[np.ndarray, np.ndarray]]:
    dev = developable_index(open_time, heldout_start_ms)
    n = len(dev)
    seed = n - k_folds * val_block_bars
    if seed <= 0:
        raise ValueError(f"seed segment non-positive (n={n}, k={k_folds}, "
                         f"val={val_block_bars})")
    folds = []
    for f in range(k_folds):
        v_start = seed + f * val_block_bars
        v_end = v_start + val_block_bars
        val_idx = dev[v_start:v_end]
        train_end = v_start - purge_bars - embargo_bars
        train_idx = dev[:max(train_end, 0)]
        guard_no_heldout(np.asarray(open_time)[train_idx], heldout_start_ms)
        guard_no_heldout(np.asarray(open_time)[val_idx], heldout_start_ms)
        folds.append((train_idx, val_idx))
    return folds


def nonoverlap_subsample(n: int, h: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    mask[::h] = True
    return mask


def write_fold_boundaries(open_time, folds, reports_dir) -> Path:
    reports_dir = Path(reports_dir); reports_dir.mkdir(parents=True, exist_ok=True)
    ot = np.asarray(open_time)

    def iso(ms):
        return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")

    lines = ["# Walk-Forward Fold Boundaries (frozen literals)", "",
             "Anchored expanding, K+1 tiling. Assert against these literals; "
             "do not re-derive.", "",
             "| fold | train bars | train end (UTC) | val start (UTC) | val end (UTC) | val start_ms |",
             "|---|---|---|---|---|---|"]
    for f, (tr, va) in enumerate(folds, 1):
        lines.append(f"| {f} | {len(tr):,} | {iso(ot[tr[-1]])} | {iso(ot[va[0]])} | "
                     f"{iso(ot[va[-1]])} | {int(ot[va[0]])} |")
    out = reports_dir / "fold_boundaries.md"
    out.write_text("\n".join(lines))
    return out
