import numpy as np
import pandas as pd
import pytest
from src.splits import (developable_index, guard_no_heldout,
                        walk_forward_folds, nonoverlap_subsample,
                        write_fold_boundaries)

STEP = 900_000

def _ot(n):  # contiguous 15m grid
    return np.arange(0, n * STEP, STEP, dtype="int64")

def test_developable_and_guard():
    ot = _ot(100)
    hb = 70 * STEP
    dev = developable_index(ot, hb)
    assert dev.max() == 69 and len(dev) == 70
    guard_no_heldout(ot[dev], hb)                 # no raise
    with pytest.raises(AssertionError):
        guard_no_heldout(ot[:71], hb)             # index 70 == boundary -> raise

def test_walk_forward_shapes_and_purge():
    ot = _ot(1000)
    hb = 700 * STEP                               # 700 developable bars
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=100,
                               purge_bars=16, embargo_bars=48)
    assert len(folds) == 6
    prev_val_end = None
    for tr, va in folds:
        assert len(va) == 100                     # fixed val width
        assert va.max() < 700                     # never touches held-out
        assert tr.max() < 700
        # anchored expanding: train starts at 0
        assert tr.min() == 0
        # purge+embargo gap between train end and val start
        assert va.min() - tr.max() - 1 >= 16 + 48
        # validation blocks are chronological & disjoint
        if prev_val_end is not None:
            assert va.min() > prev_val_end
        prev_val_end = va.max()

def test_walk_forward_matches_registered_tiling():
    # the real pre-heldout size: 194,289 bars, k=6, val=27755 -> seed=27759
    ot = _ot(194_289 + 10)                        # +buffer beyond boundary
    hb = 194_289 * STEP
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=27755,
                               purge_bars=16, embargo_bars=48)
    assert len(folds) == 6
    assert folds[0][1].min() == 27_759            # seed = 194289 - 6*27755
    assert folds[-1][1].max() == 194_288          # last val bar = last developable

def test_no_train_label_overlaps_val_at_horizon():
    # leak-audit #1 (2026-07-14): a train bar at index j carries a label built from
    # close[j+h]; for zero look-ahead, (max train idx)+h must stay strictly below
    # the first val idx of every fold. Assert on the real registered tiling for the
    # horizons where the edge was claimed to live (h=8, h=16).
    ot = _ot(194_289 + 10)
    hb = 194_289 * STEP
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=27755,
                               purge_bars=16, embargo_bars=48)
    for h in (8, 16):
        for tr, va in folds:
            assert tr.max() + h < va.min(), f"h={h}: train label reaches val block"


def test_write_fold_boundaries_emits_literal_timestamps(tmp_path):
    ot = _ot(1000)
    hb = 700 * STEP                               # 700 developable bars
    folds = walk_forward_folds(ot, hb, k_folds=6, val_block_bars=100,
                               purge_bars=16, embargo_bars=48)
    out_path = write_fold_boundaries(ot, folds, tmp_path)
    assert out_path == tmp_path / "fold_boundaries.md"
    text = out_path.read_text()

    def iso(ms):
        return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")

    for f, (tr, va) in enumerate(folds, 1):
        train_end_iso = iso(ot[tr[-1]])
        val_start_iso = iso(ot[va[0]])
        val_end_iso = iso(ot[va[-1]])
        val_start_ms = int(ot[va[0]])
        line = (f"| {f} | {len(tr):,} | {train_end_iso} | {val_start_iso} | "
                f"{val_end_iso} | {val_start_ms} |")
        assert line in text, (f, line)


def test_nonoverlap_subsample():
    m = nonoverlap_subsample(10, 4)
    assert m.tolist() == [True, False, False, False, True, False, False, False, True, False]
