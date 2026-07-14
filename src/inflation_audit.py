"""R5 inflation audit (registration modeling-registration-v1). Runs AFTER honest
results. Reconstructs the cumulative deflation ledger: what a naive Wang-protocol
replication would have CLAIMED on this data (Row 0), versus what survives each
registered correction (+F2, +F3, +F1, +F4), plus the fold-1 calibration-provenance
leak as its OWN labeled row (2026-07-14) — a distinct sin the original four did
not name. The accuracy-endpoint rows (0..F1) use binary drop-flat labels
(theta=0.005) on the core feature set and report the cherry-picked MAX accuracy a
naive replicator would tout; the economic rows (F4, fold-1) report G5 pass counts
read from the two grid runs (contaminated vs honest). No held-out is touched."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.dataset import load_panel, feature_columns
from src.splits import walk_forward_folds
from src.train_trees import tree_grid

BINARY_THETA = 0.005


def binary_xy(panel, feature_cols, h, theta=BINARY_THETA):
    """Wang binary labels: +1 if r_h>theta, 0 if r_h<-theta, DROP flats. Returns
    (X, y_binary, open_time) over rows with finite features and a non-flat label."""
    X = panel[feature_cols].to_numpy("float64")
    r = panel[f"r_h{h}"].to_numpy("float64")
    keep = np.isfinite(X).all(axis=1) & np.isfinite(r) & (np.abs(r) > theta)
    y = (r[keep] > theta).astype(int)          # 1 = up, 0 = down
    return X[keep], y, panel["open_time"].to_numpy("int64")[keep]


def _rf(hp):
    return RandomForestClassifier(n_estimators=hp["n_estimators"],
                                  max_depth=hp["max_depth"], random_state=17, n_jobs=1)


def _majority_acc(y):
    p = y.mean()
    return max(p, 1 - p)


def row0_chrono_8020(panel, params):
    """Row 0 faithful Wang: single chronological 80/20 split, binary, overlapping
    (all test rows), NO costs, accuracy endpoint. Returns the cherry-picked MAX
    test accuracy over the tree grid x horizons (RF stand-in; naive = unweighted),
    with the majority baseline at that operating point."""
    cols = feature_columns(params, "core")
    best = {"acc": -1.0}
    seen = set()
    for cfg in tree_grid(params):
        key = (cfg["model_name"] == "random_forest", cfg["hp"]["max_depth"], cfg["hp"]["n_estimators"])
        # one RF per (depth,n_estimators): naive replicator's cheapest defensible grid
        if cfg["model_name"] != "random_forest" or key in seen:
            continue
        seen.add(key)
        for h in params["horizon_bars"]:
            X, y, _ = binary_xy(panel, cols, h)
            n = len(y); cut = int(0.8 * n)
            m = _rf(cfg["hp"]).fit(X[:cut], y[:cut])
            acc = accuracy_score(y[cut:], m.predict(X[cut:]))
            if acc > best["acc"]:
                best = {"acc": float(acc), "maj": float(_majority_acc(y[cut:])),
                        "h": h, "hp": cfg["hp"]}
    return best


def row_purged_cv(panel, params, train_only_horizon=False):
    """+F3/+F1 level: chronological PURGED walk-forward CV, binary, accuracy.
    (F1 adds nonoverlap+bootstrap which govern significance, not point accuracy, so
    the accuracy anchor is shared; the honest-significance note is made in the memo.)
    If train_only_horizon: the reported h is the one with the best TRAIN accuracy
    (F2 discipline), not the test-cherry-picked h."""
    cols = feature_columns(params, "core")
    hs = params["heldout"]["start_ms"]; sp = params["splits"]
    ot = panel["open_time"].to_numpy("int64")
    folds = walk_forward_folds(ot, hs, sp["k_folds"], sp["val_block_bars"],
                               sp["purge_bars"], sp["embargo_bars"])
    best = {"acc": -1.0}
    seen = set()
    for cfg in tree_grid(params):
        key = (cfg["hp"]["max_depth"], cfg["hp"]["n_estimators"])
        if cfg["model_name"] != "random_forest" or key in seen:
            continue
        seen.add(key)
        for h in params["horizon_bars"]:
            X, y, ot_k = binary_xy(panel, cols, h)
            # map fold row-indices (into full panel) onto the kept binary subset
            keep_pos = {o: i for i, o in enumerate(ot_k)}
            tr_acc, te_acc = [], []
            for tr, va in folds:
                tr_i = [keep_pos[o] for o in ot[tr] if o in keep_pos]
                va_i = [keep_pos[o] for o in ot[va] if o in keep_pos]
                if len(tr_i) < 50 or len(va_i) < 20 or len(np.unique(y[tr_i])) < 2:
                    continue
                m = _rf(cfg["hp"]).fit(X[tr_i], y[tr_i])
                te_acc.append(accuracy_score(y[va_i], m.predict(X[va_i])))
                tr_acc.append(m.score(X[tr_i], y[tr_i]))
            if not te_acc:
                continue
            score = np.mean(tr_acc) if train_only_horizon else np.mean(te_acc)
            if score > best["acc"]:
                best = {"acc": float(np.mean(te_acc)), "h": h, "hp": cfg["hp"]}
    return best


def economic_rows(honest_csv, f4_passes_contaminated):
    """+F4 and the fold-1 leak row. F4 = 3-class economic G5 under the ORIGINAL
    (fold-1-contaminated) method; that grid's CSV was overwritten by the honest
    re-run, so its pass count is passed in as the documented constant
    (f4_passes_contaminated = 271, computed in-session from the pre-fix run). The
    fold-1 row = same method with the in-sample fold excluded (the leak-fix),
    read live from the honest CSV."""
    hon = pd.read_csv(honest_csv)
    def _pass(df): return int((df["g5_verdict"] == "pass").sum())
    def _allgates(df):
        m = ((df["g1_edge_pp"] >= 3) & (df["pass_g3"]) & (df["g5_verdict"] == "pass")
             & (df["g5_ci_low"] > 0))
        if "pass_g4_folds" in df:
            m &= df["pass_g4_folds"]
        return int(m.sum())
    return {"f4_passes": int(f4_passes_contaminated), "foldfix_passes": _pass(hon),
            "foldfix_clean": int((hon["g5_ci_low"] > 0).sum()),
            "honest_allgates": _allgates(hon)}
