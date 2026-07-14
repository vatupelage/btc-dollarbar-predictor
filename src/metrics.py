"""Measurement primitives. G5 is decisive; accuracy/F1 are diagnostics only.
All gate thresholds come from config/gates.yaml — never hard-coded here except
as the arithmetic the yaml describes."""
from __future__ import annotations
import numpy as np
import yaml
from pathlib import Path
from src.costs import net_trade_return
from src.splits import nonoverlap_subsample

_GATES = yaml.safe_load(Path("config/gates.yaml").read_text())


def _argmax_label(proba):
    return np.asarray(proba).argmax(axis=1) - 1   # {0,1,2} -> {-1,0,1}


def class_diagnostics(y_true, proba) -> dict:
    y = np.asarray(y_true); pred = _argmax_label(proba)
    out = {"accuracy": float((pred == y).mean())}
    f1s = []
    for name, c in (("down", -1), ("flat", 0), ("up", 1)):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[f"precision_{name}"] = prec; out[f"recall_{name}"] = rec
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out["macro_f1"] = float(np.mean(f1s))
    return out


def g1_edge_pp(y_true, proba) -> float:
    y = np.asarray(y_true); pred = _argmax_label(proba)
    vals, counts = np.unique(y, return_counts=True)
    majority = vals[counts.argmax()]
    return 100.0 * (float((pred == y).mean()) - float((y == majority).mean()))


def trade_signals(proba, p_star) -> np.ndarray:
    proba = np.asarray(proba, dtype="float64")
    p_down, p_up = proba[:, 0], proba[:, 2]
    long_ok = p_up >= p_star; short_ok = p_down >= p_star
    sig = np.zeros(len(proba), dtype="int64")
    sig[long_ok & ~short_ok] = 1
    sig[short_ok & ~long_ok] = -1
    both = long_ok & short_ok
    sig[both] = np.where(p_up[both] > p_down[both], 1,
                         np.where(p_down[both] > p_up[both], -1, 0))
    return sig


def _block_bootstrap_ci(x, block, n_boot, ci, seed):
    """Circular moving-block bootstrap (Politis-Romano): block starts range
    over the full [0, n) and blocks wrap around modulo n, so every element
    (including the tail) has equal resampling weight."""
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    block = min(block, n)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)          # any start valid
        idx = (starts[:, None] + offsets[None, :]) % n       # circular wrap
        means[b] = x[idx.ravel()[:n]].mean()
    lo = (1 - ci) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, 1 - lo))


def g5_expectancy(proba, r, h, p_star, costs, seed=17, n_boot=2000, ci=0.95) -> dict:
    g5 = _GATES["G5_net_expectancy"]
    sig = trade_signals(proba, p_star)
    traded = np.nonzero(sig != 0)[0]
    sub = nonoverlap_subsample(len(traded), h)     # every-h-th traded row
    rows = traded[sub]
    nets = np.array([net_trade_return(float(r[i]), h, int(sig[i]), costs)
                     for i in rows])
    n = len(nets)
    mean_net = float(nets.mean()) if n else float("nan")
    if n_boot <= 0:
        ci_low = ci_high = float("nan")
    else:
        ci_low, ci_high = _block_bootstrap_ci(nets, h, n_boot, ci, seed)
    floor = g5["net_expectancy_ci_lower_floor"]
    if n < g5["min_trades"]:
        verdict = g5["below_min_trades_verdict"]
    elif mean_net > 0 and ci_low > floor:
        verdict = "pass"
    else:
        verdict = "fail"
    return {"n_trades": n, "mean_net": mean_net, "ci_low": ci_low,
            "ci_high": ci_high, "block": h, "verdict": verdict}


def g4_stability(fold_stats) -> dict:
    """fold_stats: list of (mean_net, n_trades) per OUT-OF-SAMPLE fold (the
    in-sample fallback fold is excluded upstream — 2026-07-14 leak-fix). A fold
    is 'informative' iff n_trades >= min_trades_per_fold (the 30-trade floor
    harmonized from the G4 regime clause, 2026-07-14); an uninformative fold is
    neither positive nor negative and cannot count toward the positive tally."""
    g4 = _GATES["G4_stability"]
    floor = g4.get("min_trades_per_fold", 0)
    informative = [mn for (mn, nt) in fold_stats if nt >= floor]
    n_pos = int(sum(1 for mn in informative if mn > 0))
    return {"n_positive": n_pos, "n_informative": len(informative),
            "n_folds": len(fold_stats),
            "pass_folds": n_pos >= g4["min_folds_positive"]}
