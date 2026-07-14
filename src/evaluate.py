"""Validation-fold gate evaluation. Runs a model config across purged folds,
calibrates on each val fold, sweeps p* on val folds, aggregates G1/G3/G4/G5.
Held-out is NEVER read here."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.dataset import fold_frames
from src.train_trees import fit_predict_tree, tree_grid
from src.calibrate import fit_isotonic_ovr, apply_isotonic_ovr, g3_report
from src.metrics import g1_edge_pp, g5_expectancy, g4_stability

# G5 trade floor, read once from config/gates.yaml (same pattern as src/metrics.py's
# _GATES) -- never hard-code 300. See 2026-07-13 registration clarification: p*
# selection must respect this floor or it degenerates to picking 1-4 lucky trades.
_MIN_TRADES = yaml.safe_load(Path("config/gates.yaml").read_text())["G5_net_expectancy"]["min_trades"]


def p_star_grid(params: dict) -> np.ndarray:
    pol = params["modeling"]["policy"]
    step = pol["p_star_step"]
    return np.arange(pol["p_star_min"], pol["p_star_max"] + step / 2, step)


def select_best_pstar(results: dict, min_trades: int) -> float:
    """results: {p_star(float): g5_result_dict}. Returns the chosen p_star.
    Max pooled mean_net among p* with n_trades >= min_trades; if none clear the
    floor, the p* with the most trades (ties -> lower p*)."""
    eligible = [p for p, r in results.items() if r["n_trades"] >= min_trades]
    if eligible:
        return max(eligible, key=lambda p: np.nan_to_num(results[p]["mean_net"], nan=-1e9))
    return max(results, key=lambda p: (results[p]["n_trades"], -p))


def evaluate_config(panel, params, h, feature_set, model_name, hp, weight_mode,
                    p_star_grid, costs) -> dict:
    frames = fold_frames(panel, params, h, feature_set)
    # 1) fit each fold's model, cache its raw val proba (chronological fold order)
    raw = []
    for fr in frames:
        proba = fit_predict_tree(model_name, hp, fr["train"]["X"], fr["train"]["y"],
                                 fr["val"]["X"], weight_mode)
        raw.append({"fold": fr["fold"], "proba": proba, "y": fr["val"]["y"],
                    "r": fr["val"]["r"], "n_val": len(fr["val"]["y"])})
    # 2) anchored cross-fold OUT-OF-SAMPLE calibration (2026-07-13 registration
    #    clarification): fold f calibrated on folds 1..f-1 pooled val; fold 1 has no
    #    prior fold -> in-sample fallback, recorded so the report flags it visibly.
    g1s, g3_pass, fold_counts, g3_insample_folds = [], [], [], []
    per_pstar = {float(p): [] for p in p_star_grid}          # per-fold (mean_net, n_trades), OOS folds
    pooled = {float(p): {"proba": [], "r": []} for p in p_star_grid}
    for i, rec in enumerate(raw):
        if i == 0:
            iso = fit_isotonic_ovr(rec["proba"], rec["y"])   # in-sample fallback
            g3_insample_folds.append(rec["fold"])
        else:
            cal_proba = np.vstack([raw[j]["proba"] for j in range(i)])
            cal_y = np.concatenate([raw[j]["y"] for j in range(i)])
            iso = fit_isotonic_ovr(cal_proba, cal_y)
        cal = apply_isotonic_ovr(iso, rec["proba"])
        g1s.append(g1_edge_pp(rec["y"], cal))
        g3_pass.append(g3_report(iso, rec["proba"], rec["y"])["pass_g3"])
        fold_counts.append({"fold": rec["fold"], "h": h, "n_val": rec["n_val"]})
        # 2026-07-14 leak-fix: the in-sample fallback fold (i==0) is EXCLUDED from
        # the decisive G5 pooling, its 300-trade floor, the p*-selection, and the
        # G4 fold tally. Its own calibrated trades are an in-sample-calibration
        # artifact (de-calibration probe: +1.80e-3 in-sample vs -5.36e-4 raw).
        # It stays a flagged diagnostic (g1s/g3/fold_counts above) and remains
        # valid OOS calibration-training data for later folds (raw[j], j<i).
        if i == 0:
            continue
        for p in p_star_grid:
            res = g5_expectancy(cal, rec["r"], h, float(p), costs, n_boot=0)
            per_pstar[float(p)].append((res["mean_net"], res["n_trades"]))
            pooled[float(p)]["proba"].append(cal); pooled[float(p)]["r"].append(rec["r"])
    # 3) pick best p* by pooled mean_net among p* clearing the G5 trade floor
    #    (OUT-OF-SAMPLE folds only -- fold 1 excluded per the 2026-07-14 leak-fix;
    #    see also the 2026-07-13 registration clarification).
    # Sweep runs WITHOUT bootstrap (n_boot=0): p*-selection only needs mean_net/
    # n_trades, so the 2000-sample block-bootstrap CI -- discarded for every
    # non-selected p* -- is skipped here and computed once below, only for the
    # selected p*. This does not change any reported number (see 2026-07-13
    # performance clarification).
    results = {}
    for p in p_star_grid:
        pr = np.vstack(pooled[float(p)]["proba"]); rr = np.concatenate(pooled[float(p)]["r"])
        results[float(p)] = g5_expectancy(pr, rr, h, float(p), costs, n_boot=0)
    best_p = select_best_pstar(results, _MIN_TRADES)
    best = g5_expectancy(np.vstack(pooled[best_p]["proba"]),
                         np.concatenate(pooled[best_p]["r"]), h, best_p, costs)
    stab = g4_stability(per_pstar[best_p])
    return {"model": model_name, "feature_set": feature_set, "h": h,
            "hp": hp, "weight_mode": weight_mode, "best_p_star": best_p,
            "g1_edge_pp": float(np.mean(g1s)), "pass_g3": bool(np.mean(g3_pass) >= 0.5),
            "g3_insample_folds": g3_insample_folds,
            "g5_verdict": best["verdict"], "g5_mean_net": best["mean_net"],
            "g5_ci_low": best["ci_low"], "g5_n_trades": best["n_trades"],
            "n_positive_folds": stab["n_positive"],
            "n_informative_folds": stab["n_informative"],
            "pass_g4_folds": bool(stab["pass_folds"]), "fold_counts": fold_counts}


def format_hp(hp: dict) -> str:
    """Compact hp label, e.g. 'd5|n500|lr0.1' (RF has no learning_rate)."""
    s = f"d{hp.get('max_depth')}|n{hp.get('n_estimators')}"
    lr = hp.get("learning_rate")
    if lr is not None:
        s += f"|lr{lr}"
    return s


def run_trees(params, feature_sets=("core", "core_added")) -> pd.DataFrame:
    from src.dataset import load_panel
    from src.costs import load_costs
    tasks = [(cfg, fs, h) for cfg in tree_grid(params) for fs in feature_sets
             for h in params["horizon_bars"]]
    # Load the (large) panel ONCE and share it read-only across threads.
    panel = load_panel(params); costs = load_costs(); psg = p_star_grid(params)
    workers = int(os.environ.get("MODELING_WORKERS", "4"))

    def _run(task):
        cfg, fs, h = task
        return evaluate_config(panel, params, h, fs, cfg["model_name"], cfg["hp"],
                               cfg["weight_mode"], psg, costs)

    if workers <= 1:
        rows = [_run(t) for t in tasks]
    else:
        # THREAD pool, not processes. The workload is fit-bound and RandomForest
        # (Cython), XGBoost and LightGBM (C++) all release the GIL during fit, so
        # threads give real parallelism while SHARING the read-only panel. This
        # avoids the process-pool failure we hit both ways: 'fork' and 'spawn' both
        # deadlocked against the BLAS/OpenMP threads that numpy/sklearn spawn at
        # import (idle CPU, no workers progressing). Threads also avoid per-worker
        # panel duplication (tight RAM). BLAS is pinned to 1 thread (set at the top
        # of scripts/run_modeling.py, before numpy import) so N fit-threads don't
        # oversubscribe the cores. Determinism is preserved: every model uses
        # random_state=17 and every bootstrap its own default_rng(17); no shared
        # mutable RNG state, and the output is re-sorted below.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_run, tasks))

    df = pd.DataFrame(rows)
    if len(df):
        # deterministic order regardless of worker scheduling
        df["_hp_sort"] = df["hp"].apply(format_hp)
        df = (df.sort_values(["model", "feature_set", "h", "weight_mode", "_hp_sort"],
                             kind="mergesort")
                .drop(columns="_hp_sort")
                .reset_index(drop=True))
    return df


def any_tree_clears_g1(df: pd.DataFrame, min_edge_pp: float) -> bool:
    return bool((df["g1_edge_pp"] >= min_edge_pp).any())


def _fold_counts_table(df: pd.DataFrame) -> list[str]:
    """Compact per-(feature_set, h) validation fold-count table. fold_counts depends
    only on feature_set+h (not model/hp), so one representative row per group suffices;
    this is where the fold-6 long-horizon label-seam reduction becomes visible."""
    max_fold = max((c["fold"] for fc in df["fold_counts"] for c in fc), default=0)
    header = ["feature_set", "h"] + [f"fold {i}" for i in range(1, max_fold + 1)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    first = df.drop_duplicates(subset=["feature_set", "h"]).sort_values(["feature_set", "h"])
    for _, r in first.iterrows():
        by_fold = {c["fold"]: c["n_val"] for c in r.fold_counts}
        cells = [str(by_fold.get(i, "")) for i in range(1, max_fold + 1)]
        lines.append(f"| {r.feature_set} | {int(r.h)} | " + " | ".join(cells) + " |")
    return lines


def write_validation_report(df: pd.DataFrame, path="reports/validation_folds.md") -> Path:
    out = Path(path)
    lines = ["# Validation-Fold Gate Report (held-out NOT touched)", "",
             "G5 decisive. G1/G4 are gates; G3 calibration is scored **out-of-sample** "
             "(anchored cross-fold; fold 1 = in-sample fallback, flagged in its own "
             "column). Per-(feature_set, h) fold counts are in the table below "
             "('Per-(feature_set, h) validation fold counts'), not per model/hp row "
             "(fold_counts depends only on feature_set+h); fold-6 long-h counts are "
             "reduced by the label-seam fix (visible, not silent). Read G1 through the "
             "drift lens: where the majority baseline is drift-weakened (see "
             "per-(fold,h) class balance in reports/baselines_report.md), a G1 pass "
             "leans harder on G4.", "",
             "**2026-07-14 leak-fix:** the in-sample fallback fold (fold 1) is "
             "EXCLUDED from the decisive G5 (expectancy, CI, 300-trade floor) and "
             "the G4 fold tally; it remains a flagged G3 diagnostic and OOS "
             "calibration-training data. G4 folds are the OOS folds only; a fold "
             "with <30 trades is uninformative and cannot count (30-floor "
             "harmonized from the regime clause). 'trades' and '+folds' are "
             "OOS-only. G4 needs >=5 informative positive folds.", "",
             "| model | feat | h | weight | hp | best p* | G1 pp | G3 | G3 in-sample folds | G5 verdict | mean net | CI low | OOS trades | +folds | inf | G4 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        insample = ",".join(str(f) for f in r.g3_insample_folds)
        lines.append(f"| {r.model} | {r.feature_set} | {int(r.h)} | {r.weight_mode} "
                     f"| {format_hp(r.hp)} | {r.best_p_star:.2f} "
                     f"| {r.g1_edge_pp:+.2f} | {'Y' if r.pass_g3 else 'N'} | {insample} "
                     f"| {r.g5_verdict} | {r.g5_mean_net:+.2e} | {r.g5_ci_low:+.2e} "
                     f"| {int(r.g5_n_trades)} | {int(r.n_positive_folds)} "
                     f"| {int(r.n_informative_folds)} | {'Y' if r.pass_g4_folds else 'N'} |")
    lines += ["", "## Per-(feature_set, h) validation fold counts", ""]
    lines += _fold_counts_table(df)
    out.write_text("\n".join(lines))
    return out
