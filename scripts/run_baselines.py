"""make baselines — reference predictors on every fold×horizon; ⏸ checkpoint 1."""
from pathlib import Path
import numpy as np
from src.config import load_params
from src.dataset import load_panel, fold_frames
from src.baselines import run_all_baselines


def _class_pcts(y):
    y = np.asarray(y)
    n = len(y) or 1
    return 100 * (y == -1).mean(), 100 * (y == 0).mean(), 100 * (y == 1).mean()


def _class_distribution_rows(params):
    panel = load_panel(params)
    rows = []
    for h in params["horizon_bars"]:
        for fr in fold_frames(panel, params, h, "core"):
            td, tf, tu = _class_pcts(fr["train"]["y"])
            vd, vf, vu = _class_pcts(fr["val"]["y"])
            rows.append((h, fr["fold"], td, tf, tu, vd, vf, vu))
    return rows


def main():
    params = load_params()
    df = run_all_baselines(params)
    agg = (df.groupby(["baseline", "h"])
             .agg(acc_mean=("accuracy", "mean"),
                  g1_mean=("g1_edge_pp", "mean"),
                  n_val_min=("n_val", "min")).reset_index())

    lines = ["# Baseline Report (walk-forward validation folds)", "",
             "Diagnostics only. No baseline is expected to clear G1; this is the "
             "floor every ML model must beat (G1 = beat majority by >=3pp).", "",
             "| baseline | h | mean accuracy | mean G1 edge (pp) | min n_val |",
             "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {r.baseline} | {int(r.h)} | {r.acc_mean:.4f} | "
                     f"{r.g1_mean:+.3f} | {int(r.n_val_min):,} |")

    lines += ["", "## Reading these numbers (before they calcify)", "",
              "**Majority accuracy below 1/3 at h=8 is a real non-stationarity "
              "signal, not a bug.** The largest class in any sample is >=33.3% *in "
              "that sample*; the baseline is chosen on the TRAIN fold and scored on "
              "VAL, and the class mix drifts across time, so the train-period majority "
              "is not the val-period majority. Two consequences carried into the "
              "modeling checkpoints: (a) G1's +3pp bar sits over a drift-weakened "
              "baseline at those (h,fold), so a G1 pass there leans harder on the G4 "
              "regime-stability lens than the headline number suggests; (b) the drift "
              "itself is regime-dependent class balance -- exactly the non-stationarity "
              "G4 exists to probe. Per-(fold,h) class balance is tabulated below.", "",
              "**Momentum's large negative edge is mostly the dead-zone, not mean "
              "reversion.** Last-bar-sign momentum never predicts flat, so where the "
              "flat class dominates (h=1, ~70% flat) its accuracy is structurally "
              "capped at the +-1 share regardless of any directional information -- "
              "most of the -54.7pp at h=1 is the dead-zone penalizing a baseline that "
              "cannot abstain. The honest mean-reversion residue is the h=16 figure "
              "(-3.8pp, classes roughly balanced): real but mild. Do not read '15m is "
              "mean-reverting' into the short-horizon momentum numbers.", "",
              "## Per-(fold,h) class balance (train vs val)", "",
              "| h | fold | train -1/0/+1 % | val -1/0/+1 % |",
              "|---|---|---|---|"]
    for h, fold, td, tf, tu, vd, vf, vu in _class_distribution_rows(params):
        lines.append(f"| {h} | {fold} | {td:.0f}/{tf:.0f}/{tu:.0f} | "
                     f"{vd:.0f}/{vf:.0f}/{vu:.0f} |")

    Path("reports/baselines_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
