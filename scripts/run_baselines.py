"""make baselines — reference predictors on every fold×horizon; ⏸ checkpoint 1."""
from pathlib import Path
from src.config import load_params
from src.baselines import run_all_baselines


def main():
    params = load_params()
    df = run_all_baselines(params)
    agg = (df.groupby(["baseline", "h"])
             .agg(acc_mean=("accuracy", "mean"),
                  g1_mean=("g1_edge_pp", "mean"),
                  n_val_min=("n_val", "min")).reset_index())
    out = Path("reports/baselines_report.md")
    lines = ["# Baseline Report (walk-forward validation folds)", "",
             "Diagnostics only. No baseline is expected to clear G1; this is the "
             "floor every ML model must beat.", "",
             "| baseline | h | mean accuracy | mean G1 edge (pp) | min n_val |",
             "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {r.baseline} | {int(r.h)} | {r.acc_mean:.4f} | "
                     f"{r.g1_mean:+.3f} | {int(r.n_val_min):,} |")
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
