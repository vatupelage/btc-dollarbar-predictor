"""make modeling — trees across grid×h×feature-set on validation folds.
Emits reports/validation_folds.md. ⏸ checkpoint 2 (tree G1) then ⏸ checkpoint 3
(full sign-off). Held-out is NOT touched."""
# Pin BLAS/OpenMP to 1 thread BEFORE numpy is imported (transitively via src.evaluate),
# so the thread-pool parallelism in run_trees gets clean N-way parallelism instead of
# N fit-threads each fanning out to 16 BLAS threads and oversubscribing the cores.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import yaml
from pathlib import Path
from src.config import load_params
from src.evaluate import run_trees, write_validation_report, any_tree_clears_g1, format_hp


def main():
    params = load_params()
    gates = yaml.safe_load(Path("config/gates.yaml").read_text())
    df = run_trees(params)
    csv_df = df.drop(columns=["fold_counts"]).copy()
    csv_df["hp"] = df["hp"].apply(format_hp)
    csv_df["g3_insample_folds"] = df["g3_insample_folds"].apply(
        lambda folds: ",".join(str(f) for f in folds))
    csv_df.to_csv("reports/validation_folds.csv", index=False)
    write_validation_report(df)
    min_edge = gates["G1_edge"]["min_edge_pp"]
    cleared = any_tree_clears_g1(df, min_edge)
    print(f"\n⏸ CHECKPOINT 2 — any tree clears G1 (>= {min_edge}pp)? {cleared}")
    if not cleared:
        print("No tree clears G1 on validation folds at any horizon/feature set.")
        print("STOP: the LSTM decision is the user's to make here (build step 3).")
    print("⏸ CHECKPOINT 3 — full validation-fold report at reports/validation_folds.md; "
          "await user sign-off before any held-out touch.")


if __name__ == "__main__":
    main()
