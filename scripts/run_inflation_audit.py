"""R5 inflation-audit ledger. Reconstructs the cumulative deflation from a naive
Wang replication (Row 0) through each registered correction to the honest verdict,
with the fold-1 calibration-provenance leak as its own labeled row. Held-out is
NEVER touched: all computation is restricted to pre-held-out (developable) bars."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from src.config import load_params
from src.dataset import load_panel
from src.inflation_audit import row0_chrono_8020, row_purged_cv, economic_rows

F4_PASSES_CONTAMINATED = 271   # documented in-session from the pre-fix grid run
                               # (overwritten by the honest re-run; recorded here)


def main():
    params = load_params()
    panel = load_panel(params)
    hs = params["heldout"]["start_ms"]
    pre = panel[panel["open_time"] < hs].reset_index(drop=True)   # keep held-out SEALED

    print("Row 0 (faithful Wang: 80/20, binary, no cost, accuracy) ...", flush=True)
    r0 = row0_chrono_8020(pre, params)
    print("+F2 (train-only horizon selection) ...", flush=True)
    f2 = row_purged_cv(pre, params, train_only_horizon=True)
    print("+F3/+F1 (chronological purged CV; nonoverlap+bootstrap = significance) ...", flush=True)
    f31 = row_purged_cv(pre, params, train_only_horizon=False)
    econ = economic_rows("reports/validation_folds.csv", F4_PASSES_CONTAMINATED)

    lines = [
        "# R5 Inflation Audit — cumulative deflation ledger",
        "",
        "What a naive Wang-protocol replication would have **claimed** on this data, "
        "versus what survives each registered correction. Rows 0–F1 use binary "
        "drop-flat labels (theta=0.005) on the core feature set, RandomForest, and "
        "report the cherry-picked MAX accuracy a naive replicator would tout. F4 and "
        "the fold-1 row switch to the 3-class **economic** endpoint (G5, taker costs) "
        "and report configs passing the G5 verdict. Held-out is NOT touched (pre-"
        "held-out bars only).",
        "",
        "| Row | Correction added (cumulative) | Endpoint | Headline claim |",
        "|---|---|---|---|",
        f"| **0** | faithful Wang (chrono 80/20, binary, overlapping, **no costs**, accuracy) | accuracy | **{r0['acc']*100:.1f}%** (majority {r0['maj']*100:.1f}%), h={r0['h']} |",
        f"| +F2 | train-only horizon selection | accuracy | {f2['acc']*100:.1f}% (h={f2['h']}, chosen on train) |",
        f"| +F3 | chronological **purged** walk-forward CV (LSTM shuffled→chrono) | accuracy | {f31['acc']*100:.1f}% (h={f31['h']}) |",
        f"| +F1 | purge+embargo+non-overlap+block-bootstrap | accuracy + honest significance | {f31['acc']*100:.1f}% — edge within noise vs majority (see G1 in validation report) |",
        f"| +F4 | 3-class + **economic** θ + G5 (taker costs on) | G5 econ passes | **{econ['f4_passes']}** configs 'pass' G5 |",
        f"| **+fold-1 leak-fix** (calibration provenance; 2026-07-14) | exclude in-sample fallback fold from decisive G5/G4 | G5 econ passes | **{econ['foldfix_passes']}** pass verdict; **{econ['foldfix_clean']}** clean (CI>0); **{econ['honest_allgates']}** pass ALL gates |",
        "",
        "## Reading the ledger",
        "",
        f"The naive replication tops out at **~{r0['acc']*100:.0f}% binary directional "
        f"accuracy** (majority ~{r0['maj']*100:.0f}%) — a headline a careless write-up "
        "would sell as a working signal.",
        "",
        "The instructive result is **where the inflation is and isn't**. The "
        "split-rigor corrections (F2 train-only horizon, F3 purged walk-forward CV, "
        "F1 embargo + block-bootstrap) do NOT strip that edge: accuracy stays "
        "~52–57% through all of them (the F2 dip is a horizon-selection effect, not "
        "leakage). For tree models on this data the inflation is therefore NOT "
        "primarily temporal-split leakage — the classic Wang critique does not bite "
        "here. It comes from two other places:",
        "",
        "1. **The endpoint** — a ~6pp directional-accuracy edge is worth nothing once "
        "trades are priced at 11 bps taker costs and judged economically (F4). "
        "Accuracy is not profitability.",
        f"2. **The fold-1 calibration-provenance leak** — the sin the original F1–F4 "
        f"never named — inflated the economic result: {econ['f4_passes']} pass-verdict "
        f"→ {econ['foldfix_passes']} after the leak-fix → {econ['foldfix_clean']} clean "
        f"(CI>0) → {econ['honest_allgates']} passing all gates.",
        "",
        "Honest distance from Row 0 to the last row: a real ~57%-accuracy signal that "
        "is worth $0 after taker costs, plus a calibration artifact that briefly made "
        "it look otherwise.",
    ]
    out = Path("reports/inflation_audit.md")
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
