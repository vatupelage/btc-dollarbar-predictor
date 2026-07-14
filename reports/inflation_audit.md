# R5 Inflation Audit — cumulative deflation ledger

What a naive Wang-protocol replication would have **claimed** on this data, versus what survives each registered correction. Rows 0–F1 use binary drop-flat labels (theta=0.005) on the core feature set, RandomForest, and report the cherry-picked MAX accuracy a naive replicator would tout. F4 and the fold-1 row switch to the 3-class **economic** endpoint (G5, taker costs) and report configs passing the G5 verdict. Held-out is NOT touched (pre-held-out bars only).

| Row | Correction added (cumulative) | Endpoint | Headline claim |
|---|---|---|---|
| **0** | faithful Wang (chrono 80/20, binary, overlapping, **no costs**, accuracy) | accuracy | **56.6%** (majority 50.7%), h=1 |
| +F2 | train-only horizon selection | accuracy | 52.3% (h=16, chosen on train) |
| +F3 | chronological **purged** walk-forward CV (LSTM shuffled→chrono) | accuracy | 56.9% (h=1) |
| +F1 | purge+embargo+non-overlap+block-bootstrap | accuracy + honest significance | 56.9% — edge within noise vs majority (see G1) |
| +F4 | 3-class + **economic** θ + G5 (taker costs on) | G5 econ passes | **271** configs 'pass' G5 |
| **+fold-1 leak-fix** (calibration provenance; 2026-07-14) | exclude in-sample fallback fold from decisive G5/G4 | G5 econ passes | **32** pass verdict; **1** clean (CI>0); **0** pass ALL gates |

## Reading the ledger

The naive replication tops out at **~57% binary directional accuracy** (majority ~51%) — a ~6pp edge a careless write-up would sell as a working signal.

The instructive result is **where the inflation is and isn't**. The split-rigor corrections (F2 train-only horizon, F3 purged walk-forward CV, F1 embargo + block-bootstrap) do **not** strip that edge: accuracy stays ~52–57% through all of them (the F2 dip is a horizon-selection effect, not leakage). For tree models on this data, the inflation is therefore **not** primarily temporal-split leakage — the classic Wang critique does not bite here.

It comes from two other places:

1. **The endpoint.** A ~6pp directional-accuracy edge is worth **nothing** once trades are priced at 11 bps taker costs and judged economically (F4). Accuracy is not profitability — this is the decisive gap.
2. **The fold-1 calibration-provenance leak** — the sin the original F1–F4 never named — which inflated the *economic* result: **271** pass-verdict → **32** after the leak-fix → **1** clean (CI > 0) → **0** passing all gates.

Honest distance from Row 0 to the last row: a **real ~57%-accuracy signal that is worth $0 after taker costs**, plus a calibration artifact that briefly made it look otherwise. The lesson for the next project is aimed at the endpoint and the calibration provenance, not at split hygiene — which was already sound.
