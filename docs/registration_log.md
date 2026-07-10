# Registration Log

Chronological, append-only record of pre-registered research decisions and any
later amendments. Each entry is dated. The **commit that adds an entry is the
timestamp proof** that the decision predates the work it governs — cite these
in the final report's methods section. Amendments are added, never edited over.

---

## 2026-07-10 — Features & Labels pre-registration (`pre-registration-v1`)

Freezes the cost model, the verdict contract, and the features/labels/splits
parameters **before** any implementation planning or modeling.

**Artifacts frozen by this entry:**
- `config/costs.yaml` — most-conservative stack (taker both sides + slippage + pro-rata funding).
- `config/gates.yaml` — the five-gate verdict contract (G1–G5); G5 decisive.
- `config/params.yaml` — reconciled `volatility` / `labels` / `features` / `splits` blocks.
- `docs/superpowers/specs/2026-07-10-features-labels-design.md` — the design (D1–D10).

**Design summary (see spec for full text):** σ_robust = EWMA span 96 is the single
volatility definition; fixed-horizon 3-class labels {−1,0,+1} with a trained dead-zone;
economic θ primary (horizon-dependent, symmetric) with vol_scaled as a train-only,
non-persisted ablation; MFE/MAE path stats persisted for diagnostics + the triple-barrier
promotion gate (triple-barrier itself is gated, pre-parameterized, and built by re-scan —
not reconstructable from MFE/MAE aggregates); anchored expanding purged+embargoed
walk-forward; funding applied sign-aware in G5 expectancy.

**Decisions resolved in the spec-review exchange, recorded here for the registration history:**

1. **G5 CI-lower-bound floor = −0.00055** (= −`round_trip_fixed`/2), restored per the
   master registration — **not** 0.0. An authorship-time draft proposed 0.0 ("stricter is
   safer"); rejected on two grounds: (a) *principled* — gate values are frozen at
   registration and tightening-after-the-fact establishes that gates are editable, which
   this discipline forbids in both directions; (b) *practical* — a 0.0 floor demands ~t-stat 2
   on per-trade returns at 300 trades, which at 15m horizons with ~22bp thresholds would
   kill nearly any real-but-modest edge indistinguishably from a true null, collapsing the
   intended three-way outcome space (clear pass / positive-but-uncertain / clear kill) into
   near-always-kill. The floor's job is to separate "point-positive, CI slightly straddling
   zero → proceed with more data" from "CI deeply negative → kill." G5 also keeps the
   point-estimate `net_expectancy > 0` requirement and the ≥300-trade minimum
   (below which the verdict is `insufficient_evidence`, not pass and not fail-for-tweaking).

2. **Walk-forward tiling: 7-segment (seed + 6 equal validation blocks), K = 6.** This is a
   **logged deviation from the registered 8 folds.** Reason: 6 keeps each validation block
   ≈289 days (`val_block_bars = 27755`), preserving enough ±1-class events per fold for the
   ≥300-trade G5 floor and stable per-fold expectancy CIs; 8 would thin per-fold counts.
   The tiling is fully determined by two already-registered facts (data start,
   `heldout.start_ms = 1752696900000`), so it introduces zero researcher DoF. `splits.py`
   emits the literal per-fold boundary timestamps to `reports/fold_boundaries.md` at build
   time; the boundary-audit test asserts against those literals (same immutability pattern as
   the held-out boundary). G4's stability threshold is set to match: ≥5 of 6 folds positive.

**Prior registered fact referenced above (from Phase 0-1, commit 056c3a1):** the immutable
held-out boundary `heldout.start_ms = 1752696900000` (2025-07-16T20:15:00Z).
