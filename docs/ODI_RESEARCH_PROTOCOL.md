# ODI Historical Score Research Protocol

## Scope

This is a separate ODI research line. It does not modify the frozen T20 v2 benchmark or reuse the exposed 1,142-match T20 holdout for model selection.

The first ODI model will study **first-innings final-score forecasting on archived matches only**. The initial research question is how forecast error changes as an ODI innings progresses. This phase is not a future-match prediction product and does not support a generic percentage-accuracy claim.

## Source and immutable snapshot

- Source: official Cricsheet ODI JSON archive (`odis_json.zip`).
- Every research snapshot must record the archive SHA-256 in `source_manifest.json`.
- After the first accepted profiling run, the observed source digest is committed to an ODI snapshot lock and later workflows must fail closed if the archive bytes drift.
- Raw source snapshots are immutable; normalized Parquet tables are derived artifacts.

## Phase 0: label-blind metadata profile

Before any score-model fitting, only `matches.parquet` metadata is used to establish the chronological partition. Final innings scores and delivery-level target values must not be used to choose split boundaries.

The proposed whole-match partition is:

- train: 65%
- tuning: 15%
- calibration: 10%
- final historical holdout: 10%

Boundaries are selected chronologically and grouped by match date, so matches on the same date cannot be split across adjacent partitions. Exact dates and counts are locked only after the immutable source snapshot is profiled.

## Initial modeling scope

- Format: ODI only.
- Innings: first innings only.
- Target: final first-innings runs, modeled as a continuous value.
- Rain/reduced-overs matches: retain when metadata is valid; use the match-specific scheduled innings length rather than assuming 300 legal balls.
- Super overs: exclude from the initial first-innings training target.
- Declared/forfeited innings: exclude from the initial score target if present.
- Training/serving historical context: strict-before-date only; same-day and future history must be excluded.

## Fixed reporting checkpoints

Historical evaluation will report one forecast per eligible match at these legal-ball checkpoints:

- 10 overs
- 20 overs
- 30 overs
- 40 overs
- 45 overs

Checkpoint reporting is required to avoid inflating performance by averaging many near-complete innings states.

## Metrics

Point forecasts:

- MAE (primary)
- RMSE
- R²
- median absolute error
- p90 and p95 absolute error
- within ±10, ±15, ±20, ±25, ±30, ±40 and ±50 runs

Uncertainty forecasts:

- 50%, 80% and 90% empirical interval coverage
- mean and median interval width

Every tolerance result must name both the tolerance and the innings checkpoint. Interval coverage must be described as coverage, not accuracy.

## Holdout governance

The final ODI holdout remains closed during source profiling, feature development, model selection and calibration. Before it is opened, the selected candidate, data digest, feature contract, dependency environment, metrics and acceptance targets must be preregistered and reproducibility-checked.

After final ODI holdout exposure, that set cannot be reused as a clean selection set for the same benchmark. A later ODI model generation requires a new later chronological evaluation protocol.
