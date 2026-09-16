# T20 Chase Candidate Freeze — 2026-09-16

## Scope

This document freezes the T20 second-innings terminal-score candidate before the one-time chronological final-holdout evaluation. No final-holdout result was used to choose the feature contract, model family, ensemble weights, calibration method, or acceptance gates below.

The prediction target is the terminal second-innings total for standard-target T20/IT20 chases. Super overs, forfeits, incomplete/censored innings, and revised-target/DLS cases are excluded from this first production candidate.

## Frozen candidate

- Feature contract: `T20_CHASE_NUMERIC_FEATURES` in `src/cricket_predictor/features/t20_chase.py`.
- Point family: XGBoost + ExtraTrees + HistGradientBoosting.
- Point combination: stage-specific ensemble weights tuned only on the tuning partition.
- Uncertainty: XGBoost quantile models at 5/10/25/50/75/90/95 percentiles with split-conformal calibration.
- Recency weighting half-life: 730 days.
- Ensemble search step: 0.05.
- Codespaces evaluation profile: memory-bounded `codespace` profile. This profile is the candidate being evaluated and must not be changed after the final holdout is exposed.
- Chronological final holdout: still locked at the time of this freeze.

## Selection and calibration evidence

Historical feature set: 5,138 matches and 522,790 state rows.

Tuning: MAE 11.449, RMSE 18.578, within 10 runs 0.630, within 20 runs 0.814.

Calibration: MAE 11.926, RMSE 18.841, within 10 runs 0.613, within 20 runs 0.797. Relative to tuning, MAE changed by +4.165% and RMSE by +1.414%, which is sufficiently stable to justify one final untouched evaluation.

Calibration fixed checkpoints:

- 6 overs: MAE 13.231, RMSE 20.190, within 20 runs 0.771.
- 10 overs: MAE 10.911, RMSE 16.409, within 20 runs 0.810.
- 15 overs: MAE 7.037, RMSE 9.931, within 20 runs 0.927.
- 18 overs: MAE 4.186, RMSE 5.573, within 20 runs 0.996.

The earliest states are naturally less certain; fixed-checkpoint accuracy improves monotonically as more of the chase is observed. The calibrated 90% interval coverage is 0.957 with mean width 76.958 runs, so uncertainty is conservative rather than under-covering.

## Pre-declared final-holdout acceptance gates

The candidate may advance to artifact creation and live second-innings integration only if the untouched final test satisfies all of the following:

1. Overall MAE <= 14.0 runs.
2. Overall RMSE <= 22.0 runs.
3. Within-20-runs rate >= 0.75.
4. 90% interval coverage between 0.88 and 0.98.
5. Fixed-checkpoint MAE <= 16 at 6 overs, <= 14 at 10 overs, <= 10 at 15 overs, and <= 7 at 18 overs, for checkpoints present in the test set.
6. No evidence of a data-integrity or leakage failure during the final run.

If any gate fails, the candidate is rejected for production. Any redesign after seeing the holdout must be treated as a new research generation and must not reuse that holdout as an untouched test set.
