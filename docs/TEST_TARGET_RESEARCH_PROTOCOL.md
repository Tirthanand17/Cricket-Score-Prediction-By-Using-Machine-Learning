# Test Target Research Protocol

## Purpose

This phase inspects only the already-locked **train, tuning, and calibration** Test matches to decide what a defensible Test-innings score target should be. The final holdout remains closed and may not influence target selection, feature design, model family selection, calibration, or checkpoints.

## Frozen source and split

- Dataset: Cricsheet Test JSON archive.
- Source SHA-256 and chronological split are defined by `config/cricsheet_test_snapshot_lock.json` and `config/test_split_lock.json`.
- Final holdout begins on the locked date in `config/test_split_lock.json` and must not be materialized into this analysis.
- Same-start-date grouping is preserved.

## Questions this phase is allowed to answer

1. How often first innings end by declaration, all-out, forfeiture, or another terminal condition?
2. What are the distributions of observed first-innings terminal scores and legal-ball lengths?
3. How many eligible first innings reach candidate checkpoints at 20, 40, 60, 80, and 100 overs?
4. How do declaration/end-state frequencies vary across innings numbers?
5. Is a first-innings terminal-score model practical without day/session metadata, and what declaration-aware policy is required?

## Explicitly prohibited in this phase

- Reading final-holdout innings totals, declarations, delivery targets, or predictions.
- Training or tuning a score model.
- Choosing thresholds after looking at final-holdout performance.
- Making a generic accuracy claim.
- Treating Test cricket as a fixed-length ODI/T20 innings.

## Candidate target policy to evaluate

The primary candidate is **observed terminal first-innings runs** at fixed in-innings legal-ball checkpoints. The terminal score is the official innings total whether the innings ends all-out, by declaration, forfeiture, or another match-ending condition. Declaration status must remain an explicit end-state variable in research and reporting because declared innings are strategically terminated rather than naturally exhausted.

The target is not considered locked until the real pre-final profile is reviewed and a separate machine-readable design lock is committed. Until then, `model_training_allowed` remains false.
