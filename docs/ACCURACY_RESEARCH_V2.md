# Accuracy Research V2

## Purpose

This phase is for college and academic research on improving cricket first-innings score prediction. It starts after the original T20, ODI and Test final historical holdouts were consumed.

The goal is to improve development metrics without invalidating the already-published final evidence. No result from this phase may be described as a new verified accuracy improvement until it is evaluated once on genuinely new, future matches under a separately locked split.

## Non-negotiable evidence boundary

The legacy final holdouts remain reporting-only evidence. They must not be used to rank models, choose features, tune hyperparameters, choose blend weights, repair a model, or make a fresh final-performance claim.

Fresh future evidence must come from a new source snapshot containing matches strictly after the legacy source boundary for that format:

- T20: after 2026-09-09.
- ODI: after 2026-09-09.
- Test: after 2026-08-30, using the source-profile boundary rather than reopening the old 2024-08-21 to 2026-08-27 final set.

## First challenger method

V2 begins with a small, auditable challenger family: deterministic convex blends of independently trained point models. The only allowed challenger weights are `0.25`, `0.50` and `0.75`. Selection uses development MAE, with RMSE and then lower challenger weight as fixed tie-breakers.

This is intentionally narrower than an unrestricted hyperparameter search. It reduces researcher degrees of freedom, is reproducible, and can test whether models with different error patterns provide useful complementary signal.

The helper implementation is in `src/cricket_predictor/modeling/challenger.py`.

## Development evidence rules

Point-model challenger selection may use only the pre-final training and tuning partitions. The existing calibration partitions stay reserved for interval calibration and diagnostics; they are not point-model selection sets. Same-date and future-history leakage remain prohibited.

Every V2 development report must state that it is development-only evidence. A lower tuning MAE is useful for deciding which candidate deserves future testing, but it is not a new final accuracy number.

## Promotion sequence

1. Build and compare challengers only on permitted development partitions.
2. Freeze the winning challenger specification before looking at new future labels for final selection.
3. Acquire and hash a new source snapshot containing genuinely later matches.
4. Lock chronological future development/calibration/final boundaries before label-driven decisions.
5. Open the new final holdout once.
6. Compare the frozen incumbent and frozen challenger on the exact same new final matches.
7. Promote only through a separate governed production decision if the preregistered improvement criteria are met.

## Existing frozen production artifacts

The public T20, ODI and Test artifacts released under `production-artifacts-2026-09-14-v1` remain unchanged during V2 research. This phase does not alter their model files, parameters, calibration, serving contracts or historical result records.

## Claim policy

Do not state a generic percentage accuracy unless a metric is explicitly defined and supported by the locked evaluation. Prefer MAE, RMSE, R², checkpoint metrics and interval coverage with their exact evaluation population.
