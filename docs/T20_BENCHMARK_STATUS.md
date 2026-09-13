# T20 Historical Benchmark Status

Last updated: 2026-09-13

## Scope

This document records model-selection evidence from archived historical T20 matches only. It is a research decision log, not a claim about future-match certainty.

The final chronological holdout remains unopened. No model may be selected, tuned, or redesigned from final-test results.

## Dataset and split

The completed Cricsheet benchmark normalized:

- 5,700 matches
- 11,412 innings
- 1,289,472 deliveries
- 628,892 first-innings feature rows

Chronological split used for current research:

- training: 3,100 matches, ending 2024-05-09
- tuning: 655 matches, ending 2025-01-23
- calibration: 485 matches, ending 2025-08-02
- hidden final test: 1,142 matches

The hidden test has not been exposed.

## Feature ablation

The simple state feature set beat both the historical-prior and full-engineered sets on the chronological tuning partition.

| Feature set | Overall MAE | Within ±20 | 6-over MAE | 6-over within ±20 | 10-over MAE | 15-over MAE | 18-over MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| state only | 17.44 | 68.41% | 21.90 | 53.89% | 15.86 | 9.54 | 5.43 |
| state + history | 19.06 | 63.58% | 23.26 | 49.47% | 19.07 | 12.68 | 8.57 |
| full engineered | 19.20 | 63.26% | 23.37 | 49.31% | 18.74 | 13.09 | 8.57 |

Decision: do not promote the existing generic team/venue historical priors merely because they add more information. They materially worsened the tuning benchmark.

## Focused Extra Trees candidates

A separate tuning-only comparison tested global and stage-specific Extra Trees regressors using state features and live derived features.

Ranking by both overall MAE and within-±20 accuracy:

1. `global_state_plus_live_extra_trees`
2. `stage_state_plus_live_extra_trees`
3. `stage_state_extra_trees`
4. `global_state_extra_trees`

Key results:

| Candidate | Overall MAE | Within ±20 | 6-over MAE | 6-over within ±20 | 10-over MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| global state + live | 18.51 | 66.56% | 23.07 | 53.74% | 16.47 |
| stage state + live | 18.51 | 66.54% | 23.20 | 53.13% | 16.42 |
| stage state | 18.55 | 66.47% | 23.57 | 52.98% | 16.54 |
| global state | 18.58 | 66.35% | 23.41 | 52.21% | 16.57 |

Decision: stage-specific Extra Trees did not provide a meaningful improvement and were slightly worse at the 6-over checkpoint. Do not promote stage specialists from this experiment.

## Current ensemble calibration benchmark

The existing point ensemble, after tuning and calibration, achieved on the calibration partition:

- overall MAE: 16.27
- within ±20 runs: 70.48%
- after 6 overs: MAE 19.38, within ±20 60.41%
- after 10 overs: MAE 15.20, within ±20 71.13%
- after 15 overs: MAE 10.41, within ±20 88.30%
- after 18 overs: MAE 5.89, within ±20 99.10%
- powerplay overall within ±20: 47.85%
- middle-over within ±20: 72.60%
- death-over within ±20: 96.67%

The calibrated 90% interval achieved approximately 90.00% empirical coverage on the calibration partition, with a mean width of about 73.37 runs. This is interval coverage, not 90% exact-score accuracy.

The tuned point blend placed essentially all weight on Extra Trees, except powerplay where it used 90% Extra Trees and 10% XGBoost.

## Current bottleneck

The main unresolved error is early-innings prediction. Late innings are already substantially more predictable because much of the final score has already been observed.

Improving the 6-over and powerplay metrics has higher research value than optimizing 18-over metrics further.

## Active experiment: leakage-safe player priors

The next candidate adds earlier-date-only statistics for the current batter, non-striker, and bowler:

- prior batter strike rate
- prior batter boundary rate
- batter historical experience
- non-striker equivalents
- prior bowler economy
- prior bowler dot-ball rate
- prior bowler wicket rate
- bowler historical experience

Same-day matches are excluded from each date's prior, and future matches cannot influence earlier rows. The player features are opt-in research features and are not part of the production serving contract.

## Promotion gates

A research candidate may replace the current feature/model choice only when it satisfies all of the following on chronological tuning/calibration data:

1. no leakage or serving-parity violation;
2. lower overall MAE or a clearly justified trade-off;
3. meaningful improvement at 6 and/or 10 overs;
4. no material degradation at 15 or 18 overs;
5. stable behavior across phases rather than improvement from only one narrow subset;
6. reproducible run with tests/lint passing.

Only after the architecture and hyperparameters are frozen should the 1,142-match final holdout be exposed once for the final historical evaluation.

## Accuracy target

The aspirational target remains at least 90% of archived holdout forecasts within a predefined run band, but no 90% overall claim is currently supported. The metric definition must not be changed after final-test results are observed.
