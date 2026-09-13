# T20 Historical Benchmark Status

Last updated: 2026-09-13

## Scope

This document records model-selection evidence from archived historical T20 matches only. It is a research decision log, not a claim about future-match certainty.

The project is intended for educational and sports-analytics use. Historical model metrics must not be presented as guarantees or as a basis for wagering decisions.

The final chronological holdout remains unopened. No model may be selected, tuned, or redesigned from final-test results.

## Dataset and split

The completed Cricsheet benchmark normalized:

- 5,700 matches
- 11,412 innings
- 1,289,472 deliveries
- approximately 628,892 first-innings feature rows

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

## Stage-specialist experiment

A separate tuning-only comparison tested global and stage-specific Extra Trees regressors using state features and live derived features.

| Candidate | Overall MAE | Within ±20 | 6-over MAE | 6-over within ±20 | 10-over MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| global state + live | 18.51 | 66.56% | 23.07 | 53.74% | 16.47 |
| stage state + live | 18.51 | 66.54% | 23.20 | 53.13% | 16.42 |
| stage state | 18.55 | 66.47% | 23.57 | 52.98% | 16.54 |
| global state | 18.58 | 66.35% | 23.41 | 52.21% | 16.57 |

Decision: stage-specific Extra Trees did not provide a meaningful improvement and were slightly worse at the 6-over checkpoint. Do not promote stage specialists from this experiment.

## Previous ensemble calibration benchmark

The earlier calibrated point ensemble achieved on the calibration partition:

- overall MAE: approximately 16.27
- within ±20 runs: approximately 70.48%
- after 6 overs: MAE 19.38, within ±20 60.41%
- after 10 overs: MAE 15.20, within ±20 71.13%
- after 15 overs: MAE 10.41, within ±20 88.30%
- after 18 overs: MAE 5.89, within ±20 99.10%
- powerplay overall within ±20: 47.85%
- middle-over within ±20: 72.60%
- death-over within ±20: 96.67%

The calibrated 90% interval achieved approximately 90.00% empirical coverage on that calibration partition, with a mean width of about 73.37 runs. This is interval coverage, not 90% point-prediction accuracy.

## Leakage-safe player-prior experiment

The player-prior candidate adds earlier-date-only statistics for the current batter, non-striker, and bowler:

- prior batter strike rate
- prior batter boundary rate
- batter historical experience
- non-striker equivalents
- prior bowler economy
- prior bowler dot-ball rate
- prior bowler wicket rate
- bowler historical experience

Same-day matches are excluded from each date's prior, and future matches cannot influence earlier rows. Dedicated leakage tests cover this behavior.

On the chronological tuning partition, the global state + player Extra Trees candidate materially beat the earlier non-player Extra Trees candidates. A final tuning-only comparison then tested player priors with and without the deterministic live-derived feature set.

| Frozen-choice candidate | Overall MAE | Within ±20 | 6-over MAE | 6-over within ±20 | 10-over MAE | 15-over MAE | 18-over MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| state + player | 16.29 | 70.87% | 21.12 | 54.96% | 15.78 | 9.62 | 5.45 |
| state + live + player | 16.29 | 70.87% | 20.86 | 56.03% | 15.64 | 9.65 | 5.53 |

The two variants are essentially tied overall. `state + live + player` was frozen before calibration because it improved the main unresolved early-innings checkpoints without a material overall or late-innings penalty, and its live-derived inputs are deterministic transforms of already-known score state.

## Frozen player-live calibration result

The frozen `player_live` candidate was evaluated once on the later 485-match calibration period without opening the final test set.

| Metric | Calibration result |
| --- | ---: |
| Overall MAE | 15.55 |
| Overall within ±20 | 71.83% |
| Overall within ±30 | 85.37% |
| 6-over MAE | 18.88 |
| 6-over within ±20 | 60.41% |
| 10-over MAE | 14.41 |
| 10-over within ±20 | 73.81% |
| 15-over MAE | 10.14 |
| 15-over within ±20 | 88.94% |
| 18-over MAE | 5.89 |
| 18-over within ±20 | 98.65% |
| Powerplay MAE | 23.78 |
| Powerplay within ±20 | 50.61% |
| Middle-over MAE | 14.58 |
| Middle-over within ±20 | 73.56% |
| Death-over MAE | 6.45 |
| Death-over within ±20 | 96.90% |

Decision: accept `state + live + leakage-safe player priors` as the leading historical research candidate. It improved the calibration-period overall MAE and ±20 rate relative to the earlier ensemble baseline, with especially useful improvement around 10 overs. It does **not** support a 90% overall point-accuracy claim.

## Current bottleneck

The main unresolved error remains the powerplay and early innings. At 6 overs, only about 60% of calibration forecasts are within ±20 runs. This reflects both model limitations and genuine uncertainty because most of the innings has not yet happened.

Late-innings metrics must not be used to imply that the model has comparable accuracy early in the innings.

## Reproducibility gate before final test

Each benchmark run currently creates an immutable Cricsheet snapshot inside that run, but the upstream download archive can be revised over time. Before the final test is opened, the project must freeze the exact research data snapshot across runs by recording and enforcing its archive SHA-256 and retaining the corresponding source artifact in a reproducible location.

The downloader now rejects invalid/non-ZIP responses, retries transient failures, and tests the retry behavior. This prevents HTML/challenge pages from silently becoming research inputs.

## Serving-parity gate before promotion

The accepted research candidate is **not yet a production-serving candidate**. The current API request/context store does not carry the current batter, non-striker, and bowler identifiers required by the player-prior model.

Before any serving-model switch, the project must have:

1. a documented player-context snapshot/update policy;
2. player identifiers in the prediction contract where the feature is used;
3. deterministic serving transforms matching training transforms;
4. cold-start behavior for unseen/missing player IDs;
5. training-serving parity tests;
6. model-artifact metadata that declares the exact feature contract.

Until these are complete, the existing serving behavior should remain unchanged.

## Promotion gates

A research candidate may replace the current feature/model choice only when it satisfies all of the following on chronological tuning/calibration data:

1. no leakage or serving-parity violation;
2. lower overall MAE or a clearly justified trade-off;
3. meaningful improvement at 6 and/or 10 overs;
4. no material degradation at 15 or 18 overs;
5. stable behavior across phases rather than improvement from only one narrow subset;
6. reproducible run with tests/lint passing;
7. exact dataset snapshot pinned before final-test exposure.

Only after the data snapshot, feature contract, architecture, and hyperparameters are frozen should the 1,142-match final holdout be exposed once for the final historical evaluation.

## Accuracy target

The aspirational target remains at least 90% of archived holdout forecasts within a predefined run band, but no 90% overall claim is currently supported. The metric definition must not be changed after final-test results are observed.
