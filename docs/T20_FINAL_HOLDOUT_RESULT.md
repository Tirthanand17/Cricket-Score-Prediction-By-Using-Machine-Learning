# T20 Final Historical Holdout Result

## Status

The preregistered final chronological T20 holdout has been opened exactly once for model evaluation. Model selection is permanently closed for this 1,142-match benchmark.

This is an archived historical research result. It is not a claim of certainty for future matches, and the tolerance/coverage metrics below must not be described as generic "accuracy".

## Provenance

- Evaluation workflow run: `34806102601`
- Final result artifact: `t20-final-holdout-34806102601` (`10333128927`)
- Final artifact SHA-256: `993247becc28fc8513471701ba17b61b75214dd0472e3784a2f3820aad31958c`
- Frozen model: `t20-player-live-frozen-20260914T041655Z`
- Frozen source archive SHA-256: `966b20e62138fe38e2112935080e29f6c48db3bb5fc15dc6c51cea61079c9391`
- Prediction file SHA-256: `ea15dc21cf7d3ab4ff70e95ae20c69bf248d3364e599b7e63954f060742447b3`
- Holdout dates: 2025-08-03 through 2026-09-09
- Holdout matches: 1,142
- Holdout feature rows: 133,011
- Final walk-forward player-serving parity: passed, maximum absolute feature delta `0.0`

An earlier workflow run (`34805854513`) failed before artifact download, dataset construction, or holdout prediction because the artifact-metadata output directory had not been created. The operational retry changed only that filesystem setup and did not change the frozen model, dataset, metric definitions, or targets.

## Overall point prediction

| Metric | Final historical holdout |
| --- | ---: |
| MAE | 16.7435 runs |
| RMSE | 24.0310 runs |
| R² | 0.74195 |
| Median absolute error | 11.3889 runs |
| P90 absolute error | 38.7289 runs |
| P95 absolute error | 50.7489 runs |
| Within ±5 runs | 26.60% |
| Within ±10 runs | 45.74% |
| Within ±15 runs | 59.70% |
| Within ±20 runs | 70.01% |
| Within ±25 runs | 77.69% |
| Within ±30 runs | 83.33% |

The model therefore did **not** demonstrate a generic 90% point-prediction result on the independent final holdout.

## Fixed innings checkpoints

| Checkpoint | MAE | Within ±20 | Within ±30 |
| --- | ---: | ---: | ---: |
| After 6 overs | 21.2515 | 55.78% | 76.18% |
| After 10 overs | 15.9480 | 70.56% | 86.91% |
| After 15 overs | 10.1214 | 88.91% | 98.27% |
| After 18 overs | 5.7484 | 99.34% | 100.00% |

The early innings remain the hardest portion. Accuracy improves substantially as more of the innings becomes observed, which is expected and is why checkpoint-specific reporting is required.

## Prediction intervals

| Nominal interval | Final coverage | Mean width |
| --- | ---: | ---: |
| 50% | 47.66% | 25.24 runs |
| 80% | 78.51% | 49.48 runs |
| 90% | 88.28% | 65.74 runs |

The preregistered 90% interval acceptance range was 88%–92%, so the independent 90% interval coverage **passed** at 88.28%. This is interval coverage, not 88.28% exact-score accuracy.

## Preregistered target results

| Target | Required | Observed | Result |
| --- | ---: | ---: | --- |
| After 10 overs within ±30 runs | ≥90% | 86.91% | Missed |
| After 15 overs within ±20 runs | ≥90% | 88.91% | Missed |
| After 18 overs within ±20 runs | ≥90% | 99.34% | Passed |
| Nominal 90% interval coverage | 88%–92% | 88.28% | Passed |

Two point-prediction checkpoint targets therefore missed on the independent final period, while the late-innings target and interval-calibration target passed.

## Calibration versus final holdout

Before the holdout was opened, calibration MAE was 15.5448 and overall within-±20 was 71.74%. On the independent final holdout, MAE was 16.7435 and within-±20 was 70.01%. The largest weakening was in the early innings: 6-over MAE moved from 19.3244 on calibration to 21.2515 on the final period, while the 15- and 18-over errors remained comparatively stable/strong.

This comparison is diagnostic only. The final holdout must not be used to retune this candidate or select a replacement model.

## Governance after holdout exposure

No further model or feature selection may use these 1,142 matches as a clean holdout. Any future T20 model version that is developed after seeing these results must use a new, later chronological holdout and a new preregistered evaluation protocol. The current final result should remain immutable historical evidence for `t20-player-live-extra-trees-v2-asof`.
