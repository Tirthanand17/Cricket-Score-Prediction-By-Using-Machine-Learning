# ODI Historical Final Evaluation

## Status

The preregistered one-shot ODI first-innings historical final evaluation completed successfully.
The predeclared final gate passed. The final holdout is now **consumed** and must not be reused
as fresh model-selection or final-validation evidence.

This document describes historical research performance only. It does not make a generic
"accuracy" claim and does not establish future-match certainty.

## Evidence identity

- Workflow run: `34811582488`
- Workflow head SHA: `8a7dbc6396858d0ac3503ef66478b330b87c48ed`
- Evidence artifact: `odi-final-holdout-34811582488`
- Artifact ID: `10334164800`
- Artifact SHA-256 digest:
  `9a7939011d3555578277d5363cd4e38eaa86b84d76cbf2f6e4674df8164a6128`
- Locked Cricsheet ODI archive SHA-256:
  `28350ee04a2ee710f959de939eb2240f737e684a2f7f93e00f3c2be26e4f415e`

## Frozen design

The model and evaluation rules were fixed before the final holdout was opened:

- first-innings ODI final-score regression;
- Extra Trees point model;
- 31 numeric features (`baseline_plus_player_priors`);
- player history restricted to strictly earlier dates;
- no same-date or future player history;
- train + tuning used for the final point-model fit;
- deterministic over-end training sample (`stride_balls = 6`);
- 1095-day time-decay half-life;
- checkpoint-specific 50%, 80%, and 90% split-conformal intervals fixed from the earlier
  calibration-fit partition;
- fixed checkpoints after 10, 20, 30, 40, and 45 overs.

No point-model hyperparameters, feature contract, or conformal corrections were changed during
final evaluation.

## Final holdout

The locked source holdout contained 317 ODI matches from 2024-12-10 through 2026-09-09.
After the same eligibility rules used by the research feature pipeline, 279 matches supplied at
least one final-evaluation state and the final feature table contained 79,643 delivery states.

Historical context inside the final period was sequential: a match could use information from
strictly earlier dates, including earlier dates within the holdout period, but never same-date or
future information. The model itself was not retrained inside the holdout.

## Primary point result

The preregistered primary point metric was the unweighted mean MAE across the five fixed
checkpoints.

| Metric | Final result |
| --- | ---: |
| Mean fixed-checkpoint MAE | **26.2908 runs** |
| Overall delivery-state MAE | 30.7765 runs |
| Overall RMSE | 42.2682 runs |
| Overall R² | 0.5843 |
| Overall median absolute error | 21.6370 runs |
| Overall within ±20 runs | 47.21% |
| Overall within ±30 runs | 61.27% |
| Overall p90 absolute error | 71.8339 runs |
| Overall p95 absolute error | 89.4917 runs |

The all-delivery-state metrics are secondary because they give many observations to each innings.
The fixed-checkpoint results provide the clearer match-level comparison.

## Fixed-checkpoint point performance

| Checkpoint | Matches | MAE | RMSE | R² | Within ±20 | Within ±30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 overs | 279 | 43.5548 | 55.8467 | 0.3295 | 30.11% | 46.24% |
| 20 overs | 279 | 34.9915 | 44.3160 | 0.5778 | 37.99% | 51.25% |
| 30 overs | 273 | 25.0741 | 32.0412 | 0.7610 | 46.89% | 65.93% |
| 40 overs | 254 | 17.0181 | 21.3367 | 0.8754 | 67.72% | 82.28% |
| 45 overs | 237 | 10.8156 | 13.4482 | 0.9458 | 86.50% | 96.20% |

As expected for a remaining-runs prediction problem, uncertainty falls substantially as the
innings progresses. Early-innings forecasts should therefore be interpreted much more cautiously
than late-innings forecasts.

## Interval performance

The frozen conformal intervals produced the following macro results across the five checkpoints:

| Nominal interval | Macro historical coverage | Macro mean width |
| --- | ---: | ---: |
| 50% | 50.51% | 45.27 runs |
| 80% | 81.17% | 91.37 runs |
| 90% | **92.37%** | 126.40 runs |

The 90% interval coverage by checkpoint was:

| Checkpoint | 90% historical coverage |
| --- | ---: |
| 10 overs | 94.98% |
| 20 overs | 93.55% |
| 30 overs | 93.77% |
| 40 overs | 90.94% |
| 45 overs | 88.61% |

These are empirical historical coverage measurements. A "90% interval" is not the same as saying
the point prediction is 90% accurate.

## Predeclared final gate

All rules fixed before opening the holdout passed:

- mean fixed-checkpoint MAE ≤ 30 runs: **passed** (`26.2908`);
- every checkpoint MAE ≤ 1.25× its calibration-check MAE: **passed**;
- macro 90% interval coverage between 85% and 96%: **passed** (`92.37%`);
- 90% coverage at every checkpoint between 80% and 99%: **passed**;
- interval nesting: **passed**.

The result should therefore be described as **"the preregistered historical ODI final gate
passed"**, not as a generic percentage-accuracy claim.

## Governance after this result

The final holdout has now been marked opened, prediction-generated, and consumed in
`config/odi_split_lock.json`. It must not be reused as fresh final evidence after future model
changes. Any new feature engineering, hyperparameter tuning, architecture changes, or model
selection must be evaluated on genuinely fresh future ODI data or an independently locked
external evaluation source.

The immutable machine-readable summary is stored in
`config/odi_final_evaluation_result.json`. The original detailed report and checkpoint-level CSV
remain in the GitHub Actions artifact identified above.
