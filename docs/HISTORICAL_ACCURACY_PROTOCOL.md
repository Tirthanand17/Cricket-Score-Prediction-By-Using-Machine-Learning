# T20 Historical Accuracy Protocol

This project evaluates cricket score forecasting as an offline sports-analytics and machine-learning research task using archived matches.

## Scope

- Historical/archived matches only.
- Chronological whole-match splits only.
- No random delivery-level train/test splitting.
- No future-match or wagering optimization.
- The final holdout set stays untouched until model design is frozen.

## Fixed research targets

The primary point-forecast target is declared before viewing final holdout results:

1. Minimize MAE and RMSE on unseen historical matches.
2. Measure the share of forecasts within +/-5, +/-10, +/-15, +/-20, +/-25 and +/-30 runs.
3. Treat `within +/-20 runs >= 90%` as an aspirational research target, not a guaranteed outcome.
4. Require 90% prediction intervals to achieve approximately 90% empirical coverage on the final historical holdout.
5. Report powerplay, middle-overs and death-overs performance separately.

## Validation design

Data order is:

`train -> tuning -> calibration -> final historical holdout`

- Train: fit model parameters.
- Tuning: select ensemble weights and other model choices.
- Calibration: calibrate uncertainty intervals.
- Final historical holdout: used once for the final report.

No match may appear in more than one partition.

## Accuracy reporting

Every report must include:

- MAE
- RMSE
- R-squared
- Median absolute error
- Within +/-5 runs
- Within +/-10 runs
- Within +/-15 runs
- Within +/-20 runs
- Within +/-25 runs
- Within +/-30 runs
- 90th and 95th percentile absolute error
- 50%, 80% and 90% interval coverage
- Interval widths
- Performance by innings stage

A model is not allowed to claim `90% accuracy` without naming the exact metric and showing the untouched historical holdout result.

## Anti-leakage rules

- Historical team/venue/player summaries must use information from strictly earlier dates.
- Same-day matches cannot update one another when start times are unavailable.
- Final innings totals may only be used as labels, never as input features.
- Terminal innings states are excluded from forecasting metrics.
- Hyperparameters and ensemble weights cannot be tuned on the final holdout.

## Promotion rule

A candidate is promoted only if it improves the agreed historical metrics without degrading calibration or introducing leakage. A high training score alone is never sufficient.
