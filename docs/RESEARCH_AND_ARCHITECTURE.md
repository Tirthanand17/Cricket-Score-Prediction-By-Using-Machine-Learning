# Cricket Score Prediction — Research and Production Architecture

## 1. Executive decision

The existing notebook is a useful prototype, but it is not yet a production-grade cricket score forecasting system. It currently treats the task as a **3-class classification problem** (`<150`, `150–179`, `180+`) and reports about **74.15% test accuracy**. The next system should instead make **continuous score forecasts** with uncertainty, while retaining score bands only as a secondary display.

The main target for T20 should be:

- predicted final innings score (median / expected value),
- 50%, 80%, and 90% prediction intervals,
- checkpoint forecasts after every over and optionally every legal ball,
- optional score-band probabilities for UI convenience,
- later, ODI and Test-specific models through a common format-aware platform.

A blanket goal of “90%+ accuracy” is not scientifically meaningful for an exact continuous score. We should target **low MAE/RMSE and calibrated interval coverage**. A good production target is, for example, a 90% prediction interval that actually contains the final score close to 90% of the time, while also minimizing interval width and point-prediction error.

## 2. Current repository audit

The current repository contains a Jupyter notebook and presentation, but no reusable package, service layer, frontend, backend API, automated tests, reproducible data pipeline, model registry, or deployment configuration.

The notebook currently:

- loads `ball_by_ball_it20.csv`,
- builds cumulative score, wickets, legal balls, balls remaining, current run rate, and recent runs,
- derives a final innings score from each match/innings,
- maps the final score into 3 broad classes,
- trains `XGBClassifier`,
- uses `train_test_split(..., random_state=42)`,
- reports approximately 74.15% accuracy,
- contains a helper for live score-class prediction.

### Major weaknesses to fix

1. **Validation leakage risk** — random delivery-level splitting can put rows from the same match/innings into both train and test data. That can produce an optimistic estimate of future performance.
2. **No time-aware holdout** — cricket changes over seasons, rules, venues, player pools, and scoring eras. The test set must represent later unseen matches.
3. **Coarse target** — three bins hide whether a forecast is off by 2 runs or 30 runs.
4. **Very limited context** — no robust team, player, venue, toss, competition, phase, opposition-strength, or weather features.
5. **T20 hard-coding** — `120 - legal_balls` makes the implementation format-specific and does not handle reduced-over games safely.
6. **No uncertainty** — a single class prediction gives no calibrated confidence range.
7. **No MLOps** — there is no dataset snapshot, feature contract, experiment log, model version, reproducibility record, drift monitoring, or model promotion policy.
8. **No production surface** — there is no FastAPI service, React/Next.js frontend, database schema, authentication boundary, caching, or API contract.
9. **No edge-case policy** — DLS/revised targets, abandoned/no-result matches, super overs, rain-shortened innings, forfeits, unusual balls-per-over formats, and incomplete matches need explicit handling.

## 3. Research findings

### 3.1 Public cricket data

**Cricsheet** is the strongest primary public source for this project because it provides structured ball-by-ball data and a stable player registry. As of September 2026, its downloads cover tens of thousands of matches, including thousands of T20Is, ODIs, and hundreds of Tests, plus major domestic T20 leagues. JSON is its primary and most complete format.

Cricsheet also provides a Register with stable player identifiers and cross-source identifiers. This solves one of the hardest data-engineering problems in cricket: player-name variation.

Recommended initial datasets:

- Men’s T20 Internationals JSON
- IPL JSON
- BBL JSON
- PSL JSON
- CPL JSON
- SA20 JSON
- T20 Blast JSON
- Syed Mushtaq Ali Trophy JSON
- additional competitions only after domain-quality checks

For a first international model, T20Is should be a distinct training/evaluation domain. Domestic league data can later be included with competition/team-type indicators or used for player priors, rather than blindly pooled.

### 3.2 Weather

Open-Meteo provides historical hourly weather/reanalysis variables such as temperature, relative humidity, precipitation, pressure, wind, cloud cover, and other variables. It is suitable as an optional enrichment source after venue geocoding.

Weather should be treated as **secondary** to cricket state and player/team context. It should never block prediction if unavailable.

### 3.3 What recent research suggests

Recent T20 score-prediction work commonly finds gradient-boosted tree models competitive or superior to simpler regressors when contextual features are engineered well. Published work has used XGBoost, ridge/lasso, random forests, gradient boosting, and deep learning. Research on dynamic T20 outcome prediction also shows that predictability increases substantially as a match progresses, so model performance should be measured by innings stage rather than as one undifferentiated average.

This matters for the product: we should publish accuracy/error by checkpoints such as pre-match, 1–5 overs, 6–10, 11–15, and 16–20, not one headline number.

## 4. Prediction products

### T20 v1 — priority

#### A. Live first-innings final-score forecast
Input:

- current runs
- wickets
- legal balls / over
- recent delivery sequence
- batting team
- bowling team
- venue
- match date/time
- playing XI when known
- current batter(s) and bowler when known
- competition/team type
- toss / batting order when available
- reduced-over limit if applicable

Output:

- expected final score
- median final score
- 50%, 80%, 90% intervals
- score-band probabilities (optional)
- top contributing features / explanation
- model version and prediction timestamp

#### B. Pre-innings first-innings forecast
Uses team, player, venue, opposition, toss, competition, and weather context before any ball is bowled.

#### C. Second-innings projection
This must be modeled separately or explicitly conditioned on chase target because second innings ends when the target is reached. A naive first-innings model is not valid for chase totals.

### ODI v2

Reuse the event/data platform but train separate format-specific models. ODI adds 300-ball pacing, longer phase structure, different wicket value, and more pronounced middle-over dynamics.

### Test v3

Test cricket is not just “T20 with more balls.” It needs separate targets and state logic, for example:

- innings total forecast,
- remaining runs in innings,
- expected innings duration,
- match state / result probabilities,
- declaration and follow-on context,
- day/session/new-ball/pitch-age effects.

A dedicated Test model family is required.

## 5. Data architecture

```text
Public Sources
  ├── Cricsheet JSON archives
  ├── Cricsheet Register
  └── Optional historical weather
          │
          ▼
Raw / Immutable Zone
  data/raw/{source}/{snapshot_date}/
          │
          ▼
Validation + Normalization
  - schema checks
  - duplicate detection
  - match-status filtering
  - player ID normalization
  - venue normalization
  - legal-ball logic
          │
          ▼
Canonical Parquet / DuckDB Layer
  matches
  innings
  deliveries
  players
  teams
  venues
  weather
          │
          ▼
Feature Pipeline
  historical team features
  player form / quality features
  venue priors
  match-state features
  rolling-window features
  opponent-adjusted features
          │
          ▼
Training Dataset Snapshots
          │
          ├── baseline models
          ├── boosted tree models
          ├── quantile models
          └── ensemble/calibration
          │
          ▼
Model Registry + Evaluation Reports
          │
          ▼
FastAPI Prediction Service
          │
          ├── PostgreSQL prediction log
          ├── Redis cache (optional)
          └── monitoring / drift
          │
          ▼
Next.js / React Frontend
```

## 6. Canonical data model

### `matches`

- `match_id`
- `date`
- `format`
- `competition`
- `team_type`
- `team_a_id`
- `team_b_id`
- `venue_id`
- `city`
- `gender`
- `toss_winner`
- `toss_decision`
- `scheduled_overs`
- `balls_per_over`
- `result_type`
- `winner_id`
- `source`
- `source_version`

### `innings`

- `match_id`
- `innings_no`
- `batting_team_id`
- `bowling_team_id`
- `target_runs`
- `target_overs`
- `final_runs`
- `final_wickets`
- `legal_balls`
- `revised_target_flag`

### `deliveries`

- `match_id`
- `innings_no`
- `delivery_index`
- `over_no`
- `ball_in_over`
- `legal_ball_no`
- `batter_id`
- `non_striker_id`
- `bowler_id`
- `runs_batter`
- `runs_extras`
- `runs_total`
- `wicket_flag`
- `dismissal_type`
- `player_out_id`
- `is_legal`

### Derived state row

Each prediction training row represents only information that would have been known at prediction time:

- runs
- wickets
- legal balls elapsed
- balls remaining
- current RR
- runs in last 6/12/18 legal balls
- wickets in last N balls
- dot-ball rate
- boundary rate
- phase
- striker/non-striker state
- current bowler spell state
- team batting-strength priors
- opposition bowling-strength priors
- venue priors
- season/competition priors
- optional weather

## 7. Feature engineering plan

### Match-state features

- score / wickets / legal balls
- balls remaining based on actual scheduled overs
- current run rate
- projected score at current RR
- recent 6/12/18/30 legal-ball run rate
- dot-ball %, boundary %, singles %, extras rate
- recent wickets
- partnership runs and balls
- wickets in hand
- phase: powerplay / middle / death

### Team-strength features

Compute historical features **as-of the match date only**:

- Elo-style team rating
- batting and bowling strength
- last 5/10/20 match form
- opponent-adjusted scoring rate
- first-innings scoring distribution
- chase/defend context where relevant

### Player features

Using stable Cricsheet IDs:

- batter strike rate and average, exponentially weighted
- phase-specific batter performance
- bowling economy, strike rate, wicket rate
- matchup priors when sample size is sufficient
- player recent form
- career prior with shrinkage for sparse players

Use empirical-Bayes/shrinkage logic for small samples instead of trusting raw averages.

### Venue features

- median and quantile first-innings score
- powerplay/middle/death scoring rates
- wicket rates by phase
- team-adjusted venue par score
- chasing tendency only where statistically supported

Venue statistics must also be computed as-of date to prevent future leakage.

### Context features

- toss decision
- batting first/second
- competition
- team type
- season/year
- day/night when available
- weather: temperature, humidity, precipitation, wind, pressure

## 8. Modeling architecture

### Baselines

Always keep simple baselines:

1. current run-rate extrapolation
2. venue + phase historical mean
3. ridge / elastic-net regression
4. random forest / ExtraTrees baseline

If an advanced model cannot beat these on a future holdout, it should not be promoted.

### Primary point model

Start with **LightGBM/CatBoost/XGBoost regression** and choose through time-aware cross-validation. Tree boosting is appropriate for nonlinear interactions between wickets, phase, venue, players, and recent scoring state.

### Uncertainty model

Use **quantile regression** for at least `q05`, `q10`, `q25`, `q50`, `q75`, `q90`, `q95`. XGBoost supports quantile-loss objectives, so the model can directly produce score intervals.

Then evaluate calibration and, if necessary, apply a conformal calibration layer on a held-out calibration period.

### Ensemble

After individual models are validated:

```text
Final prediction =
    w1 * boosted_tree
  + w2 * CatBoost
  + w3 * regularized_linear_baseline
  + optional stage-specific specialist
```

Weights must be learned only from validation data and frozen before the final holdout.

### Stage specialists

A strong design may use specialists by match stage:

- pre-match
- overs 1–5
- overs 6–10
- overs 11–15
- overs 16–20

or a single global model with explicit phase/ball features. Both should be benchmarked; complexity is justified only if it improves unseen-match performance.

## 9. Validation strategy — mandatory

### Never use random delivery-level splitting as the primary evaluation

Rows from one innings are highly correlated. Instead:

1. group rows by `match_id`,
2. order matches chronologically,
3. train on earlier dates,
4. validate on later dates,
5. reserve the newest period as a final untouched holdout.

Example:

```text
Train:      2005–2023
Validation: 2024–2025
Final test: 2026
```

Exact dates will be chosen after inspecting dataset coverage and sample counts.

### Metrics

For point score prediction:

- MAE
- RMSE
- median absolute error
- R² (secondary)
- % within ±5, ±10, ±15, ±20 runs

For uncertainty:

- 50/80/90% interval coverage
- mean interval width
- pinball loss by quantile
- calibration by innings stage

For optional score bands:

- balanced accuracy
- macro F1
- confusion matrix
- calibration / Brier score where probabilities are shown

### Slice evaluation

Report every model by:

- overs / innings phase
- team
- venue
- competition
- season/year
- score range
- wickets lost
- batting first vs chase
- new vs established players

## 10. “90%+” success criterion

Do **not** claim 90% exact-score accuracy.

A defensible target can be:

- 90% prediction interval coverage close to 90%,
- strong ±10 / ±15-run hit rate late in the innings,
- materially lower MAE than baselines,
- no severe degradation on the newest season,
- calibrated uncertainty.

If a classifier reports >90% very early in an innings, treat that as a leakage warning until independently proven on a future holdout.

## 11. Backend architecture

Recommended stack:

- Python 3.12+
- FastAPI
- Pydantic v2
- SQLAlchemy / Alembic
- PostgreSQL for metadata/prediction logs
- DuckDB + Parquet for analytical/training data
- Redis optional for prediction/cache workloads
- MLflow for experiment tracking and model registry
- Pandera or Pydantic/Polars validation for tabular contracts
- pytest for tests

### API endpoints

```text
GET  /health
GET  /v1/models/current?format=T20
POST /v1/predict/t20/innings-total
POST /v1/predict/t20/pre-innings
GET  /v1/reference/teams
GET  /v1/reference/venues
GET  /v1/predictions/{prediction_id}
```

Example response:

```json
{
  "format": "T20",
  "point_prediction": 181.4,
  "median": 180.0,
  "intervals": {
    "50": [171, 190],
    "80": [160, 202],
    "90": [153, 211]
  },
  "model_version": "t20-total-2026.09.1",
  "feature_timestamp": "..."
}
```

## 12. Frontend architecture

Recommended: Next.js/React + TypeScript.

### Main screen

- format selector (T20 first; ODI/Test disabled until models are validated)
- competition / match type
- teams
- venue
- toss / batting team
- innings state input
- current batters/bowler optional
- “Predict” action

### Results

- expected total
- score range / uncertainty band
- over-by-over projection curve
- confidence/uncertainty explanation
- key features influencing prediction
- model version and data recency

### Advanced analyst page

- actual vs predicted chart
- residual distribution
- MAE by over
- interval coverage by phase
- model comparison
- dataset/model version

## 13. Proposed repository structure

```text
cricket_score_prediction/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── Makefile
├── docker-compose.yml
├── docs/
│   ├── RESEARCH_AND_ARCHITECTURE.md
│   ├── DATA_CONTRACT.md
│   ├── MODEL_EVALUATION.md
│   └── ROADMAP.md
├── data/
│   ├── raw/.gitkeep
│   ├── interim/.gitkeep
│   ├── processed/.gitkeep
│   └── README.md
├── src/cricket_predictor/
│   ├── config.py
│   ├── domain/
│   │   ├── formats.py
│   │   └── schemas.py
│   ├── ingestion/
│   │   ├── cricsheet.py
│   │   ├── registry.py
│   │   └── weather.py
│   ├── validation/
│   ├── features/
│   │   ├── state.py
│   │   ├── team.py
│   │   ├── player.py
│   │   ├── venue.py
│   │   └── pipeline.py
│   ├── modeling/
│   │   ├── baseline.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── quantiles.py
│   │   └── registry.py
│   └── service/
│       ├── predictor.py
│       └── explanations.py
├── backend/
│   ├── app/main.py
│   ├── app/api/
│   ├── app/db/
│   └── tests/
├── frontend/
│   ├── package.json
│   ├── src/app/
│   ├── src/components/
│   └── src/lib/
├── scripts/
│   ├── download_cricsheet.py
│   ├── build_dataset.py
│   ├── train_t20.py
│   └── evaluate_t20.py
├── models/.gitkeep
├── notebooks/
│   └── legacy/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── data_quality/
└── .github/workflows/
    ├── test.yml
    └── model-smoke.yml
```

Large raw datasets and trained model binaries should not be committed directly to Git. Store source URLs, checksums, snapshot metadata, and small fixtures in Git; use object storage or reproducible download scripts for bulk data.

## 14. Build sequence

### Phase 0 — repository and baseline audit

- preserve the old notebook as `notebooks/legacy/`
- add architecture/data/model contracts
- establish Python package, tests, linting, CI

### Phase 1 — T20 data foundation

- download Cricsheet T20 datasets
- ingest JSON
- normalize matches/innings/deliveries/players
- implement legal-ball and reduced-overs rules
- build immutable snapshot manifest
- add data-quality tests

### Phase 2 — leakage-safe baseline

- reproduce legacy features
- replace random row split with chronological grouped split
- train linear + tree baselines
- publish honest baseline metrics

### Phase 3 — advanced T20 feature store

- team Elo/form
- player form and shrinkage
- venue priors
- phase/partnership features
- optional weather

### Phase 4 — advanced models

- XGBoost/LightGBM/CatBoost point models
- quantile prediction
- calibration
- ensemble
- hyperparameter tuning confined to training/validation periods

### Phase 5 — backend

- FastAPI schemas and prediction endpoint
- model loading/versioning
- DB prediction audit log
- health/readiness endpoints

### Phase 6 — frontend

- T20 match-state input
- prediction card
- interval visualization
- explanation panel
- analyst evaluation page

### Phase 7 — hardening

- Docker
- CI
- model smoke tests
- drift checks
- reproducibility report
- security / input validation

### Phase 8 — ODI

- format adapter
- ODI-specific phases and models
- independent validation and model registration

### Phase 9 — Test

- Test-specific state/targets/features/models
- separate evaluation contracts

## 15. Promotion gate

A model becomes “production” only when all of these pass:

- no target/future leakage found by automated checks
- future-season holdout performance beats baseline
- interval calibration acceptable
- feature parity test passes between training and API
- reproducible from pinned data snapshot + code commit
- API smoke test passes
- latency threshold passes
- model card generated

## 16. Sources

1. Cricsheet — Available match data downloads: https://cricsheet.org/downloads/
2. Cricsheet — Match data and coverage: https://cricsheet.org/matches/
3. Cricsheet — Data formats: https://cricsheet.org/format/
4. Cricsheet — JSON format / stable registry identifiers: https://cricsheet.org/format/json/
5. Cricsheet Register: https://cricsheet.org/register/
6. Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
7. Open-Meteo Historical Forecast API: https://open-meteo.com/en/docs/historical-forecast-api
8. Tonmoy et al., “A Data-Driven Approach to Predict Scores in T20 Cricket Match Using Machine Learning Classifier,” Springer, 2024, DOI 10.1007/978-981-99-8937-9_49.
9. Tyagi et al., “XGBoosting Cricket: Enhancing Predictive Modeling for Twenty20 Match Results Using Machine Learning and Statistical Techniques,” SN Computer Science, 2024, DOI 10.1007/s42979-024-03385-0.
10. Shenoy et al., “Prediction of the outcome of a Twenty-20 Cricket Match: A Machine Learning Approach,” arXiv:2209.06346.
11. Agrawal & Kandhway, “Predicting the Winner of a Twenty20 International Cricket Match: Classification and Explainable Machine Learning Approach,” Journal of Prediction Markets, 2024, DOI 10.5750/jpm.v18i1.2109.
12. scikit-learn — Cross-validation / time series guidance: https://scikit-learn.org/stable/modules/cross_validation.html
13. scikit-learn — Probability calibration: https://scikit-learn.org/stable/modules/calibration.html
14. XGBoost — Quantile regression objective and prediction intervals: https://xgboost.readthedocs.io/en/latest/parameter.html

---

This architecture is intended for cricket analytics and model-development evaluation. Accuracy claims must always be tied to a clearly defined target, split method, metric, and unseen holdout period.
