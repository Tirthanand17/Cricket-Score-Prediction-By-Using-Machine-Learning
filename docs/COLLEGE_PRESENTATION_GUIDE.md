# College Presentation Guide

## 1. One-line project introduction

**Cricket Score Prediction using Machine Learning** is a three-format innings-total forecasting platform that uses historical ball-by-ball cricket data, leakage-safe chronological features and format-specific machine-learning models to estimate a final innings score with uncertainty information.

## 2. What makes this project stronger than a basic notebook

This repository is not only a model-training notebook. It demonstrates the full ML lifecycle:

1. real historical data ingestion and validation;
2. chronological feature engineering that avoids future-data leakage;
3. separate T20, ODI and Test modeling contracts;
4. frozen evaluation evidence on later matches;
5. uncertainty / prediction-interval handling;
6. FastAPI model serving;
7. a unified API for all three formats;
8. a Next.js prediction interface;
9. runtime model-readiness checks;
10. automated tests, CI and reproducible model artifacts.

## 3. Architecture to draw in the viva

```mermaid
flowchart TD
    A[Historical ball-by-ball data] --> B[Parser and normalization]
    B --> C[Data quality checks]
    C --> D[Chronological feature builder]
    D --> E1[T20 feature contract]
    D --> E2[ODI feature contract]
    D --> E3[Test feature contract]
    E1 --> F1[T20 Extra Trees + quantile uncertainty]
    E2 --> F2[ODI Extra Trees]
    E3 --> F3[Test Extra Trees]
    F1 --> G[FastAPI service]
    F2 --> G
    F3 --> G
    G --> H[Unified prediction route]
    G --> I[Runtime readiness route]
    H --> J[Next.js web UI]
    I --> J
```

### Short explanation

- **Data layer:** reads and normalizes cricket match data.
- **Feature layer:** converts the live innings state and only past information into numeric model inputs.
- **Model layer:** keeps separate contracts because T20, ODI and Test innings behave differently.
- **Service layer:** loads the approved model artifacts and validates requests.
- **UI layer:** lets the user select a format, enter a live match state and receive the forecast.

## 4. Verified results to present

### T20

- Final chronological holdout: **1,142 matches**.
- Overall MAE: **16.74 runs**.
- RMSE: **24.03 runs**.
- R²: **0.742**.
- Nominal 90% interval empirical coverage: **88.28%**.
- After 10 overs: MAE **15.95 runs**.
- After 15 overs: MAE **10.12 runs**.
- After 18 overs: MAE **5.75 runs**.

### ODI

- Locked final source: **317 matches**, with **279 eligible** for the final evaluation protocol.
- Overall MAE: **30.78 runs**.
- RMSE: **42.27 runs**.
- R²: **0.584**.

### Test

- Final holdout: **91 matches**.
- Overall MAE: **69.65 runs**.
- RMSE: **89.74 runs**.
- R²: **0.594**.
- Model is served only at the validated checkpoints: **20, 40, 60, 80 and 100 overs** (120/240/360/480/600 legal balls).

### Correct wording

Do not say “the model has 90% accuracy.” Score prediction is a regression problem. Present **MAE, RMSE, R², tolerance hit rates and interval coverage** with their exact meaning.

## 5. Recommended 7-minute live presentation

### Minute 0–1: Problem

Explain that a cricket innings score changes with runs, wickets, balls completed, recent momentum, players and historical context. A single static average cannot represent these conditions.

### Minute 1–2: Data and leakage prevention

Show the repository structure and explain that features for a match use information available **before that match/date**. Future matches are never used to create the live prediction features.

### Minute 2–3: Models

Explain why there are separate format models:

- T20 is short and highly sensitive to current run rate, wickets and recent momentum.
- ODI has a longer innings and different pacing/resource behavior.
- Test cricket has declarations and no fixed first-innings length, so it uses checkpoint forecasting rather than pretending the innings always has a fixed number of balls.

### Minute 3–4: Historical evidence dashboard

Open `/` and show the T20 final historical benchmark. Point out that prediction error becomes smaller later in the innings as more information is observed.

### Minute 4–5: Runtime readiness

Open `/runtime`. Explain that readiness is different from research accuracy: this page verifies whether the required model and context artifacts can actually be loaded for serving.

### Minute 5–6: Prediction UI

Open `/predict`, select a format and demonstrate the input validation and prediction flow. For Test, show that only validated checkpoints are selectable.

### Minute 6–7: Engineering quality

Show GitHub Actions / tests and explain:

- automated lint and tests;
- frontend type checking and production build;
- checksum-verifiable model artifacts;
- reproducible model evidence;
- unified API while retaining format-specific validation.

## 6. Viva questions and strong answers

### Why did you use chronological splits instead of a random split?

A future cricket match must be predicted using past information. A random split can place later information in training while earlier matches appear in testing, producing unrealistic leakage. Chronological evaluation better represents real deployment.

### What is MAE?

Mean Absolute Error is the average absolute difference between the predicted final score and the actual final score. An MAE of 16.74 means the T20 model's prediction differed by about 16.74 runs on average over that historical holdout.

### What is RMSE?

Root Mean Squared Error also measures prediction error but gives larger errors more weight than MAE, so it helps reveal whether occasional large misses are a problem.

### What does R² mean?

R² measures how much of the variation in the target is explained by the model relative to a simple mean baseline. It should be presented together with direct error metrics such as MAE and RMSE.

### Why Extra Trees?

Tree ensembles model nonlinear relationships and interactions between match-state features without requiring a purely linear relationship. The selected models were chosen from development evidence under the project's evaluation rules rather than from the final holdout.

### Why does T20 use player context?

The frozen T20 contract includes batter, non-striker and bowler priors derived strictly from matches before the prediction date. This adds player form/experience information without using future results.

### Why are Test predictions limited to checkpoints?

Test first innings do not have a fixed length and may end through declarations or wickets. The project validates specific legal-ball checkpoints instead of inventing a false fixed-length innings assumption.

### Why are historical final holdouts not reused?

Once final test data has influenced a development decision, it is no longer truly unseen. Preserving it as historical evidence prevents overfitting the project to its final exam. This does not block new work; future improvements can use development data and genuinely later unseen matches.

### What is the purpose of prediction intervals?

A point prediction gives one estimated total. A prediction interval communicates uncertainty by giving a plausible range around the forecast. Its quality is evaluated using empirical coverage.

### Why did you build an API and web frontend?

It demonstrates deployment engineering: data validation, model loading, request schemas, runtime health, consistent format routing and a user-facing application rather than only offline experiments.

## 7. Important files to show the examiner

- `README.md` — current project overview and run instructions.
- `docs/RESEARCH_AND_ARCHITECTURE.md` — technical design and research background.
- `backend/app/main.py` — API routing and runtime model loading.
- `frontend/app/predict/page.tsx` — prediction interface.
- `frontend/app/runtime/page.tsx` — deployment readiness interface.
- `src/cricket_predictor/features/` — feature engineering.
- `src/cricket_predictor/modeling/` — model and portable-serving code.
- `config/` — exact research/evaluation contracts and evidence identity.
- `reports/` — final evaluation/production integration records.
- `.github/workflows/` — automated validation and reproducibility workflows.

## 8. What the evidence files mean

Words such as *frozen*, *spent* or *lock* in `config/` describe **research evidence**, not a disabled application feature. They preserve what model/data/evaluation protocol produced a reported result. This is similar to keeping an exam answer sheet unchanged after marks are declared.

For college demonstration, all normal source code, API routes, frontend pages and development workflows remain inspectable and usable.

## 9. Final closing statement

> “This project started as a cricket score prediction prototype and was extended into a reproducible three-format ML system. The main contribution is not only making a prediction, but showing how to build, evaluate and serve it without future-data leakage, while preserving uncertainty and reproducible evidence.”
