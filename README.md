# Cricket Score Prediction

Production-oriented cricket innings score forecasting project.

## Current status

The original Jupyter notebook and presentation are preserved as the legacy prototype. The rebuild starts with **T20 innings-total forecasting**, then extends the shared data platform to ODI and finally to Test cricket with format-specific models.

The system is designed for cricket analytics and model evaluation. Performance claims must be based on leakage-safe future holdouts and clearly defined metrics.

## Architecture

See [`docs/RESEARCH_AND_ARCHITECTURE.md`](docs/RESEARCH_AND_ARCHITECTURE.md) for the research findings, data strategy, model architecture, backend/frontend design, validation rules, and phased roadmap.

## Target outputs for T20

- continuous final-score prediction
- median / expected score
- 50%, 80%, and 90% prediction intervals
- checkpoint forecasts by over / legal ball
- optional score-band probabilities
- model version and explanation metadata

## Repository migration plan

The existing notebook remains a reference baseline. Production code will live in `src/cricket_predictor`, the API in `backend`, and the web application in `frontend`. Raw datasets and model binaries will not be committed directly; reproducible download/build scripts and snapshot manifests will be versioned instead.

## Build order

1. Repository/data contracts and CI
2. Cricsheet T20 ingestion and normalization
3. Leakage-safe chronological baseline
4. Advanced team/player/venue/state features
5. Quantile/ensemble modeling
6. FastAPI backend
7. React/Next.js frontend
8. Model monitoring and reproducibility
9. ODI extension
10. Test extension
