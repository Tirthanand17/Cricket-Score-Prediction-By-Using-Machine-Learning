"""HTTP entry point for the cricket prediction service."""

from fastapi import FastAPI

app = FastAPI(
    title="Cricket Score Prediction API",
    version="0.1.0",
    description="Format-aware cricket innings score forecasting service.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "cricket-score-prediction"}
