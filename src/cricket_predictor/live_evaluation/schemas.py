"""API contracts for prospective live evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.schemas import UnifiedPredictionRequest


class LiveEvaluationCaptureRequest(BaseModel):
    """Capture one prediction before the innings result is known."""

    provider: str = Field(min_length=1, max_length=64)
    provider_fixture_id: str = Field(min_length=1, max_length=128)
    checkpoint_label: str = Field(min_length=1, max_length=64)
    prediction_request: UnifiedPredictionRequest
    raw_live_snapshot: dict[str, Any] | None = None
    provider_identity_status: Literal[
        "model_native_ids",
        "name_resolved",
        "cold_start",
        "not_applicable",
    ] = "not_applicable"
    notes: str | None = Field(default=None, max_length=1000)


class LiveEvaluationOutcomeRequest(BaseModel):
    """Attach the terminal first-innings score once it is known."""

    actual_final_total: int = Field(ge=0, le=2000)
    outcome_source: str = Field(min_length=1, max_length=64)
    outcome_reference: str = Field(min_length=1, max_length=500)
    raw_outcome_snapshot: dict[str, Any] | None = None


class LiveEvaluationRecord(BaseModel):
    id: str
    created_at_utc: str
    provider: str
    provider_fixture_id: str
    cricket_format: str
    checkpoint_label: str
    legal_balls: int
    current_runs: int
    current_wickets: int
    model_version: str
    point_prediction: float
    interval_50_lower: float | None = None
    interval_50_upper: float | None = None
    interval_80_lower: float | None = None
    interval_80_upper: float | None = None
    interval_90_lower: float | None = None
    interval_90_upper: float | None = None
    prediction_sha256: str
    provider_snapshot_sha256: str | None = None
    provider_identity_status: str
    actual_total: int | None = None
    resolved_at_utc: str | None = None
    outcome_source: str | None = None
    outcome_reference: str | None = None
    outcome_sha256: str | None = None
    notes: str | None = None


class LiveEvaluationSummary(BaseModel):
    protocol: str = "prospective-live-evaluation-v1"
    cricket_format: str | None = None
    checkpoint_label: str | None = None
    captured_predictions: int
    resolved_predictions: int
    unresolved_predictions: int
    mae: float | None = None
    rmse: float | None = None
    median_absolute_error: float | None = None
    within_10_runs: float | None = None
    within_20_runs: float | None = None
    within_30_runs: float | None = None
    interval_50_coverage: float | None = None
    interval_50_observations: int = 0
    interval_80_coverage: float | None = None
    interval_80_observations: int = 0
    interval_90_coverage: float | None = None
    interval_90_observations: int = 0
    claim_status: str


class ProviderSnapshotEnvelope(BaseModel):
    provider: str
    fixture_id: str
    observed_live: bool
    payload: dict[str, Any]

    @model_validator(mode="after")
    def require_live_fixture(self) -> "ProviderSnapshotEnvelope":
        if not self.observed_live:
            raise ValueError("provider fixture snapshot is not marked live")
        return self
