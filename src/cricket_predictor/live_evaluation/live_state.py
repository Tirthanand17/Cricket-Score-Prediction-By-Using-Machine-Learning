"""Convert normalized live ball-by-ball observations into model request state."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.chase_schemas import T20ChasePredictionRequest
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import UnifiedPredictionRequest


class NormalizedLiveDelivery(BaseModel):
    """One chronological provider delivery normalized to model-independent fields."""

    sequence: int = Field(ge=1)
    runs_total: int = Field(ge=0, le=20)
    runs_batter: int = Field(ge=0, le=12)
    is_legal: bool
    wickets: int = Field(default=0, ge=0, le=2)


class NormalizedLiveInningsSnapshot(BaseModel):
    """Provider-neutral live innings snapshot captured at a legal-ball endpoint."""

    provider: str = Field(min_length=1, max_length=64)
    provider_fixture_id: str = Field(min_length=1, max_length=128)
    format: CricketFormat
    match_date: date
    innings_no: int = Field(default=1, ge=1, le=4)
    observed_live: bool = True
    batting_team: str = Field(min_length=1, max_length=100)
    bowling_team: str = Field(min_length=1, max_length=100)
    venue: str | None = Field(default=None, max_length=200)
    scheduled_overs: int | None = Field(default=None, ge=1, le=50)
    balls_per_over: int = Field(default=6, ge=1, le=12)
    deliveries: list[NormalizedLiveDelivery] = Field(min_length=1)
    target_runs: int | None = Field(default=None, ge=1)
    revised_target: bool = False
    batter_id: str | None = Field(default=None, min_length=1, max_length=100)
    non_striker_id: str | None = Field(default=None, min_length=1, max_length=100)
    bowler_id: str | None = Field(default=None, min_length=1, max_length=100)
    batter_name: str | None = Field(default=None, min_length=1, max_length=150)
    non_striker_name: str | None = Field(default=None, min_length=1, max_length=150)
    bowler_name: str | None = Field(default=None, min_length=1, max_length=150)
    provider_identity_status: str = Field(default="not_applicable", max_length=64)

    @model_validator(mode="after")
    def validate_snapshot(self) -> NormalizedLiveInningsSnapshot:
        if not self.observed_live:
            raise ValueError(
                "prospective capture requires a state observed while the innings was live"
            )
        sequences = [item.sequence for item in self.deliveries]
        if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
            raise ValueError("deliveries must have unique ascending sequence values")
        if not self.deliveries[-1].is_legal:
            raise ValueError(
                "live snapshots must end immediately after a legal delivery so the "
                "state matches historical feature checkpoints"
            )
        if self.format == CricketFormat.T20 and self.scheduled_overs is None:
            self.scheduled_overs = 20
        if self.format == CricketFormat.ODI and self.scheduled_overs is None:
            self.scheduled_overs = 50
        if self.format == CricketFormat.TEST and self.scheduled_overs is not None:
            raise ValueError("Test live snapshots do not use scheduled_overs")
        if self.innings_no == 1 and self.target_runs is not None:
            raise ValueError("first-innings snapshots cannot carry a chase target")
        return self


class NormalizedLiveCaptureRequest(BaseModel):
    """One provider-neutral live snapshot plus optional raw provider evidence."""

    snapshot: NormalizedLiveInningsSnapshot
    checkpoint_label: str | None = Field(default=None, min_length=1, max_length=64)
    raw_provider_snapshot: dict[str, Any] | None = None
    notes: str | None = Field(default=None, max_length=1000)


def _legal_endpoints(
    deliveries: list[NormalizedLiveDelivery],
) -> tuple[list[int], list[int], list[NormalizedLiveDelivery]]:
    cumulative_runs = 0
    cumulative_wickets = 0
    run_endpoints: list[int] = []
    wicket_endpoints: list[int] = []
    legal: list[NormalizedLiveDelivery] = []
    for delivery in deliveries:
        cumulative_runs += delivery.runs_total
        cumulative_wickets += delivery.wickets
        if delivery.is_legal:
            legal.append(delivery)
            run_endpoints.append(cumulative_runs)
            wicket_endpoints.append(cumulative_wickets)
    return run_endpoints, wicket_endpoints, legal


def _delta(endpoint_values: list[int], window: int) -> int:
    current = endpoint_values[-1]
    if len(endpoint_values) <= window:
        return current
    return current - endpoint_values[-(window + 1)]


def _rate(legal: list[NormalizedLiveDelivery], window: int, *, kind: str) -> float:
    selected = legal[-window:]
    if not selected:
        raise ValueError("at least one legal delivery is required")
    if kind == "dot":
        hits = sum(delivery.runs_total == 0 for delivery in selected)
    elif kind == "boundary":
        hits = sum(delivery.runs_batter >= 4 for delivery in selected)
    else:
        raise ValueError(f"unsupported rate kind: {kind}")
    return hits / len(selected)


def build_t20_chase_prediction_request(
    snapshot: NormalizedLiveInningsSnapshot,
) -> T20ChasePredictionRequest:
    """Derive the validated target-aware T20 second-innings serving request."""
    if snapshot.format != CricketFormat.T20 or snapshot.innings_no != 2:
        raise ValueError("T20 chase prediction requires a live T20 second-innings snapshot")
    if snapshot.revised_target:
        raise ValueError("revised/DLS chase targets are not supported by this frozen model")
    if snapshot.target_runs is None:
        raise ValueError("live T20 chase target is unavailable")

    run_endpoints, wicket_endpoints, legal = _legal_endpoints(snapshot.deliveries)
    if not legal:
        raise ValueError("live prediction requires at least one legal delivery")
    if snapshot.scheduled_overs is None:
        raise ValueError("T20 chase scheduled overs are unavailable")

    return T20ChasePredictionRequest(
        runs=run_endpoints[-1],
        wickets=wicket_endpoints[-1],
        legal_balls=len(legal),
        scheduled_overs=snapshot.scheduled_overs,
        balls_per_over=snapshot.balls_per_over,
        batting_team=snapshot.batting_team,
        bowling_team=snapshot.bowling_team,
        venue=snapshot.venue,
        target_runs=snapshot.target_runs,
        runs_last_6=_delta(run_endpoints, 6),
        runs_last_12=_delta(run_endpoints, 12),
        runs_last_18=_delta(run_endpoints, 18),
        wickets_last_12=_delta(wicket_endpoints, 12),
        dot_rate_last_12=_rate(legal, 12, kind="dot"),
        boundary_rate_last_12=_rate(legal, 12, kind="boundary"),
    )


def build_unified_prediction_request(
    snapshot: NormalizedLiveInningsSnapshot,
) -> UnifiedPredictionRequest:
    """Derive the exact observed first-innings fields used by frozen serving contracts."""
    if snapshot.innings_no != 1:
        raise ValueError(
            "unified innings-total serving currently accepts first-innings snapshots only"
        )

    run_endpoints, wicket_endpoints, legal = _legal_endpoints(snapshot.deliveries)
    if not legal:
        raise ValueError("live prediction requires at least one legal delivery")

    current_runs = run_endpoints[-1]
    current_wickets = wicket_endpoints[-1]
    legal_balls = len(legal)
    common: dict[str, object] = {
        "runs": current_runs,
        "wickets": current_wickets,
        "legal_balls": legal_balls,
        "balls_per_over": snapshot.balls_per_over,
        "batting_team": snapshot.batting_team,
        "bowling_team": snapshot.bowling_team,
        "venue": snapshot.venue,
        "match_date": snapshot.match_date.isoformat(),
    }

    if snapshot.format == CricketFormat.T20:
        state = {
            **common,
            "scheduled_overs": snapshot.scheduled_overs,
            "runs_last_6": _delta(run_endpoints, 6),
            "runs_last_12": _delta(run_endpoints, 12),
            "runs_last_18": _delta(run_endpoints, 18),
            "wickets_last_12": _delta(wicket_endpoints, 12),
            "dot_rate_last_12": _rate(legal, 12, kind="dot"),
            "boundary_rate_last_12": _rate(legal, 12, kind="boundary"),
            "batter_id": snapshot.batter_id,
            "non_striker_id": snapshot.non_striker_id,
            "bowler_id": snapshot.bowler_id,
        }
        return UnifiedPredictionRequest(format=CricketFormat.T20, state=state)

    if snapshot.format == CricketFormat.ODI:
        state = {
            **common,
            "scheduled_overs": snapshot.scheduled_overs,
            "runs_last_12": _delta(run_endpoints, 12),
            "runs_last_30": _delta(run_endpoints, 30),
            "runs_last_60": _delta(run_endpoints, 60),
            "wickets_last_30": _delta(wicket_endpoints, 30),
            "dot_rate_last_30": _rate(legal, 30, kind="dot"),
            "boundary_rate_last_30": _rate(legal, 30, kind="boundary"),
            "batter_id": snapshot.batter_id,
            "batter_name": snapshot.batter_name,
            "non_striker_id": snapshot.non_striker_id,
            "non_striker_name": snapshot.non_striker_name,
            "bowler_id": snapshot.bowler_id,
            "bowler_name": snapshot.bowler_name,
        }
        return UnifiedPredictionRequest(format=CricketFormat.ODI, state=state)

    state = {
        **common,
        "runs_last_12": _delta(run_endpoints, 12),
        "runs_last_30": _delta(run_endpoints, 30),
        "runs_last_60": _delta(run_endpoints, 60),
        "wickets_last_30": _delta(wicket_endpoints, 30),
        "wickets_last_60": _delta(wicket_endpoints, 60),
        "dot_rate_last_30": _rate(legal, 30, kind="dot"),
        "boundary_rate_last_30": _rate(legal, 30, kind="boundary"),
    }
    return UnifiedPredictionRequest(format=CricketFormat.TEST, state=state)


def default_checkpoint_label(snapshot: NormalizedLiveInningsSnapshot) -> str:
    legal_balls = sum(delivery.is_legal for delivery in snapshot.deliveries)
    prefix = "" if snapshot.innings_no == 1 else f"innings_{snapshot.innings_no}_"
    if legal_balls % snapshot.balls_per_over == 0:
        overs = legal_balls // snapshot.balls_per_over
        return f"{prefix}after_{overs}_overs"
    return f"{prefix}after_{legal_balls}_legal_balls"
