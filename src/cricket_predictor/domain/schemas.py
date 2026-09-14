"""Validated request/response contracts shared by model and API layers."""

from datetime import date
from typing import Any

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.formats import CricketFormat, limited_overs_balls_remaining

_TEST_CHECKPOINT_BALLS = {120, 240, 360, 480, 600}


class T20LiveState(BaseModel):
    format: CricketFormat = CricketFormat.T20
    runs: int = Field(ge=0)
    wickets: int = Field(ge=0, le=10)
    legal_balls: int = Field(ge=0)
    scheduled_overs: int = Field(default=20, ge=1, le=20)
    balls_per_over: int = Field(default=6, ge=1, le=12)
    batting_team: str = Field(min_length=1, max_length=100)
    bowling_team: str = Field(min_length=1, max_length=100)
    venue: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_state(self) -> "T20LiveState":
        if self.format != CricketFormat.T20:
            raise ValueError("T20LiveState only accepts T20 format")
        limited_overs_balls_remaining(
            legal_balls=self.legal_balls,
            scheduled_overs=self.scheduled_overs,
            balls_per_over=self.balls_per_over,
        )
        if self.wickets == 10 and self.legal_balls == 0:
            raise ValueError("an innings cannot be all out before a legal ball")
        return self


class T20PredictionRequest(T20LiveState):
    """Live T20 state plus recent-state summaries used by the trained model."""

    runs_last_6: int = Field(ge=0)
    runs_last_12: int = Field(ge=0)
    runs_last_18: int = Field(ge=0)
    wickets_last_12: int = Field(ge=0, le=10)
    dot_rate_last_12: float = Field(ge=0.0, le=1.0)
    boundary_rate_last_12: float = Field(ge=0.0, le=1.0)
    match_date: date | None = None
    batter_id: str | None = Field(default=None, min_length=1, max_length=100)
    non_striker_id: str | None = Field(default=None, min_length=1, max_length=100)
    bowler_id: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_recent_summaries(self) -> "T20PredictionRequest":
        if self.legal_balls == 0:
            raise ValueError("live innings prediction requires at least one legal ball")
        scheduled_balls = self.scheduled_overs * self.balls_per_over
        if self.legal_balls >= scheduled_balls or self.wickets == 10:
            raise ValueError("the innings is already complete")
        if self.runs_last_6 > self.runs_last_12:
            raise ValueError("runs_last_6 cannot exceed runs_last_12")
        if self.runs_last_12 > self.runs_last_18:
            raise ValueError("runs_last_12 cannot exceed runs_last_18")
        if self.wickets_last_12 > self.wickets:
            raise ValueError("wickets_last_12 cannot exceed current wickets")
        return self


class ODILiveState(BaseModel):
    """Validated live state for the historical ODI model contract."""

    format: CricketFormat = CricketFormat.ODI
    runs: int = Field(ge=0)
    wickets: int = Field(ge=0, le=10)
    legal_balls: int = Field(ge=0)
    scheduled_overs: int = Field(default=50, ge=1, le=50)
    balls_per_over: int = Field(default=6, ge=6, le=6)
    batting_team: str = Field(min_length=1, max_length=100)
    bowling_team: str = Field(min_length=1, max_length=100)
    venue: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_state(self) -> "ODILiveState":
        if self.format != CricketFormat.ODI:
            raise ValueError("ODILiveState only accepts ODI format")
        limited_overs_balls_remaining(
            legal_balls=self.legal_balls,
            scheduled_overs=self.scheduled_overs,
            balls_per_over=self.balls_per_over,
        )
        if self.wickets == 10 and self.legal_balls == 0:
            raise ValueError("an innings cannot be all out before a legal ball")
        return self


class ODIPredictionRequest(ODILiveState):
    """Live ODI state matching the validated 31-feature serving contract."""

    runs_last_12: int = Field(ge=0)
    runs_last_30: int = Field(ge=0)
    runs_last_60: int = Field(ge=0)
    wickets_last_30: int = Field(ge=0, le=10)
    dot_rate_last_30: float = Field(ge=0.0, le=1.0)
    boundary_rate_last_30: float = Field(ge=0.0, le=1.0)
    match_date: date
    batter_id: str | None = Field(default=None, min_length=1, max_length=100)
    batter_name: str | None = Field(default=None, min_length=1, max_length=150)
    non_striker_id: str | None = Field(default=None, min_length=1, max_length=100)
    non_striker_name: str | None = Field(default=None, min_length=1, max_length=150)
    bowler_id: str | None = Field(default=None, min_length=1, max_length=100)
    bowler_name: str | None = Field(default=None, min_length=1, max_length=150)

    @model_validator(mode="after")
    def validate_recent_summaries(self) -> "ODIPredictionRequest":
        if self.legal_balls == 0:
            raise ValueError("live innings prediction requires at least one legal ball")
        scheduled_balls = self.scheduled_overs * self.balls_per_over
        if self.legal_balls >= scheduled_balls or self.wickets == 10:
            raise ValueError("the innings is already complete")
        if self.runs_last_12 > self.runs_last_30:
            raise ValueError("runs_last_12 cannot exceed runs_last_30")
        if self.runs_last_30 > self.runs_last_60:
            raise ValueError("runs_last_30 cannot exceed runs_last_60")
        if self.wickets_last_30 > self.wickets:
            raise ValueError("wickets_last_30 cannot exceed current wickets")

        identities = (
            ("batter", self.batter_id, self.batter_name),
            ("non_striker", self.non_striker_id, self.non_striker_name),
            ("bowler", self.bowler_id, self.bowler_name),
        )
        for role, player_id, player_name in identities:
            if player_id is None and player_name is None:
                raise ValueError(f"{role} requires an id or name for ODI player priors")
        return self


class TestPredictionRequest(BaseModel):
    """Active Test first-innings state at one frozen research checkpoint."""

    format: CricketFormat = CricketFormat.TEST
    runs: int = Field(ge=0)
    wickets: int = Field(ge=0, le=9)
    legal_balls: int = Field(ge=1)
    balls_per_over: int = Field(default=6, ge=1, le=12)
    batting_team: str = Field(min_length=1, max_length=100)
    bowling_team: str = Field(min_length=1, max_length=100)
    venue: str | None = Field(default=None, max_length=200)
    runs_last_12: int = Field(ge=0)
    runs_last_30: int = Field(ge=0)
    runs_last_60: int = Field(ge=0)
    wickets_last_30: int = Field(ge=0, le=9)
    wickets_last_60: int = Field(ge=0, le=9)
    dot_rate_last_30: float = Field(ge=0.0, le=1.0)
    boundary_rate_last_30: float = Field(ge=0.0, le=1.0)
    match_date: date

    @model_validator(mode="after")
    def validate_checkpoint_state(self) -> "TestPredictionRequest":
        if self.format != CricketFormat.TEST:
            raise ValueError("TestPredictionRequest only accepts TEST format")
        if self.legal_balls not in _TEST_CHECKPOINT_BALLS:
            raise ValueError(
                "Test prediction is only validated at 120, 240, 360, 480, "
                "or 600 legal balls"
            )
        if self.runs_last_12 > self.runs_last_30:
            raise ValueError("runs_last_12 cannot exceed runs_last_30")
        if self.runs_last_30 > self.runs_last_60:
            raise ValueError("runs_last_30 cannot exceed runs_last_60")
        if self.wickets_last_30 > self.wickets_last_60:
            raise ValueError("wickets_last_30 cannot exceed wickets_last_60")
        if self.wickets_last_60 > self.wickets:
            raise ValueError("wickets_last_60 cannot exceed current wickets")
        return self


class UnifiedPredictionRequest(BaseModel):
    """Format-aware envelope that preserves each format's existing state schema."""

    format: CricketFormat
    state: dict[str, Any]

    @model_validator(mode="after")
    def validate_format_consistency(self) -> "UnifiedPredictionRequest":
        embedded = self.state.get("format")
        if embedded is not None and CricketFormat(embedded) != self.format:
            raise ValueError("state.format must match the top-level format")
        return self

    def format_payload(self) -> dict[str, Any]:
        payload = dict(self.state)
        payload["format"] = self.format
        return payload


class PredictionInterval(BaseModel):
    lower: float
    upper: float


class InningsTotalPrediction(BaseModel):
    format: CricketFormat
    point_prediction: float
    median: float
    interval_50: PredictionInterval
    interval_80: PredictionInterval
    interval_90: PredictionInterval
    model_version: str
    context_as_of: str


class ODIInningsTotalPrediction(BaseModel):
    """ODI point forecast plus intervals only where historical calibration exists."""

    format: CricketFormat
    point_prediction: float
    interval_50: PredictionInterval | None = None
    interval_80: PredictionInterval | None = None
    interval_90: PredictionInterval | None = None
    uncertainty_status: str
    uncertainty_checkpoint: str | None = None
    model_version: str
    context_before: str


class TestInningsTotalPrediction(BaseModel):
    """Test first-innings forecast at an exact validated checkpoint."""

    format: CricketFormat
    point_prediction: float
    interval_50: PredictionInterval
    interval_80: PredictionInterval
    interval_90: PredictionInterval
    checkpoint: str
    model_version: str
    context_before: str
