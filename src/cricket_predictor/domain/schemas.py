"""Validated request/response contracts shared by model and API layers."""

from datetime import date

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.formats import CricketFormat, limited_overs_balls_remaining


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
