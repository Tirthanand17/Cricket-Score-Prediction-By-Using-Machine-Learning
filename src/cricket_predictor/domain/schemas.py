"""Validated request/response contracts shared by model and API layers."""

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
    recent_legal_ball_runs: list[int] = Field(default_factory=list, max_length=30)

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
