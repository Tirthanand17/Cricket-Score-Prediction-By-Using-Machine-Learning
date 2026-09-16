"""Validated request contract for T20 second-innings score forecasting."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.formats import limited_overs_balls_remaining


class T20ChasePredictionRequest(BaseModel):
    """Observed T20 chase state used by the target-aware second-innings model."""

    runs: int = Field(ge=0)
    wickets: int = Field(ge=0, le=10)
    legal_balls: int = Field(ge=1)
    scheduled_overs: int = Field(default=20, ge=1, le=20)
    balls_per_over: int = Field(default=6, ge=1, le=12)
    batting_team: str = Field(min_length=1, max_length=100)
    bowling_team: str = Field(min_length=1, max_length=100)
    venue: str | None = Field(default=None, max_length=200)
    target_runs: int = Field(ge=1)
    runs_last_6: int = Field(ge=0)
    runs_last_12: int = Field(ge=0)
    runs_last_18: int = Field(ge=0)
    wickets_last_12: int = Field(ge=0, le=10)
    dot_rate_last_12: float = Field(ge=0.0, le=1.0)
    boundary_rate_last_12: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_chase_state(self) -> "T20ChasePredictionRequest":
        balls_remaining = limited_overs_balls_remaining(
            legal_balls=self.legal_balls,
            scheduled_overs=self.scheduled_overs,
            balls_per_over=self.balls_per_over,
        )
        if balls_remaining <= 0 or self.wickets == 10:
            raise ValueError("the chase innings is already complete")
        if self.runs >= self.target_runs:
            raise ValueError("the chase target has already been reached")
        if self.runs_last_6 > self.runs_last_12:
            raise ValueError("runs_last_6 cannot exceed runs_last_12")
        if self.runs_last_12 > self.runs_last_18:
            raise ValueError("runs_last_12 cannot exceed runs_last_18")
        if self.wickets_last_12 > self.wickets:
            raise ValueError("wickets_last_12 cannot exceed current wickets")
        return self
