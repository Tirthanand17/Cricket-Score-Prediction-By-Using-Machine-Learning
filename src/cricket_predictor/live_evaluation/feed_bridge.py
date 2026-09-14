"""Provider-neutral automation primitives for prospective live evaluation.

The bridge deliberately accepts a normalized cricket score feed instead of tying
research evidence to one vendor.  A feed adapter may run outside this project, but
it must emit this small contract and must not provide a completed innings as a
"live" snapshot.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import NormalizedLiveInningsSnapshot

LIVE_FEED_PROTOCOL = "normalized-cricket-live-feed-v1"

PRIMARY_CHECKPOINT_BALLS: dict[CricketFormat, int] = {
    CricketFormat.T20: 108,
    CricketFormat.ODI: 270,
    CricketFormat.TEST: 480,
}

DIAGNOSTIC_CHECKPOINT_BALLS: dict[CricketFormat, tuple[int, ...]] = {
    CricketFormat.T20: (36, 60, 90, 108),
    CricketFormat.ODI: (60, 120, 180, 240, 270),
    CricketFormat.TEST: (120, 240, 360, 480, 600),
}


class NormalizedLiveFeedEnvelope(BaseModel):
    """One polling response from an authorized normalized live-score source."""

    protocol: Literal["normalized-cricket-live-feed-v1"] = LIVE_FEED_PROTOCOL
    provider: str = Field(min_length=1, max_length=64)
    provider_fixture_id: str = Field(min_length=1, max_length=128)
    format: CricketFormat
    status: Literal["live_first_innings", "first_innings_complete"]
    snapshot: NormalizedLiveInningsSnapshot | None = None
    final_first_innings_total: int | None = Field(default=None, ge=0, le=2000)
    outcome_source: str | None = Field(default=None, min_length=1, max_length=64)
    outcome_reference: str | None = Field(default=None, min_length=1, max_length=500)
    raw_provider_snapshot: dict[str, object] | None = None

    @model_validator(mode="after")
    def validate_state(self) -> NormalizedLiveFeedEnvelope:
        if self.status == "live_first_innings":
            if self.snapshot is None:
                raise ValueError("live_first_innings requires snapshot")
            if self.final_first_innings_total is not None:
                raise ValueError("live_first_innings must not expose the terminal total")
            if self.snapshot.provider != self.provider:
                raise ValueError("snapshot provider does not match feed envelope")
            if self.snapshot.provider_fixture_id != self.provider_fixture_id:
                raise ValueError("snapshot fixture id does not match feed envelope")
            if self.snapshot.format != self.format:
                raise ValueError("snapshot format does not match feed envelope")
            return self

        if self.final_first_innings_total is None:
            raise ValueError("first_innings_complete requires final_first_innings_total")
        if self.outcome_source is None or self.outcome_reference is None:
            raise ValueError(
                "first_innings_complete requires outcome_source and outcome_reference"
            )
        return self


def legal_ball_count(snapshot: NormalizedLiveInningsSnapshot) -> int:
    return sum(delivery.is_legal for delivery in snapshot.deliveries)


def eligible_checkpoint_label(
    snapshot: NormalizedLiveInningsSnapshot,
    *,
    primary_only: bool = True,
) -> str | None:
    """Return an exact preregistered checkpoint label or None.

    The collector intentionally does not interpolate or reconstruct a missed state.
    A provider poll must contain an exact legal-ball endpoint so player/state identity
    remains the same information that was observable at prediction time.
    """
    balls = legal_ball_count(snapshot)
    allowed = (
        (PRIMARY_CHECKPOINT_BALLS[snapshot.format],)
        if primary_only
        else DIAGNOSTIC_CHECKPOINT_BALLS[snapshot.format]
    )
    if balls not in allowed:
        return None
    if balls % snapshot.balls_per_over == 0:
        return f"after_{balls // snapshot.balls_per_over}_overs"
    return f"after_{balls}_legal_balls"
