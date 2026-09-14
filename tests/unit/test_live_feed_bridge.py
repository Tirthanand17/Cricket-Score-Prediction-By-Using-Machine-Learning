from __future__ import annotations

import pytest
from pydantic import ValidationError

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.feed_bridge import (
    NormalizedLiveFeedEnvelope,
    eligible_checkpoint_label,
)
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
)


def _snapshot(*, legal_balls: int, format_: CricketFormat = CricketFormat.T20):
    deliveries = [
        NormalizedLiveDelivery(
            sequence=index + 1,
            runs_total=1,
            runs_batter=1,
            is_legal=True,
            wickets=0,
        )
        for index in range(legal_balls)
    ]
    return NormalizedLiveInningsSnapshot(
        provider="authorized-score-feed",
        provider_fixture_id="fixture-1",
        format=format_,
        innings_no=1,
        observed_live=True,
        match_date="2026-09-15",
        batting_team="Team A",
        bowling_team="Team B",
        venue="Ground",
        scheduled_overs=None if format_ == CricketFormat.TEST else (
            20 if format_ == CricketFormat.T20 else 50
        ),
        deliveries=deliveries,
        provider_identity_status=(
            "not_applicable" if format_ == CricketFormat.TEST else "cold_start"
        ),
    )


def test_primary_checkpoints_are_exact_and_preregistered() -> None:
    assert eligible_checkpoint_label(_snapshot(legal_balls=108)) == "after_18_overs"
    assert eligible_checkpoint_label(_snapshot(legal_balls=107)) is None
    assert (
        eligible_checkpoint_label(
            _snapshot(legal_balls=270, format_=CricketFormat.ODI)
        )
        == "after_45_overs"
    )
    assert (
        eligible_checkpoint_label(
            _snapshot(legal_balls=480, format_=CricketFormat.TEST)
        )
        == "after_80_overs"
    )


def test_diagnostic_mode_accepts_only_declared_checkpoints() -> None:
    assert eligible_checkpoint_label(_snapshot(legal_balls=36), primary_only=False) == (
        "after_6_overs"
    )
    assert eligible_checkpoint_label(_snapshot(legal_balls=37), primary_only=False) is None


def test_live_envelope_forbids_terminal_total_before_innings_finishes() -> None:
    with pytest.raises(ValidationError, match="must not expose the terminal total"):
        NormalizedLiveFeedEnvelope(
            provider="authorized-score-feed",
            provider_fixture_id="fixture-1",
            format="T20",
            status="live_first_innings",
            snapshot=_snapshot(legal_balls=108),
            final_first_innings_total=181,
        )


def test_live_envelope_requires_snapshot_identity_consistency() -> None:
    with pytest.raises(ValidationError, match="fixture id does not match"):
        NormalizedLiveFeedEnvelope(
            provider="authorized-score-feed",
            provider_fixture_id="different-fixture",
            format="T20",
            status="live_first_innings",
            snapshot=_snapshot(legal_balls=108),
        )


def test_completed_envelope_requires_verifiable_outcome_reference() -> None:
    with pytest.raises(ValidationError, match="outcome_source and outcome_reference"):
        NormalizedLiveFeedEnvelope(
            provider="authorized-score-feed",
            provider_fixture_id="fixture-1",
            format="T20",
            status="first_innings_complete",
            final_first_innings_total=181,
        )

    completed = NormalizedLiveFeedEnvelope(
        provider="authorized-score-feed",
        provider_fixture_id="fixture-1",
        format="T20",
        status="first_innings_complete",
        final_first_innings_total=181,
        outcome_source="official-scorecard",
        outcome_reference="fixture-1-final",
    )
    assert completed.final_first_innings_total == 181
