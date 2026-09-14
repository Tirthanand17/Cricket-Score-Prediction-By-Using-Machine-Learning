from __future__ import annotations

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.campaign_preflight import (
    assess_campaign_preflight,
)
from cricket_predictor.live_evaluation.feed_bridge import NormalizedLiveFeedEnvelope


def _live_envelope(legal_balls: int = 12) -> NormalizedLiveFeedEnvelope:
    deliveries = [
        {
            "sequence": index + 1,
            "runs_total": 1 if index % 3 == 0 else 0,
            "runs_batter": 1 if index % 3 == 0 else 0,
            "is_legal": True,
            "wickets": 0,
        }
        for index in range(legal_balls)
    ]
    return NormalizedLiveFeedEnvelope.model_validate(
        {
            "protocol": "normalized-cricket-live-feed-v1",
            "provider": "authorized-feed",
            "provider_fixture_id": "fixture-1",
            "format": "T20",
            "status": "live_first_innings",
            "snapshot": {
                "provider": "authorized-feed",
                "provider_fixture_id": "fixture-1",
                "format": "T20",
                "match_date": "2026-09-15",
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "venue": "Ground",
                "scheduled_overs": 20,
                "deliveries": deliveries,
                "provider_identity_status": "cold_start",
            },
        }
    )


def _readiness(context_before: str = "2026-09-15") -> dict[str, object]:
    return {
        "status": "ready",
        "all_formats_ready": True,
        "formats": [
            {
                "format": "T20",
                "ready": True,
                "reason": "ready",
                "model_version": "t20-frozen-test",
                "context_before": context_before,
            },
            {"format": "ODI", "ready": True, "reason": "ready"},
            {"format": "TEST", "ready": True, "reason": "ready"},
        ],
    }


def test_preflight_ready_before_primary_checkpoint() -> None:
    report = assess_campaign_preflight(
        envelope=_live_envelope(12),
        readiness=_readiness(),
        records=[],
        expected_format=CricketFormat.T20,
    )

    assert report["ready"] is True
    assert report["capture_state"] == "waiting_for_primary_checkpoint"
    assert report["remaining_legal_balls_to_primary"] == 96
    assert report["primary_checkpoint_label"] == "after_18_overs"
    assert report["errors"] == []


def test_preflight_fails_on_stale_context_date() -> None:
    report = assess_campaign_preflight(
        envelope=_live_envelope(12),
        readiness=_readiness("2026-09-14"),
        records=[],
    )

    assert report["ready"] is False
    assert any(
        str(error).startswith("context_date_mismatch") for error in report["errors"]
    )


def test_preflight_marks_exact_primary_checkpoint_due() -> None:
    report = assess_campaign_preflight(
        envelope=_live_envelope(108),
        readiness=_readiness(),
        records=[],
    )

    assert report["ready"] is True
    assert report["capture_state"] == "capture_due_now"
    assert report["exact_primary_checkpoint_now"] == "after_18_overs"
    assert "primary_checkpoint_is_due_now" in report["warnings"]


def test_preflight_fails_when_primary_checkpoint_was_missed() -> None:
    report = assess_campaign_preflight(
        envelope=_live_envelope(109),
        readiness=_readiness(),
        records=[],
    )

    assert report["ready"] is False
    assert report["capture_state"] == "primary_checkpoint_missed"
    assert any(
        str(error).startswith("primary_checkpoint_missed")
        for error in report["errors"]
    )


def test_preflight_allows_post_checkpoint_when_primary_was_captured() -> None:
    records = [
        {
            "provider": "authorized-feed",
            "provider_fixture_id": "fixture-1",
            "cricket_format": "T20",
            "checkpoint_label": "after_18_overs",
            "actual_total": None,
        }
    ]
    report = assess_campaign_preflight(
        envelope=_live_envelope(109),
        readiness=_readiness(),
        records=records,
    )

    assert report["ready"] is True
    assert report["capture_state"] == "already_captured"
    assert report["unresolved_primary_record_count"] == 1


def test_preflight_completed_innings_requires_existing_capture() -> None:
    envelope = NormalizedLiveFeedEnvelope.model_validate(
        {
            "protocol": "normalized-cricket-live-feed-v1",
            "provider": "authorized-feed",
            "provider_fixture_id": "fixture-1",
            "format": "T20",
            "status": "first_innings_complete",
            "final_first_innings_total": 184,
            "outcome_source": "official-scorecard",
            "outcome_reference": "fixture-1-final",
        }
    )

    missing = assess_campaign_preflight(
        envelope=envelope,
        readiness=_readiness(),
        records=[],
    )
    assert missing["ready"] is False
    assert missing["capture_state"] == "complete_without_primary_capture"

    existing = assess_campaign_preflight(
        envelope=envelope,
        readiness=_readiness(),
        records=[
            {
                "provider": "authorized-feed",
                "provider_fixture_id": "fixture-1",
                "cricket_format": "T20",
                "checkpoint_label": "after_18_overs",
                "actual_total": None,
            }
        ],
    )
    assert existing["ready"] is True
    assert existing["capture_state"] == "resolution_due"


def test_preflight_expected_format_mismatch_fails() -> None:
    report = assess_campaign_preflight(
        envelope=_live_envelope(12),
        readiness=_readiness(),
        records=[],
        expected_format=CricketFormat.ODI,
    )

    assert report["ready"] is False
    assert any(str(error).startswith("feed_format_mismatch") for error in report["errors"])
