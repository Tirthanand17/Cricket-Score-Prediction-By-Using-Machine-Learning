"""Read-only safety checks before prospective live evidence collection.

The preflight never captures a prediction and never changes a model. It validates
that the normalized feed, serving runtime and evidence journal are mutually
consistent before a preregistered checkpoint is reached.
"""

from __future__ import annotations

from typing import Any

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.feed_bridge import (
    PRIMARY_CHECKPOINT_BALLS,
    NormalizedLiveFeedEnvelope,
    eligible_checkpoint_label,
    legal_ball_count,
)


def _primary_label(format_: CricketFormat, balls_per_over: int = 6) -> str:
    balls = PRIMARY_CHECKPOINT_BALLS[format_]
    if balls % balls_per_over == 0:
        return f"after_{balls // balls_per_over}_overs"
    return f"after_{balls}_legal_balls"


def _runtime_for_format(
    readiness: object,
    format_: CricketFormat,
) -> dict[str, object] | None:
    if not isinstance(readiness, dict):
        return None
    formats = readiness.get("formats")
    if not isinstance(formats, list):
        return None
    for item in formats:
        if isinstance(item, dict) and item.get("format") == format_.value:
            return item
    return None


def _fixture_records(
    records: object,
    envelope: NormalizedLiveFeedEnvelope,
) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        return []
    return [
        item
        for item in records
        if isinstance(item, dict)
        and item.get("provider") == envelope.provider
        and item.get("provider_fixture_id") == envelope.provider_fixture_id
        and item.get("cricket_format") == envelope.format.value
    ]


def assess_campaign_preflight(
    *,
    envelope: NormalizedLiveFeedEnvelope,
    readiness: object,
    records: object,
    expected_format: CricketFormat | None = None,
) -> dict[str, object]:
    """Assess whether a collector can safely operate for one normalized fixture.

    This function is deliberately pure and read-only. It does not call the
    prediction endpoint, write the journal or resolve outcomes.
    """

    errors: list[str] = []
    warnings: list[str] = []

    if expected_format is not None and envelope.format != expected_format:
        errors.append(
            "feed_format_mismatch: "
            f"expected {expected_format.value}, received {envelope.format.value}"
        )

    runtime = _runtime_for_format(readiness, envelope.format)
    if runtime is None:
        errors.append("runtime_format_missing")
    elif runtime.get("ready") is not True:
        reason = runtime.get("reason", "runtime_unavailable")
        errors.append(f"runtime_not_ready: {reason}")

    if not isinstance(records, list):
        errors.append("evidence_journal_unavailable")

    fixture_records = _fixture_records(records, envelope)
    primary_balls = PRIMARY_CHECKPOINT_BALLS[envelope.format]
    primary_label = _primary_label(envelope.format)

    match_date: str | None = None
    legal_balls: int | None = None
    exact_checkpoint: str | None = None
    capture_state: str

    if envelope.status == "live_first_innings":
        snapshot = envelope.snapshot
        if snapshot is None:
            raise AssertionError("validated live envelope lost its snapshot")
        match_date = snapshot.match_date.isoformat()
        legal_balls = legal_ball_count(snapshot)
        exact_checkpoint = eligible_checkpoint_label(snapshot, primary_only=True)
        primary_label = _primary_label(envelope.format, snapshot.balls_per_over)

        if runtime is not None and runtime.get("ready") is True:
            context_before = runtime.get("context_before")
            if isinstance(context_before, str) and context_before != match_date:
                errors.append(
                    "context_date_mismatch: "
                    f"runtime context_before={context_before}, feed match_date={match_date}"
                )

    primary_records = [
        item for item in fixture_records if item.get("checkpoint_label") == primary_label
    ]
    unresolved_primary = [
        item for item in primary_records if item.get("actual_total") is None
    ]

    if envelope.status == "live_first_innings":
        if primary_records:
            capture_state = "already_captured"
        elif legal_balls is not None and legal_balls > primary_balls:
            capture_state = "primary_checkpoint_missed"
            errors.append(
                "primary_checkpoint_missed: "
                f"observed {legal_balls} legal balls after target {primary_balls}"
            )
        elif legal_balls == primary_balls:
            capture_state = "capture_due_now"
            warnings.append("primary_checkpoint_is_due_now")
        else:
            capture_state = "waiting_for_primary_checkpoint"
    else:
        if unresolved_primary:
            capture_state = "resolution_due"
            warnings.append("first_innings_complete_with_unresolved_primary_record")
        elif primary_records:
            capture_state = "primary_record_resolved"
        else:
            capture_state = "complete_without_primary_capture"
            errors.append("first_innings_completed_without_primary_capture")

    if len(primary_records) > 1:
        errors.append("duplicate_primary_records_detected")

    remaining_legal_balls: int | None = None
    if legal_balls is not None:
        remaining_legal_balls = max(0, primary_balls - legal_balls)

    return {
        "protocol": "prospective-campaign-preflight-v1",
        "ready": not errors,
        "provider": envelope.provider,
        "provider_fixture_id": envelope.provider_fixture_id,
        "format": envelope.format.value,
        "feed_status": envelope.status,
        "match_date": match_date,
        "legal_balls": legal_balls,
        "primary_checkpoint_balls": primary_balls,
        "primary_checkpoint_label": primary_label,
        "remaining_legal_balls_to_primary": remaining_legal_balls,
        "exact_primary_checkpoint_now": exact_checkpoint,
        "capture_state": capture_state,
        "runtime": runtime,
        "fixture_record_count": len(fixture_records),
        "primary_record_count": len(primary_records),
        "unresolved_primary_record_count": len(unresolved_primary),
        "errors": errors,
        "warnings": warnings,
        "governance": {
            "prediction_created": False,
            "journal_mutated": False,
            "model_parameters_changed": False,
            "holdout_reused": False,
        },
    }
