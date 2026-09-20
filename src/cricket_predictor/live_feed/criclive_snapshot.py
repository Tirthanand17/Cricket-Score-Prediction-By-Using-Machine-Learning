"""Build exact ODI live snapshots from cached CricLive commentary evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
)
from cricket_predictor.live_feed.criclive_history import parse_commentary_delivery

_BALL_METRIC_RE = re.compile(r"^(\d+)\.([0-9]+)$")


class CricLiveSnapshotNotReady(ValueError):
    """Cached CricLive evidence is not yet sufficient for an exact model snapshot."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class _ParsedEvent:
    timestamp: int
    ball_index: int | None
    delivery: NormalizedLiveDelivery
    raw: dict[str, Any]


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: object, *, field: str) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CricLiveSnapshotNotReady(
            "invalid_provider_state",
            f"CricLive {field} is unavailable or invalid",
        ) from exc


def _legal_balls_from_overs(value: object, *, balls_per_over: int = 6) -> int:
    text = str(value or "").strip()
    match = _BALL_METRIC_RE.fullmatch(text)
    if match is None:
        raise CricLiveSnapshotNotReady(
            "invalid_provider_state",
            "CricLive overs value is unavailable or invalid",
        )
    completed_overs = int(match.group(1))
    ball_in_over = int(match.group(2))
    if ball_in_over < 0 or ball_in_over > balls_per_over:
        raise CricLiveSnapshotNotReady(
            "invalid_provider_state",
            "CricLive overs value contains an invalid legal-ball position",
        )
    return completed_overs * balls_per_over + ball_in_over


def _ball_index(value: object, *, balls_per_over: int = 6) -> int | None:
    match = _BALL_METRIC_RE.fullmatch(str(value or "").strip())
    if match is None:
        return None
    completed_overs = int(match.group(1))
    ball_in_over = int(match.group(2))
    if ball_in_over < 1 or ball_in_over > balls_per_over:
        return None
    return completed_overs * balls_per_over + ball_in_over


def _looks_like_delivery(item: dict[str, Any]) -> bool:
    text = re.sub(r"<[^>]+>", "", str(item.get("text") or ""))
    return item.get("ball_metric") is not None and " to " in text and "," in text


def _event_identity(item: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(item.get("timestamp") or ""),
        str(item.get("ball_metric") or ""),
        str(item.get("text") or ""),
    )


def _parsed_events(records: list[dict[str, Any]], innings_id: int) -> list[_ParsedEvent]:
    seen: set[tuple[str, str, str]] = set()
    result: list[_ParsedEvent] = []
    for item in records:
        if item.get("innings_id") != innings_id:
            continue
        identity = _event_identity(item)
        if identity in seen:
            continue
        seen.add(identity)
        parsed = parse_commentary_delivery(item, sequence=1)
        if parsed is None:
            continue
        index = _ball_index(item.get("ball_metric")) if parsed.is_legal else None
        if parsed.is_legal and index is None:
            continue
        result.append(
            _ParsedEvent(
                timestamp=int(item.get("timestamp") or 0),
                ball_index=index,
                delivery=parsed,
                raw=item,
            )
        )
    result.sort(key=lambda item: item.timestamp)
    return result


def _team_pair(
    miniscore: dict[str, Any],
    header: dict[str, Any],
) -> tuple[str, str]:
    batting_id = miniscore.get("bat_team_id")
    team1 = _dict(header.get("team1"))
    team2 = _dict(header.get("team2"))
    team1_id = team1.get("id")
    team2_id = team2.get("id")
    if batting_id == team1_id:
        batting, bowling = team1, team2
    elif batting_id == team2_id:
        batting, bowling = team2, team1
    else:
        raise CricLiveSnapshotNotReady(
            "team_identity_unavailable",
            "CricLive batting team could not be matched to the match header",
        )
    batting_name = str(batting.get("name") or "").strip()
    bowling_name = str(bowling.get("name") or "").strip()
    if not batting_name or not bowling_name:
        raise CricLiveSnapshotNotReady(
            "team_identity_unavailable",
            "CricLive team names are unavailable",
        )
    return batting_name, bowling_name


def _player_fields(value: object) -> tuple[str | None, str | None]:
    player = _dict(value)
    raw_id = player.get("id")
    raw_name = str(player.get("name") or "").strip()
    player_id = str(raw_id) if raw_id is not None else None
    return player_id, raw_name or None


def build_criclive_odi_snapshot(
    fixture_id: str,
    cache_state: dict[str, Any],
    *,
    match_date: date | None = None,
    venue: str | None = None,
    scheduled_overs: int = 50,
) -> NormalizedLiveInningsSnapshot:
    """Build an exact first-innings ODI snapshot from cached provider evidence."""
    miniscore = _dict(cache_state.get("latest_miniscore"))
    header = _dict(cache_state.get("latest_match_header"))
    if not miniscore or not header:
        raise CricLiveSnapshotNotReady(
            "metadata_unavailable",
            "CricLive live metadata has not been cached yet",
        )

    format_text = str(miniscore.get("match_format") or header.get("format") or "").upper()
    if format_text != CricketFormat.ODI.value:
        raise CricLiveSnapshotNotReady(
            "unsupported_format",
            "CricLive cached snapshot bridge currently supports ODI only",
        )

    innings_id = _int(miniscore.get("innings_id"), field="innings_id")
    if innings_id != 1:
        raise CricLiveSnapshotNotReady(
            "unsupported_innings",
            "unified innings-total prediction currently supports first innings only",
        )

    state_text = str(miniscore.get("state") or header.get("state") or "").strip().lower()
    if state_text and "progress" not in state_text and "live" not in state_text:
        raise CricLiveSnapshotNotReady(
            "not_live",
            "CricLive cached match state is not live",
        )

    current_runs = _int(miniscore.get("bat_team_score"), field="bat_team_score")
    current_wickets = _int(miniscore.get("bat_team_wickets"), field="bat_team_wickets")
    current_legal_balls = _legal_balls_from_overs(miniscore.get("overs"))
    if current_legal_balls < 61:
        raise CricLiveSnapshotNotReady(
            "warming_up_live_history",
            "ODI live history needs at least 61 legal-ball endpoints",
        )

    raw_records = cache_state.get("records")
    records = [item for item in raw_records if isinstance(item, dict)] if isinstance(
        raw_records, list
    ) else []
    events = _parsed_events(records, innings_id)
    if not events:
        raise CricLiveSnapshotNotReady(
            "warming_up_live_history",
            "no parsed CricLive deliveries are cached for the current innings",
        )

    latest_legal: dict[int, _ParsedEvent] = {}
    for event in events:
        if event.delivery.is_legal and event.ball_index is not None:
            latest_legal[event.ball_index] = event

    baseline_index = current_legal_balls - 60
    expected_indices = list(range(baseline_index, current_legal_balls + 1))
    missing = [index for index in expected_indices if index not in latest_legal]
    if missing:
        raise CricLiveSnapshotNotReady(
            "warming_up_live_history",
            "cached CricLive commentary does not yet contain 61 consecutive legal endpoints",
        )

    baseline_event = latest_legal[baseline_index]
    current_event = latest_legal[current_legal_balls]
    if any(event.timestamp > current_event.timestamp for event in events):
        raise CricLiveSnapshotNotReady(
            "not_legal_endpoint",
            "latest CricLive scoring event is not the cached legal-ball endpoint",
        )

    recent_events: list[_ParsedEvent] = []
    for event in events:
        if event.timestamp < baseline_event.timestamp or event.timestamp > current_event.timestamp:
            continue
        if event.delivery.is_legal:
            if event.ball_index is None or latest_legal.get(event.ball_index) is not event:
                continue
        recent_events.append(event)

    if not recent_events or not recent_events[-1].delivery.is_legal:
        raise CricLiveSnapshotNotReady(
            "not_legal_endpoint",
            "latest CricLive scoring event is not a legal-ball endpoint",
        )

    for item in records:
        if item.get("innings_id") != innings_id or not _looks_like_delivery(item):
            continue
        timestamp = int(item.get("timestamp") or 0)
        if timestamp <= baseline_event.timestamp or timestamp > current_event.timestamp:
            continue
        if parse_commentary_delivery(item, sequence=1) is None:
            raise CricLiveSnapshotNotReady(
                "unsupported_recent_delivery",
                "recent CricLive window contains a delivery outcome that cannot be parsed exactly",
            )

    deliveries = [
        event.delivery.model_copy(update={"sequence": sequence})
        for sequence, event in enumerate(recent_events, start=1)
    ]
    batting_team, bowling_team = _team_pair(miniscore, header)
    batter_id, batter_name = _player_fields(miniscore.get("striker"))
    non_striker_id, non_striker_name = _player_fields(miniscore.get("non_striker"))
    bowler_id, bowler_name = _player_fields(miniscore.get("bowler_striker"))
    provider_venue = str(header.get("venue") or "").strip() or None

    return NormalizedLiveInningsSnapshot(
        provider="criclive",
        provider_fixture_id=fixture_id.removeprefix("criclive:"),
        format=CricketFormat.ODI,
        match_date=match_date or datetime.now(UTC).date(),
        innings_no=1,
        observed_live=True,
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue or provider_venue,
        scheduled_overs=scheduled_overs,
        balls_per_over=6,
        deliveries=deliveries,
        current_runs=current_runs,
        current_wickets=current_wickets,
        current_legal_balls=current_legal_balls,
        batter_id=batter_id,
        non_striker_id=non_striker_id,
        bowler_id=bowler_id,
        batter_name=batter_name,
        non_striker_name=non_striker_name,
        bowler_name=bowler_name,
        provider_identity_status="provider_native_ids",
    )
