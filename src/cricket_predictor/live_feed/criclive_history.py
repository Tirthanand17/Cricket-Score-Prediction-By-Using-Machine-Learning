"""Persistent CricLive commentary history with conservative delivery parsing."""

from __future__ import annotations

import html
import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from cricket_predictor.live_evaluation.live_state import NormalizedLiveDelivery
from cricket_predictor.live_feed.criclive import CricLiveProviderError

_TAG_RE = re.compile(r"<[^>]+>")
_RUN_RE = re.compile(r"\b([1-6])\s+runs?\b")
_WIDE_RE = re.compile(r"\b([1-9])\s+wides?\b")
_BYE_RE = re.compile(r"\b([1-6])\s+(?:leg\s+)?byes?\b")


class _CommentaryClient(Protocol):
    def get_commentary(self, fixture_id: str) -> object: ...


def _clean_text(value: object) -> str:
    return html.unescape(_TAG_RE.sub("", str(value or ""))).strip()


def _commentary_data(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


def _commentary_items(payload: object) -> list[dict[str, Any]]:
    items = _commentary_data(payload).get("commentary")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _event_key(item: dict[str, Any]) -> str:
    return "|".join(
        (
            str(item.get("timestamp") or ""),
            str(item.get("ball_metric") or ""),
            _clean_text(item.get("text")),
        )
    )


def parse_commentary_delivery(
    item: dict[str, Any],
    *,
    sequence: int,
) -> NormalizedLiveDelivery | None:
    """Parse only commentary outcomes that are unambiguous enough for model features."""
    if item.get("ball_metric") is None:
        return None
    text = _clean_text(item.get("text"))
    if " to " not in text or "," not in text:
        return None

    outcome = text.split(",", 1)[1].split(",", 1)[0].strip().lower()
    if not outcome:
        return None

    if "wide" in outcome:
        match = _WIDE_RE.search(outcome)
        runs_total = int(match.group(1)) if match else 1
        return NormalizedLiveDelivery(
            sequence=sequence,
            runs_total=runs_total,
            runs_batter=0,
            is_legal=False,
            wickets=0,
        )

    if "no ball" in outcome or "no-ball" in outcome or "noball" in outcome:
        return None

    bye_match = _BYE_RE.search(outcome)
    if bye_match:
        return NormalizedLiveDelivery(
            sequence=sequence,
            runs_total=int(bye_match.group(1)),
            runs_batter=0,
            is_legal=True,
            wickets=0,
        )

    wickets = 1 if re.search(r"\bout\b", outcome) else 0
    if "no run" in outcome:
        runs_batter = 0
    elif "four" in outcome:
        runs_batter = 4
    elif "six" in outcome:
        runs_batter = 6
    else:
        run_match = _RUN_RE.search(outcome)
        if run_match is None:
            if wickets:
                runs_batter = 0
            else:
                return None
        else:
            runs_batter = int(run_match.group(1))

    return NormalizedLiveDelivery(
        sequence=sequence,
        runs_total=runs_batter,
        runs_batter=runs_batter,
        is_legal=True,
        wickets=wickets,
    )


def normalized_recent_deliveries(
    records: list[dict[str, Any]],
    *,
    innings_id: int | None = None,
) -> list[NormalizedLiveDelivery]:
    """Return chronological, de-duplicated deliveries parsed from cached commentary."""
    filtered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in records:
        if innings_id is not None and item.get("innings_id") != innings_id:
            continue
        key = _event_key(item)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(item)

    filtered.sort(
        key=lambda item: (
            int(item.get("timestamp") or 0),
            str(item.get("ball_metric") or ""),
        )
    )
    deliveries: list[NormalizedLiveDelivery] = []
    for item in filtered:
        parsed = parse_commentary_delivery(item, sequence=len(deliveries) + 1)
        if parsed is not None:
            deliveries.append(parsed)
    return deliveries


def commentary_coverage(
    records: list[dict[str, Any]],
    *,
    innings_id: int | None = None,
) -> dict[str, object]:
    deliveries = normalized_recent_deliveries(records, innings_id=innings_id)
    legal = sum(item.is_legal for item in deliveries)
    return {
        "parsed_deliveries": len(deliveries),
        "legal_deliveries": legal,
        "required_legal_deliveries": 61,
        "odi_recent_window_ready": legal >= 61,
    }


class CricLiveCommentaryCache:
    """Persist commentary snapshots and avoid repeated provider calls after HTTP 429."""

    def __init__(self, root: str | Path | None = None) -> None:
        configured = (
            root
            or os.getenv("CRICLIVE_HISTORY_DIR")
            or "data/live_runtime/criclive_history"
        )
        self.root = Path(configured)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = max(
            60,
            int(os.getenv("CRICLIVE_429_COOLDOWN_SECONDS", "21600")),
        )
        self.min_poll_seconds = max(
            30,
            int(os.getenv("CRICLIVE_COMMENTARY_POLL_SECONDS", "300")),
        )

    def _path(self, fixture_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", fixture_id.removeprefix("criclive:"))
        return self.root / f"{safe}.json"

    def load(self, fixture_id: str) -> dict[str, Any]:
        path = self._path(fixture_id)
        if not path.is_file():
            return {"fixture_id": fixture_id, "records": [], "blocked_until": None}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"fixture_id": fixture_id, "records": [], "blocked_until": None}
        if not isinstance(payload, dict):
            return {"fixture_id": fixture_id, "records": [], "blocked_until": None}
        payload.setdefault("fixture_id", fixture_id)
        payload.setdefault("records", [])
        payload.setdefault("blocked_until", None)
        return payload

    def _save(self, fixture_id: str, payload: dict[str, Any]) -> None:
        path = self._path(fixture_id)
        temp = path.with_suffix(".tmp")
        serialized = json.dumps(payload, indent=2, sort_keys=True, default=str)
        temp.write_text(serialized, encoding="utf-8")
        temp.replace(path)

    @staticmethod
    def _parse_time(value: object) -> datetime | None:
        if not isinstance(value, str) or not value:
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

    def merge(self, fixture_id: str, incoming: list[dict[str, Any]]) -> dict[str, Any]:
        state = self.load(fixture_id)
        existing = [item for item in state.get("records", []) if isinstance(item, dict)]
        combined = existing + incoming
        deduped: dict[str, dict[str, Any]] = {}
        for item in combined:
            deduped[_event_key(item)] = item
        records = list(deduped.values())
        records.sort(key=lambda item: int(item.get("timestamp") or 0))
        state["records"] = records
        state["updated_at"] = datetime.now(UTC).isoformat()
        state["blocked_until"] = None
        self._save(fixture_id, state)
        return state

    def collect(
        self,
        client: _CommentaryClient,
        fixture_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = now or datetime.now(UTC)
        state = self.load(fixture_id)
        blocked_at = self._parse_time(state.get("blocked_until"))
        if blocked_at is not None and current < blocked_at:
            state["collection_status"] = "cooldown"
            state["coverage"] = commentary_coverage(
                [item for item in state.get("records", []) if isinstance(item, dict)]
            )
            return state

        last_capture = self._parse_time(state.get("last_provider_capture_at"))
        if last_capture is not None and current - last_capture < timedelta(
            seconds=self.min_poll_seconds
        ):
            state["collection_status"] = "cached"
            miniscore = state.get("latest_miniscore")
            innings_id = miniscore.get("innings_id") if isinstance(miniscore, dict) else None
            state["coverage"] = commentary_coverage(
                [item for item in state.get("records", []) if isinstance(item, dict)],
                innings_id=innings_id if isinstance(innings_id, int) else None,
            )
            return state

        try:
            payload = client.get_commentary(fixture_id)
        except CricLiveProviderError as exc:
            if exc.status_code == 429 or "HTTP 429" in str(exc):
                blocked_until = current + timedelta(seconds=self.cooldown_seconds)
                state["blocked_until"] = blocked_until.isoformat()
                state["collection_status"] = "rate_limited"
                state["last_error"] = "CricLive returned HTTP 429"
                state["coverage"] = commentary_coverage(
                    [item for item in state.get("records", []) if isinstance(item, dict)]
                )
                self._save(fixture_id, state)
                return state
            raise

        incoming = _commentary_items(payload)
        data = _commentary_data(payload)
        state = self.merge(fixture_id, incoming)
        miniscore = data.get("miniscore")
        match_header = data.get("match_header")
        if isinstance(miniscore, dict):
            state["latest_miniscore"] = miniscore
        if isinstance(match_header, dict):
            state["latest_match_header"] = match_header
        state["last_provider_capture_at"] = current.isoformat()
        state["collection_status"] = "updated"
        state["last_batch_count"] = len(incoming)
        innings_id = miniscore.get("innings_id") if isinstance(miniscore, dict) else None
        state["coverage"] = commentary_coverage(
            [item for item in state.get("records", []) if isinstance(item, dict)],
            innings_id=innings_id if isinstance(innings_id, int) else None,
        )
        self._save(fixture_id, state)
        return state
