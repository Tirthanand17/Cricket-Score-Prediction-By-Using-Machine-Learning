"""CricLive API adapter used as a live-coverage fallback candidate.

The adapter supports live-fixture discovery plus verified detail endpoints. Delivery
normalization remains separate until a real commentary payload has been inspected.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from cricket_predictor.domain.formats import CricketFormat


class CricLiveProviderError(RuntimeError):
    """CricLive could not return usable data."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _format(value: object) -> CricketFormat | None:
    text = str(value or "").strip().lower().replace("-", "").replace("_", "")
    if "t20" in text or "twenty20" in text:
        return CricketFormat.T20
    if "odi" in text or "oneday" in text:
        return CricketFormat.ODI
    if "test" in text:
        return CricketFormat.TEST
    return None


def _data_list(payload: object) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("data", "matches", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            nested = value.get("matches")
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
    return []


def _team_name(match: dict[str, Any], side: int) -> str:
    direct_keys = (
        f"team{side}",
        f"team_{side}",
        f"team{side}_name",
        f"team_{side}_name",
        f"team{side}Name",
        "home_team" if side == 1 else "away_team",
        "homeTeam" if side == 1 else "awayTeam",
    )
    for key in direct_keys:
        value = match.get(key)
        if isinstance(value, dict):
            text = str(
                value.get("name")
                or value.get("short_name")
                or value.get("shortName")
                or value.get("title")
                or ""
            ).strip()
        else:
            text = str(value or "").strip()
        if text:
            return text

    teams = match.get("teams")
    if isinstance(teams, list) and len(teams) >= side:
        value = teams[side - 1]
        if isinstance(value, dict):
            return str(
                value.get("name")
                or value.get("short_name")
                or value.get("shortName")
                or "Team"
            ).strip()
        return str(value).strip()
    return f"Team {side}"


def _status_text(match: dict[str, Any]) -> str:
    return str(match.get("status") or match.get("match_status") or "").strip().lower()


def _is_terminal(match: dict[str, Any]) -> bool:
    status = _status_text(match)
    if str(match.get("completed") or "").strip().lower() in {"true", "1", "yes"}:
        return True
    terminal_markers = (
        "won by",
        " won",
        "completed",
        "result",
        "abandoned",
        "cancelled",
        "canceled",
        "no result",
        "drawn",
    )
    return any(marker in status for marker in terminal_markers)


def _is_live_candidate(match: dict[str, Any]) -> bool:
    if _is_terminal(match):
        return False
    status = _status_text(match)
    if not status:
        return False
    future_markers = ("preview", "scheduled", "not started", "upcoming", "starts at")
    if any(marker in status for marker in future_markers):
        return False
    live_markers = (
        "in progress",
        "live",
        "innings",
        "break",
        "lunch",
        "tea",
        "stumps",
        "drinks",
        "delayed",
        "interrupted",
    )
    return any(marker in status for marker in live_markers)


class CricLiveClient:
    """CricLive client for live-match coverage and detail diagnostics."""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None) -> None:
        self.api_key = (api_key or os.getenv("CRICLIVE_API_KEY") or "").strip()
        self.base_url = (
            base_url or os.getenv("CRICLIVE_BASE_URL") or "https://cricketliveapi.com"
        ).rstrip("/")
        self.live_path = (os.getenv("CRICLIVE_LIVE_PATH") or "/api/v1/cricket/live").strip()
        self.last_live_diagnostics: dict[str, object] = {}
        if not self.api_key:
            raise CricLiveProviderError("CRICLIVE_API_KEY is not configured")

    def _request(self, path: str) -> object:
        url = f"{self.base_url}/{path.lstrip('/')}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-API-Key": self.api_key,
                "User-Agent": "cricket-intelligence-live/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise CricLiveProviderError(
                f"CricLive returned HTTP {exc.code}",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise CricLiveProviderError("CricLive request failed") from exc

    def _raw_live_matches(self) -> list[dict[str, Any]]:
        return _data_list(self._request(self.live_path))

    def list_live_fixtures(self) -> list[dict[str, object]]:
        raw = self._raw_live_matches()
        active = [item for item in raw if _is_live_candidate(item)]
        result: list[dict[str, object]] = []
        unsupported = 0

        for match in active:
            format_ = _format(
                match.get("format")
                or match.get("matchType")
                or match.get("match_type")
                or match.get("type")
            )
            match_id = str(
                match.get("id")
                or match.get("match_id")
                or match.get("matchId")
                or ""
            ).strip()
            if format_ is None or not match_id:
                unsupported += 1
                continue
            result.append(
                {
                    "fixture_id": f"criclive:{match_id}",
                    "provider": "criclive",
                    "provider_fixture_id": match_id,
                    "format": format_.value,
                    "local_team": _team_name(match, 1),
                    "visitor_team": _team_name(match, 2),
                    "status": str(
                        match.get("status") or match.get("match_status") or "live"
                    ),
                    "starting_at": (
                        match.get("dateTimeGMT")
                        or match.get("start_time")
                        or match.get("startTime")
                    ),
                    "venue": match.get("venue"),
                    "name": match.get("name") or match.get("title"),
                }
            )

        self.last_live_diagnostics = {
            "endpoint": self.live_path,
            "raw_fixture_count": len(raw),
            "live_candidate_count": len(active),
            "supported_fixture_count": len(result),
            "unsupported_fixture_count": unsupported,
            "reason": "ready" if result else "provider_returned_no_supported_live_fixtures",
        }
        return result

    def get_fixture(self, fixture_id: str) -> dict[str, Any]:
        raw_id = fixture_id.removeprefix("criclive:")
        for match in self._raw_live_matches():
            candidate = str(
                match.get("id")
                or match.get("match_id")
                or match.get("matchId")
                or ""
            ).strip()
            if candidate == raw_id:
                return match
        raise CricLiveProviderError("CricLive fixture was not found")

    def get_scorecard(self, fixture_id: str) -> object:
        raw_id = fixture_id.removeprefix("criclive:")
        return self._request(f"/api/v1/cricket/match/{raw_id}/scorecard")

    def get_commentary(self, fixture_id: str) -> object:
        raw_id = fixture_id.removeprefix("criclive:")
        return self._request(f"/api/v1/cricket/match/{raw_id}/commentary")
