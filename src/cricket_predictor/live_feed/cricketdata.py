"""CricketData/CricAPI live-provider adapter.

This adapter is intentionally provider-isolated. It currently implements live-match
Discovery and scorecard retrieval without inventing ball-by-ball state. The production
prediction path should only consume this provider after its detailed delivery payload
has been inspected and normalized into ``NormalizedLiveInningsSnapshot``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from cricket_predictor.domain.formats import CricketFormat


class CricketDataProviderError(RuntimeError):
    """CricketData could not return usable data."""


def _format(value: object) -> CricketFormat | None:
    text = str(value or "").strip().lower().replace("-", "").replace("_", "")
    if text in {"t20", "t20i", "twenty20", "twenty20international"} or "t20" in text:
        return CricketFormat.T20
    if text in {"odi", "oneday", "onedayinternational"} or "odi" in text:
        return CricketFormat.ODI
    if text == "test" or "test" in text:
        return CricketFormat.TEST
    return None


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _team_names(match: dict[str, Any]) -> tuple[str, str]:
    teams = match.get("teams")
    if isinstance(teams, list):
        names = [str(item).strip() for item in teams if str(item).strip()]
        if len(names) >= 2:
            return names[0], names[1]

    team_info = match.get("teamInfo")
    if isinstance(team_info, list):
        names = [
            str(item.get("name") or item.get("shortname") or "").strip()
            for item in team_info
            if isinstance(item, dict)
        ]
        names = [item for item in names if item]
        if len(names) >= 2:
            return names[0], names[1]

    return "Team 1", "Team 2"


def _is_live(match: dict[str, Any]) -> bool:
    if _truthy(match.get("matchEnded")):
        return False
    if _truthy(match.get("matchStarted")):
        return True
    status = str(match.get("status") or "").strip().lower()
    if not status:
        return False
    terminal = ("won by", "drawn", "abandoned", "cancelled", "canceled", "no result")
    future = ("starts at", "match starts", "scheduled", "not started")
    return not any(marker in status for marker in (*terminal, *future))


class CricketDataClient:
    """Minimal CricketData client used as a coverage fallback candidate."""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None) -> None:
        self.api_key = (api_key or os.getenv("CRICKETDATA_API_KEY") or "").strip()
        self.base_url = (
            base_url
            or os.getenv("CRICKETDATA_BASE_URL")
            or "https://api.cricapi.com/v1"
        ).rstrip("/")
        self.last_live_diagnostics: dict[str, object] = {}
        if not self.api_key:
            raise CricketDataProviderError("CRICKETDATA_API_KEY is not configured")

    def _request(self, path: str, *, params: dict[str, object] | None = None) -> object:
        query_params: dict[str, object] = {"apikey": self.api_key}
        if params:
            query_params.update(params)
        query = urllib.parse.urlencode(query_params)
        url = f"{self.base_url}/{path.lstrip('/')}?{query}"
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "cricket-intelligence-live/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise CricketDataProviderError(
                f"CricketData returned HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise CricketDataProviderError("CricketData request failed") from exc

        if isinstance(payload, dict) and str(payload.get("status") or "").lower() == "failure":
            reason = str(payload.get("reason") or payload.get("message") or "provider failure")
            raise CricketDataProviderError(f"CricketData request failed: {reason}")
        return payload

    def current_matches(self) -> list[dict[str, Any]]:
        payload = self._request("/currentMatches", params={"offset": 0})
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    def list_live_fixtures(self) -> list[dict[str, object]]:
        raw = self.current_matches()
        candidates = [item for item in raw if _is_live(item)]
        result: list[dict[str, object]] = []
        unsupported = 0

        for match in candidates:
            format_ = _format(match.get("matchType") or match.get("type"))
            if format_ is None:
                unsupported += 1
                continue
            match_id = str(match.get("id") or "").strip()
            if not match_id:
                unsupported += 1
                continue
            local, visitor = _team_names(match)
            result.append(
                {
                    "fixture_id": f"cricketdata:{match_id}",
                    "provider": "cricketdata",
                    "provider_fixture_id": match_id,
                    "format": format_.value,
                    "local_team": local,
                    "visitor_team": visitor,
                    "status": str(match.get("status") or "live"),
                    "starting_at": match.get("dateTimeGMT") or match.get("date"),
                    "venue": match.get("venue"),
                    "name": match.get("name"),
                }
            )

        self.last_live_diagnostics = {
            "raw_fixture_count": len(raw),
            "live_candidate_count": len(candidates),
            "supported_fixture_count": len(result),
            "unsupported_fixture_count": unsupported,
            "reason": "ready" if result else "provider_returned_no_supported_live_fixtures",
        }
        return result

    def get_current_match(self, fixture_id: str) -> dict[str, Any]:
        raw_id = fixture_id.removeprefix("cricketdata:")
        for match in self.current_matches():
            if str(match.get("id") or "") == raw_id:
                return match
        raise CricketDataProviderError("CricketData live fixture was not found")

    def get_scorecard(self, fixture_id: str) -> dict[str, Any]:
        raw_id = fixture_id.removeprefix("cricketdata:")
        payload = self._request("/match_scorecard", params={"id": raw_id, "offset": 0})
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, dict):
            raise CricketDataProviderError("CricketData scorecard payload is unavailable")
        return data
