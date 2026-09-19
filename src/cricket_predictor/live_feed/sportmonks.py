"""Server-side Sportmonks cricket adapter for live innings prediction.

Only score, ball-by-ball, team, player and venue data are consumed. API credentials
remain server-side and are never returned to the frontend.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from typing import Any

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
)


class SportmonksProviderError(RuntimeError):
    """The upstream live cricket provider could not return usable data."""


def _integer(value: object, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def _format(value: object) -> CricketFormat | None:
    text = str(value or "").upper().replace("-", "").replace("_", "")
    if "T20" in text:
        return CricketFormat.T20
    if "ODI" in text or "ONEDAY" in text:
        return CricketFormat.ODI
    if "TEST" in text:
        return CricketFormat.TEST
    return None


def _fixture_format(fixture: dict[str, Any]) -> CricketFormat | None:
    candidates: list[object] = [fixture.get("type"), fixture.get("format")]
    league = fixture.get("league")
    if isinstance(league, dict):
        candidates.extend((league.get("code"), league.get("name"), league.get("type")))
    for candidate in candidates:
        format_ = _format(candidate)
        if format_ is not None:
            return format_
    return None


def _is_live_status(value: object) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return False
    innings_markers = ("1st innings", "2nd innings", "3rd innings", "4th innings")
    if any(marker in text for marker in innings_markers):
        return True
    return text in {
        "innings break",
        "tea break",
        "lunch",
        "dinner",
        "stump day 1",
        "stump day 2",
        "stump day 3",
        "stump day 4",
        "int.",
        "interrupted",
    }


def _full_name(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    for key in ("fullname", "full_name", "name", "display_name"):
        candidate = value.get(key)
        if candidate:
            return str(candidate)
    first = str(value.get("firstname") or "").strip()
    last = str(value.get("lastname") or "").strip()
    combined = f"{first} {last}".strip()
    return combined or None


def _team_name(fixture: dict[str, Any], side: str) -> str:
    nested = fixture.get(side)
    if isinstance(nested, dict):
        name = nested.get("name") or nested.get("code")
        if name:
            return str(name)
    fallback = fixture.get(f"{side}_name")
    return str(fallback) if fallback else side.replace("team", " team").title()


def _lineup_names(fixture: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for player in fixture.get("lineup") or []:
        if not isinstance(player, dict):
            continue
        player_id = player.get("id")
        name = _full_name(player)
        if player_id is not None and name:
            result[str(player_id)] = name
    return result


def _score(ball: dict[str, Any]) -> dict[str, Any]:
    score = ball.get("score")
    return score if isinstance(score, dict) else {}


def _is_legal(ball: dict[str, Any]) -> bool:
    score = _score(ball)
    name = str(score.get("name") or "").lower()
    is_wide = "wide" in name
    is_no_ball = (
        _integer(score.get("noball")) > 0
        or _integer(score.get("noball_runs")) > 0
        or "no ball" in name
        or "no-ball" in name
    )
    return not is_wide and not is_no_ball


def _runs_total(ball: dict[str, Any]) -> int:
    score = _score(ball)
    return max(0, _integer(score.get("runs")))


def _runs_batter(ball: dict[str, Any]) -> int:
    score = _score(ball)
    name = str(score.get("name") or "").lower()
    total = _runs_total(ball)
    if "wide" in name:
        return 0
    byes = max(0, _integer(score.get("bye")))
    leg_byes = max(0, _integer(score.get("leg_bye")))
    no_ball = 1 if (
        _integer(score.get("noball")) > 0
        or _integer(score.get("noball_runs")) > 0
        or "no ball" in name
        or "no-ball" in name
    ) else 0
    return max(0, total - byes - leg_byes - no_ball)


def _wickets(ball: dict[str, Any]) -> int:
    score = _score(ball)
    if not bool(score.get("is_wicket")):
        return 0
    if score.get("out") is False:
        return 0
    return 1


def _scoreboard_innings(value: object) -> int | None:
    text = str(value or "").strip().upper()
    if text.startswith("S") and text[1:].isdigit():
        number = int(text[1:])
        return number if 1 <= number <= 4 else None
    return None


def _active_innings_no(fixture: dict[str, Any]) -> int:
    balls = [item for item in fixture.get("balls") or [] if isinstance(item, dict)]
    explicit = [
        innings
        for innings in (_scoreboard_innings(item.get("scoreboard")) for item in balls)
        if innings is not None
    ]
    if explicit:
        return max(explicit)

    state = f"{fixture.get('status') or ''} {fixture.get('note') or ''}".lower()
    for number, markers in (
        (4, ("4th innings", "fourth innings")),
        (3, ("3rd innings", "third innings")),
        (2, ("2nd innings", "second innings")),
    ):
        if any(marker in state for marker in markers):
            return number
    return 1


def _innings_balls(fixture: dict[str, Any], innings_no: int) -> list[dict[str, Any]]:
    balls = [item for item in fixture.get("balls") or [] if isinstance(item, dict)]
    explicit_scoreboards = {
        innings
        for innings in (_scoreboard_innings(item.get("scoreboard")) for item in balls)
        if innings is not None
    }
    if explicit_scoreboards:
        selected = [
            item
            for item in balls
            if _scoreboard_innings(item.get("scoreboard")) == innings_no
        ]
    else:
        selected = balls

    if not selected:
        raise SportmonksProviderError(f"live fixture has no innings {innings_no} ball data yet")

    if all(item.get("id") is not None for item in selected):
        selected = sorted(selected, key=lambda item: _integer(item.get("id")))

    last_legal = -1
    for index, ball in enumerate(selected):
        if _is_legal(ball):
            last_legal = index
    if last_legal < 0:
        raise SportmonksProviderError(
            f"innings {innings_no} has not completed a legal delivery yet"
        )
    return selected[: last_legal + 1]


def _run_row_innings(row: dict[str, Any]) -> int | None:
    for key in ("inning", "innings", "innings_no", "inning_no"):
        value = row.get(key)
        if value not in (None, ""):
            number = _integer(value)
            if 1 <= number <= 4:
                return number
    return _scoreboard_innings(row.get("scoreboard"))


def _first_innings_total(fixture: dict[str, Any]) -> int | None:
    for row in fixture.get("runs") or []:
        if not isinstance(row, dict) or _run_row_innings(row) != 1:
            continue
        score = _integer(row.get("score"), -1)
        if score >= 0:
            return score

    first_balls = [
        item
        for item in fixture.get("balls") or []
        if isinstance(item, dict) and _scoreboard_innings(item.get("scoreboard")) == 1
    ]
    if first_balls:
        return sum(_runs_total(ball) for ball in first_balls)
    return None


def _dl_data_is_populated(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    return any(value.get(key) not in (None, "") for key in ("score", "overs", "target"))


def _has_revised_target(fixture: dict[str, Any]) -> bool:
    if _dl_data_is_populated(fixture.get("localteam_dl_data")):
        return True
    if _dl_data_is_populated(fixture.get("visitorteam_dl_data")):
        return True
    text = f"{fixture.get('status') or ''} {fixture.get('note') or ''}".lower()
    return any(marker in text for marker in ("dls", "d/l", "duckworth"))


def _scheduled_overs(fixture: dict[str, Any], format_: CricketFormat) -> int | None:
    if format_ == CricketFormat.TEST:
        return None
    default = 20 if format_ == CricketFormat.T20 else 50
    for key in ("rpc_overs", "overs", "scheduled_overs"):
        value = _integer(fixture.get(key))
        if 1 <= value <= default:
            return value
    return default


def _match_date(fixture: dict[str, Any]) -> date:
    raw = str(fixture.get("starting_at") or fixture.get("date") or "")[:10]
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise SportmonksProviderError("fixture does not expose a valid match date") from exc


def _player_name(ball: dict[str, Any], role: str, lineup: dict[str, str]) -> str | None:
    nested = ball.get(role)
    nested_name = _full_name(nested)
    if nested_name:
        return nested_name
    id_key = "batsman_id" if role == "batsman" else "bowler_id"
    player_id = ball.get(id_key)
    return lineup.get(str(player_id)) if player_id is not None else None


def _non_striker(ball: dict[str, Any], lineup: dict[str, str]) -> tuple[str | None, str | None]:
    striker = ball.get("batsman_id")
    crease = [
        ball.get("batsman_one_on_creeze_id"),
        ball.get("batsman_two_on_creeze_id"),
    ]
    for candidate in crease:
        if candidate is not None and str(candidate) != str(striker):
            key = str(candidate)
            return key, lineup.get(key)
    return None, None


class SportmonksClient:
    """Minimal live-cricket client with provider-specific parsing isolated here."""

    def __init__(self, *, token: str | None = None, base_url: str | None = None) -> None:
        self.token = (token or os.getenv("SPORTMONKS_API_TOKEN") or "").strip()
        self.base_url = (
            base_url
            or os.getenv("SPORTMONKS_CRICKET_BASE_URL")
            or "https://cricket.sportmonks.com/api/v2.0"
        ).rstrip("/")
        self.last_live_diagnostics: dict[str, object] = {}
        if not self.token:
            raise SportmonksProviderError("SPORTMONKS_API_TOKEN is not configured")

    def _request_payload(self, path: str, *, include: str, page: int | None = None) -> object:
        params: dict[str, object] = {"api_token": self.token, "include": include}
        if page is not None:
            params["page"] = page
        query = urllib.parse.urlencode(params)
        url = f"{self.base_url}/{path.lstrip('/')}?{query}"
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "cricket-intelligence-live/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise SportmonksProviderError(f"live provider returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise SportmonksProviderError("live provider request failed") from exc

    def _get(self, path: str, *, include: str) -> object:
        payload = self._request_payload(path, include=include)
        if isinstance(payload, dict) and "data" in payload:
            return payload["data"]
        return payload

    def _get_collection(self, path: str, *, include: str) -> tuple[list[dict[str, Any]], int]:
        max_pages = max(1, min(_integer(os.getenv("SPORTMONKS_MAX_LIVE_PAGES"), 5), 25))
        result: list[dict[str, Any]] = []
        page = 1
        total_pages = 1
        while page <= min(total_pages, max_pages):
            payload = self._request_payload(path, include=include, page=page)
            if isinstance(payload, dict):
                data = payload.get("data")
                meta = payload.get("meta")
                if isinstance(meta, dict):
                    pagination = meta.get("pagination")
                    if isinstance(pagination, dict):
                        total_pages = max(1, _integer(pagination.get("total_pages"), 1))
            else:
                data = payload
            if isinstance(data, list):
                result.extend(item for item in data if isinstance(item, dict))
            if page >= total_pages or page >= max_pages:
                break
            page += 1
        return result, page

    def list_live_fixtures(self) -> list[dict[str, object]]:
        include = "localteam,visitorteam,runs,venue,league"
        override = os.getenv("SPORTMONKS_LIVE_PATH", "").strip()
        paths = [override] if override else ["/livescores/now", "/livescores"]

        raw_total = 0
        live_candidates: list[dict[str, Any]] = []
        paths_tried: list[str] = []
        path_errors: dict[str, str] = {}
        pages_fetched = 0
        successful_paths = 0

        for index, path in enumerate(paths):
            paths_tried.append(path)
            try:
                fixtures, pages = self._get_collection(path, include=include)
            except SportmonksProviderError as exc:
                path_errors[path] = str(exc)
                if override:
                    break
                continue

            successful_paths += 1
            pages_fetched += pages
            raw_total += len(fixtures)

            if override or path.rstrip("/").endswith("/now"):
                candidates = fixtures
            else:
                candidates = [item for item in fixtures if _is_live_status(item.get("status"))]
            live_candidates.extend(candidates)

            # `/livescores/now` is the authoritative in-play endpoint. Only hit the
            # all-day fallback if it returned no fixtures at all.
            if not override and index == 0 and fixtures:
                break

        if successful_paths == 0:
            self.last_live_diagnostics = {
                "paths_tried": paths_tried,
                "pages_fetched": pages_fetched,
                "raw_fixture_count": 0,
                "live_candidate_count": 0,
                "supported_fixture_count": 0,
                "unsupported_fixture_count": 0,
                "path_errors": path_errors,
                "reason": "provider_request_failed",
            }
            raise SportmonksProviderError("live provider discovery failed for all endpoints")

        result: list[dict[str, object]] = []
        seen: set[str] = set()
        unsupported = 0
        for fixture in live_candidates:
            format_ = _fixture_format(fixture)
            if format_ is None:
                unsupported += 1
                continue
            fixture_id = str(fixture.get("id") or "").strip()
            if not fixture_id or fixture_id in seen:
                continue
            seen.add(fixture_id)
            result.append(
                {
                    "fixture_id": fixture_id,
                    "format": format_.value,
                    "local_team": _team_name(fixture, "localteam"),
                    "visitor_team": _team_name(fixture, "visitorteam"),
                    "status": str(fixture.get("status") or "live"),
                    "starting_at": fixture.get("starting_at"),
                    "venue": _full_name(fixture.get("venue")),
                }
            )

        if result:
            reason = "ready"
        elif raw_total == 0:
            reason = "provider_returned_no_fixtures"
        elif not live_candidates:
            reason = "provider_returned_no_in_play_fixtures"
        else:
            reason = "provider_returned_only_unsupported_formats"

        self.last_live_diagnostics = {
            "paths_tried": paths_tried,
            "pages_fetched": pages_fetched,
            "raw_fixture_count": raw_total,
            "live_candidate_count": len(live_candidates),
            "supported_fixture_count": len(result),
            "unsupported_fixture_count": unsupported,
            "path_errors": path_errors,
            "reason": reason,
        }
        return result

    def get_fixture(self, fixture_id: str) -> dict[str, Any]:
        payload = self._get(
            f"/fixtures/{urllib.parse.quote(str(fixture_id), safe='')}",
            include="localteam,visitorteam,runs,batting,bowling,lineup,balls,venue",
        )
        if not isinstance(payload, dict):
            raise SportmonksProviderError("fixture response is not an object")
        return payload

    def normalized_snapshot(self, fixture: dict[str, Any]) -> NormalizedLiveInningsSnapshot:
        format_ = _fixture_format(fixture)
        if format_ is None:
            raise SportmonksProviderError("fixture format is not T20, ODI or Test")
        innings_no = _active_innings_no(fixture)
        balls = _innings_balls(fixture, innings_no)
        latest = balls[-1]
        lineup = _lineup_names(fixture)

        deliveries = [
            NormalizedLiveDelivery(
                sequence=index,
                runs_total=_runs_total(ball),
                runs_batter=_runs_batter(ball),
                is_legal=_is_legal(ball),
                wickets=_wickets(ball),
            )
            for index, ball in enumerate(balls, start=1)
        ]

        local_id = fixture.get("localteam_id")
        visitor_id = fixture.get("visitorteam_id")
        batting_id = latest.get("team_id")
        if str(batting_id) == str(local_id):
            batting_team = _team_name(fixture, "localteam")
            bowling_team = _team_name(fixture, "visitorteam")
        elif str(batting_id) == str(visitor_id):
            batting_team = _team_name(fixture, "visitorteam")
            bowling_team = _team_name(fixture, "localteam")
        else:
            batting_team = _team_name(fixture, "localteam")
            bowling_team = _team_name(fixture, "visitorteam")

        revised_target = innings_no == 2 and _has_revised_target(fixture)
        target_runs: int | None = None
        if innings_no == 2 and format_ in (CricketFormat.T20, CricketFormat.ODI):
            first_total = _first_innings_total(fixture)
            if first_total is not None and not revised_target:
                target_runs = first_total + 1

        non_striker_id, non_striker_name = _non_striker(latest, lineup)
        venue = _full_name(fixture.get("venue"))
        batter_id = latest.get("batsman_id")
        bowler_id = latest.get("bowler_id")

        return NormalizedLiveInningsSnapshot(
            provider="sportmonks",
            provider_fixture_id=str(fixture.get("id")),
            format=format_,
            match_date=_match_date(fixture),
            innings_no=innings_no,
            batting_team=batting_team,
            bowling_team=bowling_team,
            venue=venue,
            scheduled_overs=_scheduled_overs(fixture, format_),
            balls_per_over=max(1, _integer(fixture.get("balls_per_over"), 6)),
            deliveries=deliveries,
            target_runs=target_runs,
            revised_target=revised_target,
            batter_id=str(batter_id) if batter_id is not None else None,
            non_striker_id=non_striker_id,
            bowler_id=str(bowler_id) if bowler_id is not None else None,
            batter_name=_player_name(latest, "batsman", lineup),
            non_striker_name=non_striker_name,
            bowler_name=_player_name(latest, "bowler", lineup),
            provider_identity_status=(
                "name_resolved" if format_ == CricketFormat.ODI else "cold_start"
            ),
        )
