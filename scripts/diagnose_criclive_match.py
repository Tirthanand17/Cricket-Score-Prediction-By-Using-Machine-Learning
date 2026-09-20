#!/usr/bin/env python3
"""Inspect one CricLive match without printing credentials or the full raw payload."""

from __future__ import annotations

import json
import sys
from typing import Any

from cricket_predictor.live_feed.criclive import (
    CricLiveClient,
    CricLiveProviderError,
)


_SENSITIVE_KEY_PARTS = ("api", "token", "authorization", "secret", "password")


def _shape(value: object, *, depth: int = 0) -> object:
    if depth >= 3:
        return type(value).__name__
    if isinstance(value, dict):
        return {str(key): _shape(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        sample = value[:2]
        return {
            "type": "list",
            "count": len(value),
            "sample_shapes": [_shape(item, depth=depth + 1) for item in sample],
        }
    return type(value).__name__


def _safe_excerpt(value: object, *, depth: int = 0) -> object:
    """Return a bounded public-data excerpt while redacting credential-like keys."""
    if depth >= 5:
        return type(value).__name__
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 40:
                result["..."] = f"{len(value) - 40} more keys"
                break
            text_key = str(key)
            lowered = text_key.lower()
            if any(part in lowered for part in _SENSITIVE_KEY_PARTS):
                result[text_key] = "<redacted>"
            else:
                result[text_key] = _safe_excerpt(item, depth=depth + 1)
        return result
    if isinstance(value, list):
        return [_safe_excerpt(item, depth=depth + 1) for item in value[:6]]
    if isinstance(value, str):
        return value if len(value) <= 240 else value[:237] + "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _fixture_summary(fixture: dict[str, Any]) -> dict[str, object]:
    safe_keys = (
        "id",
        "match_id",
        "name",
        "title",
        "format",
        "status",
        "match_status",
        "venue",
        "team1",
        "team2",
        "team1_name",
        "team2_name",
        "teams",
        "score",
        "overs",
        "innings",
    )
    return {key: fixture.get(key) for key in safe_keys if key in fixture}


def _dict_data(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


def _sample_list(value: object) -> dict[str, object]:
    if not isinstance(value, list):
        return {"count": 0, "first": [], "last": []}
    return {
        "count": len(value),
        "first": [_safe_excerpt(item) for item in value[:3]],
        "last": [_safe_excerpt(item) for item in value[-3:]] if len(value) > 3 else [],
    }


def main() -> int:
    fixture_id = sys.argv[1] if len(sys.argv) > 1 else "152753"
    client = CricLiveClient()
    try:
        fixture = client.get_fixture(fixture_id)
        scorecard = client.get_scorecard(fixture_id)
        commentary = client.get_commentary(fixture_id)
    except CricLiveProviderError as exc:
        print(json.dumps({"status": "provider_error", "detail": str(exc)}, indent=2))
        return 1

    scorecard_data = _dict_data(scorecard)
    commentary_data = _dict_data(commentary)
    output = {
        "status": "ok",
        "fixture_id": fixture_id.removeprefix("criclive:"),
        "fixture": _fixture_summary(fixture),
        "scorecard_shape": _shape(scorecard),
        "commentary_shape": _shape(commentary),
        "scorecard_innings_samples": _sample_list(scorecard_data.get("innings")),
        "commentary_miniscore": _safe_excerpt(commentary_data.get("miniscore")),
        "commentary_match_header": _safe_excerpt(commentary_data.get("match_header")),
        "commentary_samples": _sample_list(commentary_data.get("commentary")),
    }
    print(json.dumps(output, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
