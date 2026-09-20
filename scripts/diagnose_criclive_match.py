#!/usr/bin/env python3
"""Inspect one CricLive match without printing credentials or the full raw payload."""

from __future__ import annotations

import json
import sys
from typing import Any

from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError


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

    print(
        json.dumps(
            {
                "status": "ok",
                "fixture_id": fixture_id.removeprefix("criclive:"),
                "fixture": _fixture_summary(fixture),
                "scorecard_shape": _shape(scorecard),
                "commentary_shape": _shape(commentary),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
