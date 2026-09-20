#!/usr/bin/env python3
"""Print sanitized CricLive diagnostics without exposing credentials."""

from __future__ import annotations

import json

from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError


def main() -> int:
    try:
        client = CricLiveClient()
        matches = client.list_live_fixtures()
    except CricLiveProviderError as exc:
        print(json.dumps({"status": "provider_error", "detail": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "status": "ok",
                "diagnostics": client.last_live_diagnostics,
                "matches": matches,
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
