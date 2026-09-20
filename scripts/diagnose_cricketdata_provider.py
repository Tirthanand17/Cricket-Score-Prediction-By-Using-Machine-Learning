#!/usr/bin/env python3
"""Print sanitized CricketData fallback diagnostics without exposing credentials."""

from __future__ import annotations

import json

from cricket_predictor.live_feed.cricketdata import (
    CricketDataClient,
    CricketDataProviderError,
)


def main() -> int:
    try:
        client = CricketDataClient()
        matches = client.list_live_fixtures()
    except CricketDataProviderError as exc:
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
