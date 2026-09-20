#!/usr/bin/env python3
"""Collect one CricLive commentary batch into the persistent history cache."""

from __future__ import annotations

import json
import sys

from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError
from cricket_predictor.live_feed.criclive_history import CricLiveCommentaryCache


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: collect_criclive_history.py <fixture_id>", file=sys.stderr)
        return 2

    fixture_id = sys.argv[1]
    try:
        client = CricLiveClient()
        cache = CricLiveCommentaryCache()
        state = cache.collect(client, fixture_id)
    except CricLiveProviderError as exc:
        print(json.dumps({"status": "provider_error", "detail": str(exc)}, indent=2))
        return 1

    records = state.get("records", [])
    output = {
        "status": "ok",
        "fixture_id": fixture_id,
        "collection_status": state.get("collection_status"),
        "cached_records": len(records) if isinstance(records, list) else 0,
        "blocked_until": state.get("blocked_until"),
        "last_batch_count": state.get("last_batch_count"),
        "coverage": state.get("coverage"),
    }
    print(json.dumps(output, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
