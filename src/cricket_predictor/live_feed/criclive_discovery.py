"""Quota-aware persistent cache for CricLive live-fixture discovery."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from cricket_predictor.live_feed.criclive import CricLiveProviderError


class _FixtureClient(Protocol):
    def list_live_fixtures(self) -> list[dict[str, object]]: ...


class CricLiveDiscoveryCache:
    """Cache live fixture discovery to avoid spending provider quota on every UI refresh."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured = path or os.getenv("CRICLIVE_DISCOVERY_CACHE_PATH")
        self.path = Path(configured or "data/live_runtime/criclive_fixtures.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(
            60,
            int(os.getenv("CRICLIVE_DISCOVERY_TTL_SECONDS", "900")),
        )
        self.cooldown_seconds = max(
            60,
            int(os.getenv("CRICLIVE_429_COOLDOWN_SECONDS", "21600")),
        )

    def load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"matches": [], "blocked_until": None, "fetched_at": None}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"matches": [], "blocked_until": None, "fetched_at": None}
        if not isinstance(payload, dict):
            return {"matches": [], "blocked_until": None, "fetched_at": None}
        payload.setdefault("matches", [])
        payload.setdefault("blocked_until", None)
        payload.setdefault("fetched_at", None)
        return payload

    def _save(self, payload: dict[str, Any]) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        temp.replace(self.path)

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

    def get(
        self,
        client: _FixtureClient,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = now or datetime.now(UTC)
        state = self.load()
        matches = [
            item for item in state.get("matches", []) if isinstance(item, dict)
        ]

        blocked_until = self._parse_time(state.get("blocked_until"))
        if blocked_until is not None and current < blocked_until:
            state["status"] = "cooldown"
            state["matches"] = matches
            return state

        fetched_at = self._parse_time(state.get("fetched_at"))
        if fetched_at is not None and current - fetched_at < timedelta(
            seconds=self.ttl_seconds
        ):
            state["status"] = "cached"
            state["matches"] = matches
            return state

        try:
            fresh = client.list_live_fixtures()
        except CricLiveProviderError as exc:
            state["last_error"] = str(exc)
            if exc.status_code == 429 or "HTTP 429" in str(exc):
                state["blocked_until"] = (
                    current + timedelta(seconds=self.cooldown_seconds)
                ).isoformat()
                state["status"] = "rate_limited"
                self._save(state)
                return state
            if matches:
                state["status"] = "stale_after_error"
                return state
            raise

        state.update(
            {
                "matches": fresh,
                "fetched_at": current.isoformat(),
                "blocked_until": None,
                "last_error": None,
                "status": "updated",
            }
        )
        self._save(state)
        return state
