"""SQLite-backed append-only journal for prospective live evaluation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cricket_predictor.live_evaluation.metrics import summarize_resolved_predictions

_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_predictions (
    id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    provider TEXT NOT NULL,
    provider_fixture_id TEXT NOT NULL,
    cricket_format TEXT NOT NULL,
    checkpoint_label TEXT NOT NULL,
    legal_balls INTEGER NOT NULL,
    current_runs INTEGER NOT NULL,
    current_wickets INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    point_prediction REAL NOT NULL,
    interval_50_lower REAL,
    interval_50_upper REAL,
    interval_80_lower REAL,
    interval_80_upper REAL,
    interval_90_lower REAL,
    interval_90_upper REAL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    prediction_sha256 TEXT NOT NULL,
    provider_snapshot_json TEXT,
    provider_snapshot_sha256 TEXT,
    provider_identity_status TEXT NOT NULL,
    notes TEXT,
    actual_total INTEGER,
    resolved_at_utc TEXT,
    outcome_source TEXT,
    outcome_reference TEXT,
    outcome_snapshot_json TEXT,
    outcome_sha256 TEXT,
    UNIQUE(provider, provider_fixture_id, cricket_format, checkpoint_label)
);

CREATE INDEX IF NOT EXISTS idx_live_predictions_format
ON live_predictions(cricket_format, checkpoint_label, created_at_utc);

CREATE INDEX IF NOT EXISTS idx_live_predictions_resolution
ON live_predictions(actual_total, created_at_utc);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _interval_values(
    response: Mapping[str, Any], level: int
) -> tuple[float | None, float | None]:
    interval = response.get(f"interval_{level}")
    if not isinstance(interval, Mapping):
        return None, None
    lower = interval.get("lower")
    upper = interval.get("upper")
    if lower is None or upper is None:
        return None, None
    return float(lower), float(upper)


class LiveEvaluationStore:
    """Store immutable predictions and one-time terminal outcomes."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def capture(
        self,
        *,
        provider: str,
        provider_fixture_id: str,
        cricket_format: str,
        checkpoint_label: str,
        request_payload: Mapping[str, Any],
        response_payload: Mapping[str, Any],
        raw_live_snapshot: Mapping[str, Any] | None,
        provider_identity_status: str,
        notes: str | None,
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        record_id = str(uuid.uuid4())
        state = request_payload.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("prediction request is missing state mapping")

        point_prediction = float(response_payload["point_prediction"])
        model_version = str(response_payload["model_version"])
        interval_50_lower, interval_50_upper = _interval_values(response_payload, 50)
        interval_80_lower, interval_80_upper = _interval_values(response_payload, 80)
        interval_90_lower, interval_90_upper = _interval_values(response_payload, 90)

        immutable_payload = {
            "created_at_utc": created_at,
            "provider": provider,
            "provider_fixture_id": provider_fixture_id,
            "cricket_format": cricket_format,
            "checkpoint_label": checkpoint_label,
            "request": request_payload,
            "response": response_payload,
            "provider_identity_status": provider_identity_status,
        }
        prediction_sha = sha256_json(immutable_payload)
        provider_snapshot_json = (
            canonical_json(raw_live_snapshot) if raw_live_snapshot is not None else None
        )
        provider_snapshot_sha = (
            sha256_json(raw_live_snapshot) if raw_live_snapshot is not None else None
        )

        values = (
            record_id,
            created_at,
            provider,
            provider_fixture_id,
            cricket_format,
            checkpoint_label,
            int(state["legal_balls"]),
            int(state["runs"]),
            int(state["wickets"]),
            model_version,
            point_prediction,
            interval_50_lower,
            interval_50_upper,
            interval_80_lower,
            interval_80_upper,
            interval_90_lower,
            interval_90_upper,
            canonical_json(request_payload),
            canonical_json(response_payload),
            prediction_sha,
            provider_snapshot_json,
            provider_snapshot_sha,
            provider_identity_status,
            notes,
        )
        sql = """
        INSERT INTO live_predictions (
            id, created_at_utc, provider, provider_fixture_id, cricket_format,
            checkpoint_label, legal_balls, current_runs, current_wickets,
            model_version, point_prediction,
            interval_50_lower, interval_50_upper,
            interval_80_lower, interval_80_upper,
            interval_90_lower, interval_90_upper,
            request_json, response_json, prediction_sha256,
            provider_snapshot_json, provider_snapshot_sha256,
            provider_identity_status, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connect() as connection:
                connection.execute(sql, values)
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "this provider fixture/checkpoint has already been captured; "
                "prospective predictions are immutable"
            ) from exc
        return self.get(record_id)

    def resolve(
        self,
        record_id: str,
        *,
        actual_final_total: int,
        outcome_source: str,
        outcome_reference: str,
        raw_outcome_snapshot: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        resolved_at = utc_now_iso()
        outcome_payload = {
            "resolved_at_utc": resolved_at,
            "actual_final_total": int(actual_final_total),
            "outcome_source": outcome_source,
            "outcome_reference": outcome_reference,
            "raw_outcome_snapshot": raw_outcome_snapshot,
        }
        outcome_sha = sha256_json(outcome_payload)
        outcome_snapshot_json = (
            canonical_json(raw_outcome_snapshot)
            if raw_outcome_snapshot is not None
            else None
        )

        with self._connect() as connection:
            existing = connection.execute(
                "SELECT actual_total FROM live_predictions WHERE id = ?", (record_id,)
            ).fetchone()
            if existing is None:
                raise KeyError(record_id)
            if existing["actual_total"] is not None:
                raise ValueError("outcome is already attached and cannot be changed")
            connection.execute(
                """
                UPDATE live_predictions
                SET actual_total = ?, resolved_at_utc = ?, outcome_source = ?,
                    outcome_reference = ?, outcome_snapshot_json = ?, outcome_sha256 = ?
                WHERE id = ? AND actual_total IS NULL
                """,
                (
                    int(actual_final_total),
                    resolved_at,
                    outcome_source,
                    outcome_reference,
                    outcome_snapshot_json,
                    outcome_sha,
                    record_id,
                ),
            )
        return self.get(record_id)

    def get(self, record_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM live_predictions WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            raise KeyError(record_id)
        return dict(row)

    def list_records(
        self,
        *,
        cricket_format: str | None = None,
        checkpoint_label: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        values: list[object] = []
        if cricket_format is not None:
            conditions.append("cricket_format = ?")
            values.append(cricket_format)
        if checkpoint_label is not None:
            conditions.append("checkpoint_label = ?")
            values.append(checkpoint_label)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = (
            "SELECT * FROM live_predictions "
            f"{where} ORDER BY created_at_utc DESC LIMIT ?"
        )
        values.append(max(1, min(int(limit), 2000)))
        with self._connect() as connection:
            rows = connection.execute(sql, values).fetchall()
        return [dict(row) for row in rows]

    def summary(
        self,
        *,
        cricket_format: str | None = None,
        checkpoint_label: str | None = None,
    ) -> dict[str, object]:
        rows = self.list_records(
            cricket_format=cricket_format,
            checkpoint_label=checkpoint_label,
            limit=2000,
        )
        metrics = summarize_resolved_predictions(rows)
        resolved_count = int(metrics["resolved_predictions"])
        return {
            "protocol": "prospective-live-evaluation-v1",
            "cricket_format": cricket_format,
            "checkpoint_label": checkpoint_label,
            "captured_predictions": len(rows),
            "resolved_predictions": resolved_count,
            "unresolved_predictions": len(rows) - resolved_count,
            **metrics,
        }
