"""Build a date-scoped ODI context artifact from strictly earlier matches."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.odi_context_store import (
    build_odi_serving_context_store,
    save_odi_serving_context_store,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_odi_context_artifact(
    *,
    data_dir: Path,
    before_date: str,
    snapshot_lock: dict[str, Any],
    output_context: Path,
) -> dict[str, Any]:
    if snapshot_lock.get("dataset") != "odi":
        raise ValueError("unexpected ODI snapshot lock dataset")
    source_sha256 = str(snapshot_lock["sha256"])
    if len(source_sha256) != 64:
        raise ValueError("ODI snapshot lock SHA-256 is invalid")

    matches = pd.read_parquet(data_dir / "matches.parquet")
    innings = pd.read_parquet(data_dir / "innings.parquet")
    deliveries = pd.read_parquet(data_dir / "deliveries.parquet")
    cutoff = pd.Timestamp(before_date).normalize()

    odi_matches = matches[matches["format"] == "ODI"].copy()
    odi_matches["date"] = pd.to_datetime(odi_matches["date"], errors="raise").dt.normalize()
    prior_matches = odi_matches[odi_matches["date"] < cutoff].copy()
    if prior_matches.empty:
        raise ValueError("ODI serving context has no strictly prior source matches")

    store = build_odi_serving_context_store(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        before_date=cutoff,
    )
    if store.before_date != cutoff.date().isoformat():
        raise AssertionError("ODI context artifact date changed during build")

    save_odi_serving_context_store(store, output_context)
    latest_prior_date = prior_matches["date"].max().date().isoformat()
    snapshot_latest_date = odi_matches["date"].max().date().isoformat()
    return {
        "protocol": "odi-serving-context-artifact-v1",
        "context_before": store.before_date,
        "history_policy": "strictly earlier match dates only; same-date and future excluded",
        "source_archive_sha256": source_sha256,
        "source_snapshot_latest_date": snapshot_latest_date,
        "latest_included_match_date": latest_prior_date,
        "strictly_prior_source_matches": int(prior_matches["match_id"].nunique()),
        "context_sha256": _sha256(output_context),
        "context_path": str(output_context),
        "global_score": store.global_score,
        "global_batting_rate": store.global_batting_rate,
        "global_bowling_rate": store.global_bowling_rate,
        "batting_team_entities": len(store.batting_teams),
        "bowling_team_entities": len(store.bowling_teams),
        "venue_entities": len(store.venues),
        "batting_player_entities": len(store.batting_players),
        "bowling_player_entities": len(store.bowling_players),
        "model_parameters_changed": False,
        "final_holdout_used_for_model_fitting": False,
        "note": (
            "Historical outcomes before context_before may update serving priors; "
            "they do not refit or select the frozen point model."
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--before-date", required=True)
    parser.add_argument("--snapshot-lock", type=Path, required=True)
    parser.add_argument("--output-context", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_odi_context_artifact(
        data_dir=args.data_dir,
        before_date=args.before_date,
        snapshot_lock=_load_json(args.snapshot_lock),
        output_context=args.output_context,
    )
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"context={args.output_context}")
    print(f"manifest={args.output_manifest}")


if __name__ == "__main__":
    main()
