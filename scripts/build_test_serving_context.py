"""Build a strict-before-date Test serving context without retraining the model."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.test_context_store import (
    build_test_serving_context_store,
    load_test_serving_context_store,
    save_test_serving_context_store,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--snapshot-lock", type=Path, required=True)
    parser.add_argument("--before-date", required=True)
    parser.add_argument("--output-context", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    source = _load(args.source_manifest)
    lock = _load(args.snapshot_lock)
    if source.get("dataset") != "test" or source.get("archive") != "tests_json.zip":
        raise ValueError("unexpected Test source manifest")
    locked_sha = str(lock["sha256"])
    if str(source.get("sha256")) != locked_sha:
        raise ValueError("Test serving context source hash does not match snapshot lock")
    if source.get("sha256_locked") is not True:
        raise ValueError("Test serving context source is not checksum locked")

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.normalize()
    cutoff = pd.Timestamp(args.before_date).normalize()

    prior_matches = matches[(matches["format"] == "Test") & (matches["date"] < cutoff)].copy()
    if prior_matches.empty:
        raise ValueError("Test serving context has no strictly prior matches")
    if (prior_matches["date"] >= cutoff).any():
        raise AssertionError("same-date/future Test match leaked into serving context")

    store = build_test_serving_context_store(
        matches=matches,
        innings=innings,
        before_date=cutoff,
        prior_strength=8.0,
        cold_start_score=300.0,
    )
    save_test_serving_context_store(store, args.output_context)
    reloaded = load_test_serving_context_store(args.output_context)
    if reloaded.before_date != cutoff.date().isoformat():
        raise AssertionError("Test context round-trip date mismatch")

    first_ids = set(prior_matches["match_id"].astype(str))
    prior_innings = innings[
        innings["match_id"].astype(str).isin(first_ids)
        & (innings["innings_no"] == 1)
        & ~innings["super_over"].fillna(False)
        & ~innings["forfeited"].fillna(False)
    ].copy()

    manifest = {
        "protocol": "test-serving-context-v1",
        "before_date": cutoff.date().isoformat(),
        "source_archive_sha256": locked_sha,
        "strictly_prior_date_history_only": True,
        "same_start_date_history_allowed": False,
        "future_history_allowed": False,
        "prior_strength": 8.0,
        "cold_start_score": 300.0,
        "global_prior_score": float(store.global_score),
        "source_matches_strictly_before": int(prior_matches["match_id"].nunique()),
        "source_first_innings_strictly_before": int(len(prior_innings)),
        "latest_prior_match_date": prior_matches["date"].max().date().isoformat(),
        "batting_entities": len(store.batting),
        "bowling_entities": len(store.bowling),
        "venue_entities": len(store.venues),
        "context_sha256": _sha256(args.output_context),
        "governance": {
            "context_updates_model_parameters": False,
            "context_performs_model_selection_or_tuning": False,
            "completed_post_holdout_matches_may_supply_strict_prior_context": True,
        },
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
