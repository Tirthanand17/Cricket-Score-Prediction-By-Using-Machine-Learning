"""Prepare strict-before-date serving contexts for a future live match.

Only serving priors are refreshed.  The frozen T20/ODI/Test model artifacts are
never trained, tuned, reselected or recalibrated by this command.  Exact hashes of
the normalized input tables are recorded so a competition run can be reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.odi_context_store import (
    build_odi_serving_context_store,
    save_odi_serving_context_store,
)
from cricket_predictor.features.player_context_io import save_t20_player_context_store
from cricket_predictor.features.player_history import build_t20_player_context_store
from cricket_predictor.features.test_context_store import (
    build_test_serving_context_store,
    save_test_serving_context_store,
)
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_data_dir(path: Path | None, label: str) -> Path:
    if path is None:
        raise SystemExit(f"{label} is required for the selected format")
    for filename in ("matches.parquet", "innings.parquet", "deliveries.parquet"):
        candidate = path / filename
        if not candidate.is_file():
            raise SystemExit(f"missing normalized input: {candidate}")
    return path


def _load_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches = pd.read_parquet(data_dir / "matches.parquet")
    innings = pd.read_parquet(data_dir / "innings.parquet")
    deliveries = pd.read_parquet(data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)
    matches = matches.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.normalize()
    return matches, innings, deliveries


def _input_hashes(data_dir: Path) -> dict[str, str]:
    return {
        filename: _sha256(data_dir / filename)
        for filename in ("matches.parquet", "innings.parquet", "deliveries.parquet")
    }


def _prior_stats(
    matches: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    formats: tuple[str, ...],
) -> dict[str, Any]:
    selected = matches[matches["format"].isin(formats)].copy()
    prior = selected[selected["date"] < cutoff].copy()
    if prior.empty:
        raise ValueError(f"no strictly prior matches found for formats {formats}")
    if (prior["date"] >= cutoff).any():
        raise AssertionError("same-date/future match leaked into serving context inputs")
    return {
        "strictly_prior_matches": int(prior["match_id"].nunique()),
        "latest_included_match_date": prior["date"].max().date().isoformat(),
        "snapshot_latest_match_date": selected["date"].max().date().isoformat(),
    }


def _write_manifest(root: Path, format_: str, payload: dict[str, Any]) -> Path:
    path = root / f"{format_.lower()}_context_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _build_t20(
    *,
    data_dir: Path,
    cutoff: pd.Timestamp,
    root: Path,
) -> dict[str, Any]:
    matches, _innings, deliveries = _load_frames(data_dir)
    prior = _prior_stats(matches, cutoff=cutoff, formats=("T20", "IT20"))
    store = build_t20_player_context_store(
        matches=matches,
        deliveries=deliveries,
        before_date=cutoff,
    )
    output = root / "t20_player_context.joblib"
    save_t20_player_context_store(store, output)
    manifest = {
        "protocol": "future-t20-player-context-v1",
        "context_before": store.before_date,
        "history_policy": "strictly earlier match dates only",
        "input_parquet_sha256": _input_hashes(data_dir),
        **prior,
        "batting_entities": len(store.batting),
        "bowling_entities": len(store.bowling),
        "context_sha256": _sha256(output),
        "model_parameters_changed": False,
    }
    manifest_path = _write_manifest(root, "t20", manifest)
    return {
        "context_path": str(output),
        "manifest_path": str(manifest_path),
        "sha256": manifest["context_sha256"],
        "environment_variable": "T20_PLAYER_CONTEXT_PATH",
    }


def _build_odi(
    *,
    data_dir: Path,
    cutoff: pd.Timestamp,
    root: Path,
) -> dict[str, Any]:
    matches, innings, deliveries = _load_frames(data_dir)
    prior = _prior_stats(matches, cutoff=cutoff, formats=("ODI",))
    store = build_odi_serving_context_store(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        before_date=cutoff,
    )
    output = root / "odi_context.joblib"
    save_odi_serving_context_store(store, output)
    manifest = {
        "protocol": "future-odi-serving-context-v1",
        "context_before": store.before_date,
        "history_policy": "strictly earlier match dates only",
        "input_parquet_sha256": _input_hashes(data_dir),
        **prior,
        "batting_team_entities": len(store.batting_teams),
        "bowling_team_entities": len(store.bowling_teams),
        "venue_entities": len(store.venues),
        "batting_player_entities": len(store.batting_players),
        "bowling_player_entities": len(store.bowling_players),
        "context_sha256": _sha256(output),
        "model_parameters_changed": False,
    }
    manifest_path = _write_manifest(root, "odi", manifest)
    return {
        "context_path": str(output),
        "manifest_path": str(manifest_path),
        "sha256": manifest["context_sha256"],
        "environment_variable": "ODI_CONTEXT_PATH",
    }


def _build_test(
    *,
    data_dir: Path,
    cutoff: pd.Timestamp,
    root: Path,
) -> dict[str, Any]:
    matches, innings, _deliveries = _load_frames(data_dir)
    prior = _prior_stats(matches, cutoff=cutoff, formats=("Test",))
    store = build_test_serving_context_store(
        matches=matches,
        innings=innings,
        before_date=cutoff,
        prior_strength=8.0,
        cold_start_score=300.0,
    )
    output = root / "test_context.joblib"
    save_test_serving_context_store(store, output)
    manifest = {
        "protocol": "future-test-serving-context-v1",
        "context_before": store.before_date,
        "history_policy": "strictly earlier match dates only",
        "input_parquet_sha256": _input_hashes(data_dir),
        **prior,
        "prior_strength": 8.0,
        "cold_start_score": 300.0,
        "batting_entities": len(store.batting),
        "bowling_entities": len(store.bowling),
        "venue_entities": len(store.venues),
        "context_sha256": _sha256(output),
        "model_parameters_changed": False,
    }
    manifest_path = _write_manifest(root, "test", manifest)
    return {
        "context_path": str(output),
        "manifest_path": str(manifest_path),
        "sha256": manifest["context_sha256"],
        "environment_variable": "TEST_CONTEXT_PATH",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build strict-before-match-date serving contexts without changing frozen "
            "production model parameters."
        )
    )
    parser.add_argument("--match-date", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["T20", "ODI", "TEST"],
        required=True,
    )
    parser.add_argument("--output-root", type=Path, default=Path("models/context/live"))
    parser.add_argument("--t20-data-dir", type=Path)
    parser.add_argument("--odi-data-dir", type=Path)
    parser.add_argument("--test-data-dir", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    cutoff = pd.Timestamp(args.match_date).normalize()
    if cutoff.date().isoformat() != args.match_date:
        raise SystemExit("--match-date must be exactly YYYY-MM-DD")

    root = args.output_root / args.match_date
    root.mkdir(parents=True, exist_ok=True)
    selected = list(dict.fromkeys(args.formats))
    contexts: dict[str, dict[str, Any]] = {}

    if "T20" in selected:
        contexts["T20"] = _build_t20(
            data_dir=_require_data_dir(args.t20_data_dir, "--t20-data-dir"),
            cutoff=cutoff,
            root=root,
        )
    if "ODI" in selected:
        contexts["ODI"] = _build_odi(
            data_dir=_require_data_dir(args.odi_data_dir, "--odi-data-dir"),
            cutoff=cutoff,
            root=root,
        )
    if "TEST" in selected:
        contexts["TEST"] = _build_test(
            data_dir=_require_data_dir(args.test_data_dir, "--test-data-dir"),
            cutoff=cutoff,
            root=root,
        )

    record = {
        "protocol": "future-match-serving-context-preparation-v2",
        "match_date": args.match_date,
        "formats": selected,
        "contexts": contexts,
        "governance": {
            "strictly_prior_history_only": True,
            "same_date_history_allowed": False,
            "future_history_allowed": False,
            "production_model_parameters_changed": False,
            "model_selection_or_tuning_performed": False,
            "spent_holdouts_reopened_for_model_selection": False,
        },
    }
    record_path = root / "context_preparation_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(record, indent=2, sort_keys=True))
    print(f"record={record_path}")
    for details in contexts.values():
        print(f"set {details['environment_variable']}={details['context_path']}")


if __name__ == "__main__":
    main()
