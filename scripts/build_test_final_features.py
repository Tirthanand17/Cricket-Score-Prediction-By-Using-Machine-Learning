"""Materialize the Test final-holdout features only after final preregistration."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.test_first_innings import (
    TEST_NUMERIC_FEATURES,
    build_test_first_innings_checkpoint_features,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--final-lock", type=Path, required=True)
    parser.add_argument("--preopen-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    split_lock = _load(args.split_lock)
    design_lock = _load(args.design_lock)
    final_lock = _load(args.final_lock)
    preopen = _load(args.preopen_manifest)

    if split_lock.get("protocol") != "test-chronological-split-v1":
        raise ValueError("unexpected Test split protocol")
    if design_lock.get("protocol") != "test-target-design-v1":
        raise ValueError("unexpected Test target-design protocol")
    if final_lock.get("protocol") != "test-final-evaluation-preregistration-v1":
        raise ValueError("unexpected Test final preregistration protocol")
    if preopen.get("protocol") != "test-final-preopen-artifact-v1":
        raise ValueError("unexpected Test preopen artifact protocol")
    if preopen.get("final_holdout_opened") is not False:
        raise ValueError("preopen artifact says Test final holdout was already opened")
    if preopen.get("final_holdout_predictions_generated") is not False:
        raise ValueError("preopen artifact says Test final predictions already exist")

    final_split = split_lock["splits"]["final_holdout"]
    final_design = design_lock["final_holdout"]
    if final_split.get("opened") is not False or final_design.get("opened") is not False:
        raise ValueError("Test historical locks no longer represent a closed final holdout")
    if final_lock["final_holdout"].get("authorized_one_shot_open") is not True:
        raise ValueError("Test final one-shot opening is not preregistered")
    open_after_preopen = final_lock["final_holdout"].get(
        "open_only_after_preopen_artifact_is_built_and_verified"
    )
    if open_after_preopen is not True:
        raise ValueError("Test final open-order policy drifted")

    source_hashes = {
        split_lock["source"]["archive_sha256"],
        design_lock["source"]["archive_sha256"],
        final_lock["source"]["archive_sha256"],
        preopen["source_archive_sha256"],
    }
    if len(source_hashes) != 1:
        raise ValueError("Test final source checksum drifted")
    if preopen["feature_names"] != TEST_NUMERIC_FEATURES:
        raise ValueError("Test final feature names drifted before open")

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.normalize()

    start = pd.Timestamp(final_split["date_start"])
    end = pd.Timestamp(final_split["date_end"])
    final_source = matches[(matches["date"] >= start) & (matches["date"] <= end)].copy()
    source_matches = int(final_source["match_id"].nunique())
    expected_matches = int(final_lock["final_holdout"]["source_matches"])
    if source_matches != expected_matches:
        raise ValueError(
            f"Test final source match count drifted: {source_matches} != {expected_matches}"
        )

    # This is the first authorized opening of final score labels. Building on the
    # full chronology is deliberate: strictly earlier final-period matches may
    # update historical priors for later dates, while same-date/future matches
    # remain excluded by the historical-prior implementation.
    all_features = build_test_first_innings_checkpoint_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )
    final_features = all_features[
        (all_features["date"] >= start) & (all_features["date"] <= end)
    ].copy()
    if final_features.empty:
        raise ValueError("Test final feature set is empty")
    if final_features["date"].min() < start or final_features["date"].max() > end:
        raise AssertionError("Test final features escaped the locked date range")
    if final_features.duplicated(["match_id", "checkpoint"]).any():
        raise AssertionError("duplicate Test final match/checkpoint rows")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    feature_path = args.output_dir / "final_holdout.parquet"
    final_features.to_parquet(feature_path, index=False)

    manifest = {
        "protocol": "test-final-feature-open-v1",
        "final_preregistration_protocol": final_lock["protocol"],
        "source_archive_sha256": final_lock["source"]["archive_sha256"],
        "source_matches": source_matches,
        "eligible_feature_matches": int(final_features["match_id"].nunique()),
        "rows": int(len(final_features)),
        "date_start": final_features["date"].min().date().isoformat(),
        "date_end": final_features["date"].max().date().isoformat(),
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "checkpoint_rows": {
            str(key): int(value)
            for key, value in final_features["checkpoint"].value_counts().sort_index().items()
        },
        "strict_prior_date_history_only": True,
        "same_start_date_history_allowed": False,
        "future_history_allowed": False,
        "final_holdout_opened": True,
        "final_score_labels_materialized": True,
        "predictions_generated": False,
    }
    manifest_path = args.output_dir / "final_feature_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"final_features={feature_path}")


if __name__ == "__main__":
    main()
