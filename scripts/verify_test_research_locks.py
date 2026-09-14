"""Fail closed if the Test source/profile drifts from the pre-target locks."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path


def verify_locks(
    *,
    source_manifest: dict,
    profile: dict,
    snapshot_lock: dict,
    split_lock: dict,
) -> None:
    if snapshot_lock.get("dataset") != "test":
        raise ValueError("Test snapshot lock has wrong dataset")
    if split_lock.get("protocol") != "test-chronological-split-v1":
        raise ValueError("unsupported Test split protocol")

    expected_sha = snapshot_lock.get("sha256")
    if source_manifest.get("sha256") != expected_sha:
        raise ValueError("Test archive digest drifted from snapshot lock")
    if split_lock["source"]["archive_sha256"] != expected_sha:
        raise ValueError("Test split lock archive digest drifted")
    if source_manifest.get("sha256_locked") is not True:
        raise ValueError("Test source was not downloaded under SHA-256 lock")

    metadata = split_lock["dataset_metadata"]
    exact_profile_fields = {
        "matches": "matches",
        "unique_start_dates": "unique_start_dates",
        "date_start": "date_start",
        "latest_match_end_date": "date_end",
        "missing_scheduled_overs": "missing_scheduled_overs",
        "missing_scheduled_balls": "missing_scheduled_balls",
    }
    for lock_key, profile_key in exact_profile_fields.items():
        if metadata[lock_key] != profile[profile_key]:
            raise ValueError(f"Test metadata drifted for {lock_key}")

    expected_days = {
        str(key): int(value)
        for key, value in metadata["match_days_recorded_counts"].items()
    }
    actual_days = {
        str(key): int(value)
        for key, value in profile["match_days_recorded_counts"].items()
    }
    if expected_days != actual_days:
        raise ValueError("Test match-days distribution drifted")

    if profile["split_policy"]["labels_used_to_choose_boundaries"] is not False:
        raise ValueError("Test metadata profile used labels to choose split boundaries")
    if profile["split_policy"]["fractions"] != split_lock["split_policy"]["fractions"]:
        raise ValueError("Test split fractions drifted")

    for name in ("train", "tuning", "calibration", "final_holdout"):
        profile_split = profile["proposed_splits"][name]
        lock_split = split_lock["splits"][name]
        for key in ("matches", "date_start", "date_end"):
            if profile_split[key] != lock_split[key]:
                raise ValueError(f"Test {name} split drifted for {key}")

    final_holdout = split_lock["splits"]["final_holdout"]
    if final_holdout.get("opened") is not False:
        raise ValueError("Test final holdout must remain closed")
    if final_holdout.get("score_labels_inspected") is not False:
        raise ValueError("Test final score labels must remain uninspected")
    if final_holdout.get("model_predictions_generated") is not False:
        raise ValueError("Test final predictions must not exist")
    if split_lock["target_status"].get("model_training_allowed") is not False:
        raise ValueError("Test model training must remain disabled before target lock")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--snapshot-lock", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    args = parser.parse_args()

    verify_locks(
        source_manifest=_load(args.source_manifest),
        profile=_load(args.profile),
        snapshot_lock=_load(args.snapshot_lock),
        split_lock=_load(args.split_lock),
    )
    print("test_research_locks=passed")
    print("final_holdout_opened=false")
    print("final_holdout_score_labels_inspected=false")
    print("model_training_allowed=false")


if __name__ == "__main__":
    main()
