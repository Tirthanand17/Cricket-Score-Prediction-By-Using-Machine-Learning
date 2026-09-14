"""Fail closed if the ODI source/profile drifts from preregistered research locks."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_locks(
    *,
    source_manifest: dict,
    profile: dict,
    snapshot_lock: dict,
    split_lock: dict,
) -> None:
    if snapshot_lock.get("dataset") != "odi":
        raise ValueError("snapshot lock is not for ODI")
    if source_manifest.get("dataset") != "odi":
        raise ValueError("source manifest is not for ODI")

    expected_sha = str(snapshot_lock.get("sha256", ""))
    observed_sha = str(source_manifest.get("sha256", ""))
    if observed_sha != expected_sha:
        raise ValueError(
            f"ODI archive digest drifted: expected={expected_sha} observed={observed_sha}"
        )
    if source_manifest.get("sha256_locked") is not True:
        raise ValueError("ODI source download did not run in fail-closed locked mode")

    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("ODI split protocol drifted")
    if split_lock.get("created_before_score_model_training") is not True:
        raise ValueError("ODI split was not locked before score-model training")
    if split_lock.get("created_before_final_holdout_open") is not True:
        raise ValueError("ODI split was not locked before final holdout exposure")

    source = split_lock.get("source", {})
    if source.get("archive_sha256") != expected_sha:
        raise ValueError("ODI split lock source digest does not match snapshot lock")

    expected_metadata = split_lock.get("dataset_metadata", {})
    checks = {
        "matches": int(profile["matches"]) == int(expected_metadata["matches"]),
        "date_start": profile["date_start"] == expected_metadata["date_start"],
        "date_end": profile["date_end"] == expected_metadata["date_end"],
        "standard_50_over_matches": int(profile["standard_50_over_matches"])
        == int(expected_metadata["standard_50_over_matches"]),
        "reduced_overs_matches": int(profile["reduced_overs_matches"])
        == int(expected_metadata["reduced_overs_matches"]),
        "missing_scheduled_overs": int(profile["missing_scheduled_overs"])
        == int(expected_metadata["missing_scheduled_overs"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"ODI metadata profile drifted: {failed}")

    proposed = profile.get("proposed_splits", {})
    locked_splits = split_lock.get("splits", {})
    for name in ("train", "tuning", "calibration", "final_holdout"):
        observed = proposed.get(name, {})
        expected = locked_splits.get(name, {})
        for field in ("matches", "date_start", "date_end"):
            if observed.get(field) != expected.get(field):
                raise ValueError(
                    f"ODI {name} {field} drifted: "
                    f"expected={expected.get(field)!r} observed={observed.get(field)!r}"
                )

    final = locked_splits.get("final_holdout", {})
    if final.get("opened") is not False:
        raise ValueError("ODI final holdout must remain closed")
    if final.get("model_predictions_generated") is not False:
        raise ValueError("ODI final holdout predictions must not exist yet")

    governance = split_lock.get("governance", {})
    if governance.get("final_holdout_may_be_used_for_model_selection") is not False:
        raise ValueError("ODI final holdout model-selection prohibition drifted")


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
    print("odi_research_locks=passed")
    print("final_holdout_opened=false")
    print("final_holdout_predictions_generated=false")


if __name__ == "__main__":
    main()
