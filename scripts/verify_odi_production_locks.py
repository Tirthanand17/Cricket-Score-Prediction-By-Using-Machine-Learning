"""Verify ODI locked source metadata after the final holdout has been consumed."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_odi_production_locks(
    *,
    source_manifest: dict[str, Any],
    profile: dict[str, Any],
    snapshot_lock: dict[str, Any],
    split_lock: dict[str, Any],
    final_result: dict[str, Any],
) -> None:
    if snapshot_lock.get("dataset") != "odi" or source_manifest.get("dataset") != "odi":
        raise ValueError("ODI production source identity mismatch")

    expected_sha = str(snapshot_lock.get("sha256", ""))
    if source_manifest.get("sha256") != expected_sha:
        raise ValueError("ODI production source archive digest drifted")
    if source_manifest.get("sha256_locked") is not True:
        raise ValueError("ODI production source was not downloaded in locked mode")

    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("ODI split protocol drifted")
    if split_lock.get("source", {}).get("archive_sha256") != expected_sha:
        raise ValueError("ODI split lock source digest drifted")

    expected = split_lock["dataset_metadata"]
    checks = {
        "matches": int(profile["matches"]) == int(expected["matches"]),
        "date_start": profile["date_start"] == expected["date_start"],
        "date_end": profile["date_end"] == expected["date_end"],
        "standard_50_over_matches": int(profile["standard_50_over_matches"])
        == int(expected["standard_50_over_matches"]),
        "reduced_overs_matches": int(profile["reduced_overs_matches"])
        == int(expected["reduced_overs_matches"]),
        "missing_scheduled_overs": int(profile["missing_scheduled_overs"])
        == int(expected["missing_scheduled_overs"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"ODI production source metadata drifted: {failed}")

    proposed = profile.get("proposed_splits", {})
    for name in ("train", "tuning", "calibration", "final_holdout"):
        observed = proposed.get(name, {})
        locked = split_lock["splits"][name]
        for field in ("matches", "date_start", "date_end"):
            if observed.get(field) != locked.get(field):
                raise ValueError(f"ODI production split metadata drifted: {name}.{field}")

    final = split_lock["splits"]["final_holdout"]
    if final.get("opened") is not True or final.get("consumed") is not True:
        raise ValueError("ODI production lock must record the final holdout as consumed")
    if final.get("final_gate_passed") is not True:
        raise ValueError("ODI production lock records a failed final gate")
    if split_lock["governance"].get("final_holdout_is_consumed") is not True:
        raise ValueError("ODI production governance does not mark final holdout consumed")
    if split_lock["governance"].get("final_holdout_may_be_reused_as_fresh_final_evidence"):
        raise ValueError("ODI production governance permits invalid final-holdout reuse")

    if final_result.get("protocol") != "odi-final-evaluation-result-v1":
        raise ValueError("ODI final-result protocol drifted")
    if final_result.get("status") != "consumed_final_holdout":
        raise ValueError("ODI final-result status drifted")
    if final_result.get("final_gate_passed") is not True:
        raise ValueError("ODI final-result gate did not pass")
    if final_result["source"]["archive_sha256"] != expected_sha:
        raise ValueError("ODI final evidence source digest drifted")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--snapshot-lock", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--final-result", type=Path, required=True)
    args = parser.parse_args()

    verify_odi_production_locks(
        source_manifest=_load(args.source_manifest),
        profile=_load(args.profile),
        snapshot_lock=_load(args.snapshot_lock),
        split_lock=_load(args.split_lock),
        final_result=_load(args.final_result),
    )
    print("odi_production_locks=passed")
    print("final_holdout_status=consumed_not_reusable_as_fresh_evidence")


if __name__ == "__main__":
    main()
