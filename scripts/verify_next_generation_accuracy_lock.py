"""Verify the next-generation accuracy research lock against spent evidence."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "config" / "next_generation_accuracy_lock.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _date(value: str) -> date:
    return date.fromisoformat(value)


def _verify_format_window(
    name: str,
    policy: dict[str, Any],
    *,
    expected_dev_end: str,
    expected_spent_start: str,
    expected_spent_end: str,
    expected_source_latest: str,
) -> None:
    if policy["historical_development_end"] != expected_dev_end:
        raise AssertionError(f"{name}: historical development cutoff drifted")
    if policy["spent_holdout_start"] != expected_spent_start:
        raise AssertionError(f"{name}: spent holdout start drifted")
    if policy["spent_holdout_end"] != expected_spent_end:
        raise AssertionError(f"{name}: spent holdout end drifted")
    if policy["locked_source_latest_date"] != expected_source_latest:
        raise AssertionError(f"{name}: locked source latest date drifted")

    dev_end = _date(policy["historical_development_end"])
    spent_start = _date(policy["spent_holdout_start"])
    spent_end = _date(policy["spent_holdout_end"])
    latest = _date(policy["locked_source_latest_date"])
    fresh_after = _date(policy["fresh_data_eligible_after"])
    if not dev_end < spent_start <= spent_end <= latest:
        raise AssertionError(f"{name}: invalid historical/spent chronology")
    if fresh_after < latest:
        raise AssertionError(f"{name}: fresh data boundary predates locked source")


def main() -> None:
    lock = _load(LOCK)
    if lock.get("protocol") != "next-generation-accuracy-research-v1":
        raise AssertionError("unexpected next-generation accuracy protocol")
    if lock.get("status") != "development_only":
        raise AssertionError("next-generation research must remain development-only")
    if lock.get("production_baseline_immutable") is not True:
        raise AssertionError("frozen production baseline must remain immutable")
    if lock.get("production_replacement_allowed_in_this_phase") is not False:
        raise AssertionError("development phase cannot replace production")
    if lock.get("generic_accuracy_claim_allowed") is not False:
        raise AssertionError("generic accuracy claims must remain prohibited")

    t20 = _load(ROOT / "config" / "t20_final_holdout_result_lock.json")
    odi = _load(ROOT / "config" / "odi_split_lock.json")
    test_split = _load(ROOT / "config" / "test_split_lock.json")
    test_spent = _load(ROOT / "config" / "test_final_holdout_spent.json")

    if t20["governance"]["same_1142_match_holdout_may_be_reused_for_model_selection"]:
        raise AssertionError("T20 spent holdout unexpectedly allows model selection")
    if odi["governance"]["final_holdout_may_be_used_for_model_selection"]:
        raise AssertionError("ODI spent holdout unexpectedly allows model selection")
    if test_spent["reuse_for_model_selection_or_tuning_allowed"]:
        raise AssertionError("Test spent holdout unexpectedly allows reuse")
    if test_spent.get("spent") is not True:
        raise AssertionError("authoritative Test holdout-spent record is not spent")

    formats = lock["formats"]
    if set(formats) != {"T20", "ODI", "TEST"}:
        raise AssertionError("accuracy lock must govern exactly T20, ODI and TEST")

    _verify_format_window(
        "T20",
        formats["T20"],
        expected_dev_end="2025-08-02",
        expected_spent_start=t20["dataset"]["date_start"],
        expected_spent_end=t20["dataset"]["date_end"],
        expected_source_latest=t20["dataset"]["date_end"],
    )
    _verify_format_window(
        "ODI",
        formats["ODI"],
        expected_dev_end=odi["splits"]["calibration"]["date_end"],
        expected_spent_start=odi["splits"]["final_holdout"]["date_start"],
        expected_spent_end=odi["splits"]["final_holdout"]["date_end"],
        expected_source_latest=odi["dataset_metadata"]["date_end"],
    )
    _verify_format_window(
        "TEST",
        formats["TEST"],
        expected_dev_end=test_split["splits"]["calibration"]["date_end"],
        expected_spent_start=test_spent["spent_period"]["date_start"],
        expected_spent_end=test_spent["spent_period"]["date_end"],
        expected_source_latest=test_split["dataset_metadata"]["latest_match_end_date"],
    )

    governance = lock["governance"]
    required_false = (
        "old_final_holdout_reuse_for_selection_allowed",
        "old_final_holdout_reuse_for_tuning_allowed",
        "old_final_holdout_reuse_as_fresh_evidence_allowed",
        "same_day_history_allowed",
        "future_history_allowed",
        "fresh_future_final_holdout_may_select_or_tune_model",
        "production_model_may_change_before_new_final_evidence",
    )
    for key in required_false:
        if governance.get(key) is not False:
            raise AssertionError(f"governance flag must be false: {key}")

    required_true = (
        "walk_forward_validation_required_for_candidate_selection",
        "whole_match_splitting_required",
        "same_date_grouping_required",
        "fresh_future_final_holdout_must_be_locked_before_label_inspection",
        "frozen_public_release_must_remain_unchanged",
    )
    for key in required_true:
        if governance.get(key) is not True:
            raise AssertionError(f"governance flag must be true: {key}")

    print(
        json.dumps(
            {
                "protocol": lock["protocol"],
                "status": "passed",
                "formats": sorted(formats),
                "production_replacement_allowed": False,
                "spent_holdout_reuse_allowed": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
