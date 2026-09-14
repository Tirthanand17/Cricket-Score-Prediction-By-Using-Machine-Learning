"""Verify the accuracy-research-v2 governance lock and legacy evidence boundaries."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "config" / "accuracy_research_v2_lock.json"
ODI_SPLIT_PATH = ROOT / "config" / "odi_split_lock.json"
TEST_SPLIT_PATH = ROOT / "config" / "test_split_lock.json"
TEST_FINAL_RECORD_PATH = ROOT / "reports" / "test_final_result_record.json"
T20_FINAL_LOCK_PATH = ROOT / "config" / "t20_final_holdout_result_lock.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify() -> dict[str, object]:
    lock = _load(LOCK_PATH)
    if lock["protocol"] != "accuracy-research-v2-governance-lock-v1":
        raise ValueError("unexpected accuracy research v2 protocol")

    legacy = lock["legacy_final_evidence"]
    if set(legacy) != {"T20", "ODI", "TEST"}:
        raise ValueError("accuracy research v2 must cover exactly T20, ODI and TEST")

    for format_name, spec in legacy.items():
        if spec["spent"] is not True:
            raise ValueError(f"{format_name} legacy final evidence must be marked spent")
        for field in (
            "may_be_used_for_model_selection",
            "may_be_used_for_hyperparameter_tuning",
            "may_be_reused_as_fresh_final_evidence",
        ):
            if spec[field] is not False:
                raise ValueError(f"{format_name} {field} must be false")

    development = lock["development_evidence_policy"]
    required_true = (
        "selection_may_use_only_pre_final_training_and_tuning_partitions",
        "leakage_checks_required",
        "deterministic_seeds_required",
        "report_must_label_results_as_development_only",
    )
    for field in required_true:
        if development[field] is not True:
            raise ValueError(f"development policy requires {field}=true")
    if development["legacy_final_predictions_may_not_rank_challengers"] is not True:
        raise ValueError("spent final predictions must never rank v2 challengers")
    if development["calibration_partition_may_not_select_point_models"] is not True:
        raise ValueError("calibration data must not select v2 point models")
    if development["same_date_history_allowed"] is not False:
        raise ValueError("same-date history must remain prohibited")
    if development["future_history_allowed"] is not False:
        raise ValueError("future history must remain prohibited")

    future = lock["future_fresh_evidence"]
    for field in (
        "requires_new_source_snapshot",
        "matches_must_be_strictly_after_legacy_source_end_date",
        "split_must_be_locked_before_label_based_model_selection",
        "new_final_holdout_must_be_opened_once",
        "new_final_holdout_must_never_be_reused_for_selection",
        "production_promotion_requires_separate_governed_decision",
    ):
        if future[field] is not True:
            raise ValueError(f"future evidence policy requires {field}=true")

    odi = _load(ODI_SPLIT_PATH)
    odi_final = odi["splits"]["final_holdout"]
    if odi_final.get("consumed") is not True:
        raise ValueError("ODI final holdout must remain consumed")
    if odi["governance"]["final_holdout_may_be_reused_as_fresh_final_evidence"] is not False:
        raise ValueError("ODI final holdout reuse prohibition changed")
    if legacy["ODI"]["legacy_source_end_date"] != odi["dataset_metadata"]["date_end"]:
        raise ValueError("ODI v2 source boundary does not match locked source end date")

    test_split = _load(TEST_SPLIT_PATH)
    test_record = _load(TEST_FINAL_RECORD_PATH)
    if test_record.get("holdout_spent") is not True:
        raise ValueError("Test final holdout must remain spent")
    if test_record.get("post_final_tuning_prohibited") is not True:
        raise ValueError("Test post-final tuning prohibition changed")
    test_source_end = test_split["dataset_metadata"]["latest_match_end_date"]
    if legacy["TEST"]["legacy_source_end_date"] != test_source_end:
        raise ValueError("Test v2 source boundary does not match locked source profile")

    t20_final = _load(T20_FINAL_LOCK_PATH)
    if t20_final["governance"]["post_holdout_model_selection_allowed"] is not False:
        raise ValueError("T20 post-holdout model-selection prohibition changed")
    if t20_final["governance"]["same_1142_match_holdout_may_be_reused_for_model_selection"] is not False:
        raise ValueError("T20 spent holdout reuse prohibition changed")
    t20_date_end = t20_final["dataset"]["date_end"]
    if legacy["T20"]["legacy_source_end_date"] != t20_date_end:
        raise ValueError("T20 v2 source boundary does not match locked final evidence")

    prohibited = lock["prohibited"]
    if not all(prohibited.values()):
        raise ValueError("all prohibited accuracy-research-v2 operations must remain prohibited")

    return {
        "status": "passed",
        "protocol": lock["protocol"],
        "formats": sorted(legacy),
        "production_replacement_allowed": lock["scope"]["production_replacement_allowed"],
        "generic_accuracy_claim_allowed": lock["scope"]["generic_accuracy_claim_allowed"],
    }


def main() -> None:
    print(json.dumps(verify(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
