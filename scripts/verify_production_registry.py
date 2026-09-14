"""Verify production registry provenance against sealed historical evidence."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from cricket_predictor.service.production_registry import load_production_registry


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label} drifted: {actual!r} != {expected!r}")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("config/production_model_registry.json"),
    )
    parser.add_argument(
        "--t20-result",
        type=Path,
        default=Path("config/t20_final_holdout_result_lock.json"),
    )
    parser.add_argument(
        "--odi-result",
        type=Path,
        default=Path("config/odi_final_evaluation_result.json"),
    )
    parser.add_argument(
        "--test-result",
        type=Path,
        default=Path("reports/test_final_result_record.json"),
    )
    args = parser.parse_args()

    registry = load_production_registry(args.registry)
    t20 = _load(args.t20_result)
    odi = _load(args.odi_result)
    test = _load(args.test_result)

    t20_record = registry.record_for("T20")
    _require_equal(
        "T20 feature count",
        t20_record.feature_count,
        t20["frozen_model"]["feature_count"],
    )
    _require_equal(
        "T20 model version",
        t20_record.model["version"],
        t20["frozen_model"]["model_version"],
    )
    _require_equal(
        "T20 portable manifest",
        t20_record.model["portable_manifest_sha256"],
        t20["frozen_model"]["portable_manifest_sha256"],
    )
    _require_equal(
        "T20 workflow run",
        t20_record.evidence["workflow_run_id"],
        t20["workflow_run_id"],
    )
    _require_equal(
        "T20 artifact id",
        t20_record.evidence["artifact_id"],
        t20["final_result_artifact"]["artifact_id"],
    )
    _require_equal(
        "T20 artifact digest",
        t20_record.evidence["artifact_digest"],
        t20["final_result_artifact"]["artifact_digest"],
    )
    _require_equal(
        "T20 target-miss status",
        t20_record.research_status,
        "serving_parity_passed_with_preregistered_target_misses",
    )
    if all(item["met"] for item in t20["preregistered_targets"].values()):
        raise ValueError("T20 registry records target misses but evidence has none")
    if t20["serving_parity"]["status"] != "passed":
        raise ValueError("T20 serving parity no longer passes")
    reuse_allowed = t20["governance"][
        "same_1142_match_holdout_may_be_reused_for_model_selection"
    ]
    if reuse_allowed is not False:
        raise ValueError("T20 spent-holdout governance drifted")

    odi_record = registry.record_for("ODI")
    _require_equal(
        "ODI feature count",
        odi_record.feature_count,
        odi["frozen_design"]["feature_count"],
    )
    _require_equal(
        "ODI model family",
        odi_record.model["family"],
        odi["frozen_design"]["point_model_family"],
    )
    _require_equal(
        "ODI feature contract",
        odi_record.model["feature_contract"],
        odi["frozen_design"]["feature_contract"],
    )
    _require_equal(
        "ODI workflow run",
        odi_record.evidence["workflow_run_id"],
        odi["evidence"]["workflow_run_id"],
    )
    _require_equal(
        "ODI artifact id",
        odi_record.evidence["artifact_id"],
        odi["evidence"]["artifact_id"],
    )
    _require_equal(
        "ODI artifact digest",
        odi_record.evidence["artifact_digest"],
        odi["evidence"]["artifact_digest"],
    )
    if odi["final_gate_passed"] is not True:
        raise ValueError("ODI registry cannot claim final_gate_passed")
    if odi["governance"]["final_holdout_consumed"] is not True:
        raise ValueError("ODI final holdout is not recorded as consumed")

    test_record = registry.record_for("TEST")
    _require_equal("Test feature count", test_record.feature_count, 20)
    _require_equal(
        "Test model family",
        test_record.model["family"],
        test["point_model"]["family"],
    )
    _require_equal(
        "Test model sha",
        test_record.model["model_sha256"],
        test["point_model"]["model_sha256"],
    )
    _require_equal(
        "Test workflow run",
        test_record.evidence["workflow_run_id"],
        test["workflow"]["run_id"],
    )
    _require_equal(
        "Test artifact id",
        test_record.evidence["artifact_id"],
        test["evidence_artifact"]["artifact_id"],
    )
    _require_equal(
        "Test artifact digest",
        test_record.evidence["artifact_digest"],
        f"sha256:{test['evidence_artifact']['zip_sha256']}",
    )
    if test["holdout_spent"] is not True or test["post_final_tuning_prohibited"] is not True:
        raise ValueError("Test final holdout governance drifted")
    if test["governance"]["final_results_are_reporting_only"] is not True:
        raise ValueError("Test final result is no longer reporting-only")

    for format_name in ("T20", "ODI", "TEST"):
        record = registry.record_for(format_name)
        if record.serving_enabled:
            raise ValueError(f"{format_name} was enabled before artifact promotion")
        if not record.deployment_blockers:
            raise ValueError(f"{format_name} has no deployment blockers before promotion")

    print("production_registry_evidence=passed")
    print("serving_enabled=false")
    print("spent_holdouts_reused=false")


if __name__ == "__main__":
    main()
