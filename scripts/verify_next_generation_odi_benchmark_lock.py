"""Verify the next-generation ODI benchmark preregistration against parent governance."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NEXTGEN_LOCK = ROOT / "config" / "next_generation_accuracy_lock.json"
BENCHMARK_LOCK = ROOT / "config" / "next_generation_odi_benchmark_lock.json"
ODI_SPLIT_LOCK = ROOT / "config" / "odi_split_lock.json"
ODI_FINAL_RESULT = ROOT / "config" / "odi_final_evaluation_result.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify() -> dict[str, object]:
    nextgen = _load(NEXTGEN_LOCK)
    benchmark = _load(BENCHMARK_LOCK)
    split = _load(ODI_SPLIT_LOCK)
    final_result = _load(ODI_FINAL_RESULT)

    if nextgen["protocol"] != "next-generation-accuracy-research-v1":
        raise ValueError("unexpected next-generation parent protocol")
    if benchmark["protocol"] != "next-generation-odi-development-benchmark-v1":
        raise ValueError("unexpected ODI benchmark protocol")
    if benchmark["status"] != "preregistered_before_benchmark":
        raise ValueError("ODI benchmark must remain preregistered before execution")

    odi = nextgen["formats"]["ODI"]
    data = benchmark["data"]
    if data["historical_development_end"] != odi["historical_development_end"]:
        raise ValueError("ODI development cutoff differs from parent governance")
    if data["spent_holdout_start"] != odi["spent_holdout_start"]:
        raise ValueError("ODI spent holdout start differs from parent governance")
    if data["spent_holdout_end"] != odi["spent_holdout_end"]:
        raise ValueError("ODI spent holdout end differs from parent governance")
    if data["spent_final_holdout_allowed"] is not False:
        raise ValueError("spent ODI final holdout must remain prohibited")
    if data["same_day_history_allowed"] is not False:
        raise ValueError("same-day ODI history must remain prohibited")
    if data["future_history_allowed"] is not False:
        raise ValueError("future ODI history must remain prohibited")

    final_spec = split["splits"]["final_holdout"]
    if final_spec.get("consumed") is not True:
        raise ValueError("ODI split lock must record consumed final holdout")
    if final_spec["date_start"] != data["spent_holdout_start"]:
        raise ValueError("ODI benchmark spent start differs from split lock")
    if final_spec["date_end"] != data["spent_holdout_end"]:
        raise ValueError("ODI benchmark spent end differs from split lock")
    calibration_end = split["splits"]["calibration"]["date_end"]
    if calibration_end != data["historical_development_end"]:
        raise ValueError("ODI development end differs from historical calibration end")

    if final_result.get("status") != "consumed_final_holdout":
        raise ValueError("ODI final result must remain consumed")
    result_governance = final_result["governance"]
    if result_governance["final_holdout_consumed"] is not True:
        raise ValueError("ODI final result consumption flag changed")
    if result_governance["final_holdout_may_not_be_reused_for_model_selection"] is not True:
        raise ValueError("ODI final model-selection reuse prohibition changed")
    if result_governance["later_reruns_are_not_valid_new_final_evidence"] is not True:
        raise ValueError("ODI final rerun evidence prohibition changed")

    walk = benchmark["walk_forward"]
    for key in (
        "min_train_matches",
        "validation_matches",
        "min_validation_matches",
        "training_stride_balls",
    ):
        if int(walk[key]) <= 0:
            raise ValueError(f"ODI walk-forward {key} must be positive")
    if int(walk["min_validation_matches"]) > int(walk["validation_matches"]):
        raise ValueError("minimum ODI validation matches exceed target window")
    if float(walk["weight_half_life_days"]) <= 0:
        raise ValueError("ODI recency half-life must be positive")

    singles = benchmark["candidate_models"]["single_models"]
    if singles != ["extra_trees", "xgboost", "hist_gradient_boosting"]:
        raise ValueError("unexpected preregistered ODI single-model set")
    blend_names: set[tuple[str, str, float]] = set()
    for spec in benchmark["candidate_models"]["fixed_blends"]:
        left = str(spec["left"])
        right = str(spec["right"])
        weight = float(spec["right_weight"])
        if left not in singles or right not in singles or left == right:
            raise ValueError("invalid ODI fixed blend model pair")
        if not 0.0 < weight < 1.0:
            raise ValueError("ODI fixed blend weight must be inside (0, 1)")
        key = (left, right, weight)
        if key in blend_names:
            raise ValueError("duplicate ODI fixed blend preregistration")
        blend_names.add(key)

    if benchmark["selection"]["incumbent_reference"] != "extra_trees":
        raise ValueError("ODI incumbent reference must remain frozen Extra Trees")
    if benchmark["production_replacement_allowed"] is not False:
        raise ValueError("development benchmark cannot authorize production replacement")
    if benchmark["generic_accuracy_claim_allowed"] is not False:
        raise ValueError("generic accuracy claims remain prohibited")
    if not all(benchmark["prohibited"].values()):
        raise ValueError("all ODI benchmark prohibited operations must stay prohibited")

    return {
        "status": "passed",
        "protocol": benchmark["protocol"],
        "candidate_count": len(singles) + len(blend_names),
        "historical_development_end": data["historical_development_end"],
        "spent_final_holdout_allowed": data["spent_final_holdout_allowed"],
        "production_replacement_allowed": benchmark["production_replacement_allowed"],
    }


def main() -> None:
    print(json.dumps(verify(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
