"""Verify the frozen Test first-innings target design remains internally consistent."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections.abc import Mapping
from pathlib import Path

EXPECTED_CHECKPOINTS = {
    "after_20_overs": 120,
    "after_40_overs": 240,
    "after_60_overs": 360,
    "after_80_overs": 480,
    "after_100_overs": 600,
}


def verify_target_design(
    *,
    split_lock: Mapping[str, object],
    design_lock: Mapping[str, object],
) -> None:
    if design_lock.get("protocol") != "test-target-design-v1":
        raise ValueError("unsupported Test target design protocol")
    if split_lock.get("protocol") != "test-chronological-split-v1":
        raise ValueError("unsupported Test split protocol")

    source = design_lock["source"]
    split_source = split_lock["source"]
    if not isinstance(source, Mapping) or not isinstance(split_source, Mapping):
        raise ValueError("invalid Test source locks")
    if source.get("archive_sha256") != split_source.get("archive_sha256"):
        raise ValueError("Test target design source digest drifted from split lock")

    target = design_lock["target"]
    if not isinstance(target, Mapping):
        raise ValueError("invalid Test target contract")
    if target.get("innings") != 1:
        raise ValueError("initial Test score target must remain first innings")
    if target.get("name") != "observed_terminal_first_innings_runs":
        raise ValueError("Test score target changed")
    if target.get("declaration_is_input_feature") is not False:
        raise ValueError("future declaration status cannot be a predictor")
    if target.get("terminal_reason_is_input_feature") is not False:
        raise ValueError("future terminal reason cannot be a predictor")

    checkpoint = design_lock["checkpoint_policy"]
    if not isinstance(checkpoint, Mapping):
        raise ValueError("invalid Test checkpoint policy")
    if checkpoint.get("checkpoints") != EXPECTED_CHECKPOINTS:
        raise ValueError("Test checkpoint contract drifted")
    if checkpoint.get("fixed_length_innings_assumption_allowed") is not False:
        raise ValueError("Test design cannot assume a fixed innings length")
    if checkpoint.get("balls_remaining_feature_allowed") is not False:
        raise ValueError("balls_remaining is prohibited for Test first-innings features")

    feature_policy = design_lock["feature_policy"]
    if not isinstance(feature_policy, Mapping):
        raise ValueError("invalid Test feature policy")
    forbidden = {"balls_remaining", "declared", "terminal_reason", "final_score"}
    declared_features = set(feature_policy.get("initial_state_features", [])) | set(
        feature_policy.get("initial_history_features", [])
    )
    overlap = sorted(forbidden & declared_features)
    if overlap:
        raise ValueError(f"forbidden Test predictor features present: {overlap}")
    if feature_policy.get("future_information_allowed") is not False:
        raise ValueError("Test future information must remain prohibited")
    if feature_policy.get("same_start_date_history_allowed") is not False:
        raise ValueError("same-start-date history must remain prohibited")

    split_final = split_lock["splits"]["final_holdout"]
    design_final = design_lock["final_holdout"]
    if not isinstance(split_final, Mapping) or not isinstance(design_final, Mapping):
        raise ValueError("invalid Test final-holdout contracts")
    for key in ("date_start", "date_end"):
        if design_final.get(key) != split_final.get(key):
            raise ValueError(f"Test final holdout drifted for {key}")
    if design_final.get("source_matches") != split_final.get("matches"):
        raise ValueError("Test final holdout match count drifted")
    if split_final.get("opened") is not False or design_final.get("opened") is not False:
        raise ValueError("Test final holdout must remain closed")
    if split_final.get("score_labels_inspected") is not False:
        raise ValueError("Test split lock records final labels as inspected")
    if design_final.get("score_labels_inspected") is not False:
        raise ValueError("Test design lock records final labels as inspected")
    if design_final.get("predictions_generated") is not False:
        raise ValueError("Test final predictions already exist")

    evaluation = design_lock["evaluation_policy"]
    if not isinstance(evaluation, Mapping):
        raise ValueError("invalid Test evaluation policy")
    if evaluation.get("primary_selection_metric") != "macro_checkpoint_mae":
        raise ValueError("Test primary selection metric drifted")
    if evaluation.get("generic_accuracy_claim_allowed") is not False:
        raise ValueError("generic Test accuracy claims must remain disabled")
    if design_lock.get("model_training_allowed") is not True:
        raise ValueError("Test model training was not enabled after target lock")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    args = parser.parse_args()
    verify_target_design(
        split_lock=_load(args.split_lock),
        design_lock=_load(args.design_lock),
    )
    print("test_target_design_lock=passed")
    print("model_training_allowed=true")
    print("final_holdout_opened=false")


if __name__ == "__main__":
    main()
