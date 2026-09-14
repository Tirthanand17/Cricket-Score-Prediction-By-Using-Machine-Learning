"""Package the exact frozen Test point model into the deployable serving bundle.

This script does not train or tune a model. It consumes the immutable pre-open
model/interval artifact preserved by the successful one-shot Test final workflow
and verifies it against the spent-holdout/result records before packaging.
"""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import joblib

from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_serving import (
    TestModelBundle,
    load_test_bundle,
    save_test_bundle,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_evidence(
    *,
    preopen_dir: Path,
    result: dict[str, Any],
    spent: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    if result.get("protocol") != "test-final-result-record-v1":
        raise ValueError("unexpected Test final result protocol")
    if result.get("status") != "complete" or result.get("holdout_spent") is not True:
        raise ValueError("Test final result is not complete/spent")
    if result.get("post_final_tuning_prohibited") is not True:
        raise ValueError("Test result record does not prohibit post-final tuning")

    if spent.get("protocol") != "test-final-holdout-spent-v1":
        raise ValueError("unexpected Test spent-holdout protocol")
    if spent.get("spent") is not True:
        raise ValueError("Test final holdout is not marked spent")
    if spent.get("reuse_for_model_selection_or_tuning_allowed") is not False:
        raise ValueError("spent Test holdout incorrectly allows model reuse")
    if int(spent["spent_by_workflow_run_id"]) != int(result["workflow"]["run_id"]):
        raise ValueError("Test spent/result workflow evidence does not match")
    if int(spent["evidence_artifact_id"]) != int(result["evidence_artifact"]["artifact_id"]):
        raise ValueError("Test spent/result artifact evidence does not match")

    governance = result["governance"]
    forbidden = (
        "model_selection_performed_on_final",
        "hyperparameter_tuning_performed_on_final",
        "feature_selection_performed_on_final",
        "target_selection_performed_on_final",
        "checkpoint_selection_performed_on_final",
        "interval_method_selection_performed_on_final",
    )
    if any(governance[key] is not False for key in forbidden):
        raise ValueError("Test final result indicates design influence from final holdout")
    if governance.get("post_final_repair_on_this_holdout_allowed") is not False:
        raise ValueError("Test final result incorrectly permits holdout repair")

    manifest_path = preopen_dir / "test_final_preopen_manifest.json"
    manifest = _load(manifest_path)
    if manifest.get("protocol") != "test-final-preopen-artifact-v1":
        raise ValueError("unexpected Test pre-open artifact protocol")
    if manifest.get("feature_names") != list(TEST_NUMERIC_FEATURES):
        raise ValueError("Test pre-open artifact feature order drifted")
    if int(manifest.get("feature_count", -1)) != len(TEST_NUMERIC_FEATURES):
        raise ValueError("Test pre-open artifact feature count drifted")
    if manifest.get("calibration_used_to_change_point_model") is not False:
        raise ValueError("calibration changed the Test point model")

    point = manifest["point_model"]
    if point.get("family") != "extra_trees":
        raise ValueError("Test pre-open point model is not Extra Trees")
    if point.get("fit_partitions") != ["train", "tuning"]:
        raise ValueError("Test production point-model fit partitions drifted")
    if int(point.get("fit_matches", -1)) != int(result["point_model"]["fit_matches"]):
        raise ValueError("Test production fit-match count drifted")
    if int(point.get("fit_rows", -1)) != int(result["point_model"]["fit_rows"]):
        raise ValueError("Test production fit-row count drifted")

    source_hash = str(manifest["source_archive_sha256"])
    if source_hash != str(result["source"]["archive_sha256"]):
        raise ValueError("Test source hash drifted between pre-open and final evidence")

    model_path = preopen_dir / str(point["model_file"])
    if not model_path.is_file():
        raise ValueError(f"preserved Test point model is missing: {model_path}")
    model_sha = _sha256(model_path)
    if model_sha != str(point["model_sha256"]):
        raise ValueError("preserved Test point-model file hash does not match manifest")
    if model_sha != str(result["point_model"]["model_sha256"]):
        raise ValueError("preserved Test point-model hash does not match final record")

    interval = manifest["interval_calibration"]
    if interval.get("fit_partition") != "calibration":
        raise ValueError("Test interval calibration partition drifted")
    if int(interval.get("fit_matches", -1)) != 92:
        raise ValueError("Test calibration match count drifted")
    if int(interval.get("fit_rows", -1)) != 338:
        raise ValueError("Test calibration row count drifted")
    if interval.get("levels") != [50, 80, 90]:
        raise ValueError("Test interval levels drifted")

    expected_fit_examples = {
        "after_20_overs": 92,
        "after_40_overs": 86,
        "after_60_overs": 71,
        "after_80_overs": 51,
        "after_100_overs": 38,
    }
    if interval.get("fit_examples") != expected_fit_examples:
        raise ValueError("Test calibration checkpoint counts drifted")

    return manifest, model_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--preopen-dir", type=Path, required=True)
    parser.add_argument("--result-record", type=Path, required=True)
    parser.add_argument("--spent-lock", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output-bundle", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    result = _load(args.result_record)
    spent = _load(args.spent_lock)
    manifest, model_path = _verify_evidence(
        preopen_dir=args.preopen_dir,
        result=result,
        spent=spent,
    )

    point_model = joblib.load(model_path)
    corrections = {
        str(label): {str(level): float(value) for level, value in levels.items()}
        for label, levels in manifest["interval_calibration"][
            "checkpoint_corrections"
        ].items()
    }
    bundle = TestModelBundle(
        version=args.version,
        features=list(TEST_NUMERIC_FEATURES),
        point_model=point_model,
        checkpoint_corrections=corrections,
        source_archive_sha256=str(manifest["source_archive_sha256"]),
    )
    save_test_bundle(bundle, args.output_bundle)
    reloaded = load_test_bundle(args.output_bundle)
    if reloaded.version != args.version:
        raise AssertionError("Test bundle round-trip version mismatch")

    output = {
        "protocol": "test-production-bundle-v1",
        "model_version": args.version,
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "features": list(TEST_NUMERIC_FEATURES),
        "point_model_family": "extra_trees",
        "point_model_fit_partitions": ["train", "tuning"],
        "point_model_fit_matches": int(manifest["point_model"]["fit_matches"]),
        "point_model_fit_rows": int(manifest["point_model"]["fit_rows"]),
        "calibration_fit_matches": int(
            manifest["interval_calibration"]["fit_matches"]
        ),
        "calibration_fit_rows": int(manifest["interval_calibration"]["fit_rows"]),
        "checkpoint_corrections": corrections,
        "source_archive_sha256": str(manifest["source_archive_sha256"]),
        "preserved_point_model_sha256": _sha256(model_path),
        "production_bundle_sha256": _sha256(args.output_bundle),
        "final_evidence": {
            "workflow_run_id": int(result["workflow"]["run_id"]),
            "workflow_head_sha": str(result["workflow"]["head_sha"]),
            "artifact_id": int(result["evidence_artifact"]["artifact_id"]),
            "artifact_name": str(result["evidence_artifact"]["name"]),
            "artifact_zip_sha256": str(result["evidence_artifact"]["zip_sha256"]),
            "holdout_spent": True,
        },
        "governance": {
            "model_retrained_for_production": False,
            "calibration_recomputed_for_production": False,
            "final_holdout_reopened": False,
            "final_holdout_used_for_model_selection_or_tuning": False,
        },
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
