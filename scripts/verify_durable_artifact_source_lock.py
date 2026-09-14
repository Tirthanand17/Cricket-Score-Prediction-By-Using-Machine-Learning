#!/usr/bin/env python3
"""Verify durable artifact source identities against frozen repository evidence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
EXPECTED_FORMATS = {"T20", "ODI", "TEST"}
TWO_GIB = 2 * 1024**3


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"expected object at {key}")
    return value


def _require_equal(label: str, observed: object, expected: object) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected={expected!r} observed={observed!r}")


def validate_lock(
    *,
    source_lock: dict[str, object],
    t20_final_lock: dict[str, object],
    odi_record: dict[str, object],
    test_record: dict[str, object],
) -> dict[str, object]:
    _require_equal(
        "source lock protocol",
        source_lock.get("protocol"),
        "durable-production-artifact-source-lock-v1",
    )

    release = _mapping(source_lock, "release")
    if release.get("mode") != "draft_only":
        raise ValueError("durable release mode must remain draft_only")
    if release.get("automatic_publication_allowed") is not False:
        raise ValueError("automatic release publication must remain disabled")
    max_asset_bytes = int(release["max_asset_bytes"])
    if max_asset_bytes <= 0 or max_asset_bytes >= TWO_GIB:
        raise ValueError("max_asset_bytes must be positive and strictly below 2 GiB")

    formats = _mapping(source_lock, "formats")
    if set(formats) != EXPECTED_FORMATS:
        raise ValueError("source lock must contain exactly T20, ODI and TEST")

    for format_name, raw_record in formats.items():
        if not isinstance(raw_record, dict):
            raise ValueError(f"format record must be an object: {format_name}")
        digest = str(raw_record.get("artifact_digest", ""))
        if SHA256_RE.fullmatch(digest) is None:
            raise ValueError(f"invalid artifact digest for {format_name}")
        prefix = str(raw_record.get("release_asset_prefix", ""))
        if not prefix or Path(prefix).name != prefix:
            raise ValueError(f"unsafe release asset prefix for {format_name}")
        size = int(raw_record["artifact_size_bytes"])
        requires_chunking = bool(raw_record["requires_chunking"])
        _require_equal(
            f"{format_name} chunking policy",
            requires_chunking,
            size > max_asset_bytes,
        )

    t20 = _mapping(formats, "T20")
    frozen_t20 = _mapping(t20_final_lock, "frozen_artifact")
    _require_equal("T20 workflow run", t20["workflow_run_id"], frozen_t20["source_workflow_run_id"])
    _require_equal("T20 head SHA", t20["workflow_head_sha"], frozen_t20["source_commit_sha"])
    _require_equal("T20 artifact id", t20["artifact_id"], frozen_t20["artifact_id"])
    _require_equal("T20 artifact name", t20["artifact_name"], frozen_t20["artifact_name"])
    _require_equal("T20 artifact digest", t20["artifact_digest"], frozen_t20["artifact_digest"])
    t20_model = _mapping(t20, "model")
    _require_equal("T20 model version", t20_model["version"], frozen_t20["model_version"])
    _require_equal("T20 feature count", t20_model["feature_count"], frozen_t20["feature_count"])
    _require_equal("T20 package bytes", t20_model["package_bytes"], frozen_t20["package_bytes"])

    odi = _mapping(formats, "ODI")
    odi_artifact = _mapping(odi_record, "artifact")
    odi_workflow = _mapping(odi_record, "workflow")
    _require_equal("ODI workflow run", odi["workflow_run_id"], odi_workflow["run_id"])
    _require_equal("ODI head SHA", odi["workflow_head_sha"], odi_workflow["head_sha"])
    _require_equal("ODI artifact id", odi["artifact_id"], odi_artifact["id"])
    _require_equal("ODI artifact name", odi["artifact_name"], odi_artifact["name"])
    _require_equal("ODI artifact size", odi["artifact_size_bytes"], odi_artifact["size_bytes"])
    _require_equal("ODI artifact digest", odi["artifact_digest"], odi_artifact["digest"])
    _require_equal("ODI expires_at", odi["expires_at"], odi_artifact["expires_at"])
    odi_model = _mapping(odi, "model")
    recorded_odi_model = _mapping(odi_record, "model")
    recorded_odi_context = _mapping(odi_record, "context")
    _require_equal(
        "ODI model SHA",
        odi_model["model_sha256"],
        recorded_odi_model["model_sha256"],
    )
    _require_equal(
        "ODI context SHA",
        odi_model["context_sha256"],
        recorded_odi_context["context_sha256"],
    )

    test = _mapping(formats, "TEST")
    test_artifact = _mapping(test_record, "production_artifact")
    test_workflow = _mapping(test_record, "production_workflow")
    _require_equal("Test workflow run", test["workflow_run_id"], test_workflow["run_id"])
    _require_equal("Test head SHA", test["workflow_head_sha"], test_workflow["head_sha"])
    _require_equal("Test artifact id", test["artifact_id"], test_artifact["artifact_id"])
    _require_equal("Test artifact name", test["artifact_name"], test_artifact["name"])
    _require_equal("Test artifact size", test["artifact_size_bytes"], test_artifact["size_bytes"])
    expected_test_digest = f"sha256:{test_artifact['zip_sha256']}"
    _require_equal("Test artifact digest", test["artifact_digest"], expected_test_digest)
    test_model = _mapping(test, "model")
    recorded_test_model = _mapping(test_record, "model")
    recorded_test_context = _mapping(test_record, "serving_context")
    _require_equal(
        "Test preserved point-model SHA",
        test_model["preserved_point_model_sha256"],
        recorded_test_model["preserved_point_model_sha256"],
    )
    _require_equal(
        "Test production bundle SHA",
        test_model["production_bundle_sha256"],
        recorded_test_model["production_bundle_sha256"],
    )
    _require_equal(
        "Test context SHA",
        test_model["context_sha256"],
        recorded_test_context["context_sha256"],
    )

    governance = _mapping(source_lock, "governance")
    prohibited_true = (
        "model_files_may_be_modified",
        "model_parameters_may_be_changed",
        "research_holdouts_may_be_reopened",
        "release_may_be_published_automatically",
    )
    for key in prohibited_true:
        if governance.get(key) is not False:
            raise ValueError(f"governance invariant must remain false: {key}")
    reconstruction_required = governance.get(
        "release_assets_must_reconstruct_to_locked_actions_artifact_digest"
    )
    if reconstruction_required is not True:
        raise ValueError("release reconstruction verification must remain required")

    return {
        "status": "passed",
        "formats": sorted(formats),
        "max_asset_bytes": max_asset_bytes,
        "release_mode": release["mode"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-lock",
        type=Path,
        default=Path("config/durable_artifact_source_lock.json"),
    )
    parser.add_argument(
        "--t20-final-lock",
        type=Path,
        default=Path("config/t20_final_holdout_evaluation_lock.json"),
    )
    parser.add_argument(
        "--odi-record",
        type=Path,
        default=Path("reports/odi_production_artifact_record.json"),
    )
    parser.add_argument(
        "--test-record",
        type=Path,
        default=Path("reports/test_production_artifact_record.json"),
    )
    args = parser.parse_args()

    result = validate_lock(
        source_lock=_read_json(args.source_lock),
        t20_final_lock=_read_json(args.t20_final_lock),
        odi_record=_read_json(args.odi_record),
        test_record=_read_json(args.test_record),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
