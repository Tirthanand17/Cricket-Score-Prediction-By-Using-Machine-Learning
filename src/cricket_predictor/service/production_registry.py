"""Governed registry for research-validated model promotion into serving."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cricket_predictor.domain.formats import CricketFormat


class ProductionRegistryError(ValueError):
    """The production model registry is invalid or unsafe to serve."""


@dataclass(frozen=True, slots=True)
class ProductionModelRecord:
    format: CricketFormat
    research_status: str
    serving_enabled: bool
    feature_count: int
    request_contract: str
    validated_checkpoints: tuple[int, ...]
    model: dict[str, Any]
    evidence: dict[str, Any]
    final_holdout_spent: bool
    generic_accuracy_claim_allowed: bool
    deployment_blockers: tuple[str, ...]

    @property
    def promotable(self) -> bool:
        """Return whether this record is allowed to accept production traffic."""
        return self.serving_enabled and not self.deployment_blockers


@dataclass(frozen=True, slots=True)
class ProductionModelRegistry:
    protocol: str
    default_serving_enabled: bool
    records: dict[CricketFormat, ProductionModelRecord]
    governance: dict[str, bool]

    def record_for(self, format_: CricketFormat | str) -> ProductionModelRecord:
        try:
            key = CricketFormat(format_)
        except ValueError as exc:
            raise ProductionRegistryError(f"unsupported cricket format: {format_}") from exc
        try:
            return self.records[key]
        except KeyError as exc:
            raise ProductionRegistryError(f"registry has no record for {key.value}") from exc


def load_production_registry(path: str | Path) -> ProductionModelRegistry:
    """Load and strictly validate the production model registry."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("protocol") != "production-model-registry-v1":
        raise ProductionRegistryError("unsupported production registry protocol")
    if raw.get("default_serving_enabled") is not False:
        raise ProductionRegistryError("production registry must fail closed by default")

    formats = raw.get("formats")
    if not isinstance(formats, dict):
        raise ProductionRegistryError("registry formats must be an object")
    expected = {format_.value for format_ in CricketFormat}
    if set(formats) != expected:
        raise ProductionRegistryError(
            f"registry formats must be exactly {sorted(expected)}; got {sorted(formats)}"
        )

    records: dict[CricketFormat, ProductionModelRecord] = {}
    for name, payload in formats.items():
        if not isinstance(payload, dict):
            raise ProductionRegistryError(f"registry record {name} must be an object")
        format_ = CricketFormat(name)
        blockers = payload.get("deployment_blockers")
        checkpoints = payload.get("validated_checkpoints")
        if not isinstance(blockers, list) or any(not str(item).strip() for item in blockers):
            raise ProductionRegistryError(f"registry blockers are invalid for {name}")
        if not isinstance(checkpoints, list) or not checkpoints:
            raise ProductionRegistryError(f"registry checkpoints are invalid for {name}")
        if len(set(checkpoints)) != len(checkpoints):
            raise ProductionRegistryError(f"registry checkpoints contain duplicates for {name}")
        if any(not isinstance(item, int) or item <= 0 for item in checkpoints):
            raise ProductionRegistryError(
                f"registry checkpoints must be positive integers for {name}"
            )
        if payload.get("final_holdout_spent") is not True:
            raise ProductionRegistryError(f"final holdout must be recorded as spent for {name}")
        if payload.get("generic_accuracy_claim_allowed") is not False:
            raise ProductionRegistryError(
                f"generic accuracy claims must remain disabled for {name}"
            )
        serving_enabled = payload.get("serving_enabled")
        if not isinstance(serving_enabled, bool):
            raise ProductionRegistryError(f"serving_enabled must be boolean for {name}")
        if serving_enabled and blockers:
            raise ProductionRegistryError(f"cannot enable {name} while deployment blockers remain")
        feature_count = payload.get("feature_count")
        if not isinstance(feature_count, int) or feature_count <= 0:
            raise ProductionRegistryError(f"feature_count must be positive for {name}")
        request_contract = payload.get("request_contract")
        if not isinstance(request_contract, str) or not request_contract:
            raise ProductionRegistryError(f"request_contract is missing for {name}")
        model = payload.get("model")
        evidence = payload.get("evidence")
        if not isinstance(model, dict) or not model:
            raise ProductionRegistryError(f"model metadata is missing for {name}")
        if not isinstance(evidence, dict) or not evidence:
            raise ProductionRegistryError(f"evidence metadata is missing for {name}")

        records[format_] = ProductionModelRecord(
            format=format_,
            research_status=str(payload.get("research_status", "")),
            serving_enabled=serving_enabled,
            feature_count=feature_count,
            request_contract=request_contract,
            validated_checkpoints=tuple(checkpoints),
            model=dict(model),
            evidence=dict(evidence),
            final_holdout_spent=True,
            generic_accuracy_claim_allowed=False,
            deployment_blockers=tuple(str(item) for item in blockers),
        )

    governance = raw.get("governance")
    if not isinstance(governance, dict):
        raise ProductionRegistryError("registry governance must be an object")
    required_governance = {
        "spent_holdouts_may_not_enable_or_select_models",
        "serving_must_fail_closed_when_blockers_exist",
        "artifact_provenance_must_match_final_evidence",
        "future_model_changes_require_new_unseen_evaluation_data",
    }
    if any(governance.get(key) is not True for key in required_governance):
        raise ProductionRegistryError(
            "one or more mandatory production governance controls are off"
        )

    return ProductionModelRegistry(
        protocol=raw["protocol"],
        default_serving_enabled=False,
        records=records,
        governance={key: bool(value) for key, value in governance.items()},
    )
