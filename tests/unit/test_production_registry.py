# ruff: noqa: I001

import json
from pathlib import Path

import pytest

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.service.production_registry import (
    ProductionRegistryError,
    load_production_registry,
)


REGISTRY_PATH = Path("config/production_model_registry.json")


def test_registry_loads_all_formats_fail_closed() -> None:
    registry = load_production_registry(REGISTRY_PATH)
    assert set(registry.records) == {
        CricketFormat.T20,
        CricketFormat.ODI,
        CricketFormat.TEST,
    }
    assert registry.default_serving_enabled is False
    assert all(record.final_holdout_spent for record in registry.records.values())
    assert all(not record.promotable for record in registry.records.values())


def test_registry_preserves_format_readiness_distinctions() -> None:
    registry = load_production_registry(REGISTRY_PATH)
    assert registry.record_for("ODI").research_status == "final_gate_passed"
    assert (
        registry.record_for("T20").research_status
        == "serving_parity_passed_with_preregistered_target_misses"
    )
    assert (
        registry.record_for("TEST").research_status
        == "final_evaluation_complete_reporting_only"
    )


def test_registry_rejects_enabled_model_with_blockers(tmp_path: Path) -> None:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    payload["formats"]["ODI"]["serving_enabled"] = True
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProductionRegistryError, match="blockers remain"):
        load_production_registry(path)


def test_registry_rejects_unspent_final_holdout(tmp_path: Path) -> None:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    payload["formats"]["TEST"]["final_holdout_spent"] = False
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProductionRegistryError, match="must be recorded as spent"):
        load_production_registry(path)
