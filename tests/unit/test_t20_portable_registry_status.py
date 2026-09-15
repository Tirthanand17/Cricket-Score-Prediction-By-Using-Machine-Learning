from __future__ import annotations

from pathlib import Path

import pytest

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.service.model_registry import production_model_registry


@pytest.fixture(autouse=True)
def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "T20_MODEL_PATH",
        "ODI_MODEL_PATH",
        "ODI_CONTEXT_PATH",
        "TEST_MODEL_PATH",
        "TEST_CONTEXT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)


def test_registry_accepts_portable_t20_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    portable_root = tmp_path / "t20-portable"
    portable_root.mkdir()
    monkeypatch.setenv("T20_MODEL_PATH", str(portable_root))

    status = production_model_registry()[CricketFormat.T20]

    assert status.artifact_configured is True
    assert status.serving_ready is True
    assert status.serving_status == "ready"


def test_registry_accepts_legacy_t20_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_bundle = tmp_path / "t20.joblib"
    legacy_bundle.write_bytes(b"placeholder")
    monkeypatch.setenv("T20_MODEL_PATH", str(legacy_bundle))

    status = production_model_registry()[CricketFormat.T20]

    assert status.artifact_configured is True
    assert status.serving_ready is True


def test_registry_does_not_treat_odi_directory_as_model_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    odi_model_directory = tmp_path / "odi-model"
    odi_model_directory.mkdir()
    odi_context = tmp_path / "odi-context.joblib"
    odi_context.write_bytes(b"placeholder")
    monkeypatch.setenv("ODI_MODEL_PATH", str(odi_model_directory))
    monkeypatch.setenv("ODI_CONTEXT_PATH", str(odi_context))

    status = production_model_registry()[CricketFormat.ODI]

    assert status.artifact_configured is False
    assert status.serving_ready is False
    assert status.serving_status == "artifacts_not_configured"


def test_registry_rejects_missing_t20_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("T20_MODEL_PATH", "/path/that/does/not/exist")

    status = production_model_registry()[CricketFormat.T20]

    assert status.artifact_configured is False
    assert status.serving_ready is False
    assert status.serving_status == "artifact_not_configured"
