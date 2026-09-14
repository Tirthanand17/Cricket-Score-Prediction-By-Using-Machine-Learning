from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main

client = TestClient(main.app)


def test_registry_keeps_research_and_serving_readiness_separate(
    monkeypatch,
) -> None:
    monkeypatch.delenv("T20_MODEL_PATH", raising=False)
    monkeypatch.delenv("ODI_MODEL_PATH", raising=False)
    monkeypatch.delenv("ODI_CONTEXT_PATH", raising=False)
    monkeypatch.delenv("TEST_MODEL_PATH", raising=False)
    monkeypatch.delenv("TEST_CONTEXT_PATH", raising=False)

    response = client.get("/v1/models")

    assert response.status_code == 200
    payload = response.json()
    formats = {entry["format"]: entry for entry in payload["formats"]}

    assert formats["T20"]["research_status"] == "validated"
    assert formats["T20"]["serving_ready"] is False
    assert formats["T20"]["serving_status"] == "artifact_not_configured"

    assert formats["ODI"]["research_status"] == "validated_final_holdout_spent"
    assert formats["ODI"]["serving_ready"] is False
    assert formats["ODI"]["serving_status"] == "artifacts_not_configured"

    assert formats["TEST"]["research_status"] == "validated_final_holdout_spent"
    assert formats["TEST"]["serving_ready"] is False
    assert formats["TEST"]["serving_status"] == "artifacts_not_configured"


def test_t20_registry_ready_only_when_model_file_exists(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "t20.joblib"
    model_path.write_bytes(b"placeholder")
    monkeypatch.setenv("T20_MODEL_PATH", str(model_path))

    response = client.get("/v1/models")

    assert response.status_code == 200
    formats = {entry["format"]: entry for entry in response.json()["formats"]}
    assert formats["T20"]["artifact_configured"] is True
    assert formats["T20"]["serving_ready"] is True
    assert formats["T20"]["serving_status"] == "ready"


def test_odi_requires_both_model_and_context_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "odi.joblib"
    context_path = tmp_path / "odi-context.joblib"
    model_path.write_bytes(b"placeholder")
    context_path.write_bytes(b"placeholder")

    monkeypatch.setenv("ODI_MODEL_PATH", str(model_path))
    monkeypatch.delenv("ODI_CONTEXT_PATH", raising=False)
    response = client.get("/v1/models")
    formats = {entry["format"]: entry for entry in response.json()["formats"]}
    assert formats["ODI"]["serving_ready"] is False
    assert formats["ODI"]["artifact_configured"] is False

    monkeypatch.setenv("ODI_CONTEXT_PATH", str(context_path))
    response = client.get("/v1/models")
    formats = {entry["format"]: entry for entry in response.json()["formats"]}
    assert formats["ODI"]["serving_ready"] is True
    assert formats["ODI"]["artifact_configured"] is True
    assert formats["ODI"]["serving_status"] == "ready"


def test_test_requires_both_model_and_context_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "test.joblib"
    context_path = tmp_path / "test-context.joblib"
    model_path.write_bytes(b"placeholder")
    context_path.write_bytes(b"placeholder")

    monkeypatch.setenv("TEST_MODEL_PATH", str(model_path))
    monkeypatch.delenv("TEST_CONTEXT_PATH", raising=False)
    response = client.get("/v1/models")
    formats = {entry["format"]: entry for entry in response.json()["formats"]}
    assert formats["TEST"]["serving_ready"] is False
    assert formats["TEST"]["artifact_configured"] is False

    monkeypatch.setenv("TEST_CONTEXT_PATH", str(context_path))
    response = client.get("/v1/models")
    formats = {entry["format"]: entry for entry in response.json()["formats"]}
    assert formats["TEST"]["serving_ready"] is True
    assert formats["TEST"]["artifact_configured"] is True
    assert formats["TEST"]["serving_status"] == "ready"
