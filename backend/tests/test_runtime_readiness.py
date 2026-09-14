from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app import main

client = TestClient(main.app)


def _clear_loader_caches() -> None:
    main.load_configured_t20_model.cache_clear()
    main.load_configured_odi_model.cache_clear()
    main.load_configured_odi_context.cache_clear()
    main.load_configured_test_model.cache_clear()
    main.load_configured_test_context.cache_clear()


def test_runtime_readiness_is_degraded_without_artifacts(monkeypatch) -> None:
    for name in (
        "T20_MODEL_PATH",
        "T20_PLAYER_CONTEXT_PATH",
        "ODI_MODEL_PATH",
        "ODI_CONTEXT_PATH",
        "TEST_MODEL_PATH",
        "TEST_CONTEXT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    _clear_loader_caches()

    response = client.get("/v1/runtime/readiness")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["all_formats_ready"] is False
    formats = {item["format"]: item for item in payload["formats"]}
    assert set(formats) == {"T20", "ODI", "TEST"}
    assert all(item["ready"] is False for item in formats.values())
    assert all(item["reason"] == "artifact_not_configured" for item in formats.values())


def test_runtime_readiness_reports_all_formats_ready(monkeypatch) -> None:
    t20_bundle = SimpleNamespace(
        version="t20-runtime-test",
        player_context_store=None,
        context_store=None,
    )
    odi_bundle = SimpleNamespace(version="odi-runtime-test", features=list(range(31)))
    odi_context = SimpleNamespace(before_date="2026-09-14")
    test_bundle = SimpleNamespace(version="test-runtime-test", features=list(range(20)))
    test_context = SimpleNamespace(before_date="2026-09-14")

    monkeypatch.setattr(main, "load_configured_t20_model", lambda: t20_bundle)
    monkeypatch.setattr(main, "load_configured_odi_model", lambda: odi_bundle)
    monkeypatch.setattr(main, "load_configured_odi_context", lambda: odi_context)
    monkeypatch.setattr(main, "load_configured_test_model", lambda: test_bundle)
    monkeypatch.setattr(main, "load_configured_test_context", lambda: test_context)

    response = client.get("/v1/runtime/readiness")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["all_formats_ready"] is True
    formats = {item["format"]: item for item in payload["formats"]}
    assert formats["T20"]["model_version"] == "t20-runtime-test"
    assert formats["ODI"]["feature_count"] == 31
    assert formats["ODI"]["context_before"] == "2026-09-14"
    assert formats["TEST"]["feature_count"] == 20
    assert formats["TEST"]["context_before"] == "2026-09-14"
    assert "20/40/60/80/100" in formats["TEST"]["prediction_policy"]


def test_runtime_readiness_does_not_expose_artifact_paths(tmp_path, monkeypatch) -> None:
    missing_path = tmp_path / "private" / "missing-t20.joblib"
    monkeypatch.setenv("T20_MODEL_PATH", str(missing_path))
    monkeypatch.delenv("ODI_MODEL_PATH", raising=False)
    monkeypatch.delenv("ODI_CONTEXT_PATH", raising=False)
    monkeypatch.delenv("TEST_MODEL_PATH", raising=False)
    monkeypatch.delenv("TEST_CONTEXT_PATH", raising=False)
    _clear_loader_caches()

    response = client.get("/v1/runtime/readiness")

    assert response.status_code == 200
    body = response.text
    formats = {item["format"]: item for item in response.json()["formats"]}
    assert formats["T20"]["reason"] == "artifact_unavailable"
    assert str(missing_path) not in body
