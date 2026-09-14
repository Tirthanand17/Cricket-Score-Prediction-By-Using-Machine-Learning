from __future__ import annotations

from types import SimpleNamespace

from backend.app import main


def test_configured_t20_loader_accepts_portable_directory(tmp_path, monkeypatch) -> None:
    portable_root = tmp_path / "portable"
    portable_root.mkdir()
    expected = SimpleNamespace(
        version="portable-test",
        features=[],
        context_store=None,
        player_context_store=None,
    )

    monkeypatch.setenv("T20_MODEL_PATH", str(portable_root))
    monkeypatch.delenv("T20_PLAYER_CONTEXT_PATH", raising=False)
    monkeypatch.setattr(
        main,
        "load_t20_portable_serving_bundle",
        lambda path: expected if path == portable_root else None,
    )
    monkeypatch.setattr(main, "model_requires_historical_context", lambda _bundle: False)
    monkeypatch.setattr(main, "model_requires_player_context", lambda _bundle: False)
    main.load_configured_t20_model.cache_clear()

    assert main.load_configured_t20_model() is expected


def test_runtime_status_marks_portable_bundle_ready(monkeypatch, tmp_path) -> None:
    bundle = SimpleNamespace(
        version="portable-test",
        features=["current_runs"],
        context_store=None,
        player_context_store=None,
        portable_root=tmp_path,
    )
    monkeypatch.setattr(main, "load_configured_t20_model", lambda: bundle)

    status = main._t20_runtime_status()

    assert status["ready"] is True
    assert status["model_version"] == "portable-test"
