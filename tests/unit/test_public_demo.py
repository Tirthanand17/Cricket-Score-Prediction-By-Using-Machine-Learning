import hashlib
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from scripts import prepare_codespaces_artifacts as assets


def test_public_release_parts_match_repository_lock():
    lock = json.loads((assets.CONFIG / "durable_artifact_source_lock.json").read_text())
    assert assets.RELEASE_TAG == lock["release"]["tag"]
    for name, cfg in assets.FORMATS.items():
        manifest = json.loads((assets.CONFIG / "release" / cfg["manifest"]).read_text())
        expected = lock["formats"][name.upper()]
        assert "sha256:" + manifest["source_sha256"] == expected["artifact_digest"]
        assert sum(p["size_bytes"] for p in manifest["parts"]) == expected["artifact_size_bytes"]


def test_public_download_resume_cache_and_corruption(tmp_path, monkeypatch):
    part = tmp_path / "model.part-0001"
    digest = hashlib.sha256(b"model").hexdigest()
    calls = []

    def download(*args):
        calls.append(args)
        assert args[0] == "curl"
        assert args[-1].endswith("/model.part-0001")
        assert "-C" in args
        with part.open("ab") as output:
            output.write(b"model"[output.tell() :])

    monkeypatch.setattr(assets, "run", download)
    part.write_bytes(b"mo")
    assets.download_part(part, 5, digest)
    assets.download_part(part, 5, digest)
    assert len(calls) == 1
    part.write_bytes(b"wrong")
    assets.download_part(part, 5, digest)
    assert len(calls) == 2
    part.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid download"):
        assets.download_part(part, 5, digest)
    assert not part.exists()


def test_prepare_recovers_missing_context(tmp_path, monkeypatch):
    from scripts.durable_artifact_parts import split_artifact

    source = tmp_path / "test.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("test_model.joblib", b"model")
        archive.writestr("test_context.joblib", b"context")
    digest = assets.sha256_file(source)
    config = tmp_path / "release"
    config.mkdir()
    manifest = split_artifact(
        source=source,
        output_dir=config,
        logical_name="test.zip",
        part_size_limit=100,
        expected_sha256=digest,
    )
    (config / "test.manifest.json").write_text(json.dumps(manifest))
    lock = {"formats": {"TEST": {"artifact_digest": "sha256:" + digest}}}
    (tmp_path / "durable_artifact_source_lock.json").write_text(json.dumps(lock))
    monkeypatch.setattr(assets, "CONFIG", tmp_path)
    calls = []

    def download(path, size, digest):
        calls.append(path)
        path.write_bytes((config / path.name).read_bytes())

    monkeypatch.setattr(assets, "download_part", download)
    args = (tmp_path, "test", assets.FORMATS["test"])
    result = assets.materialize_format(*args)
    assert assets.materialize_format(*args) == result
    assert len(calls) == len(manifest["parts"])
    context = tmp_path / "models/test/test_context.joblib"
    context.unlink()
    assets.materialize_format(*args)
    assert context.read_bytes() == b"context"


def test_local_dashboard_prediction_preflight():
    client = TestClient(app)
    for host in ("localhost", "127.0.0.1", "unrelated.example"):
        origin = f"http://{host}:3000"
        response = client.options(
            "/v1/predict/innings-total",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.headers.get("access-control-allow-origin") == (
            None if host == "unrelated.example" else origin
        )
