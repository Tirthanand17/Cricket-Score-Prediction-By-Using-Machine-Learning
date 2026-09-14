from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

from cricket_predictor.ingestion import cricsheet


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        archive.writestr("match.json", "{}")
    return buffer.getvalue()


def test_archive_catalog_contains_official_t20i_and_odi_json_archives() -> None:
    assert cricsheet.CRICSHEET_ARCHIVES["t20i"].endswith("/t20s_json.zip")
    assert cricsheet.CRICSHEET_ARCHIVES["odi"].endswith("/odis_json.zip")


def test_download_valid_zip_retries_invalid_response(
    tmp_path: Path,
    monkeypatch,
) -> None:
    responses = iter([b"<html>temporary challenge</html>", _zip_bytes()])
    attempts: list[int] = []

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        del request, timeout
        attempts.append(1)
        return io.BytesIO(next(responses))

    monkeypatch.setattr(cricsheet.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cricsheet.time, "sleep", lambda _seconds: None)

    destination = tmp_path / "matches.zip"
    partial = tmp_path / "matches.zip.part"
    cricsheet._download_valid_zip(
        url="https://example.invalid/matches.zip",
        destination=destination,
        partial_path=partial,
        attempts=2,
    )

    assert len(attempts) == 2
    assert destination.is_file()
    assert zipfile.is_zipfile(destination)
    assert not partial.exists()


def test_download_valid_zip_removes_invalid_partial(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        del request, timeout
        return io.BytesIO(b"not-a-zip")

    monkeypatch.setattr(cricsheet.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cricsheet.time, "sleep", lambda _seconds: None)

    destination = tmp_path / "matches.zip"
    partial = tmp_path / "matches.zip.part"

    try:
        cricsheet._download_valid_zip(
            url="https://example.invalid/matches.zip",
            destination=destination,
            partial_path=partial,
            attempts=2,
        )
    except RuntimeError as exc:
        assert "valid Cricsheet ZIP" in str(exc)
    else:
        raise AssertionError("invalid downloads must fail")

    assert not destination.exists()
    assert not partial.exists()


def test_download_snapshot_records_matching_locked_hash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    payload = _zip_bytes()
    expected = hashlib.sha256(payload).hexdigest()

    def fake_download(*, url, destination, partial_path):  # noqa: ANN001, ANN202
        del url, partial_path
        destination.write_bytes(payload)

    monkeypatch.setattr(cricsheet, "_download_valid_zip", fake_download)

    snapshot = cricsheet.download_snapshot(
        dataset="t20i",
        output_root=tmp_path,
        snapshot_id="locked",
        expected_sha256=expected.upper(),
    )
    manifest = json.loads(
        (snapshot / "source_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["sha256"] == expected
    assert manifest["sha256_locked"] is True
    assert (snapshot / "t20s_json.zip").is_file()


def test_download_snapshot_supports_odi_catalog_entry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    payload = _zip_bytes()
    expected = hashlib.sha256(payload).hexdigest()

    def fake_download(*, url, destination, partial_path):  # noqa: ANN001, ANN202
        del partial_path
        assert url.endswith("/odis_json.zip")
        destination.write_bytes(payload)

    monkeypatch.setattr(cricsheet, "_download_valid_zip", fake_download)

    snapshot = cricsheet.download_snapshot(
        dataset="odi",
        output_root=tmp_path,
        snapshot_id="odi-locked",
        expected_sha256=expected,
    )
    manifest = json.loads(
        (snapshot / "source_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["dataset"] == "odi"
    assert manifest["sha256"] == expected
    assert manifest["sha256_locked"] is True
    assert (snapshot / "odis_json.zip").is_file()


def test_download_snapshot_rejects_hash_mismatch_and_cleans_snapshot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    payload = _zip_bytes()

    def fake_download(*, url, destination, partial_path):  # noqa: ANN001, ANN202
        del url, partial_path
        destination.write_bytes(payload)

    monkeypatch.setattr(cricsheet, "_download_valid_zip", fake_download)
    expected = "0" * 64

    try:
        cricsheet.download_snapshot(
            dataset="t20i",
            output_root=tmp_path,
            snapshot_id="mismatch",
            expected_sha256=expected,
        )
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("hash mismatch must fail")

    assert not (tmp_path / "t20i" / "mismatch").exists()
