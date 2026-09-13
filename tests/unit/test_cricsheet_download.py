from __future__ import annotations

import io
import zipfile
from pathlib import Path

from cricket_predictor.ingestion import cricsheet


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        archive.writestr("match.json", "{}")
    return buffer.getvalue()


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
