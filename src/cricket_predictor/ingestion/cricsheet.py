"""Cricsheet download, snapshot, extraction, and JSON normalization utilities."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CRICSHEET_ARCHIVES: dict[str, str] = {
    "t20i": "https://cricsheet.org/downloads/t20s_json.zip",
    "odi": "https://cricsheet.org/downloads/odis_json.zip",
    "test": "https://cricsheet.org/downloads/tests_json.zip",
}

DOWNLOAD_ATTEMPTS = 4
DOWNLOAD_TIMEOUT_SECONDS = 120
NON_WICKET_DISMISSALS = {"retired hurt"}


@dataclass(slots=True)
class ParsedMatch:
    match: dict[str, Any]
    innings: list[dict[str, Any]]
    deliveries: list[dict[str, Any]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_snapshot(
    *,
    dataset: str,
    output_root: Path,
    snapshot_id: str | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Download one immutable official Cricsheet archive and write a manifest.

    A download is accepted only after it is verified as a readable ZIP archive.
    When ``expected_sha256`` is supplied, the downloaded archive must also match
    that exact digest. This lets final research runs fail closed if Cricsheet
    silently revises the upstream archive.

    Transient HTTP/challenge/error responses are retried before the snapshot is
    failed. Returns the newly created snapshot directory. Existing snapshot
    directories are never overwritten.
    """
    if dataset not in CRICSHEET_ARCHIVES:
        raise ValueError(f"unsupported Cricsheet dataset: {dataset}")
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.strip().lower()
        if len(expected_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in expected_sha256
        ):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")

    snapshot_id = snapshot_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    snapshot_dir = output_root / dataset / snapshot_id
    snapshot_dir.mkdir(parents=True, exist_ok=False)

    url = CRICSHEET_ARCHIVES[dataset]
    archive_path = snapshot_dir / Path(url).name
    partial_path = archive_path.with_suffix(f"{archive_path.suffix}.part")

    try:
        _download_valid_zip(
            url=url,
            destination=archive_path,
            partial_path=partial_path,
        )
        actual_sha256 = sha256_file(archive_path)
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(
                "Cricsheet archive SHA-256 mismatch: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
    except Exception:
        shutil.rmtree(snapshot_dir, ignore_errors=True)
        raise

    manifest = {
        "dataset": dataset,
        "source": "Cricsheet",
        "source_url": url,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "archive": archive_path.name,
        "sha256": actual_sha256,
        "sha256_locked": expected_sha256 is not None,
        "parser_contract": "cricsheet-json-v1",
    }
    (snapshot_dir / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return snapshot_dir


def _download_valid_zip(
    *,
    url: str,
    destination: Path,
    partial_path: Path,
    attempts: int = DOWNLOAD_ATTEMPTS,
) -> None:
    """Download and validate a ZIP, retrying transient or invalid responses."""
    if attempts < 1:
        raise ValueError("download attempts must be at least one")

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        partial_path.unlink(missing_ok=True)
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "cricket-score-prediction/0.1 (+research project)",
                "Accept": "application/zip,application/octet-stream,*/*;q=0.5",
                "Cache-Control": "no-cache",
            },
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
            ) as response, partial_path.open("wb") as output:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise OSError(f"Cricsheet returned HTTP {status}")
                shutil.copyfileobj(response, output)

            if partial_path.stat().st_size == 0:
                raise ValueError("Cricsheet returned an empty archive")
            if not zipfile.is_zipfile(partial_path):
                raise ValueError("Cricsheet response is not a valid ZIP archive")

            partial_path.replace(destination)
            return
        except Exception as exc:
            last_error = exc
            partial_path.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(
        f"failed to download a valid Cricsheet ZIP after {attempts} attempts"
    ) from last_error


def extract_snapshot(snapshot_dir: Path) -> Path:
    """Safely extract a downloaded Cricsheet ZIP into the snapshot directory."""
    manifests = list(snapshot_dir.glob("source_manifest.json"))
    if len(manifests) != 1:
        raise ValueError("snapshot must contain exactly one source_manifest.json")

    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    archive_path = snapshot_dir / manifest["archive"]
    expected_hash = manifest["sha256"]
    if sha256_file(archive_path) != expected_hash:
        raise ValueError("archive checksum does not match snapshot manifest")
    if not zipfile.is_zipfile(archive_path):
        raise ValueError("snapshot archive is not a valid ZIP file")

    extract_dir = snapshot_dir / "extracted"
    extract_dir.mkdir(exist_ok=False)
    root = extract_dir.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            destination = (extract_dir / member.filename).resolve()
            if root not in destination.parents and destination != root:
                raise ValueError(f"unsafe ZIP member path: {member.filename}")
        archive.extractall(extract_dir)
    return extract_dir


def iter_match_files(extracted_dir: Path) -> Iterable[Path]:
    """Yield Cricsheet match JSON files in deterministic filename order."""
    yield from sorted(
        path
        for path in extracted_dir.rglob("*.json")
        if path.is_file() and path.name != "source_manifest.json"
    )


def parse_match_file(path: Path) -> ParsedMatch:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_match(payload, match_id=path.stem)


def parse_match(payload: dict[str, Any], *, match_id: str) -> ParsedMatch:
    """Normalize one Cricsheet JSON match into match/innings/delivery records."""
    info = payload.get("info")
    if not isinstance(info, dict):
        raise ValueError("Cricsheet payload is missing info")

    teams = list(info.get("teams") or [])
    if len(teams) != 2:
        raise ValueError("expected exactly two teams")

    registry = ((info.get("registry") or {}).get("people") or {})
    balls_per_over = int(info.get("balls_per_over") or 6)
    default_overs = info.get("overs")
    dates = info.get("dates") or []
    toss = info.get("toss") or {}
    outcome = info.get("outcome") or {}
    event = info.get("event") or {}
    meta = payload.get("meta") or {}

    match_row: dict[str, Any] = {
        "match_id": match_id,
        "date": str(dates[0]) if dates else None,
        "date_end": str(dates[-1]) if dates else None,
        "match_days_recorded": len(dates),
        "format": info.get("match_type"),
        "gender": info.get("gender"),
        "team_type": info.get("team_type"),
        "team_a": teams[0],
        "team_b": teams[1],
        "venue": info.get("venue"),
        "city": info.get("city"),
        "competition": event.get("name"),
        "season": str(info.get("season")) if info.get("season") is not None else None,
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "scheduled_overs": default_overs,
        "scheduled_balls": _overs_to_balls(default_overs, balls_per_over),
        "balls_per_over": balls_per_over,
        "winner": outcome.get("winner"),
        "result_type": outcome.get("result") or ("winner" if outcome.get("winner") else None),
        "data_version": meta.get("data_version"),
        "revision": meta.get("revision"),
    }

    innings_rows: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []

    for innings_index, innings_data in enumerate(payload.get("innings") or [], start=1):
        if not isinstance(innings_data, dict):
            continue

        batting_team = innings_data.get("team")
        bowling_team = next((team for team in teams if team != batting_team), None)
        target = innings_data.get("target") or {}
        penalty = innings_data.get("penalty_runs") or {}
        pre_penalty = int(penalty.get("pre") or 0)
        post_penalty = int(penalty.get("post") or 0)
        innings_runs = pre_penalty
        legal_ball_no = 0
        innings_wickets = 0
        delivery_index = 0

        for over_data in innings_data.get("overs") or []:
            over_no = int(over_data.get("over", 0))
            for listed_ball, delivery in enumerate(over_data.get("deliveries") or [], start=1):
                delivery_index += 1
                extras = delivery.get("extras") or {}
                runs = delivery.get("runs") or {}
                wickets = delivery.get("wickets") or []
                is_legal = "wides" not in extras and "noballs" not in extras
                if is_legal:
                    legal_ball_no += 1

                team_wickets = [
                    wicket
                    for wicket in wickets
                    if str(wicket.get("kind", "")).lower() not in NON_WICKET_DISMISSALS
                ]
                innings_wickets += len(team_wickets)
                runs_total = int(runs.get("total") or 0)
                innings_runs += runs_total

                batter_name = delivery.get("batter")
                non_striker_name = delivery.get("non_striker")
                bowler_name = delivery.get("bowler")
                players_out = [wicket.get("player_out") for wicket in team_wickets]

                delivery_rows.append(
                    {
                        "match_id": match_id,
                        "innings_no": innings_index,
                        "delivery_index": delivery_index,
                        "over_no": over_no,
                        "listed_ball": listed_ball,
                        "actual_delivery": delivery.get("actual_delivery"),
                        "legal_ball_no": legal_ball_no,
                        "is_legal": is_legal,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "batter": batter_name,
                        "batter_id": registry.get(batter_name),
                        "non_striker": non_striker_name,
                        "non_striker_id": registry.get(non_striker_name),
                        "bowler": bowler_name,
                        "bowler_id": registry.get(bowler_name),
                        "runs_batter": int(runs.get("batter") or 0),
                        "runs_extras": int(runs.get("extras") or 0),
                        "runs_total": runs_total,
                        "wides": int(extras.get("wides") or 0),
                        "noballs": int(extras.get("noballs") or 0),
                        "byes": int(extras.get("byes") or 0),
                        "legbyes": int(extras.get("legbyes") or 0),
                        "penalty": int(extras.get("penalty") or 0),
                        "wickets_on_delivery": len(team_wickets),
                        "dismissal_kinds": "|".join(
                            str(wicket.get("kind")) for wicket in team_wickets
                        ),
                        "players_out": "|".join(str(name) for name in players_out if name),
                        "players_out_ids": "|".join(
                            str(registry.get(name))
                            for name in players_out
                            if name and registry.get(name)
                        ),
                        "cumulative_runs": innings_runs,
                        "cumulative_wickets": innings_wickets,
                    }
                )

        innings_runs += post_penalty
        target_overs = target.get("overs")
        innings_rows.append(
            {
                "match_id": match_id,
                "innings_no": innings_index,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "target_runs": target.get("runs"),
                "target_overs": target_overs,
                "target_balls": _overs_to_balls(target_overs, balls_per_over),
                "final_runs": innings_runs,
                "final_wickets": innings_wickets,
                "legal_balls": legal_ball_no,
                "pre_penalty_runs": pre_penalty,
                "post_penalty_runs": post_penalty,
                "declared": bool(innings_data.get("declared", False)),
                "forfeited": bool(innings_data.get("forfeited", False)),
                "super_over": bool(innings_data.get("super_over", False)),
            }
        )

    return ParsedMatch(match=match_row, innings=innings_rows, deliveries=delivery_rows)


def _overs_to_balls(overs: Any, balls_per_over: int) -> int | None:
    """Convert cricket over notation (e.g. 35.1) to a legal-ball count."""
    if overs is None:
        return None
    text = str(overs)
    if "." not in text:
        return int(text) * balls_per_over
    completed_text, balls_text = text.split(".", maxsplit=1)
    completed = int(completed_text)
    partial = int(balls_text or 0)
    if partial >= balls_per_over:
        raise ValueError(f"invalid over notation for {balls_per_over}-ball overs: {overs}")
    return completed * balls_per_over + partial
