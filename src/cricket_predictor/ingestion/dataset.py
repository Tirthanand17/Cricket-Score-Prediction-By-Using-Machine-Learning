"""Build deterministic normalized analytical datasets from Cricsheet JSON."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cricket_predictor.ingestion.cricsheet import iter_match_files, parse_match_file, sha256_file


def build_parquet_dataset(
    *,
    extracted_dir: Path,
    output_dir: Path,
    allowed_match_types: Iterable[str] = ("T20", "IT20"),
) -> dict[str, object]:
    """Normalize match JSON files into matches/innings/deliveries Parquet tables."""
    allowed = set(allowed_match_types)
    matches: list[dict] = []
    innings: list[dict] = []
    deliveries: list[dict] = []
    skipped = 0

    for path in iter_match_files(extracted_dir):
        parsed = parse_match_file(path)
        if parsed.match.get("format") not in allowed:
            skipped += 1
            continue
        matches.append(parsed.match)
        innings.extend(parsed.innings)
        deliveries.extend(parsed.deliveries)

    if not matches:
        raise ValueError("no supported matches found in extracted directory")

    output_dir.mkdir(parents=True, exist_ok=False)

    matches_df = (
        pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True)
    )
    innings_df = (
        pd.DataFrame(innings)
        .sort_values(["match_id", "innings_no"])
        .reset_index(drop=True)
    )
    deliveries_df = (
        pd.DataFrame(deliveries)
        .sort_values(["match_id", "innings_no", "delivery_index"])
        .reset_index(drop=True)
    )

    paths = {
        "matches": output_dir / "matches.parquet",
        "innings": output_dir / "innings.parquet",
        "deliveries": output_dir / "deliveries.parquet",
    }
    matches_df.to_parquet(paths["matches"], index=False)
    innings_df.to_parquet(paths["innings"], index=False)
    deliveries_df.to_parquet(paths["deliveries"], index=False)

    manifest: dict[str, object] = {
        "built_at_utc": datetime.now(UTC).isoformat(),
        "source_extracted_dir": str(extracted_dir),
        "allowed_match_types": sorted(allowed),
        "match_count": len(matches_df),
        "innings_count": len(innings_df),
        "delivery_count": len(deliveries_df),
        "skipped_match_count": skipped,
        "files": {
            name: {
                "path": path.name,
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        },
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest
