"""Export prospective live-evaluation records and metrics for academic evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from cricket_predictor.live_evaluation.store import LiveEvaluationStore

PUBLIC_COLUMNS = [
    "id",
    "created_at_utc",
    "provider",
    "provider_fixture_id",
    "cricket_format",
    "checkpoint_label",
    "legal_balls",
    "current_runs",
    "current_wickets",
    "model_version",
    "point_prediction",
    "interval_50_lower",
    "interval_50_upper",
    "interval_80_lower",
    "interval_80_upper",
    "interval_90_lower",
    "interval_90_upper",
    "prediction_sha256",
    "provider_snapshot_sha256",
    "provider_identity_status",
    "actual_total",
    "resolved_at_utc",
    "outcome_source",
    "outcome_reference",
    "outcome_sha256",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/live/live_evaluation.sqlite3"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", choices=["T20", "ODI", "TEST"])
    parser.add_argument("--checkpoint")
    args = parser.parse_args()

    store = LiveEvaluationStore(args.db)
    records = store.list_records(
        cricket_format=args.format,
        checkpoint_label=args.checkpoint,
        limit=2000,
    )
    summary = store.summary(
        cricket_format=args.format,
        checkpoint_label=args.checkpoint,
    )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "prospective_live_records.csv"
    json_path = output / "prospective_live_report.json"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PUBLIC_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({column: record.get(column) for column in PUBLIC_COLUMNS})

    payload = {
        "protocol": "prospective-live-evaluation-v1",
        "generated_at_utc": datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "filters": {
            "cricket_format": args.format,
            "checkpoint_label": args.checkpoint,
        },
        "summary": summary,
        "records_exported": len(records),
        "records_csv": csv_path.name,
        "records_csv_sha256": _sha256(csv_path),
        "claim_policy": {
            "minimum_resolved_predictions": 30,
            "generic_accuracy_percentage_prohibited": True,
            "live_records_used_for_current_model_tuning": False,
        },
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"report={json_path}")
    print(f"records_csv={csv_path}")
    print(f"records_csv_sha256={payload['records_csv_sha256']}")
    print(f"resolved_predictions={summary['resolved_predictions']}")
    print(f"claim_status={summary['claim_status']}")


if __name__ == "__main__":
    main()
