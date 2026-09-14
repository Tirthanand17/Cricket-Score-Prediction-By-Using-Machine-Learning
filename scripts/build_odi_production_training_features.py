"""Rebuild only frozen ODI train+tuning features after final holdout consumption."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.odi import (
    ODI_AUGMENTED_NUMERIC_FEATURES,
    build_odi_first_innings_features,
)

PRODUCTION_TRAINING_PARTITIONS = ("train", "tuning")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_odi_production_training_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    split_lock: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Materialize only partitions authorized to fit the validated point model."""
    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("unsupported ODI split protocol")

    final_spec = split_lock["splits"]["final_holdout"]
    if final_spec.get("consumed") is not True:
        raise ValueError("ODI production rebuild requires the final holdout to be consumed")
    if final_spec.get("opened") is not True:
        raise ValueError("ODI consumed holdout must be recorded as opened")
    if split_lock["governance"].get("final_holdout_may_be_reused_as_fresh_final_evidence"):
        raise ValueError("ODI holdout governance unexpectedly permits reuse")

    match_frame = matches.copy()
    match_frame["date"] = pd.to_datetime(match_frame["date"], errors="raise").dt.normalize()
    match_frame = match_frame[match_frame["format"] == "ODI"].copy()

    train_start = pd.Timestamp(split_lock["splits"]["train"]["date_start"])
    tuning_end = pd.Timestamp(split_lock["splits"]["tuning"]["date_end"])
    allowed_matches = match_frame[
        (match_frame["date"] >= train_start) & (match_frame["date"] <= tuning_end)
    ].copy()
    if allowed_matches.empty:
        raise ValueError("ODI production training match window is empty")

    calibration_start = pd.Timestamp(split_lock["splits"]["calibration"]["date_start"])
    final_start = pd.Timestamp(final_spec["date_start"])
    if (allowed_matches["date"] >= calibration_start).any():
        raise AssertionError("ODI calibration dates leaked into production training matches")
    if (allowed_matches["date"] >= final_start).any():
        raise AssertionError("ODI final dates leaked into production training matches")

    allowed_ids = set(allowed_matches["match_id"].astype(str))
    training_innings = innings[innings["match_id"].astype(str).isin(allowed_ids)].copy()
    training_deliveries = deliveries[
        deliveries["match_id"].astype(str).isin(allowed_ids)
    ].copy()

    features = build_odi_first_innings_features(
        matches=allowed_matches,
        innings=training_innings,
        deliveries=training_deliveries,
        require_known_full_length=True,
    )
    if features.empty:
        raise ValueError("ODI production training feature builder produced no rows")

    feature_dates = pd.to_datetime(features["date"], errors="raise").dt.normalize()
    if (feature_dates >= calibration_start).any():
        raise AssertionError("ODI calibration or final rows leaked into training features")

    partitions: dict[str, pd.DataFrame] = {}
    report_partitions: dict[str, object] = {}
    seen_ids: set[str] = set()
    for name in PRODUCTION_TRAINING_PARTITIONS:
        spec = split_lock["splits"][name]
        start = pd.Timestamp(spec["date_start"])
        end = pd.Timestamp(spec["date_end"])
        subset = features.loc[(feature_dates >= start) & (feature_dates <= end)].copy()
        subset = subset.reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"ODI production {name} partition is empty")
        ids = set(subset["match_id"].astype(str).unique())
        if seen_ids & ids:
            raise AssertionError(f"ODI production partition overlap detected in {name}")
        seen_ids.update(ids)
        partitions[name] = subset
        report_partitions[name] = {
            "rows": int(len(subset)),
            "eligible_matches": int(subset["match_id"].nunique()),
            "locked_source_matches": int(spec["matches"]),
            "date_start": pd.to_datetime(subset["date"]).min().date().isoformat(),
            "date_end": pd.to_datetime(subset["date"]).max().date().isoformat(),
        }

    return partitions, {
        "protocol": "odi-production-training-features-v1",
        "source_split_protocol": split_lock["protocol"],
        "authorized_partitions": list(PRODUCTION_TRAINING_PARTITIONS),
        "feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "features": list(ODI_AUGMENTED_NUMERIC_FEATURES),
        "partitions": report_partitions,
        "calibration_rows_materialized": False,
        "final_holdout_rows_materialized": False,
        "final_holdout_consumed": True,
        "final_holdout_used_for_training": False,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    partitions, report = build_odi_production_training_features(
        matches=pd.read_parquet(args.data_dir / "matches.parquet"),
        innings=pd.read_parquet(args.data_dir / "innings.parquet"),
        deliveries=pd.read_parquet(args.data_dir / "deliveries.parquet"),
        split_lock=_load_json(args.split_lock),
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, frame in partitions.items():
        frame.to_parquet(args.output_dir / f"{name}.parquet", index=False)
    (args.output_dir / "feature_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"features={args.output_dir}")


if __name__ == "__main__":
    main()
