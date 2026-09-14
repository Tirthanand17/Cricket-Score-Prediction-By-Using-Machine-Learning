"""Build ODI train/tuning/calibration feature tables while keeping final holdout closed."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.odi import ODI_NUMERIC_FEATURES, build_odi_first_innings_features

PARTITIONS = ("train", "tuning", "calibration")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _partition_mask(dates: pd.Series, spec: dict) -> pd.Series:
    start = pd.Timestamp(spec["date_start"])
    end = pd.Timestamp(spec["date_end"])
    return (dates >= start) & (dates <= end)


def _first_innings_quality(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
) -> dict[str, object]:
    schedules = matches[["match_id", "scheduled_balls", "balls_per_over"]].copy()
    first = innings[innings["innings_no"] == 1].copy()
    first = first.merge(schedules, on="match_id", how="inner", validate="many_to_one")
    first = first[first["scheduled_balls"].notna()].copy()
    first["schedule_delta_balls"] = (
        first["legal_balls"].astype(float) - first["scheduled_balls"].astype(float)
    )

    overrun = first[first["schedule_delta_balls"] > 0]
    ambiguous_short = first[
        (first["schedule_delta_balls"] < 0) & (first["final_wickets"] < 10)
    ]
    max_overrun = (
        int(overrun["schedule_delta_balls"].max()) if not overrun.empty else 0
    )
    return {
        "first_innings_with_schedule": int(len(first)),
        "schedule_overrun_matches": int(overrun["match_id"].nunique()),
        "max_schedule_overrun_balls": max_overrun,
        "schedule_overrun_match_ids_sample": sorted(
            overrun["match_id"].astype(str).unique()
        )[:20],
        "ambiguous_short_non_allout_matches": int(
            ambiguous_short["match_id"].nunique()
        ),
    }


def build_research_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    split_lock: dict,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("unsupported ODI split lock protocol")
    final_spec = split_lock["splits"]["final_holdout"]
    if final_spec.get("opened") is not False:
        raise ValueError("ODI final holdout is already marked open")
    if final_spec.get("model_predictions_generated") is not False:
        raise ValueError("ODI final holdout predictions already exist")

    matches_work = matches.copy()
    matches_work["date"] = pd.to_datetime(matches_work["date"], errors="raise").dt.normalize()
    matches_work = matches_work[matches_work["format"] == "ODI"].copy()

    calibration_end = pd.Timestamp(split_lock["splits"]["calibration"]["date_end"])
    research_matches = matches_work[matches_work["date"] <= calibration_end].copy()
    final_start = pd.Timestamp(final_spec["date_start"])
    final_matches = matches_work[matches_work["date"] >= final_start].copy()
    if set(research_matches["match_id"]) & set(final_matches["match_id"]):
        raise AssertionError("ODI research and final-holdout match IDs overlap")

    allowed_ids = set(research_matches["match_id"].astype(str))
    research_innings = innings[innings["match_id"].astype(str).isin(allowed_ids)].copy()
    research_deliveries = deliveries[
        deliveries["match_id"].astype(str).isin(allowed_ids)
    ].copy()
    quality = _first_innings_quality(
        matches=research_matches,
        innings=research_innings,
    )

    features = build_odi_first_innings_features(
        matches=research_matches,
        innings=research_innings,
        deliveries=research_deliveries,
        require_known_full_length=True,
    )
    if features.empty:
        raise ValueError("ODI research feature builder produced no rows")

    feature_dates = pd.to_datetime(features["date"], errors="raise").dt.normalize()
    if (feature_dates >= final_start).any():
        raise AssertionError("final ODI holdout leaked into research feature rows")

    partitions: dict[str, pd.DataFrame] = {}
    partition_report: dict[str, object] = {}
    seen_matches: set[str] = set()
    for name in PARTITIONS:
        spec = split_lock["splits"][name]
        subset = features.loc[_partition_mask(feature_dates, spec)].copy().reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"ODI {name} feature partition is empty")
        ids = set(subset["match_id"].astype(str).unique())
        if seen_matches & ids:
            raise AssertionError(f"ODI match leakage detected into {name}")
        seen_matches.update(ids)
        partitions[name] = subset
        partition_report[name] = {
            "rows": int(len(subset)),
            "eligible_matches": int(subset["match_id"].nunique()),
            "locked_source_matches": int(spec["matches"]),
            "date_start": pd.to_datetime(subset["date"]).min().date().isoformat(),
            "date_end": pd.to_datetime(subset["date"]).max().date().isoformat(),
        }

    report: dict[str, object] = {
        "protocol": "odi-pre-final-feature-build-v1",
        "split_protocol": split_lock["protocol"],
        "final_holdout_opened": False,
        "final_holdout_predictions_generated": False,
        "final_holdout_matches_locked": int(final_spec["matches"]),
        "final_holdout_date_start": final_spec["date_start"],
        "final_holdout_date_end": final_spec["date_end"],
        "feature_count": len(ODI_NUMERIC_FEATURES),
        "features": list(ODI_NUMERIC_FEATURES),
        "data_quality": quality,
        "partitions": partition_report,
    }
    return partitions, report


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    split_lock = _load_json(args.split_lock)

    partitions, report = build_research_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        split_lock=split_lock,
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
