"""Open the preregistered ODI final holdout and build historical replay features."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.odi import (
    ODI_AUGMENTED_NUMERIC_FEATURES,
    build_odi_first_innings_features,
)

PREREG_PROTOCOL = "odi-final-evaluation-preregistration-v1"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_locks(*, split_lock: dict, preregistration: dict) -> dict:
    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("unsupported ODI split protocol")
    if preregistration.get("protocol") != PREREG_PROTOCOL:
        raise ValueError("unsupported ODI final preregistration protocol")
    if preregistration.get("created_before_final_holdout_open") is not True:
        raise ValueError("final holdout was not preregistered before opening")
    if preregistration.get("created_before_final_holdout_predictions") is not True:
        raise ValueError("final predictions were not preregistered")
    if preregistration.get("single_use_evaluation") is not True:
        raise ValueError("ODI final evaluation must be single-use")

    source = preregistration["source"]
    if source["archive_sha256"] != split_lock["source"]["archive_sha256"]:
        raise ValueError("ODI final preregistration source digest drifted")

    locked = split_lock["splits"]["final_holdout"]
    registered = preregistration["final_holdout"]
    for key in ("date_start", "date_end"):
        if registered[key] != locked[key]:
            raise ValueError(f"ODI final preregistration {key} drifted")
    if int(registered["locked_source_matches"]) != int(locked["matches"]):
        raise ValueError("ODI final preregistration match count drifted")
    return locked


def build_final_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    split_lock: dict,
    preregistration: dict,
) -> tuple[pd.DataFrame, dict[str, object]]:
    final_spec = _validate_locks(
        split_lock=split_lock,
        preregistration=preregistration,
    )
    matches_work = matches.copy()
    matches_work["date"] = pd.to_datetime(matches_work["date"], errors="raise").dt.normalize()
    matches_work = matches_work[matches_work["format"] == "ODI"].copy()

    start = pd.Timestamp(final_spec["date_start"])
    end = pd.Timestamp(final_spec["date_end"])
    source_holdout = matches_work[(matches_work["date"] >= start) & (matches_work["date"] <= end)]
    if source_holdout["match_id"].nunique() != int(final_spec["matches"]):
        raise ValueError("ODI final source match count no longer matches the split lock")

    history_and_holdout = matches_work[matches_work["date"] <= end].copy()
    allowed_ids = set(history_and_holdout["match_id"].astype(str))
    innings_work = innings[innings["match_id"].astype(str).isin(allowed_ids)].copy()
    deliveries_work = deliveries[deliveries["match_id"].astype(str).isin(allowed_ids)].copy()

    all_features = build_odi_first_innings_features(
        matches=history_and_holdout,
        innings=innings_work,
        deliveries=deliveries_work,
        require_known_full_length=True,
    )
    if all_features.empty:
        raise ValueError("ODI final feature builder produced no rows")

    dates = pd.to_datetime(all_features["date"], errors="raise").dt.normalize()
    final = all_features.loc[(dates >= start) & (dates <= end)].copy().reset_index(drop=True)
    if final.empty:
        raise ValueError("ODI final holdout has no eligible feature rows")
    final_dates = pd.to_datetime(final["date"], errors="raise").dt.normalize()
    if (final_dates < start).any() or (final_dates > end).any():
        raise AssertionError("ODI final feature dates escaped the locked holdout")

    missing = sorted(set(ODI_AUGMENTED_NUMERIC_FEATURES) - set(final.columns))
    if missing:
        raise ValueError(f"ODI final augmented features missing: {missing}")

    report: dict[str, object] = {
        "protocol": "odi-final-holdout-feature-build-v1",
        "preregistration_protocol": preregistration["protocol"],
        "final_holdout_opened": True,
        "final_holdout_predictions_generated": False,
        "sequential_history_policy": preregistration["final_holdout"][
            "sequential_history_policy"
        ],
        "same_date_history_allowed": False,
        "future_history_allowed": False,
        "locked_source_matches": int(final_spec["matches"]),
        "source_holdout_matches": int(source_holdout["match_id"].nunique()),
        "eligible_matches": int(final["match_id"].nunique()),
        "rows": int(len(final)),
        "date_start": final_dates.min().date().isoformat(),
        "date_end": final_dates.max().date().isoformat(),
        "feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "features": list(ODI_AUGMENTED_NUMERIC_FEATURES),
        "generic_accuracy_claim_allowed": False,
    }
    return final, report


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    split_lock = _load_json(args.split_lock)
    preregistration = _load_json(args.preregistration)

    final, report = build_final_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        split_lock=split_lock,
        preregistration=preregistration,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    final.to_parquet(args.output_dir / "final_holdout.parquet", index=False)
    (args.output_dir / "final_feature_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"final_features={args.output_dir}")


if __name__ == "__main__":
    main()
