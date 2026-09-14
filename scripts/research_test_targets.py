"""Inspect pre-final Test innings structure without opening the final holdout."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

CHECKPOINT_OVERS = (20, 40, 60, 80, 100)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_filtered_parquet(path: Path, match_ids: list[str]) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(filter=ds.field("match_id").isin(match_ids))
    return table.to_pandas()


def _terminal_reason(row: pd.Series) -> str:
    if bool(row.get("forfeited", False)):
        return "forfeited"
    if bool(row.get("declared", False)):
        return "declared"
    if int(row.get("final_wickets", 0)) >= 10:
        return "all_out"
    return "other"


def _quantiles(series: pd.Series) -> dict[str, float]:
    numeric = pd.to_numeric(series, errors="raise")
    return {
        "min": float(numeric.min()),
        "p10": float(numeric.quantile(0.10)),
        "p25": float(numeric.quantile(0.25)),
        "median": float(numeric.median()),
        "p75": float(numeric.quantile(0.75)),
        "p90": float(numeric.quantile(0.90)),
        "max": float(numeric.max()),
        "mean": float(numeric.mean()),
    }


def build_target_research(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    split_lock: dict,
) -> dict[str, object]:
    final_start = pd.Timestamp(split_lock["splits"]["final_holdout"]["date_start"])
    calibration_end = pd.Timestamp(split_lock["splits"]["calibration"]["date_end"])

    match_work = matches[["match_id", "date", "format"]].copy()
    match_work["date"] = pd.to_datetime(match_work["date"], errors="raise").dt.normalize()
    if set(match_work["format"].dropna().astype(str).unique()) != {"Test"}:
        raise ValueError("target research expected only Test matches")

    pre_final = match_work[match_work["date"] <= calibration_end].copy()
    leaked = match_work[match_work["date"] >= final_start]
    if pre_final.empty:
        raise ValueError("pre-final Test research set is empty")
    if set(pre_final["match_id"]) & set(leaked["match_id"]):
        raise AssertionError("final-holdout match leaked into Test target research")

    allowed_ids = set(pre_final["match_id"].astype(str))
    if not set(innings["match_id"].astype(str)).issubset(allowed_ids):
        raise AssertionError("innings input contains a final-holdout match")
    if not set(deliveries["match_id"].astype(str)).issubset(allowed_ids):
        raise AssertionError("deliveries input contains a final-holdout match")

    first = innings[innings["innings_no"] == 1].copy()
    if first["match_id"].duplicated().any():
        raise ValueError("expected at most one first innings per Test match")
    first["terminal_reason"] = first.apply(_terminal_reason, axis=1)

    first_ids = set(first["match_id"].astype(str))
    first_deliveries = deliveries[
        (deliveries["innings_no"] == 1)
        & deliveries["match_id"].astype(str).isin(first_ids)
    ].copy()
    max_legal = (
        first_deliveries.groupby("match_id", sort=False)["legal_ball_no"]
        .max()
        .astype(int)
    )

    checkpoint_profile: dict[str, object] = {}
    for overs in CHECKPOINT_OVERS:
        balls = overs * 6
        eligible_ids = set(max_legal[max_legal >= balls].index.astype(str))
        eligible = first[first["match_id"].astype(str).isin(eligible_ids)]
        checkpoint_profile[f"after_{overs}_overs"] = {
            "legal_balls": balls,
            "eligible_innings": int(len(eligible)),
            "eligible_fraction": float(len(eligible) / len(first)) if len(first) else 0.0,
            "declared_terminal_fraction": (
                float((eligible["terminal_reason"] == "declared").mean())
                if len(eligible)
                else 0.0
            ),
        }

    by_innings_no: dict[str, object] = {}
    all_innings = innings.copy()
    all_innings["terminal_reason"] = all_innings.apply(_terminal_reason, axis=1)
    for innings_no, group in all_innings.groupby("innings_no", sort=True):
        by_innings_no[str(int(innings_no))] = {
            "innings": int(len(group)),
            "terminal_reason_counts": {
                str(key): int(value)
                for key, value in group["terminal_reason"].value_counts().items()
            },
            "declaration_fraction": float((group["terminal_reason"] == "declared").mean()),
        }

    result = {
        "protocol": "test-pre-final-target-research-v1",
        "scope": (
            "train+tuning+calibration only; final holdout excluded before "
            "label materialization"
        ),
        "source_matches_pre_final": int(len(pre_final)),
        "first_innings": int(len(first)),
        "final_holdout_opened": False,
        "final_holdout_score_labels_inspected": False,
        "model_training_performed": False,
        "target_locked": False,
        "candidate_target": "observed terminal first-innings runs",
        "first_innings_terminal_reason_counts": {
            str(key): int(value)
            for key, value in first["terminal_reason"].value_counts().items()
        },
        "first_innings_declaration_fraction": float(
            (first["terminal_reason"] == "declared").mean()
        ),
        "first_innings_score_distribution": _quantiles(first["final_runs"]),
        "first_innings_legal_ball_distribution": _quantiles(first["legal_balls"]),
        "checkpoint_availability": checkpoint_profile,
        "all_innings_terminal_profile": by_innings_no,
        "research_decision_requirements": {
            "declaration_aware_reporting_required": True,
            "fixed_length_innings_assumption_allowed": False,
            "day_or_session_features_available": False,
            "generic_accuracy_claim_allowed": False,
            "final_holdout_may_influence_target_choice": False,
        },
    }
    return result


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split_lock = _load_json(args.split_lock)
    if split_lock.get("protocol") != "test-chronological-split-v1":
        raise ValueError("unsupported Test split lock")
    if split_lock["splits"]["final_holdout"].get("opened") is not False:
        raise ValueError("Test final holdout must be closed before target research")

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    calibration_end = pd.Timestamp(split_lock["splits"]["calibration"]["date_end"])
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.normalize()
    allowed_ids = (
        matches.loc[matches["date"] <= calibration_end, "match_id"].astype(str).tolist()
    )

    innings = _read_filtered_parquet(args.data_dir / "innings.parquet", allowed_ids)
    deliveries = _read_filtered_parquet(args.data_dir / "deliveries.parquet", allowed_ids)
    result = build_target_research(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        split_lock=split_lock,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
