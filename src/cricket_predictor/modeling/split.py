"""Chronological splitting at whole-date boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_end_date: pd.Timestamp
    validation_end_date: pd.Timestamp


@dataclass(slots=True)
class TuningCalibrationSplit:
    tuning: pd.DataFrame
    calibration: pd.DataFrame
    tuning_end_date: pd.Timestamp


def chronological_split(
    frame: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> ChronologicalSplit:
    """Split rows by date without allowing one match/date into multiple partitions."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must leave room for test")
    if "date" not in frame or "match_id" not in frame:
        raise ValueError("frame must contain date and match_id")

    dated = frame.copy()
    dated["date"] = pd.to_datetime(dated["date"], errors="raise").dt.normalize()
    unique_dates = pd.Index(sorted(dated["date"].dropna().unique()))
    if len(unique_dates) < 3:
        raise ValueError("at least three distinct match dates are required")

    train_date_count = max(1, int(len(unique_dates) * train_fraction))
    validation_date_count = max(1, int(len(unique_dates) * validation_fraction))
    if train_date_count + validation_date_count >= len(unique_dates):
        train_date_count = len(unique_dates) - 2
        validation_date_count = 1

    train_end = pd.Timestamp(unique_dates[train_date_count - 1])
    validation_end = pd.Timestamp(
        unique_dates[train_date_count + validation_date_count - 1]
    )

    train = dated[dated["date"] <= train_end].copy()
    validation = dated[(dated["date"] > train_end) & (dated["date"] <= validation_end)].copy()
    test = dated[dated["date"] > validation_end].copy()

    _assert_disjoint_matches(train, validation, test)
    return ChronologicalSplit(
        train=train,
        validation=validation,
        test=test,
        train_end_date=train_end,
        validation_end_date=validation_end,
    )


def split_tuning_calibration(
    validation: pd.DataFrame,
    *,
    tuning_fraction: float = 0.60,
) -> TuningCalibrationSplit:
    """Chronologically split validation rows into model tuning and calibration sets."""
    if not 0 < tuning_fraction < 1:
        raise ValueError("tuning_fraction must be between 0 and 1")
    if "date" not in validation or "match_id" not in validation:
        raise ValueError("validation frame must contain date and match_id")

    dated = validation.copy()
    dated["date"] = pd.to_datetime(dated["date"], errors="raise").dt.normalize()
    unique_dates = pd.Index(sorted(dated["date"].dropna().unique()))
    if len(unique_dates) < 2:
        raise ValueError("validation requires at least two distinct dates")

    tuning_date_count = max(1, int(len(unique_dates) * tuning_fraction))
    if tuning_date_count >= len(unique_dates):
        tuning_date_count = len(unique_dates) - 1

    tuning_end = pd.Timestamp(unique_dates[tuning_date_count - 1])
    tuning = dated[dated["date"] <= tuning_end].copy()
    calibration = dated[dated["date"] > tuning_end].copy()
    _assert_disjoint_matches(tuning, calibration)

    if tuning.empty or calibration.empty:
        raise ValueError("tuning/calibration split produced an empty partition")
    return TuningCalibrationSplit(
        tuning=tuning,
        calibration=calibration,
        tuning_end_date=tuning_end,
    )


def _assert_disjoint_matches(*frames: pd.DataFrame) -> None:
    match_sets = [set(frame["match_id"].unique()) for frame in frames]
    for left_index, left in enumerate(match_sets):
        for right in match_sets[left_index + 1 :]:
            if left & right:
                raise AssertionError("match leakage detected across chronological splits")
