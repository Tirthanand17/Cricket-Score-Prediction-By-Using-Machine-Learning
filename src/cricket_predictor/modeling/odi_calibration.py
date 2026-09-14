"""Preregistered checkpoint calibration helpers for historical ODI research."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cricket_predictor.modeling.odi_evaluate import ODI_CHECKPOINTS


@dataclass(slots=True)
class ODICheckpointCalibration:
    """Symmetric split-conformal corrections at fixed ODI checkpoints."""

    corrections: dict[str, dict[int, float]]
    fit_examples: dict[str, int]
    levels: tuple[int, ...]


@dataclass(slots=True)
class ODICalibrationSplit:
    """Chronological same-date-grouped calibration fit/check split."""

    fit: pd.DataFrame
    check: pd.DataFrame
    boundary_date: str
    fit_matches: int
    check_matches: int


def split_odi_calibration_partition(
    frame: pd.DataFrame,
    *,
    fit_fraction: float = 0.60,
) -> ODICalibrationSplit:
    """Split calibration using only match identity and date metadata.

    The boundary is the interior date whose cumulative unique-match count is
    closest to the requested fit fraction. Same-date matches cannot be split.
    Ties choose the earlier date because candidate dates are processed in order.
    Target values are never consulted by this function.
    """
    if not 0.0 < fit_fraction < 1.0:
        raise ValueError("fit_fraction must be strictly between 0 and 1")
    required = {"match_id", "date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI calibration frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("ODI calibration frame cannot be empty")

    match_dates = frame[["match_id", "date"]].copy()
    match_dates["date"] = pd.to_datetime(match_dates["date"], errors="raise").dt.normalize()
    date_counts = match_dates.groupby("match_id")["date"].nunique()
    if (date_counts != 1).any():
        raise ValueError("each ODI calibration match must map to exactly one date")
    match_dates = match_dates.drop_duplicates("match_id")
    grouped = (
        match_dates.groupby("date", as_index=False)
        .agg(matches=("match_id", "nunique"))
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(grouped) < 2:
        raise ValueError("ODI calibration split requires at least two unique dates")

    grouped["cumulative_matches"] = grouped["matches"].cumsum()
    total_matches = int(grouped["matches"].sum())
    target = float(total_matches) * fit_fraction
    candidates = grouped.iloc[:-1].copy()
    candidates["distance"] = (candidates["cumulative_matches"] - target).abs()
    minimum_distance = candidates["distance"].min()
    boundary = candidates.loc[candidates["distance"] == minimum_distance].iloc[0]
    boundary_date = pd.Timestamp(boundary["date"])

    normalized_dates = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    fit = frame.loc[normalized_dates <= boundary_date].copy().reset_index(drop=True)
    check = frame.loc[normalized_dates > boundary_date].copy().reset_index(drop=True)
    if fit.empty or check.empty:
        raise AssertionError("ODI calibration metadata split produced an empty side")

    fit_ids = set(fit["match_id"].astype(str).unique())
    check_ids = set(check["match_id"].astype(str).unique())
    if fit_ids & check_ids:
        raise AssertionError("ODI calibration fit/check match IDs overlap")

    return ODICalibrationSplit(
        fit=fit,
        check=check,
        boundary_date=boundary_date.date().isoformat(),
        fit_matches=len(fit_ids),
        check_matches=len(check_ids),
    )


def fit_odi_checkpoint_conformal(
    *,
    frame: pd.DataFrame,
    predictions: np.ndarray,
    levels: tuple[int, ...] = (50, 80, 90),
    minimum_examples: int = 60,
) -> ODICheckpointCalibration:
    """Fit symmetric finite-sample conformal bands at fixed checkpoints."""
    pred = np.asarray(predictions, dtype=float)
    if len(frame) != len(pred):
        raise ValueError("ODI calibration frame and predictions must have equal length")
    if minimum_examples <= 0:
        raise ValueError("minimum_examples must be positive")
    if not levels or any(level <= 0 or level >= 100 for level in levels):
        raise ValueError("ODI interval levels must be between 0 and 100")
    if tuple(sorted(set(levels))) != levels:
        raise ValueError("ODI interval levels must be unique and increasing")

    required = {"match_id", "legal_balls", "final_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI conformal frame missing columns: {missing}")

    work = frame[["match_id", "legal_balls", "final_score"]].copy()
    work["prediction"] = pred
    corrections: dict[str, dict[int, float]] = {}
    fit_examples: dict[str, int] = {}

    for label, legal_balls in ODI_CHECKPOINTS.items():
        checkpoint = work[work["legal_balls"] == legal_balls].copy()
        if checkpoint["match_id"].duplicated().any():
            raise AssertionError(f"duplicate ODI calibration row at {label}")
        n = len(checkpoint)
        if n < minimum_examples:
            raise ValueError(
                f"ODI checkpoint {label} has only {n} calibration examples; "
                f"minimum is {minimum_examples}"
            )
        residuals = np.abs(
            checkpoint["final_score"].to_numpy(dtype=float)
            - checkpoint["prediction"].to_numpy(dtype=float)
        )
        fit_examples[label] = int(n)
        corrections[label] = {}
        previous = -np.inf
        for level in levels:
            coverage = level / 100.0
            quantile_level = min(
                1.0,
                float(np.ceil((n + 1) * coverage) / n),
            )
            correction = float(
                np.quantile(residuals, quantile_level, method="higher")
            )
            if correction < previous:
                raise AssertionError("ODI conformal corrections must be nested")
            corrections[label][level] = correction
            previous = correction

    return ODICheckpointCalibration(
        corrections=corrections,
        fit_examples=fit_examples,
        levels=levels,
    )


def odi_checkpoint_interval_metrics(
    *,
    frame: pd.DataFrame,
    predictions: np.ndarray,
    calibration: ODICheckpointCalibration,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate calibrated interval coverage and width on fixed checkpoints."""
    pred = np.asarray(predictions, dtype=float)
    if len(frame) != len(pred):
        raise ValueError("ODI interval frame and predictions must have equal length")
    required = {"match_id", "legal_balls", "current_runs", "final_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI interval frame missing columns: {missing}")

    work = frame[list(required)].copy()
    work["prediction"] = pred
    results: dict[str, dict[str, dict[str, float]]] = {}
    for label, legal_balls in ODI_CHECKPOINTS.items():
        checkpoint = work[work["legal_balls"] == legal_balls].copy()
        if checkpoint.empty:
            raise ValueError(f"ODI interval check has no rows at {label}")
        if checkpoint["match_id"].duplicated().any():
            raise AssertionError(f"duplicate ODI interval row at {label}")

        truth = checkpoint["final_score"].to_numpy(dtype=float)
        current = checkpoint["current_runs"].to_numpy(dtype=float)
        point = checkpoint["prediction"].to_numpy(dtype=float)
        by_level: dict[str, dict[str, float]] = {}
        previous_lower: np.ndarray | None = None
        previous_upper: np.ndarray | None = None

        for level in calibration.levels:
            correction = calibration.corrections[label][level]
            lower = np.maximum(current, point - correction)
            upper = point + correction
            if previous_lower is not None and previous_upper is not None:
                if np.any(lower > previous_lower + 1e-12):
                    raise AssertionError("ODI interval lower endpoints are not nested")
                if np.any(upper < previous_upper - 1e-12):
                    raise AssertionError("ODI interval upper endpoints are not nested")
            covered = (truth >= lower) & (truth <= upper)
            widths = upper - lower
            by_level[str(level)] = {
                "coverage": float(np.mean(covered)),
                "mean_width": float(np.mean(widths)),
                "median_width": float(np.median(widths)),
                "correction": float(correction),
                "matches": float(len(checkpoint)),
            }
            previous_lower = lower
            previous_upper = upper
        results[label] = by_level
    return results


def odi_macro_interval_metrics(
    metrics: dict[str, dict[str, dict[str, float]]],
    *,
    levels: tuple[int, ...] = (50, 80, 90),
) -> dict[str, dict[str, float]]:
    """Return unweighted macro averages across preregistered checkpoints."""
    missing = [label for label in ODI_CHECKPOINTS if label not in metrics]
    if missing:
        raise ValueError(f"missing ODI interval checkpoints: {missing}")
    output: dict[str, dict[str, float]] = {}
    for level in levels:
        key = str(level)
        coverage = [metrics[label][key]["coverage"] for label in ODI_CHECKPOINTS]
        width = [metrics[label][key]["mean_width"] for label in ODI_CHECKPOINTS]
        output[key] = {
            "macro_coverage": float(np.mean(coverage)),
            "macro_mean_width": float(np.mean(width)),
        }
    return output
