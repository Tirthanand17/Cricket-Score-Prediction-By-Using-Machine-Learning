"""Metrics for prospective, genuinely unseen cricket score forecasts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from statistics import median


def _coverage(row: Mapping[str, object], level: int) -> bool | None:
    lower = row.get(f"interval_{level}_lower")
    upper = row.get(f"interval_{level}_upper")
    actual = row.get("actual_total")
    if lower is None or upper is None or actual is None:
        return None
    return float(lower) <= float(actual) <= float(upper)


def summarize_resolved_predictions(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Summarize only resolved prospective predictions.

    The function intentionally reports tolerance rates with their run tolerance;
    it never converts regression performance into a generic accuracy percentage.
    """
    resolved = [
        row
        for row in rows
        if row.get("actual_total") is not None and row.get("point_prediction") is not None
    ]
    if not resolved:
        return {
            "resolved_predictions": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "within_10_runs": None,
            "within_20_runs": None,
            "within_30_runs": None,
            "interval_50_coverage": None,
            "interval_80_coverage": None,
            "interval_90_coverage": None,
            "claim_status": "insufficient_live_evidence",
        }

    errors = [
        abs(float(row["point_prediction"]) - float(row["actual_total"]))
        for row in resolved
    ]
    squared = [error * error for error in errors]

    summary: dict[str, object] = {
        "resolved_predictions": len(resolved),
        "mae": sum(errors) / len(errors),
        "rmse": math.sqrt(sum(squared) / len(squared)),
        "median_absolute_error": float(median(errors)),
        "within_10_runs": sum(error <= 10.0 for error in errors) / len(errors),
        "within_20_runs": sum(error <= 20.0 for error in errors) / len(errors),
        "within_30_runs": sum(error <= 30.0 for error in errors) / len(errors),
        "claim_status": (
            "primary_live_evidence_ready"
            if len(resolved) >= 30
            else "insufficient_live_evidence"
        ),
    }

    for level in (50, 80, 90):
        observations = [
            covered
            for row in resolved
            if (covered := _coverage(row, level)) is not None
        ]
        summary[f"interval_{level}_coverage"] = (
            sum(observations) / len(observations) if observations else None
        )
        summary[f"interval_{level}_observations"] = len(observations)
    return summary
