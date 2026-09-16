"""Print a compact review report from an existing T20 chase evaluation.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "—"


def _print_point(title: str, block: dict[str, object]) -> None:
    point = block.get("point") or {}
    interval90 = block.get("interval_90") or {}
    print(title)
    keys = (
        "mae",
        "rmse",
        "median_absolute_error",
        "within_10_runs",
        "within_20_runs",
        "p90_absolute_error",
        "p95_absolute_error",
    )
    for key in keys:
        print(f"  {key:24} {_fmt(point.get(key))}")
    print(f"  {'interval_90_coverage':24} {_fmt(interval90.get('coverage'))}")
    print(f"  {'interval_90_mean_width':24} {_fmt(interval90.get('mean_width'))}")
    print(f"  {'interval_90_median_width':24} {_fmt(interval90.get('median_width'))}")


def _print_breakdown(title: str, block: dict[str, object]) -> None:
    print(title)
    if not block:
        print("  —")
        return
    for name, metrics in block.items():
        print(
            f"  {name:20} MAE={_fmt(metrics.get('mae'))}  "
            f"RMSE={_fmt(metrics.get('rmse'))}  "
            f"<=10={_fmt(metrics.get('within_10_runs'))}  "
            f"<=20={_fmt(metrics.get('within_20_runs'))}  "
            f"matches={_fmt(metrics.get('matches'), 0)}"
        )


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "data/live_runtime/t20_chase_research/2026-09-16/evaluation.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))

    print("=== T20 CHASE MODEL REVIEW ===")
    print(f"report: {path}")
    print(f"feature matches: {report.get('feature_matches')}")
    print(f"feature rows: {report.get('feature_rows')}")
    print(f"resource profile: {report.get('resource_profile', '—')}")
    print(f"final holdout exposed: {report.get('final_test_exposed')}")
    print()

    tuning = report.get("tuning") or {}
    calibration = report.get("calibration") or {}
    _print_point("TUNING", tuning)
    print()
    _print_point("CALIBRATION", calibration)
    print()
    _print_breakdown("CALIBRATION BY STAGE", calibration.get("by_stage") or {})
    print()
    _print_breakdown(
        "CALIBRATION FIXED CHECKPOINTS",
        calibration.get("at_fixed_checkpoints") or {},
    )

    t_mae = float((tuning.get("point") or {}).get("mae", float("nan")))
    c_mae = float((calibration.get("point") or {}).get("mae", float("nan")))
    t_rmse = float((tuning.get("point") or {}).get("rmse", float("nan")))
    c_rmse = float((calibration.get("point") or {}).get("rmse", float("nan")))
    print()
    print("SELECTION-STABILITY CHECK")
    print(f"  MAE change:  {_fmt((c_mae / t_mae - 1.0) * 100.0)}%")
    print(f"  RMSE change: {_fmt((c_rmse / t_rmse - 1.0) * 100.0)}%")
    print("  Final holdout remains locked; review stage/checkpoint behavior before exposure.")


if __name__ == "__main__":
    main()
