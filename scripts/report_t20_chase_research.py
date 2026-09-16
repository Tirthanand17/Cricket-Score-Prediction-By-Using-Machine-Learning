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


def _gate(label: str, passed: bool, value: object, rule: str) -> bool:
    state = "PASS" if passed else "FAIL"
    print(f"  [{state}] {label}: {_fmt(value)} ({rule})")
    return passed


def _print_final_gates(test: dict[str, object]) -> None:
    point = test.get("point") or {}
    interval90 = test.get("interval_90") or {}
    checkpoints = test.get("at_fixed_checkpoints") or {}
    results: list[bool] = []

    print("FINAL HOLDOUT ACCEPTANCE GATES")
    mae = float(point.get("mae", float("inf")))
    rmse = float(point.get("rmse", float("inf")))
    within20 = float(point.get("within_20_runs", float("-inf")))
    coverage = float(interval90.get("coverage", float("nan")))
    results.append(_gate("overall MAE", mae <= 14.0, mae, "<= 14.0"))
    results.append(_gate("overall RMSE", rmse <= 22.0, rmse, "<= 22.0"))
    results.append(_gate("within 20 runs", within20 >= 0.75, within20, ">= 0.75"))
    results.append(
        _gate(
            "90% interval coverage",
            0.88 <= coverage <= 0.98,
            coverage,
            "0.88 to 0.98",
        )
    )

    checkpoint_limits = {
        "after_6_overs": 16.0,
        "after_10_overs": 14.0,
        "after_15_overs": 10.0,
        "after_18_overs": 7.0,
    }
    for name, limit in checkpoint_limits.items():
        if name not in checkpoints:
            continue
        value = float(checkpoints[name].get("mae", float("inf")))
        results.append(_gate(f"{name} MAE", value <= limit, value, f"<= {limit:.1f}"))

    print(f"  OVERALL: {'PASS' if results and all(results) else 'FAIL'}")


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

    test = report.get("test") or {}
    if report.get("final_test_exposed") and test:
        print()
        _print_point("FINAL HOLDOUT", test)
        print()
        _print_breakdown("FINAL HOLDOUT BY STAGE", test.get("by_stage") or {})
        print()
        _print_breakdown(
            "FINAL HOLDOUT FIXED CHECKPOINTS",
            test.get("at_fixed_checkpoints") or {},
        )
        print()
        _print_final_gates(test)
    else:
        print("  Final holdout remains locked; review stage/checkpoint behavior before exposure.")


if __name__ == "__main__":
    main()
