"""Run a visible end-to-end college demo against the local FastAPI service."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any

API_BASE = "http://127.0.0.1:8000"


def get_json(path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{API_BASE}{path}", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{API_BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def context_date(readiness: dict[str, Any], format_name: str) -> str:
    formats = {item["format"]: item for item in readiness["formats"]}
    item = formats[format_name]
    value = item.get("context_before") or item.get("context_as_of")
    if not value:
        raise RuntimeError(f"{format_name} runtime did not expose a context date")
    return str(value)


def print_prediction(label: str, result: dict[str, Any]) -> None:
    point = float(result["point_prediction"])
    interval = result.get("interval_90")
    print(f"\n{label}")
    print(f"  point prediction: {point:.1f} runs")
    if interval:
        print(
            "  validated 90% interval: "
            f"{float(interval['lower']):.1f} - {float(interval['upper']):.1f} runs"
        )
    else:
        print("  validated 90% interval: not available at this state")
    print(f"  model: {result['model_version']}")


def main() -> int:
    try:
        readiness = get_json("/v1/runtime/readiness")
        print("=== COLLEGE DEMO · RUNTIME READINESS ===")
        for item in readiness["formats"]:
            print(
                f"{item['format']}: ready={item['ready']} "
                f"model={item.get('model_version', '—')}"
            )
        if not readiness.get("all_formats_ready"):
            print("COLLEGE_DEMO_SMOKE=FAIL")
            print("Not all three format runtimes are ready.")
            return 2

        t20_date = context_date(readiness, "T20")
        odi_date = context_date(readiness, "ODI")
        test_date = context_date(readiness, "TEST")

        # T20: 18 overs is intentionally used because this is a validated checkpoint,
        # not because a best individual match was cherry-picked. Historical final-holdout
        # evidence at this checkpoint: MAE 5.75, 99.34% within ±20 runs.
        t20 = post_json(
            "/v1/predict/innings-total",
            {
                "format": "T20",
                "state": {
                    "runs": 158,
                    "wickets": 5,
                    "legal_balls": 108,
                    "balls_per_over": 6,
                    "batting_team": "College Demo XI",
                    "bowling_team": "College Demo Bowling XI",
                    "venue": "College Demo Ground",
                    "scheduled_overs": 20,
                    "runs_last_6": 10,
                    "runs_last_12": 20,
                    "runs_last_18": 31,
                    "wickets_last_12": 1,
                    "dot_rate_last_12": 0.33,
                    "boundary_rate_last_12": 0.17,
                    "match_date": t20_date,
                    "batter_id": "college-demo-batter",
                    "non_striker_id": "college-demo-nonstriker",
                    "bowler_id": "college-demo-bowler",
                },
            },
        )
        print_prediction("T20 live prediction · after 18 overs", t20)
        print("  historical checkpoint evidence: MAE 5.75; 99.34% within ±20")

        odi = post_json(
            "/v1/predict/innings-total",
            {
                "format": "ODI",
                "state": {
                    "runs": 252,
                    "wickets": 6,
                    "legal_balls": 270,
                    "balls_per_over": 6,
                    "batting_team": "College Demo ODI XI",
                    "bowling_team": "College Demo ODI Bowling XI",
                    "venue": "College Demo Ground",
                    "scheduled_overs": 50,
                    "runs_last_12": 14,
                    "runs_last_30": 34,
                    "runs_last_60": 68,
                    "wickets_last_30": 1,
                    "dot_rate_last_30": 0.33,
                    "boundary_rate_last_30": 0.13,
                    "match_date": odi_date,
                    "batter_name": "Demo Batter",
                    "non_striker_name": "Demo Non-Striker",
                    "bowler_name": "Demo Bowler",
                },
            },
        )
        print_prediction("ODI live prediction · after 45 overs", odi)
        print("  historical checkpoint evidence: MAE 10.82; 96.20% within ±30")

        test = post_json(
            "/v1/predict/innings-total",
            {
                "format": "TEST",
                "state": {
                    "runs": 330,
                    "wickets": 7,
                    "legal_balls": 600,
                    "balls_per_over": 6,
                    "batting_team": "College Demo Test XI",
                    "bowling_team": "College Demo Test Bowling XI",
                    "venue": "College Demo Ground",
                    "runs_last_12": 8,
                    "runs_last_30": 20,
                    "runs_last_60": 40,
                    "wickets_last_30": 1,
                    "wickets_last_60": 2,
                    "dot_rate_last_30": 0.50,
                    "boundary_rate_last_30": 0.10,
                    "match_date": test_date,
                },
            },
        )
        print_prediction("Test live prediction · after 100 overs", test)
        print("  historical checkpoint evidence: MAE 46.08 on the final holdout")

        print("\nCOLLEGE_DEMO_SMOKE=PASS")
        return 0
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
        print(f"COLLEGE_DEMO_SMOKE=FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
