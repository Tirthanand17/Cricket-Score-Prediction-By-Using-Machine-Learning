"""Read-only preflight for a prospective live-evidence campaign.

The command validates the normalized feed, runtime readiness/context date and
journal visibility. It never creates a prediction or changes the evidence store.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from pydantic import ValidationError

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.campaign_preflight import (
    assess_campaign_preflight,
)
from cricket_predictor.live_evaluation.feed_bridge import NormalizedLiveFeedEnvelope


def _json_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> object:
    request = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _auth_headers(args: argparse.Namespace) -> dict[str, str]:
    if args.auth_value_env is None:
        return {}
    value = os.getenv(args.auth_value_env)
    if not value:
        raise RuntimeError(
            f"environment variable {args.auth_value_env} is not set"
        )
    return {args.auth_header: value}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only safety check for a normalized prospective cricket campaign. "
            "No prediction is created."
        )
    )
    parser.add_argument("--feed-url", required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--expected-format",
        choices=[item.value for item in CricketFormat],
    )
    parser.add_argument("--auth-header", default="Authorization")
    parser.add_argument(
        "--auth-value-env",
        help="Environment variable containing the feed authorization header value.",
    )
    return parser


def _failure(message: str) -> int:
    print(
        json.dumps(
            {
                "protocol": "prospective-campaign-preflight-v1",
                "ready": False,
                "errors": [message],
                "governance": {
                    "prediction_created": False,
                    "journal_mutated": False,
                    "model_parameters_changed": False,
                    "holdout_reused": False,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 2


def main() -> int:
    args = _parser().parse_args()
    if args.timeout <= 0:
        return _failure("--timeout must be positive")

    try:
        headers = _auth_headers(args)
        feed_raw = _json_get(args.feed_url, headers=headers, timeout=args.timeout)
        envelope = NormalizedLiveFeedEnvelope.model_validate(feed_raw)

        api_base = args.api_base.rstrip("/")
        readiness = _json_get(
            f"{api_base}/v1/runtime/readiness",
            timeout=args.timeout,
        )
        records = _json_get(
            f"{api_base}/v1/live-evaluation/records?"
            + urllib.parse.urlencode({"limit": "2000"}),
            timeout=args.timeout,
        )
        expected = (
            CricketFormat(args.expected_format) if args.expected_format is not None else None
        )
        report = assess_campaign_preflight(
            envelope=envelope,
            readiness=readiness,
            records=records,
            expected_format=expected,
        )
    except ValidationError as exc:
        return _failure(f"normalized_feed_validation_failed: {exc}")
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        return _failure(f"preflight_io_failed: {exc}")

    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0 if report["ready"] is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
