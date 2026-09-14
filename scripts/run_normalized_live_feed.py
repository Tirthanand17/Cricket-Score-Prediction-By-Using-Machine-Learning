"""Poll an authorized normalized cricket feed and journal prospective evidence.

The upstream URL must emit ``normalized-cricket-live-feed-v1`` envelopes.  This
script never consumes odds or betting data; it needs only live first-innings
score observations and the verified terminal first-innings total.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from cricket_predictor.live_evaluation.feed_bridge import (
    NormalizedLiveFeedEnvelope,
    eligible_checkpoint_label,
)


def _json_request(
    *,
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> object:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request_headers = dict(headers or {})
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url,
        data=body,
        headers=request_headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _auth_headers(args: argparse.Namespace) -> dict[str, str]:
    if args.auth_value_env is None:
        return {}
    value = os.getenv(args.auth_value_env)
    if not value:
        raise SystemExit(f"environment variable {args.auth_value_env} is not set")
    return {args.auth_header: value}


def _api_post(api_base: str, path: str, payload: dict[str, Any]) -> tuple[int, object]:
    url = f"{api_base.rstrip('/')}{path}"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            detail: object = json.loads(raw)
        except json.JSONDecodeError:
            detail = raw
        return exc.code, detail


def _api_get(api_base: str, path: str, query: dict[str, str] | None = None) -> object:
    suffix = f"?{urllib.parse.urlencode(query)}" if query else ""
    return _json_request(url=f"{api_base.rstrip('/')}{path}{suffix}")


def _capture(
    envelope: NormalizedLiveFeedEnvelope,
    *,
    api_base: str,
    primary_only: bool,
) -> None:
    snapshot = envelope.snapshot
    if snapshot is None:
        raise AssertionError("validated live envelope lost its snapshot")
    checkpoint = eligible_checkpoint_label(snapshot, primary_only=primary_only)
    if checkpoint is None:
        return

    payload = {
        "snapshot": snapshot.model_dump(mode="json"),
        "checkpoint_label": checkpoint,
        "raw_provider_snapshot": envelope.raw_provider_snapshot,
        "notes": "automated prospective capture from normalized live score feed",
    }
    status, result = _api_post(
        api_base,
        "/v1/live-evaluation/capture-normalized",
        payload,
    )
    if status == 201:
        record_id = result.get("id") if isinstance(result, dict) else None
        print(f"captured checkpoint={checkpoint} record_id={record_id}")
        return
    if status == 409:
        print(f"checkpoint={checkpoint} already captured; keeping immutable record")
        return
    raise RuntimeError(f"capture failed HTTP {status}: {result}")


def _resolve(
    envelope: NormalizedLiveFeedEnvelope,
    *,
    api_base: str,
) -> int:
    records = _api_get(api_base, "/v1/live-evaluation/records", {"limit": "2000"})
    if not isinstance(records, list):
        raise RuntimeError("live-evaluation records endpoint returned a non-list payload")

    unresolved = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("provider") == envelope.provider
        and record.get("provider_fixture_id") == envelope.provider_fixture_id
        and record.get("cricket_format") == envelope.format.value
        and record.get("actual_total") is None
    ]
    resolved = 0
    for record in unresolved:
        record_id = str(record["id"])
        payload = {
            "actual_final_total": envelope.final_first_innings_total,
            "outcome_source": envelope.outcome_source,
            "outcome_reference": envelope.outcome_reference,
            "raw_outcome_snapshot": envelope.raw_provider_snapshot,
        }
        status, result = _api_post(
            api_base,
            f"/v1/live-evaluation/{record_id}/resolve",
            payload,
        )
        if status == 200:
            resolved += 1
            print(
                "resolved "
                f"record_id={record_id} actual={envelope.final_first_innings_total}"
            )
        elif status == 409:
            print(f"record_id={record_id} was already resolved; leaving it unchanged")
        else:
            raise RuntimeError(f"resolve failed HTTP {status}: {result}")
    return resolved


def _poll_once(args: argparse.Namespace, headers: dict[str, str]) -> bool:
    raw = _json_request(url=args.feed_url, headers=headers, timeout=args.timeout)
    envelope = NormalizedLiveFeedEnvelope.model_validate(raw)

    if envelope.status == "live_first_innings":
        _capture(
            envelope,
            api_base=args.api_base,
            primary_only=not args.all_checkpoints,
        )
        return False

    resolved = _resolve(envelope, api_base=args.api_base)
    print(
        "first innings complete "
        f"fixture={envelope.provider_fixture_id} resolved_records={resolved}"
    )
    return True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Poll an authorized normalized cricket score feed and capture immutable "
            "prospective predictions at preregistered checkpoints."
        )
    )
    parser.add_argument("--feed-url", required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--all-checkpoints",
        action="store_true",
        help="Capture diagnostic checkpoints too; primary evidence uses one checkpoint per format.",
    )
    parser.add_argument(
        "--auth-header",
        default="Authorization",
        help="HTTP header name used only when --auth-value-env is supplied.",
    )
    parser.add_argument(
        "--auth-value-env",
        help="Environment variable containing the authorization header value.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.poll_seconds < 1.0:
        raise SystemExit("--poll-seconds must be at least 1 second")
    headers = _auth_headers(args)

    while True:
        try:
            complete = _poll_once(args, headers)
        except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
            if args.once:
                raise SystemExit(str(exc)) from exc
            print(f"poll_error={exc}")
            complete = False
        if args.once or complete:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
