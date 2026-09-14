"""Capture, resolve and summarize genuinely prospective live predictions."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _request_json(
    *,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
) -> object:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail}") from exc


def _capture(args: argparse.Namespace) -> None:
    payload = _read_json(args.snapshot)
    if args.checkpoint:
        payload["checkpoint_label"] = args.checkpoint
    if args.raw_provider_snapshot:
        payload["raw_provider_snapshot"] = _read_json(args.raw_provider_snapshot)
    if args.notes:
        payload["notes"] = args.notes
    result = _request_json(
        method="POST",
        url=f"{args.api_base.rstrip('/')}/v1/live-evaluation/capture-normalized",
        payload=payload,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _resolve(args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {
        "actual_final_total": args.actual_total,
        "outcome_source": args.outcome_source,
        "outcome_reference": args.outcome_reference,
    }
    if args.outcome_snapshot:
        payload["raw_outcome_snapshot"] = _read_json(args.outcome_snapshot)
    result = _request_json(
        method="POST",
        url=(
            f"{args.api_base.rstrip('/')}/v1/live-evaluation/"
            f"{args.record_id}/resolve"
        ),
        payload=payload,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _summary(args: argparse.Namespace) -> None:
    query: dict[str, str] = {}
    if args.format:
        query["cricket_format"] = args.format
    if args.checkpoint:
        query["checkpoint_label"] = args.checkpoint
    suffix = f"?{urllib.parse.urlencode(query)}" if query else ""
    result = _request_json(
        method="GET",
        url=f"{args.api_base.rstrip('/')}/v1/live-evaluation/summary{suffix}",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prospective live-evaluation client for the local prediction API"
    )
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser("capture-normalized")
    capture.add_argument("--snapshot", type=Path, required=True)
    capture.add_argument("--raw-provider-snapshot", type=Path)
    capture.add_argument("--checkpoint")
    capture.add_argument("--notes")
    capture.set_defaults(func=_capture)

    resolve = subparsers.add_parser("resolve")
    resolve.add_argument("--record-id", required=True)
    resolve.add_argument("--actual-total", type=int, required=True)
    resolve.add_argument("--outcome-source", required=True)
    resolve.add_argument("--outcome-reference", required=True)
    resolve.add_argument("--outcome-snapshot", type=Path)
    resolve.set_defaults(func=_resolve)

    summary = subparsers.add_parser("summary")
    summary.add_argument("--format", choices=["T20", "ODI", "TEST"])
    summary.add_argument("--checkpoint")
    summary.set_defaults(func=_summary)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
