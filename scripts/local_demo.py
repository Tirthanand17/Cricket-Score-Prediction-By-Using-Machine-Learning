"""Prepare the fixed classroom example and optionally serve it on loopback."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .prepare_codespaces_artifacts import FORMATS, materialize_format

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo_assets"


def build_context(day: date) -> Path:
    context = ASSETS / f"t20_player_context_{day}.joblib"
    if context.is_file() and context.stat().st_size:
        return context

    def run(script: str, *args: str | Path) -> None:
        subprocess.run([sys.executable, ROOT / "scripts" / script, *args], check=True)

    # Keep partial snapshots and incomplete joblib files out of the reusable cache.
    with TemporaryDirectory(dir=ASSETS) as work:
        raw = Path(work) / "raw"
        frames = Path(work) / "processed"
        run(
            "download_cricsheet.py",
            "--dataset",
            "t20i",
            "--output-root",
            raw,
            "--snapshot-id",
            "demo",
            "--lock-file",
            ROOT / "config/cricsheet_t20_snapshot_lock.json",
            "--extract",
        )
        run(
            "build_dataset.py",
            "--extracted-dir",
            raw / "t20i/demo/extracted",
            "--output-dir",
            frames,
            "--match-types",
            "T20",
            "IT20",
        )
        output = Path(work) / "context.joblib"
        run(
            "build_t20_player_context.py",
            "--data-dir",
            frames,
            "--before-date",
            day.isoformat(),
            "--output",
            output,
        )
        output.replace(context)
    return context


def prepare(day: date, force: bool = False) -> dict[str, str]:
    ASSETS.mkdir(exist_ok=True)
    env = {}
    for key, cfg in FORMATS.items():
        paths = materialize_format(ASSETS, key, cfg, force=force)
        env[f"{key.upper()}_MODEL_PATH"] = paths["model_path"]
        if key != "t20":
            env[f"{key.upper()}_CONTEXT_PATH"] = paths["frozen_context_path"]
    env["T20_PLAYER_CONTEXT_PATH"] = str(build_context(day))
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=date(2026, 9, 14))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    env = prepare(args.date, args.force)
    if args.prepare_only:
        (ASSETS / "demo-paths.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
        return

    import uvicorn

    os.environ.update(env)
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
