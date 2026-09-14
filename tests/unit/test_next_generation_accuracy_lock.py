from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_next_generation_accuracy_lock_matches_spent_holdout_evidence() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_next_generation_accuracy_lock.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout.strip())
    assert result == {
        "formats": ["ODI", "T20", "TEST"],
        "production_replacement_allowed": False,
        "protocol": "next-generation-accuracy-research-v1",
        "spent_holdout_reuse_allowed": False,
        "status": "passed",
    }
