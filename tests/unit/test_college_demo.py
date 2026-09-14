from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cricket_predictor.domain.schemas import (
    ODIPredictionRequest,
    T20PredictionRequest,
    TestPredictionRequest,
)
from scripts.college_demo_smoke import build_odi_state, build_t20_state, build_test_state

ROOT = Path(__file__).resolve().parents[2]


def test_college_demo_smoke_states_satisfy_real_request_schemas() -> None:
    demo_date = "2026-09-14"
    t20 = T20PredictionRequest.model_validate(build_t20_state(demo_date))
    odi = ODIPredictionRequest.model_validate(build_odi_state(demo_date))
    test = TestPredictionRequest.model_validate(build_test_state(demo_date))

    assert t20.legal_balls == 108
    assert odi.legal_balls == 270
    assert test.legal_balls == 600


def test_accuracy_page_matches_committed_final_evidence() -> None:
    page = (ROOT / "frontend/app/accuracy/page.tsx").read_text(encoding="utf-8")
    t20 = json.loads((ROOT / "config/t20_final_holdout_result_lock.json").read_text())
    odi = json.loads((ROOT / "config/odi_final_evaluation_result.json").read_text())
    test = json.loads((ROOT / "reports/test_final_result_record.json").read_text())

    t20_18 = t20["fixed_checkpoints"]["after_18_overs"]
    odi_45 = odi["point_metrics"]["checkpoints"]["after_45_overs"]
    test_100 = test["checkpoint_metrics"]["after_100_overs"]

    assert f"{float(t20_18['mae']):.2f}" in page
    assert f"{100 * float(t20_18['within_20_runs']):.2f}%" in page
    assert f"{float(odi_45['mae']):.2f}" in page
    assert f"{100 * float(odi_45['within_30_runs']):.2f}%" in page
    assert f"{float(test_100['mae']):.2f}" in page


def test_college_demo_powershell_scripts_parse_when_pwsh_is_available() -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell Core is not installed in this environment")

    for relative in (
        "scripts/prepare_college_demo.ps1",
        "scripts/run_college_demo.ps1",
    ):
        path = ROOT / relative
        escaped = str(path).replace("'", "''")
        command = f"$null = [scriptblock]::Create((Get-Content -Raw '{escaped}'))"
        completed = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout
