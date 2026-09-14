from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "verify_odi_research_locks.py"
SPEC = importlib.util.spec_from_file_location("verify_odi_research_locks", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
verify_locks = MODULE.verify_locks


def _fixtures() -> tuple[dict, dict, dict, dict]:
    sha = "a" * 64
    source_manifest = {"dataset": "odi", "sha256": sha, "sha256_locked": True}
    profile = {
        "matches": 100,
        "date_start": "2020-01-01",
        "date_end": "2026-01-01",
        "standard_50_over_matches": 100,
        "reduced_overs_matches": 0,
        "missing_scheduled_overs": 0,
        "proposed_splits": {
            "train": {"matches": 65, "date_start": "2020-01-01", "date_end": "2022-01-01"},
            "tuning": {"matches": 15, "date_start": "2022-01-02", "date_end": "2023-01-01"},
            "calibration": {"matches": 10, "date_start": "2023-01-02", "date_end": "2024-01-01"},
            "final_holdout": {"matches": 10, "date_start": "2024-01-02", "date_end": "2026-01-01"},
        },
    }
    snapshot_lock = {"dataset": "odi", "sha256": sha}
    split_lock = {
        "protocol": "odi-chronological-split-v1",
        "created_before_score_model_training": True,
        "created_before_final_holdout_open": True,
        "source": {"archive_sha256": sha},
        "dataset_metadata": {
            "matches": 100,
            "date_start": "2020-01-01",
            "date_end": "2026-01-01",
            "standard_50_over_matches": 100,
            "reduced_overs_matches": 0,
            "missing_scheduled_overs": 0,
        },
        "splits": {
            **profile["proposed_splits"],
            "final_holdout": {
                **profile["proposed_splits"]["final_holdout"],
                "opened": False,
                "model_predictions_generated": False,
            },
        },
        "governance": {"final_holdout_may_be_used_for_model_selection": False},
    }
    return source_manifest, profile, snapshot_lock, split_lock


def test_odi_research_locks_accept_exact_match() -> None:
    source_manifest, profile, snapshot_lock, split_lock = _fixtures()
    verify_locks(
        source_manifest=source_manifest,
        profile=profile,
        snapshot_lock=snapshot_lock,
        split_lock=split_lock,
    )


def test_odi_research_locks_reject_source_drift() -> None:
    source_manifest, profile, snapshot_lock, split_lock = _fixtures()
    source_manifest["sha256"] = "b" * 64

    try:
        verify_locks(
            source_manifest=source_manifest,
            profile=profile,
            snapshot_lock=snapshot_lock,
            split_lock=split_lock,
        )
    except ValueError as exc:
        assert "archive digest drifted" in str(exc)
    else:
        raise AssertionError("source drift must fail")


def test_odi_research_locks_reject_open_final_holdout() -> None:
    source_manifest, profile, snapshot_lock, split_lock = _fixtures()
    split_lock["splits"]["final_holdout"]["opened"] = True

    try:
        verify_locks(
            source_manifest=source_manifest,
            profile=profile,
            snapshot_lock=snapshot_lock,
            split_lock=split_lock,
        )
    except ValueError as exc:
        assert "final holdout must remain closed" in str(exc)
    else:
        raise AssertionError("opened final holdout must fail")
