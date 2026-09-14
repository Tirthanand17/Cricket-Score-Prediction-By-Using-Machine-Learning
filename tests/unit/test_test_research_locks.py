import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "verify_test_research_locks.py"
SPEC = importlib.util.spec_from_file_location("verify_test_research_locks", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
verify_locks = MODULE.verify_locks


def _fixtures() -> tuple[dict, dict, dict, dict]:
    sha = "a" * 64
    source_manifest = {"dataset": "test", "sha256": sha, "sha256_locked": True}
    profile = {
        "matches": 100,
        "unique_start_dates": 90,
        "date_start": "2001-01-01",
        "date_end": "2026-01-05",
        "missing_scheduled_overs": 100,
        "missing_scheduled_balls": 100,
        "match_days_recorded_counts": {"3": 10, "4": 30, "5": 60},
        "split_policy": {
            "labels_used_to_choose_boundaries": False,
            "fractions": {
                "train": 0.65,
                "tuning": 0.15,
                "calibration": 0.10,
                "final_holdout": 0.10,
            },
        },
        "proposed_splits": {
            "train": {"matches": 65, "date_start": "2001-01-01", "date_end": "2018-01-01"},
            "tuning": {"matches": 15, "date_start": "2018-01-02", "date_end": "2022-01-01"},
            "calibration": {"matches": 10, "date_start": "2022-01-02", "date_end": "2024-01-01"},
            "final_holdout": {"matches": 10, "date_start": "2024-01-02", "date_end": "2026-01-01"},
        },
    }
    snapshot_lock = {"dataset": "test", "sha256": sha}
    split_lock = {
        "protocol": "test-chronological-split-v1",
        "source": {"archive_sha256": sha},
        "dataset_metadata": {
            "matches": 100,
            "unique_start_dates": 90,
            "date_start": "2001-01-01",
            "latest_match_end_date": "2026-01-05",
            "missing_scheduled_overs": 100,
            "missing_scheduled_balls": 100,
            "match_days_recorded_counts": {"3": 10, "4": 30, "5": 60},
        },
        "split_policy": {"fractions": profile["split_policy"]["fractions"]},
        "splits": {
            **profile["proposed_splits"],
            "final_holdout": {
                **profile["proposed_splits"]["final_holdout"],
                "opened": False,
                "score_labels_inspected": False,
                "model_predictions_generated": False,
            },
        },
        "target_status": {"model_training_allowed": False},
    }
    return source_manifest, profile, snapshot_lock, split_lock


def test_test_research_locks_accept_exact_match() -> None:
    source_manifest, profile, snapshot_lock, split_lock = _fixtures()
    verify_locks(
        source_manifest=source_manifest,
        profile=profile,
        snapshot_lock=snapshot_lock,
        split_lock=split_lock,
    )


def test_test_research_locks_reject_source_drift() -> None:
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


def test_test_research_locks_reject_inspected_final_labels() -> None:
    source_manifest, profile, snapshot_lock, split_lock = _fixtures()
    split_lock["splits"]["final_holdout"]["score_labels_inspected"] = True

    try:
        verify_locks(
            source_manifest=source_manifest,
            profile=profile,
            snapshot_lock=snapshot_lock,
            split_lock=split_lock,
        )
    except ValueError as exc:
        assert "score labels must remain uninspected" in str(exc)
    else:
        raise AssertionError("inspected final labels must fail")
