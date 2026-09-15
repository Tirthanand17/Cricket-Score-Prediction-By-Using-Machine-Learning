"""Format-aware production readiness registry.

Research validation and deployable serving are deliberately separate states. A
format is only serving-ready when the runtime artifact contract for that format
has been implemented and all required artifacts are configured.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from cricket_predictor.domain.formats import CricketFormat


@dataclass(frozen=True, slots=True)
class ModelFormatStatus:
    format: CricketFormat
    research_status: str
    serving_status: str
    serving_ready: bool
    artifact_env: str | None
    artifact_configured: bool
    notes: str

    def as_dict(self) -> dict[str, str | bool | None]:
        payload = asdict(self)
        payload["format"] = self.format.value
        return payload


def _artifact_configured(
    env_name: str | None,
    *,
    allow_directory: bool = False,
) -> bool:
    if env_name is None:
        return False
    value = os.getenv(env_name)
    if not value:
        return False
    path = Path(value)
    return path.is_file() or (allow_directory and path.is_dir())


def production_model_registry() -> dict[CricketFormat, ModelFormatStatus]:
    """Return the current format integration state without loading model bytes."""
    t20_configured = _artifact_configured("T20_MODEL_PATH", allow_directory=True)
    odi_model_configured = _artifact_configured("ODI_MODEL_PATH")
    odi_context_configured = _artifact_configured("ODI_CONTEXT_PATH")
    odi_ready = odi_model_configured and odi_context_configured
    test_model_configured = _artifact_configured("TEST_MODEL_PATH")
    test_context_configured = _artifact_configured("TEST_CONTEXT_PATH")
    test_ready = test_model_configured and test_context_configured

    return {
        CricketFormat.T20: ModelFormatStatus(
            format=CricketFormat.T20,
            research_status="validated",
            serving_status="ready" if t20_configured else "artifact_not_configured",
            serving_ready=t20_configured,
            artifact_env="T20_MODEL_PATH",
            artifact_configured=t20_configured,
            notes=(
                "Existing production bundle contract and live API are implemented. "
                "T20_MODEL_PATH may be either the legacy bundle file or the verified "
                "portable-v2 serving directory."
            ),
        ),
        CricketFormat.ODI: ModelFormatStatus(
            format=CricketFormat.ODI,
            research_status="validated_final_holdout_spent",
            serving_status="ready" if odi_ready else "artifacts_not_configured",
            serving_ready=odi_ready,
            artifact_env="ODI_MODEL_PATH + ODI_CONTEXT_PATH",
            artifact_configured=odi_ready,
            notes=(
                "Validated 31-feature ODI serving contract is implemented. "
                "Context must be rebuilt strictly before each prediction date; "
                "calibrated intervals are returned only at locked checkpoints."
            ),
        ),
        CricketFormat.TEST: ModelFormatStatus(
            format=CricketFormat.TEST,
            research_status="validated_final_holdout_spent",
            serving_status="ready" if test_ready else "artifacts_not_configured",
            serving_ready=test_ready,
            artifact_env="TEST_MODEL_PATH + TEST_CONTEXT_PATH",
            artifact_configured=test_ready,
            notes=(
                "Validated 20-feature Test checkpoint serving contract is implemented. "
                "Context must be rebuilt strictly before each prediction date; "
                "predictions and intervals are only served at 20/40/60/80/100-over "
                "legal-ball checkpoints."
            ),
        ),
    }
