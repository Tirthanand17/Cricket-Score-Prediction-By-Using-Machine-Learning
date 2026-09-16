#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$REPO_ROOT/data/live_runtime"
ENV_FILE="$RUNTIME_ROOT/live.env"
PY="$REPO_ROOT/.venv/bin/python"

if [[ ! -x "$PY" ]]; then
  echo "Codespaces runtime is not prepared. Run scripts/prepare_live_dashboard_codespaces.sh first." >&2
  exit 1
fi

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

MATCH_DATE="${LIVE_CONTEXT_MATCH_DATE:-$(date +%F)}"
DEFAULT_DATA_DIR="$RUNTIME_ROOT/context_source/processed/$MATCH_DATE/t20i"
DATA_DIR="${T20_CHASE_DATA_DIR:-$DEFAULT_DATA_DIR}"
OUTPUT_DIR="${T20_CHASE_RESEARCH_DIR:-$RUNTIME_ROOT/t20_chase_research/$MATCH_DATE}"

for filename in matches.parquet innings.parquet deliveries.parquet dataset_manifest.json; do
  if [[ ! -f "$DATA_DIR/$filename" ]]; then
    echo "Required normalized T20 file missing: $DATA_DIR/$filename" >&2
    echo "Re-run scripts/prepare_live_dashboard_codespaces.sh for $MATCH_DATE if needed." >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR"

# Bound native and joblib/OpenMP worker counts. The previous unrestricted profile
# could be killed by the Codespaces VM while ExtraTrees/XGBoost were training.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-2}"

echo "=== T20 SECOND-INNINGS RESEARCH ==="
echo "Normalized data: /workspaces/Cricket-Score-Prediction-By-Using-Machine-Learning/data/live_runtime/context_source/processed/$MATCH_DATE/t20i"
echo "Output:          $OUTPUT_DIR"
echo "Final holdout:   LOCKED (not exposed by this runner)"
echo "Revised targets: EXCLUDED from the production-candidate research contract"
echo "Model artifact:  NOT SAVED during this selection run (avoids multi-GB disk use)"
echo "Resource profile: CODESPACE (2-worker cap, reduced tree memory)"
echo

"$PY" "$REPO_ROOT/scripts/train_t20_chase.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --resource-profile codespace \
  --no-save-model

echo
"$PY" - "$OUTPUT_DIR/evaluation.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))

print("=== T20 CHASE RESEARCH SUMMARY ===")
print(f"feature matches: {report.get('feature_matches')}")
print(f"feature rows:    {report.get('feature_rows')}")
print(f"model version:   {report.get('selection_model_version')}")
print(f"model saved:     {report.get('selection_model_saved')}")
print(f"resource profile:{report.get('resource_profile')}")
print("final holdout:   LOCKED")

for section in ("tuning", "calibration"):
    block = report.get(section) or {}
    point = block.get("point") or {}
    interval = block.get("interval_90") or {}
    print()
    print(section.upper())
    for key in ("mae", "rmse", "within_10_runs", "within_20_runs"):
        if key in point:
            print(f"  {key}: {point[key]}")
    if "coverage" in interval:
        print(f"  interval_90_coverage: {interval['coverage']}")

print()
print(f"full report: {path}")
PY

echo
echo "Research selection/calibration complete. Do not expose the final holdout until the model design is reviewed and frozen."
