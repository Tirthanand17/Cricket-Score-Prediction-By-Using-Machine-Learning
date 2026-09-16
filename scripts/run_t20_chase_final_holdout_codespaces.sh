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
DATA_DIR="${T20_CHASE_DATA_DIR:-$RUNTIME_ROOT/context_source/processed/$MATCH_DATE/t20i}"
OUTPUT_DIR="${T20_CHASE_FINAL_DIR:-$RUNTIME_ROOT/t20_chase_final_holdout/$MATCH_DATE}"
SELECTION_REPORT="${T20_CHASE_SELECTION_REPORT:-$RUNTIME_ROOT/t20_chase_research/$MATCH_DATE/evaluation.json}"
MARKER="$OUTPUT_DIR/FINAL_HOLDOUT_EXPOSED"
EVALUATION="$OUTPUT_DIR/evaluation.json"

for filename in matches.parquet innings.parquet deliveries.parquet dataset_manifest.json; do
  [[ -f "$DATA_DIR/$filename" ]] || {
    echo "Required normalized T20 file missing: $DATA_DIR/$filename" >&2
    exit 1
  }
done

if [[ ! -f "$SELECTION_REPORT" ]]; then
  echo "Frozen T20 selection report missing: $SELECTION_REPORT" >&2
  echo "Run scripts/run_t20_chase_research_codespaces.sh first." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

if [[ ! -f "$MARKER" && -f "$EVALUATION" ]]; then
  if "$PY" - "$EVALUATION" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raise SystemExit(0 if report.get("final_test_exposed") and report.get("test") else 1)
PY
  then
    {
      echo "exposed_at_utc=recovered-existing-completed-evaluation"
      echo "git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
    } > "$MARKER"
    echo "Recovered a completed final-holdout evaluation from an interrupted shell."
    "$PY" "$REPO_ROOT/scripts/report_t20_chase_research.py" "$EVALUATION"
    exit 0
  fi
fi

if [[ -f "$MARKER" && "${ALLOW_T20_CHASE_HOLDOUT_RERUN:-0}" != "1" ]]; then
  echo "Final T20 chase holdout has already been exposed: $MARKER" >&2
  echo "Refusing to rerun. This protects the one-time test contract." >&2
  exit 1
fi

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

cat <<EOF
=== T20 CHASE FINAL HOLDOUT ===
Normalized data:  $DATA_DIR
Frozen selection: $SELECTION_REPORT
Output:           $OUTPUT_DIR
Resource profile: codespace
Revised targets:  EXCLUDED
Model artifact:   NOT SAVED in this evaluation pass
Execution mode:   ONE final model bundle; frozen tuning/calibration evidence reused
WARNING: successful completion exposes the previously untouched chronological final holdout.
EOF

"$PY" "$REPO_ROOT/scripts/train_t20_chase.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --resource-profile codespace \
  --no-save-model \
  --final-test \
  --frozen-selection-report "$SELECTION_REPORT"

{
  echo "exposed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
} > "$MARKER"

"$PY" "$REPO_ROOT/scripts/report_t20_chase_research.py" "$EVALUATION"

echo
echo "Final holdout evaluation complete. Do not tune this candidate against these test results."
