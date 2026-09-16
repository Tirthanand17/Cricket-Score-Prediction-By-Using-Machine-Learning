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
SELECTION_REPORT="${T20_CHASE_SELECTION_REPORT:-$RUNTIME_ROOT/t20_chase_research/$MATCH_DATE/evaluation.json}"
HOLDOUT_REPORT="${T20_CHASE_HOLDOUT_REPORT:-$RUNTIME_ROOT/t20_chase_final_holdout/$MATCH_DATE/evaluation.json}"
OUTPUT_DIR="${T20_CHASE_PRODUCTION_DIR:-$RUNTIME_ROOT/t20_chase_production}"
MODEL_PATH="$OUTPUT_DIR/t20_chase_model.joblib"

for filename in matches.parquet innings.parquet deliveries.parquet dataset_manifest.json; do
  [[ -f "$DATA_DIR/$filename" ]] || {
    echo "Required normalized T20 file missing: $DATA_DIR/$filename" >&2
    exit 1
  }
done
[[ -f "$SELECTION_REPORT" ]] || { echo "Frozen selection report missing: $SELECTION_REPORT" >&2; exit 1; }
[[ -f "$HOLDOUT_REPORT" ]] || { echo "Final holdout report missing: $HOLDOUT_REPORT" >&2; exit 1; }

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

cat <<EOF
=== T20 CHASE PRODUCTION BUILD ===
Normalized data:  $DATA_DIR
Selection report: $SELECTION_REPORT
Holdout report:   $HOLDOUT_REPORT
Output:           $OUTPUT_DIR
Resource profile: codespace
Policy:           final holdout metrics validate gates only; test labels are not fitted
EOF

"$PY" "$REPO_ROOT/scripts/build_t20_chase_production.py" \
  --data-dir "$DATA_DIR" \
  --selection-report "$SELECTION_REPORT" \
  --holdout-report "$HOLDOUT_REPORT" \
  --output-dir "$OUTPUT_DIR" \
  --resource-profile codespace

[[ -f "$MODEL_PATH" ]] || { echo "Production model was not created: $MODEL_PATH" >&2; exit 1; }

if [[ -f "$ENV_FILE" ]]; then
  "$PY" - "$ENV_FILE" "$MODEL_PATH" <<'PY'
import pathlib
import shlex
import sys

path = pathlib.Path(sys.argv[1])
model = pathlib.Path(sys.argv[2]).resolve()
lines = path.read_text(encoding="utf-8").splitlines()
lines = [line for line in lines if not line.startswith("export T20_CHASE_MODEL_PATH=")]
lines.append(f"export T20_CHASE_MODEL_PATH={shlex.quote(str(model))}")
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
fi

echo
echo "Production path: $MODEL_PATH"
echo "live.env updated with T20_CHASE_MODEL_PATH."
echo "Next: bash scripts/run_live_dashboard_codespaces.sh"
