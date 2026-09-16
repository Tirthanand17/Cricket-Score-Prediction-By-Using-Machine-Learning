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
MARKER="$OUTPUT_DIR/FINAL_HOLDOUT_EXPOSED"

for filename in matches.parquet innings.parquet deliveries.parquet dataset_manifest.json; do
  [[ -f "$DATA_DIR/$filename" ]] || {
    echo "Required normalized T20 file missing: $DATA_DIR/$filename" >&2
    exit 1
  }
done

if [[ -f "$MARKER" && "${ALLOW_T20_CHASE_HOLDOUT_RERUN:-0}" != "1" ]]; then
  echo "Final T20 chase holdout has already been exposed: $MARKER" >&2
  echo "Refusing to rerun. This protects the one-time test contract." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

cat <<EOF
=== T20 CHASE FINAL HOLDOUT ===
Normalized data: $DATA_DIR
Output:          $OUTPUT_DIR
Resource profile: codespace
Revised targets: EXCLUDED
Model artifact:  NOT SAVED in this evaluation pass
WARNING: this exposes the previously untouched chronological final holdout.
EOF

"$PY" "$REPO_ROOT/scripts/train_t20_chase.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --resource-profile codespace \
  --no-save-model \
  --final-test

{
  echo "exposed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
} > "$MARKER"

"$PY" "$REPO_ROOT/scripts/report_t20_chase_research.py" \
  "$OUTPUT_DIR/evaluation.json"

echo
echo "Final holdout evaluation complete. Do not tune this candidate against these test results."
