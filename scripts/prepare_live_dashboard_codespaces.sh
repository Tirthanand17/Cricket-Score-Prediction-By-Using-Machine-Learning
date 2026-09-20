#!/usr/bin/env bash
set -euo pipefail

MATCH_DATE="${1:-$(date +%F)}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$REPO_ROOT/data/live_runtime"
RAW_ROOT="$RUNTIME_ROOT/context_source/raw"
PROCESSED_ROOT="$RUNTIME_ROOT/context_source/processed/$MATCH_DATE"
CONTEXT_ROOT="$RUNTIME_ROOT/contexts"
VENV="$REPO_ROOT/.venv"
PY="$VENV/bin/python"
MODEL_PATHS="$RUNTIME_ROOT/model_paths.json"
ENV_FILE="$RUNTIME_ROOT/live.env"
T20_CHASE_MODEL_PATH="$RUNTIME_ROOT/t20_chase_production/t20_chase_model.joblib"

require() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }
}

for cmd in python3 node npm gh; do require "$cmd"; done
gh auth status --hostname github.com >/dev/null
mkdir -p "$RUNTIME_ROOT" "$RAW_ROOT" "$PROCESSED_ROOT" "$CONTEXT_ROOT"

if [[ ! -f "$MODEL_PATHS" ]]; then
  FREE_KB="$(df -Pk "$REPO_ROOT" | awk 'NR==2 {print $4}')"
  if [[ "$FREE_KB" -lt 12582912 ]]; then
    echo "At least 12 GiB free workspace storage is required for first-time model provisioning." >&2
    df -h "$REPO_ROOT"
    exit 1
  fi
fi

echo "=== Cricket Intelligence · Codespaces Preparation ==="
echo "Match date: $MATCH_DATE"
echo "Repository: $REPO_ROOT"

if [[ ! -x "$PY" ]]; then
  python3 -m venv "$VENV"
fi
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -e "$REPO_ROOT[api,dev]"
(
  cd "$REPO_ROOT/frontend"
  npm install --no-audit --no-fund
)

"$PY" "$REPO_ROOT/scripts/prepare_codespaces_artifacts.py" --runtime-root "$RUNTIME_ROOT"

readarray -t MODEL_EXPORTS < <("$PY" - "$MODEL_PATHS" <<'PY'
import json, pathlib, shlex, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
for name, key in (("T20_MODEL_PATH", "t20"), ("ODI_MODEL_PATH", "odi"), ("TEST_MODEL_PATH", "test")):
    value = payload[key]["model_path"]
    print(f"export {name}={shlex.quote(value)}")
PY
)
for line in "${MODEL_EXPORTS[@]}"; do eval "$line"; done

build_dataset() {
  local dataset="$1"
  shift
  local processed="$PROCESSED_ROOT/$dataset"
  if [[ "${REUSE_NORMALIZED_SOURCES:-0}" == "1" \
    && -f "$processed/matches.parquet" \
    && -f "$processed/innings.parquet" \
    && -f "$processed/deliveries.parquet" \
    && -f "$processed/dataset_manifest.json" ]]; then
    echo "Reusing normalized $dataset source: $processed" >&2
    printf '%s\n' "$processed"
    return
  fi

  rm -rf "$processed"
  local snapshot_id="live-$(date -u +%Y%m%dT%H%M%SZ)-$dataset"
  local snapshot_dir="$RAW_ROOT/$dataset/$snapshot_id"
  local extracted="$snapshot_dir/extracted"

  if ! "$PY" "$REPO_ROOT/scripts/download_cricsheet.py" \
    --dataset "$dataset" \
    --output-root "$RAW_ROOT" \
    --snapshot-id "$snapshot_id" \
    --extract >&2; then
    echo "Cricsheet download/extraction failed; removing partial snapshot: $snapshot_dir" >&2
    rm -rf "$snapshot_dir"
    return 1
  fi

  if ! "$PY" "$REPO_ROOT/scripts/build_dataset.py" \
    --extracted-dir "$extracted" \
    --output-dir "$processed" \
    --match-types "$@" >&2; then
    echo "Dataset normalization failed; removing partial normalized data: $processed" >&2
    rm -rf "$processed"
    if [[ "${KEEP_FAILED_RAW_SNAPSHOT:-0}" != "1" ]]; then
      echo "Removing failed raw snapshot: $snapshot_dir" >&2
      rm -rf "$snapshot_dir"
    fi
    return 1
  fi

  if [[ "${KEEP_RAW_EXTRACTED:-0}" != "1" ]]; then
    echo "Cleaning extracted raw files after successful normalization: $extracted" >&2
    rm -rf "$extracted"
  fi

  printf '%s\n' "$processed"
}

T20_DATA="$(build_dataset t20i T20 IT20)"
ODI_DATA="$(build_dataset odi ODI)"
TEST_DATA="$(build_dataset test Test)"

"$PY" "$REPO_ROOT/scripts/prepare_live_match_contexts.py" \
  --match-date "$MATCH_DATE" \
  --formats T20 ODI TEST \
  --output-root "$CONTEXT_ROOT" \
  --t20-data-dir "$T20_DATA" \
  --odi-data-dir "$ODI_DATA" \
  --test-data-dir "$TEST_DATA"

DATE_ROOT="$CONTEXT_ROOT/$MATCH_DATE"
export T20_PLAYER_CONTEXT_PATH="$DATE_ROOT/t20_player_context.joblib"
export ODI_CONTEXT_PATH="$DATE_ROOT/odi_context.joblib"
export TEST_CONTEXT_PATH="$DATE_ROOT/test_context.joblib"
export T20_CHASE_MODEL_PATH
export LIVE_CONTEXT_MATCH_DATE="$MATCH_DATE"
export LIVE_EVALUATION_DB_PATH="$RUNTIME_ROOT/live_evaluation.sqlite3"
export API_PROXY_TARGET="http://127.0.0.1:8000"
export NEXT_PUBLIC_API_URL=""

for path in \
  "$T20_MODEL_PATH" "$ODI_MODEL_PATH" "$TEST_MODEL_PATH" \
  "$T20_PLAYER_CONTEXT_PATH" "$ODI_CONTEXT_PATH" "$TEST_CONTEXT_PATH"; do
  [[ -e "$path" ]] || { echo "Required runtime path missing: $path" >&2; exit 1; }
done

"$PY" - "$ENV_FILE" <<'PY'
import os, pathlib, shlex, sys
keys = [
    "LIVE_CONTEXT_MATCH_DATE", "T20_MODEL_PATH", "T20_PLAYER_CONTEXT_PATH",
    "T20_CHASE_MODEL_PATH", "ODI_MODEL_PATH", "ODI_CONTEXT_PATH",
    "TEST_MODEL_PATH", "TEST_CONTEXT_PATH", "LIVE_EVALUATION_DB_PATH",
    "API_PROXY_TARGET", "NEXT_PUBLIC_API_URL",
]
path = pathlib.Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as handle:
    handle.write("# Generated by scripts/prepare_live_dashboard_codespaces.sh\n")
    for key in keys:
        handle.write(f"export {key}={shlex.quote(os.environ[key])}\n")
PY

echo
echo "=== CODESPACES PREPARATION COMPLETE ==="
echo "Frozen first-innings models were verified from release production-artifacts-2026-09-14-v1."
echo "Serving contexts contain only history strictly before $MATCH_DATE."
if [[ -f "$T20_CHASE_MODEL_PATH" ]]; then
  echo "T20 second-innings artifact: ready"
else
  echo "T20 second-innings artifact: not built yet"
  echo "Build it with: bash scripts/build_t20_chase_production_codespaces.sh"
fi
echo "Environment: $ENV_FILE"
echo "Next: bash scripts/run_live_dashboard_codespaces.sh"
