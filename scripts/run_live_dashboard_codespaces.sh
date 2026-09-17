#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$REPO_ROOT/data/live_runtime"
ENV_FILE="$RUNTIME_ROOT/live.env"
PY="$REPO_ROOT/.venv/bin/python"
LOG_ROOT="$RUNTIME_ROOT/logs"
BACKEND_LOG="$LOG_ROOT/backend.log"
FRONTEND_LOG="$LOG_ROOT/frontend.log"
BACKEND_PID_FILE="$RUNTIME_ROOT/backend.pid"
FRONTEND_PID_FILE="$RUNTIME_ROOT/frontend.pid"
NEXT_BIN="$REPO_ROOT/frontend/node_modules/.bin/next"

command -v curl >/dev/null 2>&1 || { echo "curl is required." >&2; exit 1; }
command -v ss >/dev/null 2>&1 || { echo "ss is required." >&2; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "Live runtime is not prepared. Run prepare_live_dashboard_codespaces.sh first." >&2; exit 1; }
[[ -x "$PY" ]] || { echo "Python virtual environment is missing." >&2; exit 1; }
[[ -x "$NEXT_BIN" ]] || { echo "Next.js dependencies are missing. Re-run preparation." >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENV_FILE"

TODAY="$(date +%F)"
[[ "$LIVE_CONTEXT_MATCH_DATE" == "$TODAY" ]] || {
  echo "Serving contexts are for $LIVE_CONTEXT_MATCH_DATE, not $TODAY. Re-run preparation." >&2
  exit 1
}
[[ -n "${SPORTMONKS_API_TOKEN:-}" ]] || {
  echo "SPORTMONKS_API_TOKEN is not available in this Codespace." >&2
  exit 1
}

for name in T20_MODEL_PATH T20_PLAYER_CONTEXT_PATH T20_CHASE_MODEL_PATH ODI_MODEL_PATH ODI_CONTEXT_PATH TEST_MODEL_PATH TEST_CONTEXT_PATH; do
  value="${!name:-}"
  if [[ -z "$value" || ! -e "$value" ]]; then
    if [[ "$name" == "T20_CHASE_MODEL_PATH" ]]; then
      echo "T20 second-innings artifact is missing. Run: bash scripts/build_t20_chase_production_codespaces.sh" >&2
    else
      echo "Required runtime path missing: $name" >&2
    fi
    exit 1
  fi
done

mkdir -p "$LOG_ROOT"
BACKEND_PID=""
FRONTEND_PID=""

process_cwd() {
  local pid="$1"
  readlink -f "/proc/$pid/cwd" 2>/dev/null || true
}

stop_repo_pid() {
  local pid="$1"
  local label="$2"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  kill -0 "$pid" 2>/dev/null || return 0

  local cwd
  cwd="$(process_cwd "$pid")"
  if [[ "$cwd" != "$REPO_ROOT" && "$cwd" != "$REPO_ROOT"/* ]]; then
    echo "$label is using a runtime port from outside this repository (PID $pid, cwd ${cwd:-unknown})." >&2
    return 1
  fi

  echo "Stopping stale $label process (PID $pid)..."
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.25
  done
  kill -9 "$pid" 2>/dev/null || true
}

listener_pids() {
  local port="$1"
  ss -ltnp "sport = :$port" 2>/dev/null \
    | grep -oE 'pid=[0-9]+' \
    | cut -d= -f2 \
    | sort -u \
    || true
}

release_runtime_port() {
  local port="$1"
  local label="$2"
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    stop_repo_pid "$pid" "$label"
  done < <(listener_pids "$port")

  sleep 0.2
  if [[ -n "$(listener_pids "$port")" ]]; then
    echo "Port $port is still occupied; refusing to start a second $label instance." >&2
    ss -ltnp "sport = :$port" >&2 || true
    exit 1
  fi
}

cleanup() {
  [[ -n "$FRONTEND_PID" ]] && kill "$FRONTEND_PID" 2>/dev/null || true
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  [[ -f "$FRONTEND_PID_FILE" ]] && [[ "$(cat "$FRONTEND_PID_FILE" 2>/dev/null || true)" == "$FRONTEND_PID" ]] && rm -f "$FRONTEND_PID_FILE"
  [[ -f "$BACKEND_PID_FILE" ]] && [[ "$(cat "$BACKEND_PID_FILE" 2>/dev/null || true)" == "$BACKEND_PID" ]] && rm -f "$BACKEND_PID_FILE"
}
trap cleanup EXIT INT TERM

# Previous interrupted SSH sessions can leave a Next.js or FastAPI listener alive.
# Reclaim only listeners whose working directory belongs to this repository.
release_runtime_port 3000 "Next.js"
release_runtime_port 8000 "FastAPI"

: >"$BACKEND_LOG"
: >"$FRONTEND_LOG"
export API_PROXY_TARGET="http://127.0.0.1:8000"
export NEXT_PUBLIC_API_URL=""

echo "=== Cricket Intelligence · Codespaces Live Runtime ==="
echo "Starting FastAPI..."
(
  cd "$REPO_ROOT"
  exec "$PY" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
) >"$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!
printf '%s\n' "$BACKEND_PID" >"$BACKEND_PID_FILE"

for _ in $(seq 1 120); do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "FastAPI exited during startup. Last backend log lines:" >&2
    tail -40 "$BACKEND_LOG" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/v1/runtime/readiness >"$RUNTIME_ROOT/readiness.json" 2>/dev/null; then
    break
  fi
  sleep 2
done
curl -fsS http://127.0.0.1:8000/v1/runtime/readiness >"$RUNTIME_ROOT/readiness.json" || {
  echo "FastAPI did not become ready. Last backend log lines:" >&2
  tail -40 "$BACKEND_LOG" >&2
  exit 1
}

"$PY" - "$RUNTIME_ROOT/readiness.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
if not payload.get("all_formats_ready"):
    raise SystemExit(f"One or more first-innings model runtimes are not ready: {payload}")
print("T20/ODI/Test first-innings runtime: ready")
PY

curl -fsS http://127.0.0.1:8000/v1/live-prediction/status >"$RUNTIME_ROOT/provider.json"
"$PY" - "$RUNTIME_ROOT/provider.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
if not payload.get("configured"):
    raise SystemExit(f"Live provider is not configured: {payload}")
if not payload.get("t20_second_innings_model_configured"):
    raise SystemExit(f"T20 second-innings runtime is not configured: {payload}")
print("Live provider: configured")
print("T20 second-innings runtime: ready")
PY

if ! curl -fsS http://127.0.0.1:8000/v1/live-prediction/matches >"$RUNTIME_ROOT/live_matches.json"; then
  echo "The live provider token is configured, but a real live-feed request failed." >&2
  echo "Check the provider subscription/permissions and backend log." >&2
  tail -40 "$BACKEND_LOG" >&2
  exit 1
fi
"$PY" - "$RUNTIME_ROOT/live_matches.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
if not isinstance(payload.get("matches"), list):
    raise SystemExit(f"Unexpected live matches payload: {payload}")
print(f"Live provider request: success ({payload.get('count', len(payload['matches']))} supported live matches)")
PY

echo "Starting Next.js dashboard..."
(
  cd "$REPO_ROOT/frontend"
  exec "$NEXT_BIN" dev --hostname 0.0.0.0 --port 3000
) >"$FRONTEND_LOG" 2>&1 &
FRONTEND_PID=$!
printf '%s\n' "$FRONTEND_PID" >"$FRONTEND_PID_FILE"

for _ in $(seq 1 90); do
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "Next.js exited during startup. Last frontend log lines:" >&2
    tail -40 "$FRONTEND_LOG" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:3000/live >/dev/null 2>&1 && \
     curl -fsS http://127.0.0.1:3000/v1/live-prediction/status >"$RUNTIME_ROOT/proxy-provider.json" 2>/dev/null; then
    break
  fi
  sleep 2
done

curl -fsS http://127.0.0.1:3000/live >/dev/null || {
  echo "Next.js dashboard did not become ready. Last frontend log lines:" >&2
  tail -40 "$FRONTEND_LOG" >&2
  exit 1
}
kill -0 "$FRONTEND_PID" 2>/dev/null || {
  echo "Next.js exited after readiness. Last frontend log lines:" >&2
  tail -40 "$FRONTEND_LOG" >&2
  exit 1
}

echo
echo "Codespaces forwarding trigger:"
echo "http://localhost:3000/predict"
echo "http://localhost:8000/v1/live-prediction/matches"

DASHBOARD_BASE=""
API_BASE=""
if [[ -n "${CODESPACE_NAME:-}" ]] && command -v gh >/dev/null 2>&1; then
  for _ in $(seq 1 20); do
    DASHBOARD_BASE="$(gh codespace ports -c "$CODESPACE_NAME" --json sourcePort,browseUrl --jq '.[] | select(.sourcePort == 3000) | .browseUrl' 2>/dev/null | head -n1 || true)"
    API_BASE="$(gh codespace ports -c "$CODESPACE_NAME" --json sourcePort,browseUrl --jq '.[] | select(.sourcePort == 8000) | .browseUrl' 2>/dev/null | head -n1 || true)"
    [[ -n "$DASHBOARD_BASE" ]] && break
    sleep 1
  done
fi

FORWARDING_NOTE=""
if [[ -n "$DASHBOARD_BASE" ]]; then
  DASHBOARD_URL="${DASHBOARD_BASE%/}/predict"
else
  DASHBOARD_URL="http://localhost:3000/predict"
  FORWARDING_NOTE="Port 3000 was not registered yet. Use local port forwarding and open /predict."
fi

if [[ -n "$API_BASE" ]]; then
  API_URL="${API_BASE%/}/v1/live-prediction/matches"
else
  API_URL="http://localhost:8000/v1/live-prediction/matches"
fi

echo
echo "=== LIVE PREDICTION DASHBOARD READY ==="
echo "Dashboard: $DASHBOARD_URL"
echo "API:       $API_URL"
[[ -n "$FORWARDING_NOTE" ]] && echo "Forwarding: $FORWARDING_NOTE"
echo "Backend PID: $BACKEND_PID"
echo "Frontend PID: $FRONTEND_PID"
echo "Logs: $LOG_ROOT"
echo "Keep this terminal running. Press Ctrl+C to stop both services."

wait "$FRONTEND_PID"
