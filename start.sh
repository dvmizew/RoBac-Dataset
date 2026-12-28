#!/usr/bin/env bash
# First-run setup + fast dev launcher for RoBac-Dataset (FastAPI + RAG + React).
# Usage:
#   ./start.sh              # First run: full setup; next runs: quick sanity check + start servers
#   ./start.sh --setup      # Force re-checking dependencies and rebuilding the index
#   ./start.sh --setup-only # Run setup/sanity check without starting servers
set -Eeuo pipefail

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  echo "Run ./start.sh directly; do not source it." >&2
  return 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

FORCE_SETUP=0
SETUP_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --setup) FORCE_SETUP=1 ;;
    --setup-only) SETUP_ONLY=1 ;;
    *)
      echo "Unknown option: $arg (supported: --setup, --setup-only)" >&2
      exit 1
      ;;
  esac
done

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
INDEX_FILE="${ROBAC_INDEX_PATH:-data/index/robac_index.sqlite}"
SETUP_MARKER=".venv/.robac_ready"

log() { printf '[start] %s\n' "$*"; }

is_ready() {
  [[ -f "$SETUP_MARKER" ]] \
    && [[ -x .venv/bin/uvicorn ]] \
    && [[ -s "$INDEX_FILE" ]] \
    && [[ -x frontend/node_modules/.bin/vite ]]
}

if (( FORCE_SETUP == 0 )) && is_ready; then
  log "Environment ready — skipping setup."
else
  log "Running setup..."

  # 1. .env (never overwrite existing .env)
  if [[ ! -f .env && -f .env.example ]]; then
    cp .env.example .env
    log "Created .env from .env.example."
  fi

  # 2. Python virtual environment + dependencies
  if [[ ! -x .venv/bin/python ]]; then
    log "Creating .venv..."
    if command -v uv >/dev/null 2>&1; then
      uv venv .venv
    else
      python3 -m venv .venv
    fi
  fi

  if (( FORCE_SETUP == 1 )) || ! .venv/bin/python -c "import fastapi, uvicorn, dotenv, pydantic, sklearn, src.api.main" >/dev/null 2>&1; then
    log "Installing Python dependencies..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python .venv/bin/python -e .
    else
      .venv/bin/pip install -q -e .
    fi
  fi

  # 3. Local SQLite vector index
  if (( FORCE_SETUP == 1 )) || [[ ! -s "$INDEX_FILE" ]]; then
    DATA_FILE="${ROBAC_DATA_PATH:-}"
    if [[ -z "$DATA_FILE" ]]; then
      if [[ -f data/robac_full.jsonl ]]; then
        DATA_FILE="data/robac_full.jsonl"
      else
        DATA_FILE="data/sample.jsonl"
      fi
    fi
    log "Building local vector index from ${DATA_FILE}..."
    .venv/bin/python -m src.rag.build_index --data "$DATA_FILE" --output "$INDEX_FILE"
  fi

  # 4. Frontend dependencies
  if (( FORCE_SETUP == 1 )) || [[ ! -x frontend/node_modules/.bin/vite ]]; then
    log "Installing frontend dependencies..."
    if [[ -f frontend/package-lock.json ]]; then
      npm --prefix frontend ci
    else
      npm --prefix frontend install
    fi
  fi

  touch "$SETUP_MARKER"
  log "Setup complete."
fi

if (( SETUP_ONLY == 1 )); then
  exit 0
fi

# 5. Verify ports are free (IPv4 + IPv6)
check_port_free() {
  local port="$1"
  local label="$2"
  if command -v ss >/dev/null 2>&1; then
    if ss -H -ltn "sport = :${port}" | grep -q .; then
      echo "Error: Port ${port} (${label}) is already in use:" >&2
      ss -ltnp "sport = :${port}" >&2 || true
      return 1
    fi
  elif command -v lsof >/dev/null 2>&1; then
    if lsof -nP -iTCP:"${port}" -sTCP:LISTEN -t >/dev/null 2>&1; then
      echo "Error: Port ${port} (${label}) is already in use:" >&2
      lsof -nP -iTCP:"${port}" -sTCP:LISTEN >&2 || true
      return 1
    fi
  fi
}

check_port_free "$BACKEND_PORT" "FastAPI / uvicorn"
check_port_free "$FRONTEND_PORT" "Vite frontend"

# 6. Launch both servers with clean shutdown trap (no orphan processes)
PIDS=()

cleanup() {
  local exit_code=$?
  trap - EXIT INT
  trap '' TERM

  if [[ ${#PIDS[@]} -gt 0 ]]; then
    echo ""
    log "Shutting down backend and frontend..."
    local pgid
    pgid="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ' || true)"
    if [[ "$pgid" == "$$" ]]; then
      kill -TERM -- -$$ 2>/dev/null || true
    else
      for pid in "${PIDS[@]}"; do
        pkill -TERM -P "$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
      done
    fi

    for _ in {1..20}; do
      local alive=0
      for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && alive=1
      done
      (( alive == 0 )) && break
      sleep 0.1
    done

    if [[ "$pgid" == "$$" ]]; then
      kill -KILL -- -$$ 2>/dev/null || true
    else
      for pid in "${PIDS[@]}"; do
        pkill -KILL -P "$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
      done
    fi
    wait 2>/dev/null || true
  fi
  exit "$exit_code"
}

trap cleanup EXIT INT TERM

wait_for_backend() {
  local pid="$1"
  local url="http://127.0.0.1:${BACKEND_PORT}/health"
  local max_ticks=200 # 200 * 0.3s = 60s max
  local i=0

  while (( i < max_ticks )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Error: FastAPI backend exited before becoming ready." >&2
      return 1
    fi
    if command -v curl >/dev/null 2>&1; then
      if curl -sf --max-time 1 "$url" >/dev/null 2>&1; then
        return 0
      fi
    else
      if .venv/bin/python -c "import urllib.request; urllib.request.urlopen('${url}', timeout=1)" >/dev/null 2>&1; then
        return 0
      fi
    fi
    sleep 0.3
    i=$((i + 1))
  done

  echo "Error: FastAPI backend did not respond at ${url} within 60s." >&2
  return 1
}

log "Starting FastAPI backend at http://127.0.0.1:${BACKEND_PORT}..."
.venv/bin/uvicorn src.api.main:app --reload --host 127.0.0.1 --port "$BACKEND_PORT" &
BACKEND_PID=$!
PIDS+=("$BACKEND_PID")

log "Waiting for backend /health to be ready..."
wait_for_backend "$BACKEND_PID"
log "Backend ready (Swagger: http://127.0.0.1:${BACKEND_PORT}/docs)"

log "Starting React frontend at http://localhost:${FRONTEND_PORT}..."
npm --prefix frontend run dev -- --port "$FRONTEND_PORT" &
PIDS+=($!)

log "All services ready. Press Ctrl+C to stop."

if (( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3) )); then
  wait -n || true
else
  wait || true
fi
