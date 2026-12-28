#!/usr/bin/env bash
# First-run setup + fast dev launcher for RoBac-Dataset (FastAPI + RAG + React + optional local llama).
# Usage:
#   ./start.sh              # First run: full setup; next runs: quick sanity check + start servers
#   ./start.sh --setup      # Force re-checking dependencies, index, and local model download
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

# Load optional launcher vars from .env without overriding already-exported shell vars
load_env() {
  [[ -f .env ]] || return 0
  while IFS='=' read -r k v || [[ -n "${k:-}" ]]; do
    k="${k//$'\r'/}"
    v="${v//$'\r'/}"
    [[ -z "$k" || "$k" == \#* ]] && continue
    k="${k//[[:space:]]/}"
    v="${v#\"}" ; v="${v%\"}"
    v="${v#\'}" ; v="${v%\'}"
    if [[ "$k" =~ ^(ROBAC_|LLM_|LLAMA_|BACKEND_PORT|FRONTEND_PORT) && -z "${!k:-}" ]]; then
      export "$k=$v"
    fi
  done < .env
}

load_env

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
INDEX_FILE="${ROBAC_INDEX_PATH:-data/index/robac_index.sqlite}"
SETUP_MARKER=".venv/.robac_ready"

LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_HF_REPO="${LLAMA_HF_REPO:-unsloth/gemma-4-E2B-it-GGUF:Q4_K_M}"
LLAMA_CTX="${LLAMA_CTX:-8192}"
LLAMA_USE_MTP="${LLAMA_USE_MTP:-0}"
LLAMA_REASONING="${LLAMA_REASONING:-on}"
LLAMA_REASONING_BUDGET="${LLAMA_REASONING_BUDGET:-256}"

log() { printf '[start] %s\n' "$*"; }

wants_local_llm() {
  [[ "${LLM_BASE_URL:-}" =~ ^http://(127\.0\.0\.1|localhost): ]]
}

llama_model_cached() {
  command -v llama >/dev/null 2>&1 || return 0
  local repo_base="${LLAMA_HF_REPO%%:*}"
  local repo_key="${repo_base//\//_}"
  local cache_out
  cache_out="$(llama serve --cache-list 2>/dev/null || true)"
  grep -qiE "${repo_base}|${repo_key}" <<< "$cache_out"
}

download_local_model() {
  if ! command -v llama >/dev/null 2>&1; then
    return 0
  fi
  local dl_args=(-hf "$LLAMA_HF_REPO" --no-mmproj)
  if [[ "$LLAMA_USE_MTP" == "1" ]]; then
    dl_args+=(--mtp)
  fi
  log "Downloading / verifying local model (${LLAMA_HF_REPO})..."
  llama download "${dl_args[@]}"
}

is_ready() {
  [[ -f "$SETUP_MARKER" ]] \
    && [[ -x .venv/bin/uvicorn ]] \
    && [[ -s "$INDEX_FILE" ]] \
    && [[ -x frontend/node_modules/.bin/vite ]] \
    && { ! wants_local_llm || llama_model_cached; }
}

if (( FORCE_SETUP == 0 )) && is_ready; then
  log "Environment ready — skipping setup."
else
  log "Running setup..."

  # 1. .env (never overwrite existing .env)
  if [[ ! -f .env && -f .env.example ]]; then
    cp .env.example .env
    load_env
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

  # 5. Local LLM model cache (when LLM_BASE_URL points to localhost)
  if wants_local_llm; then
    if command -v llama >/dev/null 2>&1; then
      if (( FORCE_SETUP == 1 )) || ! llama_model_cached; then
        download_local_model
      fi
    elif ! command -v llama-server >/dev/null 2>&1; then
      log "Warning: LLM_BASE_URL is local but neither 'llama' nor 'llama-server' is in PATH."
    fi
  fi

  touch "$SETUP_MARKER"
  log "Setup complete."
fi

if (( SETUP_ONLY == 1 )); then
  exit 0
fi

# 6. Verify ports are free (IPv4 + IPv6)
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

check_http_ok() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -sf --max-time 1 "$url" >/dev/null 2>&1
  else
    .venv/bin/python -c "import urllib.request; urllib.request.urlopen('${url}', timeout=1)" >/dev/null 2>&1
  fi
}

wait_for_http() {
  local pid="$1"
  local url="$2"
  local label="$3"
  local max_ticks="${4:-200}" # ticks * 0.3s
  local i=0

  while (( i < max_ticks )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if check_http_ok "$url"; then
      return 0
    fi
    sleep 0.3
    i=$((i + 1))
  done

  echo "Error: ${label} did not respond at ${url} in time." >&2
  return 1
}

wait_for_llama_loaded() {
  local pid="$1"
  local port="$2"
  local max_ticks="${3:-400}"
  local i=0

  while (( i < max_ticks )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if .venv/bin/python -c "
import json, sys, urllib.request
try:
    with urllib.request.urlopen('http://127.0.0.1:${port}/v1/models', timeout=1) as r:
        data = json.loads(r.read().decode()).get('data', [])
    if not data:
        sys.exit(1)
    # Router mode exposes status.value == 'loaded'; legacy llama-server has no status field
    if any(not isinstance(m.get('status'), dict) or m['status'].get('value') == 'loaded' for m in data):
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
    i=$((i + 1))
  done
  return 1
}

check_port_free "$BACKEND_PORT" "FastAPI / uvicorn"
check_port_free "$FRONTEND_PORT" "Vite frontend"

# 7. Launch services with complete cleanup trap (frees 100% RAM, stops llama service, zero orphans)
PIDS=()
STARTED_LLAMA_SERVICE=0

cleanup() {
  local exit_code=$?
  trap - EXIT INT
  trap '' TERM

  if [[ ${#PIDS[@]} -gt 0 || "$STARTED_LLAMA_SERVICE" == "1" ]]; then
    echo ""
    log "Shutting down all services and freeing memory..."

    if [[ "$STARTED_LLAMA_SERVICE" == "1" ]] && command -v llama >/dev/null 2>&1; then
      llama service stop >/dev/null 2>&1 || true
    fi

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

    for pid in "${PIDS[@]}"; do
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    log "All services stopped."
  fi
  exit "$exit_code"
}

trap cleanup EXIT INT TERM

start_llama_attempt() {
  local use_mtp="$1"
  local llama_cmd=()
  if command -v llama >/dev/null 2>&1; then
    llama_cmd=(llama serve)
    STARTED_LLAMA_SERVICE=1
  elif command -v llama-server >/dev/null 2>&1; then
    llama_cmd=(llama-server)
  else
    return 127
  fi

  local llama_args=(
    -hf "$LLAMA_HF_REPO"
    --no-mmproj
    --port "$LLAMA_PORT"
    -ngl 99
    -np 1
    -c "$LLAMA_CTX"
    -ctk q8_0 -ctv q8_0
    -fa on
    --reasoning "$LLAMA_REASONING"
  )
  if [[ "$LLAMA_REASONING" != "off" ]]; then
    llama_args+=(
      --reasoning-format deepseek
      --reasoning-budget "$LLAMA_REASONING_BUDGET"
      --reasoning-budget-message "Trec direct la răspunsul final scurt în română."
      --no-reasoning-preserve
    )
  fi
  if [[ "$use_mtp" == "1" ]]; then
    llama_args+=(--spec-type draft-mtp --spec-draft-n-max 2)
  fi

  log "Starting local ${llama_cmd[*]} (${LLAMA_HF_REPO}, ctx=${LLAMA_CTX}, reasoning=${LLAMA_REASONING}, budget=${LLAMA_REASONING_BUDGET}, mtp=${use_mtp}) on port ${LLAMA_PORT}..."
  "${llama_cmd[@]}" "${llama_args[@]}" &
  LLAMA_PID=$!
  PIDS+=("$LLAMA_PID")

  if wait_for_llama_loaded "$LLAMA_PID" "$LLAMA_PORT" 400; then
    return 0
  fi
  kill -TERM "$LLAMA_PID" 2>/dev/null || true
  wait "$LLAMA_PID" 2>/dev/null || true
  if [[ "$STARTED_LLAMA_SERVICE" == "1" ]] && command -v llama >/dev/null 2>&1; then
    llama service stop >/dev/null 2>&1 || true
  fi
  return 1
}

# Optional: manage & auto-start local LLM server when LLM_BASE_URL points to localhost/127.0.0.1
if wants_local_llm; then
  LLAMA_HEALTH="http://127.0.0.1:${LLAMA_PORT}/health"
  if check_http_ok "$LLAMA_HEALTH"; then
    log "Local LLM server already running on port ${LLAMA_PORT} — reusing it."
  elif command -v llama >/dev/null 2>&1 || command -v llama-server >/dev/null 2>&1; then
    if start_llama_attempt "$LLAMA_USE_MTP"; then
      log "Local LLM model loaded and ready on http://127.0.0.1:${LLAMA_PORT}"
    else
      log "Local LLM failed to start — attempting automatic repair..."
      if [[ "$LLAMA_USE_MTP" == "1" ]]; then
        log "Retrying without MTP speculative decoding..."
        if start_llama_attempt 0; then
          log "Local LLM ready (without MTP) on http://127.0.0.1:${LLAMA_PORT}"
        else
          log "Re-downloading model cache and retrying..."
          download_local_model || true
          start_llama_attempt 0 || log "Warning: Local LLM could not be started; /ask will fall back to offline retrieval."
        fi
      else
        log "Re-downloading model cache and retrying..."
        download_local_model || true
        start_llama_attempt 0 || log "Warning: Local LLM could not be started; /ask will fall back to offline retrieval."
      fi
    fi
  else
    log "Warning: LLM_BASE_URL is set to local (${LLM_BASE_URL}) but neither 'llama' nor 'llama-server' was found in PATH; /ask will fall back to offline retrieval."
  fi
fi

log "Starting FastAPI backend at http://127.0.0.1:${BACKEND_PORT}..."
.venv/bin/uvicorn src.api.main:app --reload --host 127.0.0.1 --port "$BACKEND_PORT" &
BACKEND_PID=$!
PIDS+=("$BACKEND_PID")

log "Waiting for backend /health to be ready..."
if ! wait_for_http "$BACKEND_PID" "http://127.0.0.1:${BACKEND_PORT}/health" "FastAPI backend" 200; then
  echo "Error: FastAPI backend failed to start." >&2
  exit 1
fi
log "Backend ready (Swagger: http://127.0.0.1:${BACKEND_PORT}/docs)"

log "Starting React frontend at http://localhost:${FRONTEND_PORT}..."
npm --prefix frontend run dev -- --port "$FRONTEND_PORT" &
FRONTEND_PID=$!
PIDS+=("$FRONTEND_PID")

log "All services ready. Press Ctrl+C to stop."

# Wait specifically on FastAPI & Vite so a llama wrapper exit doesn't tear down the whole app
if (( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )); then
  wait -n "$BACKEND_PID" "$FRONTEND_PID" || true
else
  while kill -0 "$BACKEND_PID" 2>/dev/null && kill -0 "$FRONTEND_PID" 2>/dev/null; do
    sleep 1
  done
fi
