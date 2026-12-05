#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODE="live"
OPEN_BROWSER="1"
PORT="8765"
DETERMINISTIC="0"
LLM_BASE_URL=""
LLM_MODEL=""
PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"

usage() {
  cat <<'EOF'
Usage: ./scripts/launch.sh [OPTIONS]

Launch the ClinicalPrism Desktop UI on http://127.0.0.1:<port>/ (default: live PG18 mode).

Options:
  --demo                 Launch in offline fixture mode (--mode demo) without requiring PostgreSQL 18.
  --deterministic        Default live mode turns to deterministic templates instead of local LLM.
  --llm-base-url <URL>   Override local OpenAI-compatible LLM base URL (http(s)://...).
  --llm-model <ID>       Override local LLM model ID.
  --no-open              Start the local server without automatically opening a browser tab.
  --port <PORT>          Loopback port to bind (default: 8765).
  -h, --help             Show this help message and exit.

Environment:
  PGHOST                       PostgreSQL host for live mode (default: 127.0.0.1; non-empty, no whitespace).
  PGPORT                       PostgreSQL TCP port for live mode (default: 5432; decimal 1..65535).
                               Both are forwarded to Stage 2 & Stage 5 in live mode.
  CLINICALPRISM_LLM_BASE_URL   Local OpenAI-compatible LLM endpoint (default: http://127.0.0.1:18080/v1).
  CLINICALPRISM_LLM_MODEL_ID   Model ID forwarded when --llm-model is not specified.
  CLINICALPRISM_LLM_TIMEOUT_*  Fast/thinking/health timeout overrides in seconds.
                               Use --demo for offline fixtures.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo)
      MODE="demo"
      shift
      ;;
    --deterministic)
      DETERMINISTIC="1"
      shift
      ;;
    --llm-base-url)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: --llm-base-url requires a non-empty http(s) URL argument." >&2
        exit 2
      fi
      LLM_BASE_URL="$2"
      shift 2
      ;;
    --llm-model)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: --llm-model requires a non-empty model ID argument." >&2
        exit 2
      fi
      LLM_MODEL="$2"
      shift 2
      ;;
    --no-open)
      OPEN_BROWSER="0"
      shift
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --port requires a numeric port argument." >&2
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$PORT" =~ ^[1-9][0-9]*$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
  echo "ERROR: --port must be a decimal integer between 1 and 65535 (got: $PORT)." >&2
  exit 2
fi

if [[ -n "$LLM_BASE_URL" ]] && ! [[ "$LLM_BASE_URL" =~ ^https?://[^[:space:]]+$ ]]; then
  echo "ERROR: --llm-base-url must be a valid http(s) URL without whitespace (got: $LLM_BASE_URL)." >&2
  exit 2
fi

cd "$REPO_ROOT"

if [[ "$MODE" == "live" ]]; then
  if [[ -z "$PGHOST" || "$PGHOST" =~ [[:space:]] ]]; then
    echo "ERROR: PGHOST must be a non-empty hostname without whitespace (got: ${PGHOST})." >&2
    exit 2
  fi
  if ! [[ "$PGPORT" =~ ^[1-9][0-9]*$ ]] || (( 10#$PGPORT < 1 || 10#$PGPORT > 65535 )); then
    echo "ERROR: PGPORT must be a decimal integer between 1 and 65535 (got: $PGPORT)." >&2
    exit 2
  fi
  export PGHOST PGPORT
  PG_ISREADY_BIN=""
  if command -v pg_isready >/dev/null 2>&1; then
    PG_ISREADY_BIN="$(command -v pg_isready)"
  elif [[ -x "/opt/homebrew/opt/postgresql@18/bin/pg_isready" ]]; then
    PG_ISREADY_BIN="/opt/homebrew/opt/postgresql@18/bin/pg_isready"
  elif [[ -x "/usr/local/opt/postgresql@18/bin/pg_isready" ]]; then
    PG_ISREADY_BIN="/usr/local/opt/postgresql@18/bin/pg_isready"
  fi

  PG_READY="0"
  if [[ -n "$PG_ISREADY_BIN" ]]; then
    if "$PG_ISREADY_BIN" -h "$PGHOST" -p "$PGPORT" -q; then
      PG_READY="1"
    fi
  else
    if PGHOST="$PGHOST" PGPORT="$PGPORT" uv run --offline python -c '
import os, socket, sys
host = os.environ["PGHOST"]
port = int(os.environ["PGPORT"])
try:
    with socket.create_connection((host, port), timeout=2.0):
        sys.exit(0)
except (OSError, ValueError):
    sys.exit(1)
'; then
      PG_READY="1"
    fi
  fi

  if [[ "$PG_READY" != "1" ]]; then
    echo "ERROR: PostgreSQL 18 is not reachable at ${PGHOST}:${PGPORT}." >&2
    echo "Start PostgreSQL 18 (for example: brew services start postgresql@18) and retry," >&2
    echo "or launch with offline fixtures explicitly via: ./scripts/launch.sh --demo" >&2
    exit 1
  fi
  echo "PostgreSQL 18 ready at ${PGHOST}:${PGPORT}."
  if [[ "$DETERMINISTIC" == "0" ]]; then
    PROBE_URL="${LLM_BASE_URL:-${CLINICALPRISM_LLM_BASE_URL:-http://127.0.0.1:18080/v1}}"
    if ! [[ "$PROBE_URL" =~ ^https?://[^[:space:]]+$ ]]; then
      echo "ERROR: CLINICALPRISM_LLM_BASE_URL must be a valid http(s) URL without whitespace (got: $PROBE_URL)." >&2
      exit 2
    fi
    LLM_PROBE_KEY="${CLINICALPRISM_LLM_API_KEY:-}"
    if [[ -z "$LLM_PROBE_KEY" ]] && command -v security >/dev/null 2>&1; then
      for _acct in local_gemma4 openai_compat default; do
        LLM_PROBE_KEY="$(security find-generic-password -s clinicalprism-llm -a "$_acct" -w 2>/dev/null || true)"
        if [[ -n "$LLM_PROBE_KEY" ]]; then
          break
        fi
      done
    fi
    LLM_PROBE_OK="0"
    if command -v curl >/dev/null 2>&1; then
      if [[ -n "$LLM_PROBE_KEY" ]]; then
        _esc="${LLM_PROBE_KEY//$'\r'/}"
        _esc="${_esc//$'\n'/}"
        _esc="${_esc//\\/\\\\}"
        _esc="${_esc//\"/\\\"}"
        if printf 'header = "Authorization: Bearer %s"\n' "$_esc" | curl --noproxy '*' -fsS --max-time 2 --config - "${PROBE_URL%/}/models" >/dev/null 2>&1; then
          LLM_PROBE_OK="1"
        fi
        unset _esc
      else
        if curl --noproxy '*' -fsS --max-time 2 "${PROBE_URL%/}/models" >/dev/null 2>&1; then
          LLM_PROBE_OK="1"
        fi
      fi
    fi
    unset LLM_PROBE_KEY
    if [[ "$LLM_PROBE_OK" == "1" ]]; then
      echo "Local LLM endpoint ready at ${PROBE_URL%/}."
    else
      echo "Notice: Local LLM endpoint not reachable at ${PROBE_URL%/}/models (continuing launch; switch to Deterministic in Inspector or start the local model server)."
    fi
  else
    echo "Live mode defaulting to deterministic execution (--deterministic)."
  fi
else
  echo "Starting ClinicalPrism in explicit offline fixture mode (--demo)."
fi

PLOTLY_LOCAL_PATH="${REPO_ROOT}/.cache/desktop_ui/plotly.min.js"
if [[ -f "$PLOTLY_LOCAL_PATH" ]]; then
  echo "Local Plotly.js detected: ${PLOTLY_LOCAL_PATH}"
else
  echo "Notice: Local Plotly.js not staged at ${PLOTLY_LOCAL_PATH}; CDN fallback active."
  echo "        For 100% offline charts, run: uv run python scripts/stage_plotly_js.py"
fi

CMD=(uv run --offline python -m desktop_ui --mode "$MODE" --host 127.0.0.1 --port "$PORT")
if [[ "$DETERMINISTIC" == "1" ]]; then
  CMD+=(--deterministic)
fi
if [[ -n "$LLM_BASE_URL" ]]; then
  CMD+=(--llm-base-url "$LLM_BASE_URL")
fi
if [[ -n "$LLM_MODEL" ]]; then
  CMD+=(--llm-model "$LLM_MODEL")
fi
if [[ "$OPEN_BROWSER" == "1" ]]; then
  CMD+=(--open)
fi

exec "${CMD[@]}"
