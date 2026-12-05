#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODE="live"
OPEN_BROWSER="1"
PORT="8765"
PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"

usage() {
  cat <<'EOF'
Usage: ./scripts/launch.sh [OPTIONS]

Launch the ClinicalPrism Desktop UI on http://127.0.0.1:<port>/ (default: live PG18 mode).

Options:
  --demo          Launch in offline fixture mode (--mode demo) without requiring PostgreSQL 18.
  --no-open       Start the local server without automatically opening a browser tab.
  --port <PORT>   Loopback port to bind (default: 8765).
  -h, --help      Show this help message and exit.

Environment:
  PGHOST          Live mode checks local PostgreSQL 18 on 127.0.0.1:5432 (rejects non-default).
  PGPORT          Live mode checks local PostgreSQL 18 on 127.0.0.1:5432 (rejects non-5432).
                  Use --demo for offline fixtures.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo)
      MODE="demo"
      shift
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

cd "$REPO_ROOT"

if [[ "$MODE" == "live" ]]; then
  if ! [[ "$PGPORT" =~ ^[1-9][0-9]*$ ]] || (( 10#$PGPORT < 1 || 10#$PGPORT > 65535 )); then
    echo "ERROR: PGPORT must be a decimal integer between 1 and 65535 (got: $PGPORT)." >&2
    exit 2
  fi
  if [[ "$PGHOST" != "127.0.0.1" && "$PGHOST" != "localhost" ]] || [[ "$PGPORT" != "5432" ]]; then
    echo "ERROR: Live mode requires PostgreSQL 18 on 127.0.0.1:5432 because Stage 2 terminology resolution binds to 127.0.0.1:5432 (got PGHOST=${PGHOST}, PGPORT=${PGPORT})." >&2
    echo "Unset non-default PGHOST/PGPORT overrides or launch offline fixtures via: ./scripts/launch.sh --demo" >&2
    exit 2
  fi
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
if [[ "$OPEN_BROWSER" == "1" ]]; then
  CMD+=(--open)
fi

exec "${CMD[@]}"
