#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${ORGANON_CONFIG_PATH:-/app/config.yaml}"
HOST="${ORGANON_HOST:-0.0.0.0}"
PORT="${ORGANON_PORT:-8080}"

if [[ "${ORGANON_RUN_MIGRATIONS:-false}" == "true" ]]; then
  echo "[organon] Running Alembic metadata migrations..."
  max_attempts="${ORGANON_MIGRATE_RETRIES:-10}"
  attempt=1
  until python -m core migrate --alembic-ini /app/alembic.ini; do
    if (( attempt >= max_attempts )); then
      echo "[organon] Migration failed after ${max_attempts} attempts." >&2
      exit 1
    fi
    echo "[organon] Database not ready (attempt ${attempt}/${max_attempts}); retrying in 2s..."
    attempt=$((attempt + 1))
    sleep 2
  done
fi

if [[ $# -gt 0 ]]; then
  exec "$@"
fi

exec python -m core serve --config "${CONFIG_PATH}" --host "${HOST}" --port "${PORT}"
