#!/usr/bin/env bash
set -euo pipefail

if [ ! -r /opt/new-api/.env ]; then
  echo "ERROR: /opt/new-api/.env not found or unreadable" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source /opt/new-api/.env
set +a

mkdir -p /opt/new-api/data /opt/new-api/logs

# Raise open file descriptor limit for high-concurrency upstream pooling
ulimit -n 65536 2>/dev/null || true

export HOST="127.0.0.1"
export PORT="3000"
export SQLITE_PATH="/opt/new-api/data/one-api.db"
export TZ="${TZ:-UTC}"
export MEMORY_CACHE_ENABLED="true"
export SYNC_FREQUENCY="60"
export BATCH_UPDATE_ENABLED="true"
export BATCH_UPDATE_INTERVAL="5"
export STREAMING_TIMEOUT="600"
export RELAY_TIMEOUT="0"
export RELAY_RESPONSE_HEADER_TIMEOUT="1800"
export RELAY_MAX_IDLE_CONNS="1000"
export RELAY_MAX_IDLE_CONNS_PER_HOST="500"
export FORCE_STREAM_OPTION="true"
export ERROR_LOG_ENABLED="true"
export MAX_REQUEST_BODY_MB="128"
export STREAM_SCANNER_MAX_BUFFER_MB="128"
export SHUTDOWN_TIMEOUT_SECONDS="120"
export SESSION_COOKIE_SECURE="true"
export SESSION_COOKIE_TRUSTED_URL="${PUBLIC_API_URL:-https://llm.example.com}"
export TRUSTED_PROXIES="127.0.0.1"
export CRITICAL_RATE_LIMIT_ENABLE="false"
export CRITICAL_RATE_LIMIT="5000"
export CRITICAL_RATE_LIMIT_DURATION="60"
export GLOBAL_API_RATE_LIMIT_ENABLE="false"
export GLOBAL_API_RATE_LIMIT="30000"
export GLOBAL_API_RATE_LIMIT_DURATION="60"
export GLOBAL_WEB_RATE_LIMIT_ENABLE="false"
export GLOBAL_WEB_RATE_LIMIT="10000"
export GLOBAL_WEB_RATE_LIMIT_DURATION="60"
export SEARCH_RATE_LIMIT_ENABLE="false"
export SEARCH_RATE_LIMIT="500"
export SEARCH_RATE_LIMIT_DURATION="60"

cd /opt/new-api/data
exec /opt/new-api/new-api --port "${PORT}" --log-dir /opt/new-api/logs
