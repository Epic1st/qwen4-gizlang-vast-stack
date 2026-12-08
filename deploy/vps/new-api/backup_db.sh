#!/usr/bin/env bash
set -euo pipefail

DB_PATH="/opt/new-api/data/one-api.db"
ENV_PATH="/opt/new-api/.env"
BACKUP_DIR="/opt/new-api/backups"
TIMESTAMP="$(date -u +%Y%m%d-%H%M%SZ)"
ARCHIVE_PATH="${BACKUP_DIR}/new-api-backup-${TIMESTAMP}.tar.gz"

if [ ! -f "${DB_PATH}" ]; then
  echo "ERROR: SQLite database not found at ${DB_PATH}" >&2
  exit 1
fi
if [ ! -f "${ENV_PATH}" ]; then
  echo "ERROR: Environment file not found at ${ENV_PATH}" >&2
  exit 1
fi

umask 077
mkdir -p "${BACKUP_DIR}"
chmod 700 "${BACKUP_DIR}"

TMP_DIR="$(mktemp -d "${BACKUP_DIR}/.staging-${TIMESTAMP}.XXXXXX")"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

STAGED_DB="${TMP_DIR}/one-api.db"

if command -v sqlite3 >/dev/null 2>&1; then
  sqlite3 "${DB_PATH}" ".timeout 30000" ".backup '${STAGED_DB}'"
else
  python3 - "${DB_PATH}" "${STAGED_DB}" <<'PYEOF'
import sqlite3, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
src = sqlite3.connect(src_path, timeout=30.0)
src.execute("PRAGMA busy_timeout=30000")
dst = sqlite3.connect(dst_path)
try:
    with dst:
        src.backup(dst)
finally:
    dst.close()
    src.close()
PYEOF
fi

cp -p "${ENV_PATH}" "${TMP_DIR}/.env"
chmod 600 "${TMP_DIR}/.env" "${STAGED_DB}"

tar -C "${TMP_DIR}" -czf "${ARCHIVE_PATH}" one-api.db .env
chmod 600 "${ARCHIVE_PATH}"

echo "Backup created: ${ARCHIVE_PATH}"
