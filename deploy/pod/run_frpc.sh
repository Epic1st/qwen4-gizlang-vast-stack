#!/usr/bin/env bash
set -u
LOCK_FILE="/var/run/frpc.lock"
LOG_FILE="/var/log/frpc.log"
mkdir -p /var/run /var/log

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    exit 0
fi

while true; do
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting frpc supervisor..." >> "${LOG_FILE}"
    /opt/frp/frpc -c /opt/frp/frpc.toml >> "${LOG_FILE}" 2>&1
    rc=$?
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] frpc exited (rc=${rc}); restarting in 2s..." >> "${LOG_FILE}"
    sleep 2
done
