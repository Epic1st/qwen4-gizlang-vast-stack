#!/usr/bin/env bash
set -euo pipefail

# Zero-downtime SGLang cutover script for VPS (<YOUR_VPS_IP>)
# Modes:
#   --mode dp6          (default) Keep Pod 1 (30011,30012) + add Pod 4 ports (default 30013..30016),
#                       set --overload-delta 4, keep vast-dynamic-bidder.service untouched, and enable
#                       vast-dynamic-bidder-pod4.service alongside it.
#   --mode pod4-rescue  Emergency/progressive cutover to ONLY the healthy Pod 4 --ports <csv> (1..4 ports)
#                       when Pod 1 (30011,30012) is down/preempted. Enables vast-dynamic-bidder-pod4.service,
#                       updates fallback channels #2/#3 to the first healthy Pod 4 port(s), and leaves
#                       vast-dynamic-bidder.service untouched.
#   --mode pod4-only    Full primary cutover exclusively to Pod 4 (all 4 ports 30013..30016), --overload-delta 4,
#                       update new-api SQLite fallback channels #2->:30013 and #3->:30014,
#                       enable/start vast-dynamic-bidder-pod4.service, and stop/disable Pod 1's
#                       vast-dynamic-bidder.service.

MODE="dp6"
NEW_PORTS=""
OVERLOAD_DELTA="4"
RESTART_NEW_API="false"
DRY_RUN="false"

PROXY_UNIT="/etc/systemd/system/sglang-sticky-proxy.service"
MONITOR_UNIT="/etc/systemd/system/tps-latency-monitor.service"
POD1_BIDDER="vast-dynamic-bidder.service"
POD4_BIDDER="vast-dynamic-bidder-pod4.service"
POD4_BIDDER_UNIT="/etc/systemd/system/${POD4_BIDDER}"
API_KEY_FILE="/opt/sglang/api_key.txt"
NEWAPI_DB="/opt/new-api/data/one-api.db"
PROXY_URL="http://127.0.0.1:30000"
POD1_PORTS="30011,30012"
POD4_PORTS="30013,30014,30015,30016"

usage() {
  cat <<'EOF'
Usage:
  cutover_dp6.sh [--mode dp6|pod4-rescue|pod4-only] [--ports 30013[,30014,...]] [--overload-delta 4] [--restart-new-api] [--dry-run]
  cutover_dp6.sh 30013,30014,30015,30016   (shorthand for --mode dp6 --ports ...)

Options:
  --mode <dp6|pod4-rescue|pod4-only>  Cutover mode (default: dp6)
  --ports <csv>                       Pod 4 ports for dp6 or pod4-rescue (default: 30013,30014,30015,30016)
  --overload-delta <int>              Sticky proxy --overload-delta value (default: 4)
  --restart-new-api                   In pod4-only/pod4-rescue mode, restart new-api.service immediately
  --dry-run                           Run all health checks and print planned changes without mutating anything
  -h, --help                          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires a value" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --ports)
      [[ $# -ge 2 ]] || { echo "ERROR: --ports requires a value" >&2; exit 2; }
      NEW_PORTS="$2"
      shift 2
      ;;
    --overload-delta)
      [[ $# -ge 2 ]] || { echo "ERROR: --overload-delta requires a value" >&2; exit 2; }
      OVERLOAD_DELTA="$2"
      shift 2
      ;;
    --restart-new-api)
      RESTART_NEW_API="true"
      shift
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${NEW_PORTS}" ]]; then
        NEW_PORTS="$1"
        shift
      else
        echo "ERROR: Unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [[ "${MODE}" != "dp6" && "${MODE}" != "pod4-rescue" && "${MODE}" != "pod4-only" ]]; then
  echo "ERROR: --mode must be 'dp6', 'pod4-rescue', or 'pod4-only' (got '${MODE}')" >&2
  exit 2
fi

if ! [[ "${OVERLOAD_DELTA}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --overload-delta must be a positive integer (got '${OVERLOAD_DELTA}')" >&2
  exit 2
fi

if [[ "${MODE}" == "pod4-only" ]]; then
  if [[ -n "${NEW_PORTS}" && "${NEW_PORTS}" != "${POD4_PORTS}" ]]; then
    echo "ERROR: --mode pod4-only requires all four Pod 4 ports (${POD4_PORTS}); refusing partial ports '${NEW_PORTS}'" >&2
    exit 2
  fi
  TARGET_PORTS_CSV="${POD4_PORTS}"
elif [[ "${MODE}" == "pod4-rescue" ]]; then
  [[ -n "${NEW_PORTS}" ]] || NEW_PORTS="${POD4_PORTS}"
  TARGET_PORTS_CSV="${NEW_PORTS}"
else
  [[ -n "${NEW_PORTS}" ]] || NEW_PORTS="${POD4_PORTS}"
  TARGET_PORTS_CSV="${POD1_PORTS},${NEW_PORTS}"
fi

# Validate and deduplicate target ports in order
mapfile -t TARGET_PORTS < <(
  /usr/bin/python3 - "${TARGET_PORTS_CSV}" <<'PY'
import sys
raw = [p.strip() for p in sys.argv[1].split(",") if p.strip()]
seen = set()
out = []
for p in raw:
    if not p.isdigit():
        sys.stderr.write(f"ERROR: invalid port '{p}'\n")
        sys.exit(2)
    port = int(p)
    if port < 1 or port > 65535:
        sys.stderr.write(f"ERROR: port out of range '{p}'\n")
        sys.exit(2)
    if port not in seen:
        seen.add(port)
        out.append(str(port))
if not out:
    sys.stderr.write("ERROR: empty target port list\n")
    sys.exit(2)
print("\n".join(out))
PY
)

TARGET_COUNT="${#TARGET_PORTS[@]}"
TARGET_URLS_CSV=""
for p in "${TARGET_PORTS[@]}"; do
  url="http://127.0.0.1:${p}"
  if [[ -z "${TARGET_URLS_CSV}" ]]; then
    TARGET_URLS_CSV="${url}"
  else
    TARGET_URLS_CSV="${TARGET_URLS_CSV},${url}"
  fi
done

echo "=== SGLang Cutover Pre-Flight (mode=${MODE}, DP=${TARGET_COUNT}, overload_delta=${OVERLOAD_DELTA}, dry_run=${DRY_RUN}) ==="
echo "Target backends (${TARGET_COUNT}): ${TARGET_URLS_CSV}"

for req in "${PROXY_UNIT}" "${MONITOR_UNIT}" "${POD4_BIDDER_UNIT}" "${API_KEY_FILE}"; do
  if [[ ! -r "${req}" ]]; then
    echo "ERROR: Required file missing or unreadable: ${req}" >&2
    exit 1
  fi
done

if [[ ("${MODE}" == "pod4-only" || "${MODE}" == "pod4-rescue") && ! -w "${NEWAPI_DB}" ]]; then
  echo "ERROR: new-api SQLite DB not writable: ${NEWAPI_DB}" >&2
  exit 1
fi

API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"
if [[ -z "${API_KEY}" ]]; then
  echo "ERROR: Empty API key in ${API_KEY_FILE}" >&2
  exit 1
fi

# Pre-flight health gate: EVERY target port MUST return HTTP 200 on BOTH /v1/models and /metrics
FAILURES=0
for p in "${TARGET_PORTS[@]}"; do
  models_code="$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${p}/v1/models" 2>/dev/null || true)"
  [[ -n "${models_code}" ]] || models_code="000"
  metrics_body="$(mktemp)"
  metrics_code="$(curl -sS --max-time 8 -o "${metrics_body}" -w '%{http_code}' "http://127.0.0.1:${p}/metrics" 2>/dev/null || true)"
  [[ -n "${metrics_code}" ]] || metrics_code="000"
  has_sglang="no"
  if [[ "${metrics_code}" == "200" ]] && grep -q '^sglang:' "${metrics_body}"; then
    has_sglang="yes"
  fi
  rm -f "${metrics_body}"

  if [[ "${models_code}" == "200" && "${metrics_code}" == "200" && "${has_sglang}" == "yes" ]]; then
    echo "  [OK]   127.0.0.1:${p} -> /v1/models=200, /metrics=200 (sglang metrics present)"
  else
    echo "  [FAIL] 127.0.0.1:${p} -> /v1/models=${models_code}, /metrics=${metrics_code}, sglang_metrics=${has_sglang}" >&2
    FAILURES=$((FAILURES + 1))
  fi
done

if [[ "${FAILURES}" -gt 0 ]]; then
  echo "ABORT: ${FAILURES}/${TARGET_COUNT} backend(s) failed pre-flight checks. Zero changes made." >&2
  exit 1
fi

echo "Pre-flight PASSED (${TARGET_COUNT}/${TARGET_COUNT} backends healthy)."

CH2_PORT="${TARGET_PORTS[0]}"
CH3_PORT="${TARGET_PORTS[1]:-${TARGET_PORTS[0]}}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[DRY-RUN] Would update:"
  echo "  - ${PROXY_UNIT}: --backends ${TARGET_URLS_CSV}, --overload-delta ${OVERLOAD_DELTA}, Description DP=${TARGET_COUNT}"
  echo "  - ${MONITOR_UNIT}: --sglang-urls ${TARGET_URLS_CSV}"
  echo "  - systemctl daemon-reload && systemctl restart sglang-sticky-proxy.service tps-latency-monitor.service"
  echo "  - systemctl enable --now ${POD4_BIDDER}"
  if [[ "${MODE}" == "pod4-only" || "${MODE}" == "pod4-rescue" ]]; then
    echo "  - SQLite ${NEWAPI_DB}: channels id=2 -> http://127.0.0.1:${CH2_PORT}, id=3 -> http://127.0.0.1:${CH3_PORT}"
  fi
  if [[ "${MODE}" == "pod4-only" ]]; then
    echo "  - systemctl disable --now ${POD1_BIDDER}"
  else
    echo "  - ${POD1_BIDDER} left untouched"
  fi
  exit 0
fi

# Backup current units before editing
BACKUP_DIR="/opt/sglang/backups/$(date -u +%Y%m%dT%H%M%SZ)_${MODE}_dp${TARGET_COUNT}"
mkdir -p "${BACKUP_DIR}"
cp -a "${PROXY_UNIT}" "${BACKUP_DIR}/sglang-sticky-proxy.service"
cp -a "${MONITOR_UNIT}" "${BACKUP_DIR}/tps-latency-monitor.service"
echo "Backed up systemd units to ${BACKUP_DIR}"

rollback_units() {
  echo "ROLLBACK: Restoring original systemd units from ${BACKUP_DIR}" >&2
  cp -a "${BACKUP_DIR}/sglang-sticky-proxy.service" "${PROXY_UNIT}"
  cp -a "${BACKUP_DIR}/tps-latency-monitor.service" "${MONITOR_UNIT}"
}

# Atomically patch systemd unit ExecStart flags
/usr/bin/python3 - "${PROXY_UNIT}" "${MONITOR_UNIT}" "${TARGET_URLS_CSV}" "${OVERLOAD_DELTA}" "${TARGET_COUNT}" <<'PY'
import os, re, sys
from pathlib import Path

proxy_path, monitor_path, urls_csv, overload_delta, dp_count = sys.argv[1:6]

def atomic_write(path_str: str, content: str) -> None:
    p = Path(path_str)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)

# 1. sglang-sticky-proxy.service
ptxt = Path(proxy_path).read_text(encoding="utf-8")
ptxt = re.sub(r"(?m)^(Description=SGLang DP=)\d+", rf"\g<1>{dp_count}", ptxt)
if "--backends " not in ptxt:
    raise RuntimeError("Missing --backends flag in sglang-sticky-proxy.service")
ptxt = re.sub(r"--backends\s+\S+", f"--backends {urls_csv}", ptxt, count=1)
if "--overload-delta " in ptxt:
    ptxt = re.sub(r"--overload-delta\s+\d+", f"--overload-delta {overload_delta}", ptxt, count=1)
else:
    ptxt = re.sub(r"(?m)^(ExecStart=.*)$", rf"\1 --overload-delta {overload_delta}", ptxt, count=1)
atomic_write(proxy_path, ptxt)

# 2. tps-latency-monitor.service
mtxt = Path(monitor_path).read_text(encoding="utf-8")
if "--sglang-urls " not in mtxt:
    raise RuntimeError("Missing --sglang-urls flag in tps-latency-monitor.service")
mtxt = re.sub(r"--sglang-urls\s+\S+", f"--sglang-urls {urls_csv}", mtxt, count=1)
atomic_write(monitor_path, mtxt)
PY

if ! systemd-analyze verify "${PROXY_UNIT}" "${MONITOR_UNIT}" "${POD4_BIDDER_UNIT}"; then
  rollback_units
  echo "ERROR: systemd-analyze verify failed; rolled back units." >&2
  exit 1
fi

echo "Reloading systemd and restarting sticky proxy + TPS monitor..."
systemctl daemon-reload
systemctl restart sglang-sticky-proxy.service tps-latency-monitor.service

# Wait for sticky proxy to report all expected backends healthy
HEALTH_OK="false"
HEALTH_JSON=""
for _ in $(seq 1 40); do
  HEALTH_JSON="$(curl -sS --max-time 3 "${PROXY_URL}/healthz" 2>/dev/null || true)"
  if [[ -n "${HEALTH_JSON}" ]]; then
    if /usr/bin/python3 - "${HEALTH_JSON}" "${TARGET_COUNT}" <<'PY'
import json, sys
try:
    d = json.loads(sys.argv[1])
    exp = int(sys.argv[2])
    ok = (
        d.get("status") == "ok"
        and int(d.get("total_backends", -1)) == exp
        and int(d.get("healthy_backends", -1)) == exp
    )
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PY
    then
      HEALTH_OK="true"
      break
    fi
  fi
  sleep 0.5
done

echo "Sticky proxy /healthz: ${HEALTH_JSON:-<empty>}"
if [[ "${HEALTH_OK}" != "true" ]]; then
  echo "ERROR: Sticky proxy did not reach ${TARGET_COUNT}/${TARGET_COUNT} healthy backends within 20s!" >&2
  curl -sS --max-time 3 "${PROXY_URL}/proxy-stats" || true
  exit 1
fi

# Update bidder services and (in pod4-only/pod4-rescue mode) new-api fallback channels
systemctl enable --now "${POD4_BIDDER}"
echo "Enabled & started ${POD4_BIDDER}."

if [[ "${MODE}" == "pod4-only" || "${MODE}" == "pod4-rescue" ]]; then
  echo "Updating new-api SQLite fallback channels (#2 -> :${CH2_PORT}, #3 -> :${CH3_PORT})..."
  /usr/bin/python3 - "${NEWAPI_DB}" "${BACKUP_DIR}/newapi_channels_before.txt" "http://127.0.0.1:${CH2_PORT}" "http://127.0.0.1:${CH3_PORT}" <<'PY'
import sqlite3, sys
from pathlib import Path

db_path, snap_path, ch2_url, ch3_url = sys.argv[1:5]
conn = sqlite3.connect(db_path, timeout=10.0)
try:
    conn.execute("PRAGMA busy_timeout = 10000")
    before = conn.execute("SELECT id, name, status, base_url, priority FROM channels WHERE id IN (2,3,4) ORDER BY id").fetchall()
    Path(snap_path).write_text("\n".join(repr(r) for r in before) + "\n", encoding="utf-8")
    with conn:
        conn.execute("UPDATE channels SET base_url = ? WHERE id = 2", (ch2_url,))
        conn.execute("UPDATE channels SET base_url = ? WHERE id = 3", (ch3_url,))
    after = conn.execute("SELECT id, name, status, base_url, priority FROM channels WHERE id IN (2,3,4) ORDER BY id").fetchall()
    print("Updated new-api channels:")
    for row in after:
        print(" ", row)
finally:
    conn.close()
PY

  if [[ "${RESTART_NEW_API}" == "true" ]]; then
    echo "Restarting new-api.service as requested (--restart-new-api)..."
    systemctl restart new-api.service
  else
    echo "new-api.service left running (SYNC_FREQUENCY=60 refreshes fallback channels #2/#3 within 60s with zero dropped streams)."
  fi
fi

if [[ "${MODE}" == "pod4-only" ]]; then
  echo "Stopping & disabling Pod 1 bidder (${POD1_BIDDER})..."
  systemctl disable --now "${POD1_BIDDER}"
else
  echo "Mode ${MODE}: Pod 1 bidder (${POD1_BIDDER}) left untouched."
fi

echo "=== Cutover COMPLETE (mode=${MODE}, DP=${TARGET_COUNT}) ==="
systemctl is-active sglang-sticky-proxy.service tps-latency-monitor.service "${POD4_BIDDER}" || true
