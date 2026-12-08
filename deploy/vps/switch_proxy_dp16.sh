#!/usr/bin/env bash
set -euo pipefail

# Idempotent DP=16 Sticky Proxy Cutover Script for VPS (<YOUR_VPS_IP>)
# Switches sglang-sticky-proxy.service from 8 backends (30031..30038)
# to 16 backends (30031..30038 + 30051..30058) after strict 16/16 readiness check.

PROXY_UNIT="/etc/systemd/system/sglang-sticky-proxy.service"
BACKUP_UNIT="${PROXY_UNIT}.bak.dp8"
PROXY_STATS_URL="http://127.0.0.1:30000/proxy-stats"
API_KEY_FILE="/opt/sglang/api_key.txt"

PORTS=(
  30031 30032 30033 30034 30035 30036 30037 30038
  30051 30052 30053 30054 30055 30056 30057 30058
)

BACKENDS_CSV=""
for p in "${PORTS[@]}"; do
  url="http://127.0.0.1:${p}"
  if [[ -z "${BACKENDS_CSV}" ]]; then
    BACKENDS_CSV="${url}"
  else
    BACKENDS_CSV="${BACKENDS_CSV},${url}"
  fi
done

if [[ ! -f "${PROXY_UNIT}" ]]; then
  echo "ERROR: Proxy systemd unit not found: ${PROXY_UNIT}" >&2
  exit 1
fi

AUTH_ARGS=()
if [[ -r "${API_KEY_FILE}" ]]; then
  API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"
  if [[ -n "${API_KEY}" ]]; then
    AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
  fi
fi

echo "=== [1/4] Pre-checking all 16/16 backend /health endpoints (HTTP 200 + ready=true) ==="
READY_COUNT=0
FAILED_PORTS=()

for p in "${PORTS[@]}"; do
  url="http://127.0.0.1:${p}/health"
  resp="$(curl -sS --max-time 8 "${AUTH_ARGS[@]}" -w $'\n%{http_code}' "${url}" 2>/dev/null || printf '\n000')"
  http_code="${resp##*$'\n'}"
  body="${resp%$'\n'*}"

  if [[ "${http_code}" == "200" ]] && /usr/bin/python3 - "${body}" <<'PY'
import json, sys
try:
    data = json.loads(sys.argv[1])
    sys.exit(0 if isinstance(data, dict) and data.get("ready") is True else 1)
except Exception:
    sys.exit(1)
PY
  then
    READY_COUNT=$((READY_COUNT + 1))
    echo "  [OK]   ${url} -> HTTP 200, ready=true"
  else
    FAILED_PORTS+=("${p}")
    snippet="$(printf '%s' "${body}" | tr '\r\n' ' ' | cut -c1-160)"
    echo "  [FAIL] ${url} -> HTTP ${http_code} body=${snippet:-<empty>}" >&2
  fi
done

if [[ "${READY_COUNT}" -ne 16 || "${#FAILED_PORTS[@]}" -ne 0 ]]; then
  echo "ABORT: Only ${READY_COUNT}/16 backends passed HTTP 200 + ready=true. Unready ports: ${FAILED_PORTS[*]}" >&2
  echo "No files were modified and sglang-sticky-proxy.service was NOT restarted." >&2
  exit 1
fi
echo "Pre-check PASSED: 16/16 backends returned HTTP 200 with ready=true."

echo ""
echo "=== [2/4] Backing up ${PROXY_UNIT} -> ${BACKUP_UNIT} (if not already present) ==="
if [[ ! -e "${BACKUP_UNIT}" ]]; then
  cp -a "${PROXY_UNIT}" "${BACKUP_UNIT}"
  echo "Created backup: ${BACKUP_UNIT}"
else
  echo "Backup already exists (preserving original): ${BACKUP_UNIT}"
fi

echo ""
echo "=== [3/4] Updating --backends in ${PROXY_UNIT} to 16 backends (preserving all existing flags) ==="
/usr/bin/python3 - "${PROXY_UNIT}" "${BACKENDS_CSV}" <<'PY'
import os, re, sys
from pathlib import Path

unit_path = Path(sys.argv[1])
backends_csv = sys.argv[2]

orig = unit_path.read_text(encoding="utf-8")
if not re.search(r"(?m)^ExecStart=.*--backends\s+\S+", orig):
    raise RuntimeError(f"Could not find ExecStart with --backends in {unit_path}")

updated = re.sub(
    r"(?m)^(ExecStart=.*?--backends\s+)\S+",
    lambda m: f"{m.group(1)}{backends_csv}",
    orig,
    count=1,
)
updated = re.sub(
    r"(?m)^(Description=Gizlang )DP=\d+",
    r"\1DP=16",
    updated,
    count=1,
)

exec_match = re.search(r"(?m)^ExecStart=(.*)$", updated)
if not exec_match:
    raise RuntimeError("Missing ExecStart after rewrite")
exec_line = exec_match.group(1)
if "--overload-delta 5" not in exec_line:
    raise RuntimeError(f"Expected '--overload-delta 5' to be preserved in ExecStart, got: {exec_line}")
if f"--backends {backends_csv}" not in exec_line:
    raise RuntimeError("Updated --backends value missing from ExecStart")

tmp_path = unit_path.with_suffix(unit_path.suffix + ".tmp")
tmp_path.write_text(updated, encoding="utf-8")
os.chmod(tmp_path, 0o644)
os.replace(tmp_path, unit_path)
print("Atomically updated", unit_path)
PY

if ! systemd-analyze verify "${PROXY_UNIT}"; then
  echo "ERROR: systemd-analyze verify failed for ${PROXY_UNIT}; restoring ${BACKUP_UNIT}." >&2
  cp -a "${BACKUP_UNIT}" "${PROXY_UNIT}"
  exit 1
fi
echo "Verified systemd unit syntax."

echo ""
echo "=== [4/4] Reloading systemd, restarting sglang-sticky-proxy.service, waiting 3s, asserting 16/16 ==="
systemctl daemon-reload
systemctl restart sglang-sticky-proxy.service
sleep 3

if ! systemctl is-active --quiet sglang-sticky-proxy.service; then
  echo "ERROR: sglang-sticky-proxy.service is NOT active after restart!" >&2
  systemctl status sglang-sticky-proxy.service --no-pager >&2 || true
  exit 1
fi

STATS_JSON="$(curl -sS --max-time 5 "${PROXY_STATS_URL}")"
/usr/bin/python3 - "${STATS_JSON}" "${BACKENDS_CSV}" <<'PY'
import json, sys

stats = json.loads(sys.argv[1])
expected_urls = [u for u in sys.argv[2].split(",") if u]
healthy = stats.get("healthy_backends")
total = stats.get("total_backends")
overload_delta = stats.get("overload_delta")
backends = stats.get("backends") or {}

missing = [u for u in expected_urls if u not in backends]
unhealthy = [u for u in expected_urls if not (backends.get(u) or {}).get("healthy")]

print(
    f"proxy-stats: healthy_backends={healthy}, total_backends={total}, "
    f"overload_delta={overload_delta}, uptime_seconds={stats.get('uptime_seconds')}"
)

if healthy != 16 or total != 16 or missing or unhealthy:
    sys.stderr.write(
        f"ERROR: DP=16 proxy assertion failed! healthy={healthy}, total={total}, "
        f"missing={missing}, unhealthy={unhealthy}\n"
    )
    sys.stderr.write(
        "Rollback command: cp -a /etc/systemd/system/sglang-sticky-proxy.service.bak.dp8 "
        "/etc/systemd/system/sglang-sticky-proxy.service && systemctl daemon-reload && "
        "systemctl restart sglang-sticky-proxy.service\n"
    )
    sys.exit(1)

print("SUCCESS: sglang-sticky-proxy.service is live with 16/16 healthy backends!")
PY
