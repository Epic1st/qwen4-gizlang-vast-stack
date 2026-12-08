#!/usr/bin/env bash
set -euo pipefail

# Atomic, Idempotent Gizlang DP=8 / DP=16 Cutover Script for VPS (<YOUR_VPS_IP>)
#
# Updates:
#   1. /etc/systemd/system/sglang-sticky-proxy.service (8 or 16 Gizlang backends, --overload-delta 5)
#   2. /etc/systemd/system/tps-latency-monitor.service (8 or 16 Gizlang backends + --probe-path)
#   3. /etc/systemd/system/new-api.service (strips legacy Wants/After=vast-ssh-tunnel.service)
#   4. /opt/new-api/data/one-api.db (online SQLite backup + Channel #4 ONLY enabled;
#      legacy bypass Channels #2/#3 and Channel #1 kept strictly DISABLED: status=2, abilities.enabled=0)
#   5. Reloads systemd, restarts services, waits up to 20s, and prints live health/status/DB rows.

PORTS_CSV="30011,30012,30013,30014,30015,30016,30017,30018"
MODEL="gizai/Qwen4-35B-A3B-Gizlang-NV4"
HEALTH_PATH="/health"
PROBE_PATH="/metrics"
DRY_RUN="false"
ALLOW_PARTIAL="false"

OVERLOAD_DELTA="5"
CONNECT_TIMEOUT="5.0"
HEALTH_TIMEOUT="15.0"
HEALTH_FAIL_THRESHOLD="3"
READ_TIMEOUT="600.0"
HEALTH_INTERVAL="5.0"

PROXY_UNIT="/etc/systemd/system/sglang-sticky-proxy.service"
MONITOR_UNIT="/etc/systemd/system/tps-latency-monitor.service"
NEWAPI_UNIT="/etc/systemd/system/new-api.service"
API_KEY_FILE="/opt/sglang/api_key.txt"
NEWAPI_DB="/opt/new-api/data/one-api.db"
PROXY_URL="http://127.0.0.1:30000"
MONITOR_URL="http://127.0.0.1:30090"

usage() {
  cat <<'EOF'
Usage:
  cutover_gizlang_dp8.sh [options]

Options:
  --ports <csv>           Comma-separated localhost backend ports (8 for DP=8 or 16 for DP=16)
                          (default: 30011,30012,30013,30014,30015,30016,30017,30018;
                           DP=16 example: 30031,30032,30033,30034,30035,30036,30037,30038,30051,30052,30053,30054,30055,30056,30057,30058)
  --model <name>          Target Gizlang model ID
                          (default: gizai/Qwen4-35B-A3B-Gizlang-NV4)
  --overload-delta <int>  Sticky proxy --overload-delta threshold (default: 5)
  --health-path <path>    Sticky proxy --health-path and primary pre-flight probe path
                          (default: /health)
  --probe-path <path>     TPS monitor --probe-path (auto-falls back to /health & /v1/models
                          on 404/401/403; default: /metrics)
  --allow-partial         Allow cutover when fewer than all requested backends are reachable
                          (>=1 required); only reachable backends are wired into proxy & monitor
  --dry-run               Run pre-flight checks and print planned changes without mutating anything
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ports)
      [[ $# -ge 2 ]] || { echo "ERROR: --ports requires a value" >&2; exit 2; }
      PORTS_CSV="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "ERROR: --model requires a value" >&2; exit 2; }
      MODEL="$2"
      shift 2
      ;;
    --overload-delta)
      [[ $# -ge 2 ]] || { echo "ERROR: --overload-delta requires a value" >&2; exit 2; }
      OVERLOAD_DELTA="$2"
      shift 2
      ;;
    --health-path)
      [[ $# -ge 2 ]] || { echo "ERROR: --health-path requires a value" >&2; exit 2; }
      HEALTH_PATH="$2"
      shift 2
      ;;
    --probe-path)
      [[ $# -ge 2 ]] || { echo "ERROR: --probe-path requires a value" >&2; exit 2; }
      PROBE_PATH="$2"
      shift 2
      ;;
    --allow-partial)
      ALLOW_PARTIAL="true"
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
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# Validate numeric and path options
[[ -n "${MODEL// /}" ]] || { echo "ERROR: --model cannot be empty" >&2; exit 2; }
if ! [[ "${OVERLOAD_DELTA}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --overload-delta must be a positive integer, got '${OVERLOAD_DELTA}'" >&2
  exit 2
fi
[[ "${HEALTH_PATH}" == /* ]] || HEALTH_PATH="/${HEALTH_PATH}"
[[ "${PROBE_PATH}" == /* ]] || PROBE_PATH="/${PROBE_PATH}"

# Validate and deduplicate target ports preserving order (supports 8-port DP=8, 16-port DP=16, etc.)
mapfile -t TARGET_PORTS < <(
  /usr/bin/python3 - "${PORTS_CSV}" <<'PY'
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
    sys.stderr.write("ERROR: empty --ports list\n")
    sys.exit(2)
print("\n".join(out))
PY
)

TARGET_COUNT="${#TARGET_PORTS[@]}"

# Build canonical models CSV and model_mapping JSON (deduplicated)
readarray -t MODEL_META < <(
  /usr/bin/python3 - "${MODEL}" <<'PY'
import json, sys
target = sys.argv[1].strip()
aliases = ["Qwen/Qwen4-35B-A3B-FP8", "RadixArk/Qwen4-35B-A3B-NVFP4"]
models = []
for m in aliases + [target]:
    if m not in models:
        models.append(m)
mapping = {alias: target for alias in aliases if alias != target}
print(",".join(models))
print(json.dumps(mapping, separators=(",", ":")))
PY
)
MODELS_CSV="${MODEL_META[0]}"
MODEL_MAPPING_JSON="${MODEL_META[1]}"

echo "=== Gizlang DP=${TARGET_COUNT} Cutover Pre-Flight ==="
echo "Requested ports (${TARGET_COUNT}): ${PORTS_CSV}"
echo "Target model      : ${MODEL}"
echo "Channel models    : ${MODELS_CSV}"
echo "Model mapping     : ${MODEL_MAPPING_JSON}"
echo "Overload delta    : ${OVERLOAD_DELTA}"
echo "Health path       : ${HEALTH_PATH}"
echo "Monitor probe path: ${PROBE_PATH}"
echo "Allow partial     : ${ALLOW_PARTIAL}"
echo "Dry run           : ${DRY_RUN}"

# Verify required files exist before probing
for req in "${PROXY_UNIT}" "${MONITOR_UNIT}" "${NEWAPI_UNIT}" "${API_KEY_FILE}" "${NEWAPI_DB}"; do
  if [[ ! -r "${req}" ]]; then
    echo "ERROR: Required file missing or unreadable: ${req}" >&2
    exit 1
  fi
done

if [[ "${DRY_RUN}" != "true" && ! -w "${NEWAPI_DB}" ]]; then
  echo "ERROR: new-api SQLite DB not writable: ${NEWAPI_DB}" >&2
  exit 1
fi

API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"
if [[ -z "${API_KEY}" ]]; then
  echo "ERROR: Empty API key in ${API_KEY_FILE}" >&2
  exit 1
fi

# Step (a): Pre-flight reachability check on every requested port BEFORE mutating anything
echo ""
echo "--- Pre-flight backend reachability check (${HEALTH_PATH} ready=true or /v1/models -> HTTP 200) ---"
HEALTHY_PORTS=()
FAILED_PORTS=()

for p in "${TARGET_PORTS[@]}"; do
  primary_resp="$(curl -sS --max-time 8 -w $'\n%{http_code}' \
    -H "Authorization: Bearer ${API_KEY}" \
    "http://127.0.0.1:${p}${HEALTH_PATH}" 2>/dev/null || printf '\n000')"
  primary_code="${primary_resp##*$'\n'}"
  primary_body="${primary_resp%$'\n'*}"
  [[ -n "${primary_code}" ]] || primary_code="000"

  primary_ready="false"
  if [[ "${primary_code}" == "200" ]]; then
    if /usr/bin/python3 - "${primary_body}" <<'PY'
import json, sys
body = sys.argv[1].strip()
if not body:
    sys.exit(0)
try:
    data = json.loads(body)
    if isinstance(data, dict) and "ready" in data:
        sys.exit(0 if data.get("ready") is True else 1)
    sys.exit(0)
except Exception:
    sys.exit(0)
PY
    then
      primary_ready="true"
    fi
  fi

  models_code="skipped"
  if [[ "${primary_ready}" == "true" ]]; then
    HEALTHY_PORTS+=("${p}")
    echo "  [OK]   127.0.0.1:${p} -> ${HEALTH_PATH}=200 (ready=true)"
  else
    if [[ "${HEALTH_PATH}" != "/v1/models" ]]; then
      models_code="$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' \
        -H "Authorization: Bearer ${API_KEY}" \
        "http://127.0.0.1:${p}/v1/models" 2>/dev/null || true)"
      [[ -n "${models_code}" ]] || models_code="000"
    else
      models_code="${primary_code}"
    fi

    if [[ "${models_code}" == "200" ]]; then
      HEALTHY_PORTS+=("${p}")
      echo "  [OK]   127.0.0.1:${p} -> ${HEALTH_PATH}=${primary_code}, /v1/models=200"
    else
      FAILED_PORTS+=("${p}")
      echo "  [FAIL] 127.0.0.1:${p} -> ${HEALTH_PATH}=${primary_code} (ready=${primary_ready}), /v1/models=${models_code}" >&2
    fi
  fi
done

HEALTHY_COUNT="${#HEALTHY_PORTS[@]}"
FAILED_COUNT="${#FAILED_PORTS[@]}"
MIN_REQUIRED="${TARGET_COUNT}"

PREFLIGHT_OK="true"
PREFLIGHT_REASON=""
if [[ "${ALLOW_PARTIAL}" == "true" ]]; then
  if [[ "${HEALTHY_COUNT}" -lt 1 ]]; then
    PREFLIGHT_OK="false"
    PREFLIGHT_REASON="0/${TARGET_COUNT} backends reachable (at least 1 required even with --allow-partial)"
  fi
else
  if [[ "${HEALTHY_COUNT}" -lt "${MIN_REQUIRED}" || "${FAILED_COUNT}" -gt 0 ]]; then
    PREFLIGHT_OK="false"
    PREFLIGHT_REASON="${HEALTHY_COUNT}/${TARGET_COUNT} backends reachable (all ${MIN_REQUIRED} requested backends required; pass --allow-partial to override)"
  fi
fi

# Determine active backend ports for unit/DB updates
if [[ "${HEALTHY_COUNT}" -gt 0 && "${ALLOW_PARTIAL}" == "true" && "${FAILED_COUNT}" -gt 0 ]]; then
  ACTIVE_PORTS=("${HEALTHY_PORTS[@]}")
else
  ACTIVE_PORTS=("${TARGET_PORTS[@]}")
fi
ACTIVE_COUNT="${#ACTIVE_PORTS[@]}"

ACTIVE_URLS_CSV=""
for p in "${ACTIVE_PORTS[@]}"; do
  url="http://127.0.0.1:${p}"
  if [[ -z "${ACTIVE_URLS_CSV}" ]]; then
    ACTIVE_URLS_CSV="${url}"
  else
    ACTIVE_URLS_CSV="${ACTIVE_URLS_CSV},${url}"
  fi
done

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DB_BACKUP_PATH="${NEWAPI_DB}.bak.${TIMESTAMP}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo ""
  echo "=== [DRY-RUN] Planned Cutover Actions (ZERO changes made) ==="
  if [[ "${PREFLIGHT_OK}" == "true" ]]; then
    echo "  Pre-flight gate : PASS (${HEALTHY_COUNT}/${TARGET_COUNT} reachable)"
  else
    echo "  Pre-flight gate : WOULD ABORT LIVE RUN (${PREFLIGHT_REASON})"
  fi
  echo "  Active backends (${ACTIVE_COUNT}, DP=${ACTIVE_COUNT}): ${ACTIVE_URLS_CSV}"
  echo "  1. ${PROXY_UNIT}:"
  echo "       Description=Gizlang DP=${ACTIVE_COUNT} Sticky Prefix-Cache Affinity Reverse Proxy (:30000)"
  echo "       --host 127.0.0.1 --port 30000 --backends ${ACTIVE_URLS_CSV}"
  echo "       --api-key-file ${API_KEY_FILE} --health-path ${HEALTH_PATH}"
  echo "       --overload-delta ${OVERLOAD_DELTA} --connect-timeout ${CONNECT_TIMEOUT}"
  echo "       --health-timeout ${HEALTH_TIMEOUT} --health-fail-threshold ${HEALTH_FAIL_THRESHOLD}"
  echo "       --read-timeout ${READ_TIMEOUT} --health-interval ${HEALTH_INTERVAL}"
  echo "       LimitNOFILE=65536 (without legacy vast-ssh-tunnel.service dependency)"
  echo "  2. ${MONITOR_UNIT}:"
  echo "       --sglang-urls ${ACTIVE_URLS_CSV} --probe-path ${PROBE_PATH}"
  echo "  3. ${NEWAPI_UNIT}:"
  echo "       Strip legacy vast-ssh-tunnel.service from After=/Wants= so restart won't revive dead tunnel"
  echo "  4. SQLite backup & atomic update (${NEWAPI_DB} -> ${DB_BACKUP_PATH}):"
  echo "       Channel 4: name='vast-dp8-gizlang-sticky-router', type=63, status=1, priority=30, base_url='http://127.0.0.1:30000' (ONLY active channel)"
  echo "       Channel 2: keep DISABLED (status=2, abilities.enabled=0 — legacy direct bypass blocked)"
  echo "       Channel 3: keep DISABLED (status=2, abilities.enabled=0 — legacy direct bypass blocked)"
  echo "       Channel 1: keep DISABLED (status=2, abilities.enabled=0)"
  echo "       models='${MODELS_CSV}'"
  echo "       model_mapping='${MODEL_MAPPING_JSON}'"
  echo "       test_model='${MODEL}' + sync abilities table (ONLY Channel 4 enabled=1; Channels 1,2,3 enabled=0)"
  echo "  5. systemctl daemon-reload && restart sglang-sticky-proxy.service, tps-latency-monitor.service, new-api.service"
  echo "  6. Wait up to 20s and print ${PROXY_URL}/healthz, ${MONITOR_URL}/status, and new-api channels"
  exit 0
fi

if [[ "${PREFLIGHT_OK}" != "true" ]]; then
  echo "ABORT: ${PREFLIGHT_REASON}. Zero changes made." >&2
  exit 1
fi

echo "Pre-flight PASSED (${HEALTHY_COUNT}/${TARGET_COUNT} reachable; wiring ${ACTIVE_COUNT} backend(s))."

# Back up systemd units before modifying
UNIT_BACKUP_DIR="/opt/sglang/backups/${TIMESTAMP}_gizlang_dp${ACTIVE_COUNT}"
mkdir -p "${UNIT_BACKUP_DIR}"
cp -a "${PROXY_UNIT}" "${UNIT_BACKUP_DIR}/sglang-sticky-proxy.service"
cp -a "${MONITOR_UNIT}" "${UNIT_BACKUP_DIR}/tps-latency-monitor.service"
cp -a "${NEWAPI_UNIT}" "${UNIT_BACKUP_DIR}/new-api.service"
echo "Backed up systemd units to ${UNIT_BACKUP_DIR}"

rollback_units() {
  echo "ROLLBACK: Restoring systemd units from ${UNIT_BACKUP_DIR}" >&2
  cp -a "${UNIT_BACKUP_DIR}/sglang-sticky-proxy.service" "${PROXY_UNIT}"
  cp -a "${UNIT_BACKUP_DIR}/tps-latency-monitor.service" "${MONITOR_UNIT}"
  cp -a "${UNIT_BACKUP_DIR}/new-api.service" "${NEWAPI_UNIT}"
}

# Steps (b) & (c): Atomically update systemd units
/usr/bin/python3 - \
  "${PROXY_UNIT}" \
  "${MONITOR_UNIT}" \
  "${NEWAPI_UNIT}" \
  "${ACTIVE_URLS_CSV}" \
  "${ACTIVE_COUNT}" \
  "${HEALTH_PATH}" \
  "${PROBE_PATH}" \
  "${API_KEY_FILE}" \
  "${OVERLOAD_DELTA}" \
  "${CONNECT_TIMEOUT}" \
  "${HEALTH_TIMEOUT}" \
  "${HEALTH_FAIL_THRESHOLD}" \
  "${READ_TIMEOUT}" \
  "${HEALTH_INTERVAL}" <<'PY'
import os, re, sys
from pathlib import Path

(
    proxy_path,
    monitor_path,
    newapi_path,
    urls_csv,
    dp_count,
    health_path,
    probe_path,
    api_key_file,
    overload_delta,
    connect_timeout,
    health_timeout,
    health_fail_threshold,
    read_timeout,
    health_interval,
) = sys.argv[1:15]

def atomic_write(path_str: str, content: str) -> None:
    p = Path(path_str)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)

# 1. sglang-sticky-proxy.service (canonical DP=N Gizlang unit, no legacy vast-ssh-tunnel dependency)
proxy_unit = f"""[Unit]
Description=Gizlang DP={dp_count} Sticky Prefix-Cache Affinity Reverse Proxy (:30000)
After=network-online.target frps.service
Wants=network-online.target frps.service

[Service]
Type=simple
WorkingDirectory=/opt/sglang
ExecStart=/usr/bin/python3 /opt/sglang/sglang_sticky_proxy.py --host 127.0.0.1 --port 30000 --backends {urls_csv} --api-key-file {api_key_file} --overload-delta {overload_delta} --connect-timeout {connect_timeout} --health-timeout {health_timeout} --health-fail-threshold {health_fail_threshold} --read-timeout {read_timeout} --health-interval {health_interval} --health-path {health_path}
Restart=always
RestartSec=2
LimitNOFILE=65536
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""
atomic_write(proxy_path, proxy_unit)

# 2. tps-latency-monitor.service (update --sglang-urls and ensure --probe-path)
mtxt = Path(monitor_path).read_text(encoding="utf-8")
if "--sglang-urls " not in mtxt:
    raise RuntimeError("Missing --sglang-urls flag in tps-latency-monitor.service")
mtxt = re.sub(r"--sglang-urls\s+\S+", f"--sglang-urls {urls_csv}", mtxt, count=1)
if "--probe-path " in mtxt:
    mtxt = re.sub(r"--probe-path\s+\S+", f"--probe-path {probe_path}", mtxt, count=1)
else:
    mtxt = re.sub(
        r"(?m)^(ExecStart=.*)$",
        rf"\1 --probe-path {probe_path}",
        mtxt,
        count=1,
    )
atomic_write(monitor_path, mtxt)

# 3. new-api.service (remove stale vast-ssh-tunnel.service from After=/Wants= so restart won't revive it)
ntxt = Path(newapi_path).read_text(encoding="utf-8")
ntxt = re.sub(r"(?m)^Description=.*$", f"Description=new-api LLM Gateway (Qwen4 Gizlang DP={dp_count} via frps sticky proxy)", ntxt, count=1)
ntxt = re.sub(r"(?m)^(After=.*)\bvast-ssh-tunnel\.service\b ?", r"\1", ntxt)
ntxt = re.sub(r"(?m)^(Wants=.*)\bvast-ssh-tunnel\.service\b ?", r"\1", ntxt)
# Clean any duplicate/trailing spaces on After=/Wants= lines
ntxt = re.sub(r"(?m)^(After|Wants)=(.*)$", lambda m: f"{m.group(1)}={' '.join(m.group(2).split())}", ntxt)
atomic_write(newapi_path, ntxt)
PY

if ! systemd-analyze verify "${PROXY_UNIT}" "${MONITOR_UNIT}" "${NEWAPI_UNIT}"; then
  rollback_units
  echo "ERROR: systemd-analyze verify failed; rolled back systemd units." >&2
  exit 1
fi
echo "Updated and verified systemd units."

# Step (d): WAL-safe online backup of one-api.db and atomic channel + abilities update
# CRITICAL: ONLY Channel #4 (sticky proxy :30000) is enabled; legacy bypass Channels #2/#3 and #1 stay DISABLED!
echo "Backing up ${NEWAPI_DB} to ${DB_BACKUP_PATH} and updating channels/abilities (Channel #4 ONLY enabled)..."
/usr/bin/python3 - \
  "${NEWAPI_DB}" \
  "${DB_BACKUP_PATH}" \
  "${MODEL}" \
  "${MODELS_CSV}" \
  "${MODEL_MAPPING_JSON}" <<'PY'
import os, sqlite3, sys

db_path, bak_path, target_model, models_csv, model_mapping_json = sys.argv[1:6]
models_list = [m.strip() for m in models_csv.split(",") if m.strip()]

# 1. WAL-safe SQLite online backup
src_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)
dst_conn = sqlite3.connect(bak_path)
try:
    src_conn.backup(dst_conn)
finally:
    dst_conn.close()
    src_conn.close()
os.chmod(bak_path, 0o600)
print(f"Created SQLite online backup: {bak_path} ({os.path.getsize(bak_path)} bytes)")

# 2. Atomic update of channels and abilities
conn = sqlite3.connect(db_path, timeout=15.0, isolation_level=None)
try:
    conn.execute("PRAGMA busy_timeout = 15000")
    conn.execute("BEGIN IMMEDIATE")

    # Channel 4 ONLY serves traffic through sglang-sticky-proxy (:30000)
    cur4 = conn.execute(
        """
        UPDATE channels
           SET name = ?,
               type = ?,
               status = ?,
               priority = ?,
               base_url = ?,
               models = ?,
               model_mapping = ?,
               test_model = ?
         WHERE id = 4
        """,
        (
            "vast-dp8-gizlang-sticky-router",
            63,
            1,
            30,
            "http://127.0.0.1:30000",
            models_csv,
            model_mapping_json,
            target_model,
        ),
    )
    if cur4.rowcount != 1:
        raise RuntimeError(f"Expected 1 row updated for channel id=4, got {cur4.rowcount}")

    row4 = conn.execute(
        'SELECT COALESCE("group", \'default\'), COALESCE(weight, 100), COALESCE(tag, \'\') FROM channels WHERE id = 4'
    ).fetchone()
    grp_csv, weight, tag = row4
    groups = [g.strip() for g in grp_csv.split(",") if g.strip()] or ["default"]

    conn.execute("DELETE FROM abilities WHERE channel_id = 4")
    for grp in groups:
        for m in models_list:
            conn.execute(
                'INSERT OR REPLACE INTO abilities ("group", model, channel_id, enabled, priority, weight, tag) '
                "VALUES (?, ?, 4, 1, 30, ?, ?)",
                (grp, m, weight, tag),
            )

    # CRITICAL: Keep legacy direct-bypass Channels #2 (vast-gpu0-gizlang), #3 (vast-gpu1-gizlang),
    # and Channel #1 (packet-rtx6000-gpu1) strictly DISABLED (status=2, abilities.enabled=0)
    conn.execute("UPDATE channels SET status = 2 WHERE id IN (1, 2, 3)")
    conn.execute("UPDATE abilities SET enabled = 0 WHERE channel_id IN (1, 2, 3)")

    # Self-verify invariants inside the transaction before commit
    bad_ch = conn.execute(
        "SELECT id, status FROM channels WHERE id IN (1, 2, 3) AND status != 2"
    ).fetchall()
    bad_ab = conn.execute(
        "SELECT channel_id, model, enabled FROM abilities WHERE channel_id IN (1, 2, 3) AND enabled != 0"
    ).fetchall()
    if bad_ch or bad_ab:
        raise RuntimeError(f"Legacy channel disable invariant failed: bad_ch={bad_ch}, bad_ab={bad_ab}")

    conn.execute("COMMIT")
    print("SQLite channels & abilities updated atomically (Channel #4 enabled; Channels #1/#2/#3 disabled).")
except Exception:
    try:
        conn.execute("ROLLBACK")
    except Exception:
        pass
    raise
finally:
    conn.close()
PY

# Step (e): Reload systemd and restart services
echo ""
echo "Reloading systemd and restarting sglang-sticky-proxy, tps-latency-monitor, new-api..."
systemctl daemon-reload
systemctl restart sglang-sticky-proxy.service
systemctl restart tps-latency-monitor.service new-api.service

# Step (f): Wait up to 20s and print live :30000/healthz, :30090/status, and new-api channel rows
echo ""
echo "Waiting up to 20s for sticky proxy (${PROXY_URL}/healthz) and TPS monitor (${MONITOR_URL}/status)..."
DEADLINE=$(( $(date +%s) + 20 ))
PROXY_OK="false"
HEALTHZ_JSON=""

while true; do
  HEALTHZ_JSON="$(curl -sS --max-time 3 "${PROXY_URL}/healthz" 2>/dev/null || true)"
  if [[ -n "${HEALTHZ_JSON}" ]]; then
    if /usr/bin/python3 - "${HEALTHZ_JSON}" "${ACTIVE_COUNT}" <<'PY'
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
      PROXY_OK="true"
      break
    fi
  fi
  if [[ "$(date +%s)" -ge "${DEADLINE}" ]]; then
    break
  fi
  sleep 0.5
done

# Give TPS monitor any remaining budget up to deadline to publish cycle >= 1
STATUS_JSON=""
while true; do
  STATUS_JSON="$(curl -sS --max-time 3 "${MONITOR_URL}/status" 2>/dev/null || true)"
  if [[ -n "${STATUS_JSON}" ]]; then
    if /usr/bin/python3 - "${STATUS_JSON}" "${ACTIVE_COUNT}" <<'PY'
import json, sys
try:
    d = json.loads(sys.argv[1])
    l4 = d.get("layer4_tunnel") or {}
    ok = int(d.get("cycle", 0)) >= 1 and int(l4.get("total_backends", -1)) == int(sys.argv[2])
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PY
    then
      break
    fi
  fi
  if [[ "$(date +%s)" -ge "${DEADLINE}" ]]; then
    break
  fi
  sleep 0.5
done

echo ""
echo "=== Live Sticky Proxy (:30000/healthz) ==="
echo "${HEALTHZ_JSON:-<no response>}"

echo ""
echo "=== Live TPS Monitor (:30090/status summary) ==="
/usr/bin/python3 - "${STATUS_JSON}" <<'PY'
import json, sys
raw = sys.argv[1]
if not raw:
    print("<no response>")
    sys.exit(0)
try:
    d = json.loads(raw)
    summary = {
        "iso_time": d.get("iso_time"),
        "cycle": d.get("cycle"),
        "primary_state": (d.get("diagnosis") or {}).get("primary_state"),
        "active_states": (d.get("diagnosis") or {}).get("active_states"),
        "layer2_proxy": {
            k: (d.get("layer2_proxy") or {}).get(k)
            for k in ("available", "healthy_backends", "total_backends", "overload_delta")
        },
        "layer4_tunnel": {
            k: (d.get("layer4_tunnel") or {}).get(k)
            for k in ("total_backends", "reachable_backends", "slow_backends", "timeout_backends", "unreachable_backends", "tunnel_degraded")
        },
        "layer4_backends": {
            url: {
                "status": b.get("status"),
                "probe_path": b.get("probe_path"),
                "http_status": b.get("http_status"),
                "probe_rtt_ms": b.get("probe_rtt_ms"),
            }
            for url, b in ((d.get("layer4_tunnel") or {}).get("backends") or {}).items()
        },
    }
    print(json.dumps(summary, indent=2))
except Exception as exc:
    print(f"<parse error: {exc}>")
    print(raw[:1000])
PY

echo ""
echo "=== Live new-api channels (SQLite) ==="
sqlite3 -header -column "${NEWAPI_DB}" \
  "SELECT id, name, type, status, priority, base_url, models, model_mapping, test_model FROM channels ORDER BY id;"

echo ""
echo "=== Live new-api abilities (SQLite) ==="
sqlite3 -header -column "${NEWAPI_DB}" \
  'SELECT "group", model, channel_id, enabled, priority, weight FROM abilities ORDER BY channel_id, model;'

echo ""
echo "=== Systemd Service States ==="
for svc in sglang-sticky-proxy.service tps-latency-monitor.service new-api.service vast-ssh-tunnel.service; do
  st="$(systemctl is-active "${svc}" 2>/dev/null || true)"
  echo "  ${svc}: ${st}"
done

if [[ "${PROXY_OK}" != "true" ]]; then
  echo ""
  echo "ERROR: Sticky proxy did not reach ${ACTIVE_COUNT}/${ACTIVE_COUNT} healthy backends within 20s!" >&2
  curl -sS --max-time 3 "${PROXY_URL}/proxy-stats" || true
  exit 1
fi

echo ""
echo "=== Gizlang DP=${ACTIVE_COUNT} Cutover COMPLETE ==="
