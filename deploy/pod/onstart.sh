#!/usr/bin/env bash
# Permanent idempotent VRAM-aware Max-TPS GizLang DP=8 + Direct TLS FRP recovery script
set -u
export GIZ_YES=1
export HOME=/root
unset PROFILE

NUM_GPUS=8
MODEL_ALIAS="gizai/Qwen4-35B-A3B-Gizlang-NV4"
MODELS_ROOT="/opt/giz-models"
MODEL_DIR="/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4"
API_KEY_FILE="/opt/giz-ai/api_key.txt"
CACHE_ROOT="/dev/shm/giz-cache"
PERSISTENT_TUNE_DIR="/opt/giz-ai/tune"
LAUNCH_GPU="/opt/giz-ai/launch_gpu.sh"
LOG_DIR="/var/log/giz"
BASE_PORT_A=30001
BASE_PORT_B=30051
RESERVE=268435456
SLOTS=32
QUEUE=128
KV="nv4"
ROWS=2048
FUSE="conv,nv"
RECALL=0
CONTEXT=262144

mkdir -p "${LOG_DIR}" "${CACHE_ROOT}/weights" "${CACHE_ROOT}/tune" "${PERSISTENT_TUNE_DIR}" /var/log /var/run

# Belt-and-suspenders: clean stale /var/run/giz-gpu*.pid files left on container overlay across restarts
# (Docker reuses low PIDs; never keep a PID file unless /proc/<pid>/cmdline matches a live giz worker)
for _pidf in /var/run/giz-gpu*.pid; do
    [ -f "${_pidf}" ] || continue
    _old_pid="$(tr -dc '0-9' < "${_pidf}" 2>/dev/null || true)"
    _expected_pat='giz'
    _bname="$(basename "${_pidf}")"
    if [[ "${_bname}" =~ ^giz-gpu([0-9]+)([ab]?)\.pid$ ]]; then
        _gidx="${BASH_REMATCH[1]}"
        _gslot="${BASH_REMATCH[2]}"
        if [ "${_gslot}" = "b" ]; then
            _exp_port=$(( BASE_PORT_B + 10#${_gidx} ))
        else
            _exp_port=$(( BASE_PORT_A + 10#${_gidx} ))
        fi
        _expected_pat="giz.*--port[[:space:]]+${_exp_port}([[:space:]]|$)"
    fi
    if [ -z "${_old_pid}" ] || [ ! -r "/proc/${_old_pid}/cmdline" ] \
        || ! tr '\0' ' ' < "/proc/${_old_pid}/cmdline" 2>/dev/null | grep -qE "${_expected_pat}"; then
        echo "[onstart] Removing stale PID file ${_pidf} (pid=${_old_pid:-empty} not matching ${_expected_pat})."
        rm -f "${_pidf}"
    fi
done

if [ -x "/opt/giz-ai/bin/gizlang" ] && [ ! -e "/opt/giz-ai/bin/giz" ]; then
    ln -sfn "/opt/giz-ai/bin/gizlang" "/opt/giz-ai/bin/giz"
elif [ -x "/opt/giz-ai/bin/giz" ] && [ ! -e "/opt/giz-ai/bin/gizlang" ]; then
    ln -sfn "/opt/giz-ai/bin/giz" "/opt/giz-ai/bin/gizlang"
fi

GIZ_BIN=""
if [ -x "/opt/giz-ai/bin/giz" ]; then
    GIZ_BIN="/opt/giz-ai/bin/giz"
elif [ -x "/opt/giz-ai/bin/gizlang" ]; then
    GIZ_BIN="/opt/giz-ai/bin/gizlang"
elif [ -x "/opt/giz-ai/giz" ]; then
    GIZ_BIN="/opt/giz-ai/giz"
elif command -v giz >/dev/null 2>&1; then
    GIZ_BIN="$(command -v giz)"
else
    echo "[onstart] ERROR: giz/gizlang binary not found" >&2
    exit 1
fi

GIZ_YES=1 HOME=/root "${GIZ_BIN}" component add llm || true

if [ ! -f "${API_KEY_FILE}" ]; then
    echo "[onstart] ERROR: missing ${API_KEY_FILE}" >&2
    exit 1
fi
API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"

if [ ! -x "${LAUNCH_GPU}" ]; then
    echo "[onstart] ERROR: missing executable ${LAUNCH_GPU}" >&2
    exit 1
fi

# Ensure sshd and flock-guarded FRP supervisor are alive immediately (detached via setsid!)
if ! pgrep -x sshd >/dev/null 2>&1; then
    (service ssh start || /usr/sbin/sshd) >/dev/null 2>&1 || true
fi
if [ -x /opt/frp/run_frpc.sh ] && [ -f /opt/frp/frpc.toml ]; then
    (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
fi

# Restore persistent kernel .tune files into /dev/shm cache after container restart
if compgen -G "${PERSISTENT_TUNE_DIR}/*.tune" >/dev/null 2>&1; then
    cp -au "${PERSISTENT_TUNE_DIR}"/*.tune "${CACHE_ROOT}/tune/" 2>/dev/null || true
fi

persist_tune_files() {
    mkdir -p "${PERSISTENT_TUNE_DIR}" "${CACHE_ROOT}/tune"
    local f bname
    for search_dir in "${MODEL_DIR}/tune" "${CACHE_ROOT}/tune" "${CACHE_ROOT}/gpu0" "${CACHE_ROOT}/gpu0a" "${MODEL_DIR}"; do
        [ -d "${search_dir}" ] || continue
        while IFS= read -r -d '' f; do
            bname="$(basename "${f}")"
            [ "${f}" != "${PERSISTENT_TUNE_DIR}/${bname}" ] && cp -au "${f}" "${PERSISTENT_TUNE_DIR}/${bname}" 2>/dev/null || true
            [ "${f}" != "${CACHE_ROOT}/tune/${bname}" ] && cp -au "${f}" "${CACHE_ROOT}/tune/${bname}" 2>/dev/null || true
        done < <(find "${search_dir}" -maxdepth 3 -type f -name '*.tune' -print0 2>/dev/null || true)
    done
}

port_is_ready() {
    local port="$1"
    local body
    body="$(curl -fsS --max-time 3 "http://127.0.0.1:${port}/health" 2>/dev/null || true)"
    if [ -n "${body}" ]; then
        if printf '%s' "${body}" | grep -Eq '"ready"[[:space:]]*:[[:space:]]*true'; then
            return 0
        fi
        if printf '%s' "${body}" | grep -Eq '"ready"[[:space:]]*:[[:space:]]*false'; then
            return 1
        fi
        return 0
    fi
    curl -fsS --max-time 3 -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1 && return 0
    return 1
}

port_is_listening() {
    local port="$1"
    pgrep -f "giz.*--port[[:space:]]+${port}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | grep -q . && return 0
    if command -v ss >/dev/null 2>&1; then
        ss -H -ltn "sport = :${port}" 2>/dev/null | grep -q . && return 0
    fi
    port_is_ready "${port}"
}

wait_for_port_ready() {
    local port="$1"
    local timeout_sec="${2:-240}"
    local deadline=$(( $(date +%s) + timeout_sec ))
    while [ "$(date +%s)" -lt "${deadline}" ]; do
        if port_is_ready "${port}"; then
            return 0
        fi
        sleep 2
    done
    return 1
}

persist_tune_files
HAS_TUNE=0
if compgen -G "${PERSISTENT_TUNE_DIR}/*.tune" >/dev/null 2>&1 \
   || compgen -G "${MODEL_DIR}/tune/*.tune" >/dev/null 2>&1 \
   || compgen -G "${CACHE_ROOT}/tune/*.tune" >/dev/null 2>&1; then
    HAS_TUNE=1
fi

start_gpu_worker() {
    local idx="$1"
    local port=$(( BASE_PORT_A + idx ))
    local log_file="${LOG_DIR}/gpu${idx}.log"
    if port_is_listening "${port}"; then
        echo "[onstart] GPU ${idx} (:${port}) already running; skipping."
        return 0
    fi
    echo "[onstart] Launching GPU ${idx} on 127.0.0.1:${port} (DP=8 reserve=${RESERVE} kv=${KV} rows=${ROWS} fuse=${FUSE} recall=${RECALL} slots=${SLOTS} queue=${QUEUE} context=${CONTEXT})..."
    (setsid "${LAUNCH_GPU}" "${idx}" </dev/null >>"${log_file}" 2>&1 &)
}

start_gpu_worker 0
if [ "${HAS_TUNE}" -eq 0 ] && [ "${NUM_GPUS}" -gt 1 ]; then
    echo "[onstart] Waiting for GPU 0 warmup so fused .tune cache is created once..."
    wait_for_port_ready "${BASE_PORT_A}" 300 || echo "[onstart] WARNING: GPU 0 health wait timed out; continuing." >&2
    persist_tune_files
fi

for (( i=1; i<NUM_GPUS; i++ )); do
    start_gpu_worker "${i}"
done

PIDS=()
for (( i=0; i<NUM_GPUS; i++ )); do
    (wait_for_port_ready "$(( BASE_PORT_A + i ))" 240) &
    PIDS+=($!)
done
if [ "${#PIDS[@]}" -gt 0 ]; then
    wait "${PIDS[@]}" || true
fi

HEALTHY=0
for (( i=0; i<NUM_GPUS; i++ )); do
    p=$(( BASE_PORT_A + i ))
    if port_is_ready "${p}"; then
        HEALTHY=$(( HEALTHY + 1 ))
    fi
done
persist_tune_files
echo "[onstart] Gizlang DP=8 workers ready: ${HEALTHY}/${NUM_GPUS}"
