#!/usr/bin/env bash
# Permanent VRAM-aware Max-TPS GizLang worker launcher (DP=8 CandA flags, non-interactive GIZ_YES=1)
set -u
export GIZ_YES=1
export HOME=/root
unset PROFILE

MODEL_ALIAS="gizai/Qwen4-35B-A3B-Gizlang-NV4"
MODELS_ROOT="/opt/giz-models"
MODEL_DIR="/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4"
API_KEY_FILE="/opt/giz-ai/api_key.txt"
CACHE_ROOT="/dev/shm/giz-cache"
PERSISTENT_TUNE_DIR="/opt/giz-ai/tune"
RESERVE=268435456
SLOTS=32
QUEUE=128
KV="nv4"
ROWS=2048
FUSE="conv,nv"
RECALL=0
CONTEXT=262144
VRAM_CLEAR_MAX_MIB=500
VRAM_WAIT_TIMEOUT_SEC=60

GPU_IDX="${1:-0}"
SLOT="a"
NUM_GPUS=8
WORKERS_PER_GPU=1
BASE_PORT=30001
PORT=$(( BASE_PORT + GPU_IDX ))
GPU_CACHE="${CACHE_ROOT}/gpu${GPU_IDX}"
SLOT_TAG=""
PID_FILE="/var/run/giz-gpu${GPU_IDX}.pid"

mkdir -p "${CACHE_ROOT}/weights" "${CACHE_ROOT}/tune" "${PERSISTENT_TUNE_DIR}" "${GPU_CACHE}" /var/run
ln -sfn "${CACHE_ROOT}/weights" "${GPU_CACHE}/weights"
ln -sfn "${CACHE_ROOT}/tune" "${GPU_CACHE}/tune"

# Guard against stale PID reuse across container restarts:
# verify /proc/<pid>/cmdline matches this exact giz worker AND --port before trusting PID_FILE.
if [ -f "${PID_FILE}" ]; then
    OLD_PID="$(tr -dc '0-9' < "${PID_FILE}" 2>/dev/null || true)"
    if [ -n "${OLD_PID}" ] && [ "${OLD_PID}" != "$$" ] && [ -r "/proc/${OLD_PID}/cmdline" ] \
        && tr '\0' ' ' < "/proc/${OLD_PID}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)"; then
        echo "[launch_gpu] GPU ${GPU_IDX}${SLOT_TAG} (:${PORT}) already running (verified pid=${OLD_PID}); skipping."
        exit 0
    else
        echo "[launch_gpu] Removing stale PID file ${PID_FILE} (pid=${OLD_PID:-empty} is dead or does not match giz --port ${PORT})."
        rm -f "${PID_FILE}"
    fi
fi

# Fallback pgrep guard so a live worker on this exact port is never double-launched even if PID_FILE is missing
EXISTING_PID="$(pgrep -f "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | head -n 1 || true)"
if [ -n "${EXISTING_PID}" ]; then
    printf '%s\n' "${EXISTING_PID}" > "${PID_FILE}"
    echo "[launch_gpu] GPU ${GPU_IDX}${SLOT_TAG} (:${PORT}) already running (pgrep pid=${EXISTING_PID}); skipping."
    exit 0
fi

if [ -x "/opt/giz-ai/bin/gizlang" ] && [ ! -e "/opt/giz-ai/bin/giz" ]; then
    ln -sfn "/opt/giz-ai/bin/gizlang" "/opt/giz-ai/bin/giz"
elif [ -x "/opt/giz-ai/bin/giz" ] && [ ! -e "/opt/giz-ai/bin/gizlang" ]; then
    ln -sfn "/opt/giz-ai/bin/giz" "/opt/giz-ai/bin/gizlang"
fi

GIZ_BIN="/opt/giz-ai/bin/giz"
if [ ! -x "${GIZ_BIN}" ] && [ -x "/opt/giz-ai/bin/gizlang" ]; then
    GIZ_BIN="/opt/giz-ai/bin/gizlang"
elif [ ! -x "${GIZ_BIN}" ] && [ -x "/opt/giz-ai/giz" ]; then
    GIZ_BIN="/opt/giz-ai/giz"
fi

GIZ_YES=1 HOME=/root "${GIZ_BIN}" component add llm || true

API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"

# Dynamic GIZLANG_AI_GB (~76% of /dev/shm divided across NUM_GPUS, clamped 8..36)
CACHE_GB=18
SHM_GB="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9')"
if [ -n "${SHM_GB}" ] && [ "${SHM_GB}" -gt 0 ]; then
    CACHE_GB=$(( (SHM_GB * 76 + 50 * NUM_GPUS) / (100 * NUM_GPUS) ))
    [ "${CACHE_GB}" -lt 8 ] && CACHE_GB=8
    [ "${CACHE_GB}" -gt 36 ] && CACHE_GB=36
fi

# Compute GPU NUMA node + disjoint physical CPU slice (up to 12 cores/worker)
NODE="0"
CPU_LIST=""
if command -v python3 >/dev/null 2>&1; then
    read -r NODE CPU_LIST < <(
        python3 - "${GPU_IDX}" "${SLOT}" "${WORKERS_PER_GPU}" "${NUM_GPUS}" <<'PY_NUMA_PIN' 2>/dev/null || echo "0 "
import os, subprocess, sys

gpu_idx = int(sys.argv[1])
slot = sys.argv[2].strip().lower()
workers_per_gpu = max(1, int(sys.argv[3]))
num_gpus = max(1, int(sys.argv[4]))
slot_ord = 1 if (workers_per_gpu > 1 and slot == "b") else 0

def parse_cpulist(spec: str) -> list[int]:
    out = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out

def format_cpulist(cpus: list[int]) -> str:
    if not cpus:
        return ""
    cpus = sorted(set(cpus))
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)

gpu_numa = {}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        g = int(parts[0])
        raw_bdf = parts[1].lower()
        bdf = raw_bdf[4:] if raw_bdf.startswith("00000000:") else raw_bdf
        node = 0
        for cand in (f"/sys/bus/pci/devices/{bdf}/numa_node", f"/sys/bus/pci/devices/{raw_bdf}/numa_node"):
            if os.path.isfile(cand):
                try:
                    val = int(open(cand).read().strip())
                    if val >= 0:
                        node = val
                        break
                except Exception:
                    pass
        gpu_numa[g] = node
except Exception:
    pass

if not gpu_numa:
    for g in range(num_gpus):
        gpu_numa[g] = 0

node = gpu_numa.get(gpu_idx, 0)
same_node_gpus = sorted(g for g, n in gpu_numa.items() if n == node)
if gpu_idx not in same_node_gpus:
    same_node_gpus.append(gpu_idx)
    same_node_gpus.sort()

rank_in_node = same_node_gpus.index(gpu_idx) * workers_per_gpu + slot_ord
workers_on_node = max(1, len(same_node_gpus) * workers_per_gpu)

try:
    allowed = sorted(os.sched_getaffinity(0))
except Exception:
    allowed = list(range(os.cpu_count() or 1))
allowed_set = set(allowed)

node_cpus = []
cpulist_path = f"/sys/devices/system/node/node{node}/cpulist"
if os.path.isfile(cpulist_path):
    try:
        node_cpus = [c for c in parse_cpulist(open(cpulist_path).read()) if c in allowed_set]
    except Exception:
        node_cpus = []
if not node_cpus:
    node_cpus = allowed

per_worker = min(12, max(1, len(node_cpus) // workers_on_node))
start = (rank_in_node * per_worker) % max(1, len(node_cpus))
chosen = [node_cpus[(start + i) % len(node_cpus)] for i in range(min(per_worker, len(node_cpus)))]
print(f"{node} {format_cpulist(chosen)}")
PY_NUMA_PIN
    )
fi
NODE="${NODE:-0}"

# CRITICAL: taskset MUST come AFTER numactl so numactl does not overwrite CPU_LIST!
PIN_CMD=()
if command -v numactl >/dev/null 2>&1 && numactl --cpunodebind="${NODE}" true >/dev/null 2>&1; then
    PIN_CMD=(numactl --cpunodebind="${NODE}")
fi
if [ -n "${CPU_LIST}" ] && command -v taskset >/dev/null 2>&1; then
    if ${PIN_CMD[@]+"${PIN_CMD[@]}"} taskset -c "${CPU_LIST}" true >/dev/null 2>&1; then
        PIN_CMD+=(taskset -c "${CPU_LIST}")
    fi
fi

# Wait until target GPU VRAM is clear (<500 MiB) so cold/warm restarts never fall back to host memory
if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_DEADLINE=$(( $(date +%s) + VRAM_WAIT_TIMEOUT_SEC ))
    while true; do
        VRAM_USED_MIB="$(nvidia-smi -i "${GPU_IDX}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)"
        if [ -z "${VRAM_USED_MIB}" ] || [ "${VRAM_USED_MIB}" -lt "${VRAM_CLEAR_MAX_MIB}" ]; then
            break
        fi
        if [ "$(date +%s)" -ge "${VRAM_DEADLINE}" ]; then
            echo "[launch_gpu] WARNING: GPU ${GPU_IDX} VRAM still ${VRAM_USED_MIB} MiB (>= ${VRAM_CLEAR_MAX_MIB} MiB) after ${VRAM_WAIT_TIMEOUT_SEC}s; proceeding." >&2
            break
        fi
        echo "[launch_gpu] Waiting for GPU ${GPU_IDX} VRAM to clear (${VRAM_USED_MIB} MiB >= ${VRAM_CLEAR_MAX_MIB} MiB)..."
        sleep 1
    done
fi

printf '%s\n' "$$" > "${PID_FILE}"

exec env \
    GIZ_YES=1 \
    HOME=/root \
    CUDA_VISIBLE_DEVICES="${GPU_IDX}" \
    GIZ_AI_API_KEY="${API_KEY}" \
    GIZLANG_MODELS="${MODELS_ROOT}" \
    GIZLANG_CACHE="${GPU_CACHE}" \
    GIZLANG_AI_GB="${CACHE_GB}" \
${PIN_CMD[@]+"${PIN_CMD[@]}"} \
"${GIZ_BIN}" ai serve \
--host 127.0.0.1 \
--port "${PORT}" \
--reserve "${RESERVE}" \
--slots "${SLOTS}" \
--queue "${QUEUE}" \
--kv "${KV}" \
--rows "${ROWS}" \
--fuse "${FUSE}" \
--recall "${RECALL}" \
--context "${CONTEXT}" \
"${MODEL_ALIAS}=${MODEL_DIR}"
