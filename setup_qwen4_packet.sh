#!/usr/bin/env bash
# ==============================================================================
# Packet.ai 1x RTX PRO 6000 (96 GB GDDR7 ECC, Blackwell SM120, Dynamic $0.76/hr)
# Native vLLM installer & server launcher for Qwen/Qwen4-35B-A3B-FP8
#
# Target environment:
#   Linux Kubernetes GPU pod (SSH + root/sudo, NO Docker-in-Docker)
#   Hardware: 1x RTX PRO 6000 (96 GB VRAM), 6 vCPU, 96 GB RAM, 150 GB NVMe
#
# Environment overrides (optional):
#   MODEL=Qwen/Qwen4-35B-A3B-FP8     Model ID or local path
#   PORT=8000                        HTTP listen port (bound on 0.0.0.0)
#   MAX_MODEL_LEN=262144             Max context length
#   MAX_NUM_SEQS=64                  Avoids vLLM #72161 host-RAM pin bug (default 1024)
#   GPU_MEM_UTIL=0.92                GPU memory utilization fraction
#   PROFILE=concurrency              'concurrency' (default: PLE in 96 GB host RAM)
#                                    or 'speed' (PLE on GPU VRAM)
#   HF_HOME=...                      Auto: /mnt/storage/huggingface if mounted,
#                                    else /root/.cache/huggingface (or $HOME/.cache/huggingface)
#   VLLM_API_KEY=...                 Auto-generated 32-byte hex key -> /opt/vllm/api_key.txt
#   HF_TOKEN=...                     Optional Hugging Face token
#   FORCE_INSTALL=1                  Bypass host CUDA < 13.0 version guard
#   SKIP_INSTALL=1                   Skip uv pip install (fast restart / profile switch)
#   SKIP_WAIT=1                      Do not block waiting for /health after launch
#   WAIT_TIMEOUT=900                 Seconds to poll /health before returning
#   USE_TMUX=1                       Use tmux if installed (0 forces nohup)
#
# Quick management commands:
#   Logs:     tail -f /opt/vllm/vllm.log
#   Tmux:     tmux attach -t vllm
#   Status:   ps -fp "$(cat /opt/vllm/vllm.pid)" && curl -sf http://127.0.0.1:8000/health && echo " OK"
#   Stop:     kill "$(cat /opt/vllm/vllm.pid)"
#   API key:  cat /opt/vllm/api_key.txt
#   Restart:  SKIP_INSTALL=1 PROFILE=speed bash setup_qwen4_packet.sh
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# Configuration & defaults
# ------------------------------------------------------------------------------
VLLM_DIR="/opt/vllm"
LOG_FILE="${VLLM_DIR}/vllm.log"
PID_FILE="${VLLM_DIR}/vllm.pid"
API_KEY_FILE="${VLLM_DIR}/api_key.txt"
RUN_SCRIPT="${VLLM_DIR}/run_vllm.sh"

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
PROFILE="${PROFILE:-concurrency}"
FORCE_INSTALL="${FORCE_INSTALL:-0}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
SKIP_WAIT="${SKIP_WAIT:-0}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
USE_TMUX="${USE_TMUX:-1}"

case "${PROFILE}" in
  concurrency)
    # Keeps PLE tables in 96 GB host RAM for maximum GPU KV-cache & subagent concurrency
    ENGRAM_CONFIG='{"cpu_offload":true,"disk_offload":false}'
    ;;
  speed)
    # Keeps PLE tables in GPU VRAM for lowest single-stream decode latency
    ENGRAM_CONFIG='{"cpu_offload":false}'
    ;;
  *)
    echo "[ERROR] Invalid PROFILE='${PROFILE}'. Expected 'concurrency' or 'speed'." >&2
    exit 1
    ;;
esac

if [[ -z "${HF_HOME:-}" ]]; then
  if grep -qs ' /mnt/storage ' /proc/mounts 2>/dev/null || { [[ -d /mnt/storage ]] && [[ -w /mnt/storage ]]; }; then
    HF_HOME="/mnt/storage/huggingface"
  elif [[ "$(id -u)" -eq 0 ]]; then
    HF_HOME="/root/.cache/huggingface"
  else
    HF_HOME="${HOME}/.cache/huggingface"
  fi
fi

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    echo "[WARN] Not running as root and 'sudo' is unavailable; ${VLLM_DIR} must already be writable." >&2
  fi
fi

# ------------------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------------------
is_pid_alive() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  if [[ -r "/proc/${pid}/stat" ]]; then
    local state
    state="$(sed 's/.*) //' "/proc/${pid}/stat" 2>/dev/null | awk '{print $1}' || true)"
    [[ "${state}" != "Z" && "${state}" != "X" ]] || return 1
  fi
  return 0
}

generate_api_key() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  elif [[ -x "${VLLM_DIR}/bin/python" ]]; then
    "${VLLM_DIR}/bin/python" -c "import secrets; print(secrets.token_hex(32))"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c "import secrets; print(secrets.token_hex(32))"
  else
    od -An -tx1 -N32 /dev/urandom | tr -d ' \n'
    echo
  fi
}

free_disk_gb() {
  local target="$1"
  while [[ ! -e "${target}" && "${target}" != "/" ]]; do
    target="$(dirname "${target}")"
  done
  df -Pk "${target}" | LC_NUMERIC=C awk 'NR==2 {printf "%.1f", $4/1024/1024}'
}

# ------------------------------------------------------------------------------
# 1. Preflight checks (GPU, Host CUDA Version, RAM, Disk)
# ------------------------------------------------------------------------------
echo "=============================================================================="
echo " Packet.ai 1x RTX PRO 6000 — Qwen4-35B-A3B-FP8 Native vLLM Setup"
echo "=============================================================================="

if ! command -v curl >/dev/null 2>&1; then
  echo "[ERROR] 'curl' is required. Install it first (e.g. apt-get update && apt-get install -y curl)." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] 'nvidia-smi' not found. Confirm this pod has an NVIDIA GPU attached." >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
CUDA_VERSION="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
RAM_TOTAL_GB="$(LC_NUMERIC=C awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
RAM_AVAIL_GB="$(LC_NUMERIC=C awk '/MemAvailable:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
VCPU_COUNT="$(nproc 2>/dev/null || echo "unknown")"
ROOT_FREE_GB="$(free_disk_gb /)"
HF_FREE_GB="$(free_disk_gb "${HF_HOME}")"

echo "[Preflight] GPU / VRAM / Driver : ${GPU_INFO}"
echo "[Preflight] Host CUDA Version   : ${CUDA_VERSION:-UNKNOWN}"
echo "[Preflight] Host RAM / vCPU     : ${RAM_TOTAL_GB} GB total (${RAM_AVAIL_GB} GB avail) / ${VCPU_COUNT} vCPU"
echo "[Preflight] Free Disk (/)       : ${ROOT_FREE_GB} GB"
echo "[Preflight] Free Disk (HF_HOME) : ${HF_FREE_GB} GB (${HF_HOME})"
echo "[Preflight] Profile / Model     : ${PROFILE} / ${MODEL}"
echo "------------------------------------------------------------------------------"

# Host CUDA version guard
if [[ -z "${CUDA_VERSION}" ]]; then
  echo "[WARN] Could not parse Host CUDA Version from nvidia-smi output." >&2
  if [[ "${FORCE_INSTALL}" != "1" ]]; then
    echo "[ERROR] Aborting preflight. Re-run with FORCE_INSTALL=1 to override." >&2
    exit 1
  fi
else
  CUDA_MAJOR="${CUDA_VERSION%%.*}"
  CUDA_MINOR="${CUDA_VERSION#*.}"
  if (( 10#${CUDA_MAJOR} < 13 )); then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    echo "[ERROR] Host NVIDIA driver reports CUDA ${CUDA_VERSION} (< 13.0)." >&2
    echo "        - vLLM nightly (cu132) requires a CUDA 13.2-capable host driver." >&2
    echo "        - vLLM v0.34.0 requires at least CUDA 13.0." >&2
    echo "        - Packet.ai pods share the host kernel GPU driver (cannot upgrade" >&2
    echo "          NVIDIA drivers inside the container). Redeploy on a host node" >&2
    echo "          with a CUDA 13.x driver before running Qwen4 on Blackwell." >&2
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    if [[ "${FORCE_INSTALL}" != "1" ]]; then
      echo "To override and attempt installation anyway: FORCE_INSTALL=1 bash $0" >&2
      exit 1
    else
      echo "[WARN] FORCE_INSTALL=1 set — proceeding despite Host CUDA ${CUDA_VERSION} < 13.0." >&2
    fi
  elif (( 10#${CUDA_MAJOR} == 13 && 10#${CUDA_MINOR} < 2 )); then
    echo "[WARN] Host NVIDIA driver reports CUDA ${CUDA_VERSION} (13.0/13.1)." >&2
    echo "       vLLM nightly 'cu132' wheels expect a CUDA 13.2-capable driver" >&2
    echo "       (vLLM v0.34.0 requires CUDA 13.0). Continuing, but if CUDA init" >&2
    echo "       fails, redeploy on a CUDA 13.2 node or pin a cu130 vLLM wheel." >&2
  else
    echo "[OK] Host CUDA Version ${CUDA_VERSION} satisfies vLLM nightly (cu132) requirement."
  fi
fi

# Soft warnings for disk and RAM
if LC_NUMERIC=C awk "BEGIN {exit !(${HF_FREE_GB} < 60)}"; then
  echo "[WARN] Free disk at ${HF_HOME} is ${HF_FREE_GB} GB (< 60 GB recommended for FP8 weights + cache)." >&2
fi
if [[ "${PROFILE}" == "concurrency" ]] && LC_NUMERIC=C awk "BEGIN {exit !(${RAM_TOTAL_GB} < 64)}"; then
  echo "[WARN] Host RAM is ${RAM_TOTAL_GB} GB; PROFILE=concurrency offloads PLE into host RAM (96 GB recommended)." >&2
fi

# ------------------------------------------------------------------------------
# 2. Prepare /opt/vllm, install uv + Python 3.12 venv + vLLM nightly
# ------------------------------------------------------------------------------
${SUDO} mkdir -p "${VLLM_DIR}"
if [[ ! -w "${VLLM_DIR}" ]] || [[ "$(stat -c '%u' "${VLLM_DIR}" 2>/dev/null || echo "")" != "$(id -u)" ]]; then
  ${SUDO} chown -R "$(id -u):$(id -g)" "${VLLM_DIR}"
fi

if [[ "${HF_HOME}" == /mnt/storage/* ]]; then
  ${SUDO} mkdir -p "${HF_HOME}"
  if [[ ! -w "${HF_HOME}" ]] || [[ "$(stat -c '%u' "${HF_HOME}" 2>/dev/null || echo "")" != "$(id -u)" ]]; then
    ${SUDO} chown -R "$(id -u):$(id -g)" "${HF_HOME}"
  fi
else
  mkdir -p "${HF_HOME}"
fi

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "[*] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] 'uv' was installed but could not be found on PATH." >&2
  exit 1
fi
echo "[*] Using uv: $(uv --version)"

if [[ ! -x "${VLLM_DIR}/bin/python" ]]; then
  echo "[*] Creating Python 3.12 virtual environment at ${VLLM_DIR}..."
  uv venv --python 3.12 --allow-existing "${VLLM_DIR}"
fi

export VIRTUAL_ENV="${VLLM_DIR}"
export PATH="${VLLM_DIR}/bin:${PATH}"

if [[ "${SKIP_INSTALL}" != "1" ]]; then
  echo "[*] Installing vLLM nightly + hf_transfer + huggingface_hub into ${VLLM_DIR}..."
  uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
  uv pip install -U hf_transfer huggingface_hub
else
  echo "[*] SKIP_INSTALL=1 set — skipping package installation."
fi

# ------------------------------------------------------------------------------
# 3. Runtime exports & API key
# ------------------------------------------------------------------------------
export VLLM_USE_RUST_FRONTEND=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME

if [[ -z "${VLLM_API_KEY:-}" ]]; then
  if [[ -s "${API_KEY_FILE}" ]]; then
    VLLM_API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"
    chmod 600 "${API_KEY_FILE}"
    echo "[*] Reusing existing API key from ${API_KEY_FILE}"
  else
    VLLM_API_KEY="$(generate_api_key)"
    (
      umask 077
      printf '%s\n' "${VLLM_API_KEY}" > "${API_KEY_FILE}"
    )
    chmod 600 "${API_KEY_FILE}"
    echo "[*] Generated random 32-byte API key -> ${API_KEY_FILE} (chmod 600)"
  fi
else
  (
    umask 077
    printf '%s\n' "${VLLM_API_KEY}" > "${API_KEY_FILE}"
  )
  chmod 600 "${API_KEY_FILE}"
  echo "[*] Saved supplied VLLM_API_KEY -> ${API_KEY_FILE} (chmod 600)"
fi

# ------------------------------------------------------------------------------
# 4. Stop any previous vLLM instance & write launcher script
# ------------------------------------------------------------------------------
if [[ -s "${PID_FILE}" ]]; then
  OLD_PID="$(tr -d '\r\n' < "${PID_FILE}")"
  if is_pid_alive "${OLD_PID}"; then
    echo "[*] Stopping existing vLLM process (PID ${OLD_PID})..."
    kill "${OLD_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      is_pid_alive "${OLD_PID}" || break
      sleep 1
    done
    if is_pid_alive "${OLD_PID}"; then
      echo "[WARN] PID ${OLD_PID} did not exit within 15s; sending SIGKILL..."
      kill -9 "${OLD_PID}" 2>/dev/null || true
    fi
  fi
  rm -f "${PID_FILE}"
fi

{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  printf 'export VIRTUAL_ENV=%q\n' "${VLLM_DIR}"
  # Ensure nvcc is always discoverable for FlashInfer/JIT kernels
  echo 'export CUDA_HOME=/usr/local/cuda'
  printf 'export PATH="%s:/usr/local/cuda/bin:${PATH}"\n' "${VLLM_DIR}/bin"
  printf 'export HF_HOME=%q\n' "${HF_HOME}"
  echo 'export VLLM_USE_RUST_FRONTEND=1'
  echo 'export HF_HUB_ENABLE_HF_TRANSFER=1'
  echo 'export PYTHONUNBUFFERED=1'
  # Eliminates 6-vCPU OpenMP spin-wait contention warning
  echo 'export OMP_NUM_THREADS=1'
  if [[ -n "${HF_TOKEN:-}" ]]; then
    printf 'export HF_TOKEN=%q\n' "${HF_TOKEN}"
  fi
  printf 'MODEL=%q\n' "${MODEL}"
  printf 'PORT=%q\n' "${PORT}"
  printf 'MAX_MODEL_LEN=%q\n' "${MAX_MODEL_LEN}"
  printf 'MAX_NUM_SEQS=%q\n' "${MAX_NUM_SEQS}"
  printf 'GPU_MEM_UTIL=%q\n' "${GPU_MEM_UTIL}"
  printf 'ENGRAM_CONFIG=%q\n' "${ENGRAM_CONFIG}"
  cat <<'RUNEOF'
VLLM_API_KEY="$(tr -d '\r\n' < /opt/vllm/api_key.txt)"
echo $$ > /opt/vllm/vllm.pid
# --mm-encoder-attn-backend TORCH_SDPA: _vllm_fa2_C.abi3.so ships only sm_80 +
# CUDA 13.2 PTX, which fails PTX JIT on Packet.ai haishare Driver 580 / CUDA
# 13.0; TORCH_SDPA uses native SM120 PyTorch SDPA while keeping full
# vision/multimodal support.
exec /opt/vllm/bin/vllm serve "${MODEL}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --api-key "${VLLM_API_KEY}" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --disable-flashinfer-autotune \
  --mm-encoder-attn-backend TORCH_SDPA \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --engram-config "${ENGRAM_CONFIG}"
RUNEOF
} > "${RUN_SCRIPT}"
chmod 700 "${RUN_SCRIPT}"

# ------------------------------------------------------------------------------
# 5. Launch vLLM in background (tmux if available, else nohup)
# ------------------------------------------------------------------------------
rm -f "${PID_FILE}"
: > "${LOG_FILE}"

if [[ "${USE_TMUX}" == "1" ]] && command -v tmux >/dev/null 2>&1; then
  tmux kill-session -t vllm 2>/dev/null || true
  tmux new-session -d -s vllm "bash -o pipefail -c '${RUN_SCRIPT} 2>&1 | tee -a ${LOG_FILE}'"
  LAUNCH_MODE="tmux (session: vllm)"
else
  nohup "${RUN_SCRIPT}" > "${LOG_FILE}" 2>&1 </dev/null &
  LAUNCH_MODE="nohup"
fi

# Wait briefly for PID file written by run_vllm.sh
for _ in $(seq 1 25); do
  [[ -s "${PID_FILE}" ]] && break
  sleep 0.2
done

if [[ ! -s "${PID_FILE}" ]]; then
  echo "[ERROR] vLLM failed to start (no PID file created). Last log lines:" >&2
  tail -n 60 "${LOG_FILE}" >&2 || true
  exit 1
fi

VLLM_PID="$(tr -d '\r\n' < "${PID_FILE}")"
echo "[*] Launched vLLM via ${LAUNCH_MODE} (PID ${VLLM_PID})"
echo "[*] Log file: ${LOG_FILE}"
echo "[*] Watch startup in another SSH session: tail -f ${LOG_FILE}"

# ------------------------------------------------------------------------------
# 6. Poll /health until ready (or timeout)
# ------------------------------------------------------------------------------
SERVER_READY=0
if [[ "${SKIP_WAIT}" == "1" ]]; then
  echo "[*] SKIP_WAIT=1 set — not waiting for http://127.0.0.1:${PORT}/health."
else
  echo "[*] Waiting up to ${WAIT_TIMEOUT}s for http://127.0.0.1:${PORT}/health (first run downloads ~40 GB weights + compiles CUDA graphs)..."
  ELAPSED=0
  while (( ELAPSED < WAIT_TIMEOUT )); do
    if curl -fsS -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      SERVER_READY=1
      break
    fi

    if ! is_pid_alive "${VLLM_PID}"; then
      echo "[ERROR] vLLM process (PID ${VLLM_PID}) exited unexpectedly during startup." >&2
      echo "-------- Last 60 lines of ${LOG_FILE} --------" >&2
      tail -n 60 "${LOG_FILE}" >&2 || true
      exit 1
    fi

    if (( ELAPSED > 0 && ELAPSED % 15 == 0 )); then
      LAST_LINE="$(tr '\r' '\n' < "${LOG_FILE}" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c 1-110 || true)"
      echo "    [${ELAPSED}s/${WAIT_TIMEOUT}s] Still loading... ${LAST_LINE}"
    fi

    sleep 3
    ELAPSED=$((ELAPSED + 3))
  done

  if (( SERVER_READY == 1 )); then
    echo "[OK] vLLM is READY and healthy on http://127.0.0.1:${PORT}/health (${ELAPSED}s)."
  else
    echo "[WARN] Timed out after ${WAIT_TIMEOUT}s waiting for /health, but PID ${VLLM_PID} is still running."
    echo "       Monitor progress with: tail -f ${LOG_FILE}"
  fi
fi

# ------------------------------------------------------------------------------
# 7. Print summary, API key, curl smoke test, and Packet.ai exposure guide
# ------------------------------------------------------------------------------
SERVER_STATUS="STARTING (check logs)"
if (( SERVER_READY == 1 )); then
  SERVER_STATUS="READY"
fi

cat <<EOF

==============================================================================
 vLLM Server Summary
==============================================================================
  Status       : ${SERVER_STATUS}
  Model        : ${MODEL}
  Profile      : ${PROFILE}  (--engram-config '${ENGRAM_CONFIG}')
  Limits       : max_model_len=${MAX_MODEL_LEN}, max_num_seqs=${MAX_NUM_SEQS}, gpu_mem_util=${GPU_MEM_UTIL}
  Endpoint     : http://0.0.0.0:${PORT}/v1
  HF_HOME      : ${HF_HOME}
  Launch Mode  : ${LAUNCH_MODE}
  PID / Log    : ${VLLM_PID} (${PID_FILE}) / ${LOG_FILE}
  API Key File : ${API_KEY_FILE} (chmod 600)
  API Key      : ${VLLM_API_KEY}

Quick local smoke test (run on this pod):
  curl -sS http://127.0.0.1:${PORT}/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -H "Authorization: Bearer ${VLLM_API_KEY}" \\
    -d '{"model":"${MODEL}","messages":[{"role":"user","content":"Reply with OK and your model name."}],"max_tokens":64}'

Connect from your workstation / team:
  Option A (Packet.ai Public HTTPS):
    Packet.ai Dashboard -> Pod -> Exposed Services -> + Expose Port
    -> Port: ${PORT} | Protocol: TCP | Type: HTTP
    (Keep the Bearer API key above required on all requests.)

  Option B (Private SSH Tunnel — no public port):
    ssh -p <ssh_port> -N -L ${PORT}:127.0.0.1:${PORT} $(id -un)@<packet_ip>

Server management:
  Tail logs    : tail -f ${LOG_FILE}
  Attach tmux  : tmux attach -t vllm   (detach: Ctrl-b then d)
  Stop server  : kill \$(cat ${PID_FILE})
  Speed mode   : SKIP_INSTALL=1 PROFILE=speed bash setup_qwen4_packet.sh
==============================================================================
EOF
