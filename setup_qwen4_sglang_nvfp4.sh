#!/usr/bin/env bash
# ==============================================================================
# Packet.ai 1x RTX PRO 6000 (96 GB GDDR7 ECC, Blackwell SM120, Dynamic $0.76/hr)
# Native SGLang Installer & Server Launcher for RadixArk/Qwen4-35B-A3B-NVFP4
#
# Verified against the official SGLang Qwen4 cookbook:
#   https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
#   Cell: hw=rtxpro6000, variant=35b-a3b, quant=nvfp4, strategy=mtp (verified: true)
#
# Verified RTX PRO 6000 (96 GB) NVFP4 + GPU PLE + NEXTN (3/1/4) benchmarks:
#   - Peak VRAM            : ~46.89 GiB (leaving ~45+ GiB for KV cache & workspaces)
#   - Median decode speed  :  400.91 tok/s (8K input / 1K output, c=1)
#   - End-to-end output    :  204.17 tok/s (Accept length: 3.49 tokens/step)
#   - Weights on disk      : ~44 GiB (NVFP4 routed experts + FP8 PLE table)
#   - KV cache / indexer   : Native NVFP4 KV (default) + FP8 E4M3 QSA indexer
#   - Prefix caching       : RadixAttention enabled by default
#
# Target environment:
#   Linux Kubernetes GPU pod (SSH + root/sudo, NO Docker-in-Docker)
#   Hardware: 1x RTX PRO 6000 (96 GB VRAM), 6 vCPU, 96 GB RAM, 150 GB NVMe
#
# Day-0 SGLang flags to AVOID with Qwen4-35B-A3B-NVFP4 on RTX PRO 6000:
#   - DO NOT pass --enable-mixed-chunk
#       Known day-0 QSA (Qwen Sparse Attention) assert bug under ForwardMode.MIXED
#       at concurrency >= 2 (block-selection / prefix_lens % 4 == 0 constraint crash).
#   - DO NOT pass --disable-radix-cache
#       Keep RadixAttention prefix caching enabled; 96 GB VRAM has ~45 GiB headroom.
#   - DO NOT pass --ple-offload-embedding
#       Only needed on 32 GB GPUs (RTX 5090). Keep FP8 PLE on the 96 GB GPU via
#       --no-ple-offload-embedding (~46.89 GiB peak VRAM, 400.9 vs 381.5 tok/s).
#   - DO NOT pass --reasoning-parser qwen3 or qwen3-thinking
#       </think> is a special token in Qwen4; use 'auto' or 'qwen4' so
#       skip_special_tokens=False is preserved during parsing.
#   - DO NOT launch from a working directory containing an 'sglang/' checkout
#       It shadows the installed package; the launcher cds to /tmp before exec.
#   - Note on DFlash2 (--speculative-algorithm DFLASH):
#       Forces BF16 KV cache (disabling native FP4 KV) and requires a separate draft
#       checkpoint + hidden-state capture patches. NEXTN MTP-3 uses the in-checkpoint
#       MTP head with native FP4 KV and zero extra weights.
#
# Environment overrides (optional):
#   MODEL=RadixArk/Qwen4-35B-A3B-NVFP4  Model ID or local path
#   SERVED_MODEL_NAME=                  Optional alias passed via --served-model-name
#   PORT=8000                           HTTP listen port (bound on 0.0.0.0)
#   STRATEGY=mtp                        'mtp' (default: NEXTN 3/1/4) or 'none'
#   MEM_FRACTION_STATIC=0.85            Official RTX PRO 6000 cookbook default
#   CHUNKED_PREFILL_SIZE=8192           Official RTX PRO 6000 cookbook default
#   CONTEXT_LENGTH=                     Optional --context-length cap (native: 1048576)
#   MOE_RUNNER_BACKEND=                 Default auto (Marlin on SM12x); optionally set
#                                       'flashinfer_cutlass' for W4A4 (-9-10% 8K TTFT /
#                                       high-concurrency c=32 NEXTN)
#   REASONING_PARSER=auto               'auto' (official cookbook -> resolves to qwen4) or 'qwen4'
#   TOOL_CALL_PARSER=auto               'auto' (official cookbook -> resolves to qwen4) or 'qwen4'
#   SGLANG_REPO=https://github.com/sgl-project/sglang.git
#   SGLANG_REF=refs/pull/55182/head     Official Qwen4 day-0 support PR from cookbook
#   SGLANG_WHEEL_SPEC=                  Optional pip/uv package spec to bypass source checkout
#   HF_HOME=...                         Auto: /mnt/storage/huggingface if mounted,
#                                       else /root/.cache/huggingface (or $HOME/.cache/huggingface)
#   SGLANG_API_KEY=...                  Auto-generated 32-byte hex key -> /opt/sglang/api_key.txt
#   HF_TOKEN=...                        Optional Hugging Face token
#   FORCE_INSTALL=1                     Bypass Host CUDA < 12.8 preflight guard
#   SKIP_INSTALL=1                      Skip git/uv install (fast restart / flag tweaks)
#   SKIP_WAIT=1                         Do not block waiting for /health after launch
#   WAIT_TIMEOUT=900                    Seconds to poll /health before returning
#   USE_TMUX=1                          Use tmux if installed (0 forces nohup)
#
# Quick management commands:
#   Logs:     tail -f /opt/sglang/sglang.log
#   Tmux:     tmux attach -t sglang
#   Status:   ps -fp "$(cat /opt/sglang/sglang.pid)" && curl -sf http://127.0.0.1:8000/health && echo " OK"
#   Stop:     kill "$(cat /opt/sglang/sglang.pid)"
#   API key:  cat /opt/sglang/api_key.txt
#   Restart:  SKIP_INSTALL=1 bash setup_qwen4_sglang_nvfp4.sh
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# Configuration & defaults
# ------------------------------------------------------------------------------
SGLANG_DIR="/opt/sglang"
SGLANG_SRC="${SGLANG_DIR}/src/sglang"
LOG_FILE="${SGLANG_DIR}/sglang.log"
PID_FILE="${SGLANG_DIR}/sglang.pid"
API_KEY_FILE="${SGLANG_DIR}/api_key.txt"
RUN_SCRIPT="${SGLANG_DIR}/run_sglang.sh"

MODEL="${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-}"
PORT="${PORT:-8000}"
STRATEGY="${STRATEGY:-mtp}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-}"
REASONING_PARSER="${REASONING_PARSER:-auto}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-auto}"

SGLANG_REPO="${SGLANG_REPO:-https://github.com/sgl-project/sglang.git}"
SGLANG_REF="${SGLANG_REF:-refs/pull/55182/head}"
SGLANG_WHEEL_SPEC="${SGLANG_WHEEL_SPEC:-}"

FORCE_INSTALL="${FORCE_INSTALL:-0}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
SKIP_WAIT="${SKIP_WAIT:-0}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
USE_TMUX="${USE_TMUX:-1}"

case "${STRATEGY}" in
  mtp|none)
    ;;
  *)
    echo "[ERROR] Invalid STRATEGY='${STRATEGY}'. Expected 'mtp' (NEXTN 3/1/4) or 'none'." >&2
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
    echo "[WARN] Not running as root and 'sudo' is unavailable; ${SGLANG_DIR} must already be writable." >&2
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
  elif [[ -x "${SGLANG_DIR}/bin/python" ]]; then
    "${SGLANG_DIR}/bin/python" -c "import secrets; print(secrets.token_hex(32))"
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
# 1. Preflight checks (GPU, VRAM, Driver, CUDA Version, RAM, Free Disk)
# ------------------------------------------------------------------------------
echo "=============================================================================="
echo " Packet.ai 1x RTX PRO 6000 — Qwen4-35B-A3B-NVFP4 Native SGLang Setup"
echo "=============================================================================="

if ! command -v curl >/dev/null 2>&1; then
  echo "[ERROR] 'curl' is required. Install it first (e.g. apt-get update && apt-get install -y curl)." >&2
  exit 1
fi

if [[ "${SKIP_INSTALL}" != "1" && -z "${SGLANG_WHEEL_SPEC}" ]] && ! command -v git >/dev/null 2>&1; then
  echo "[ERROR] 'git' is required to fetch SGLang Qwen4 PR #55182. Install it first (e.g. apt-get update && apt-get install -y git)." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] 'nvidia-smi' not found. Confirm this pod has an NVIDIA GPU attached." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
GPU_VRAM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n 1 | xargs)"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | xargs)"
CUDA_VERSION="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
RAM_TOTAL_GB="$(LC_NUMERIC=C awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
RAM_AVAIL_GB="$(LC_NUMERIC=C awk '/MemAvailable:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
VCPU_COUNT="$(nproc 2>/dev/null || echo "unknown")"
ROOT_FREE_GB="$(free_disk_gb /)"
HF_FREE_GB="$(free_disk_gb "${HF_HOME}")"

echo "[Preflight] GPU                 : ${GPU_NAME}"
echo "[Preflight] GPU VRAM            : ${GPU_VRAM}"
echo "[Preflight] NVIDIA Driver       : ${DRIVER_VERSION}"
echo "[Preflight] Host CUDA Version   : ${CUDA_VERSION:-UNKNOWN}"
echo "[Preflight] Host RAM / vCPU     : ${RAM_TOTAL_GB} GB total (${RAM_AVAIL_GB} GB avail) / ${VCPU_COUNT} vCPU"
echo "[Preflight] Free Disk (/)       : ${ROOT_FREE_GB} GB"
echo "[Preflight] Free Disk (HF_HOME) : ${HF_FREE_GB} GB (${HF_HOME})"
echo "[Preflight] Model / Strategy    : ${MODEL} / ${STRATEGY} (PLE on GPU VRAM)"
echo "------------------------------------------------------------------------------"

# Blackwell (SM120) / FP8 QSA indexer / NVFP4 CUDA version check
if [[ -z "${CUDA_VERSION}" ]]; then
  echo "[WARN] Could not parse Host CUDA Version from nvidia-smi output." >&2
  if [[ "${FORCE_INSTALL}" != "1" ]]; then
    echo "[ERROR] Aborting preflight. Re-run with FORCE_INSTALL=1 to override." >&2
    exit 1
  fi
else
  CUDA_MAJOR="${CUDA_VERSION%%.*}"
  CUDA_MINOR="${CUDA_VERSION#*.}"
  if (( 10#${CUDA_MAJOR} < 12 || (10#${CUDA_MAJOR} == 12 && 10#${CUDA_MINOR} < 8) )); then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    echo "[ERROR] Host NVIDIA driver reports CUDA ${CUDA_VERSION} (< 12.8)." >&2
    echo "        - RTX PRO 6000 Blackwell (SM120) NVFP4 + FlashInfer GDN + FP8 QSA" >&2
    echo "          require at least CUDA 12.8+ (CUDA 13.x recommended)." >&2
    echo "        - Packet.ai pods share the host kernel GPU driver (cannot upgrade" >&2
    echo "          NVIDIA drivers inside the container). Redeploy on a newer host." >&2
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    if [[ "${FORCE_INSTALL}" != "1" ]]; then
      echo "To override and attempt installation anyway: FORCE_INSTALL=1 bash $0" >&2
      exit 1
    else
      echo "[WARN] FORCE_INSTALL=1 set — proceeding despite Host CUDA ${CUDA_VERSION} < 12.8." >&2
    fi
  else
    echo "[OK] Host CUDA Version ${CUDA_VERSION} (Driver ${DRIVER_VERSION}) supports Blackwell SM120 NVFP4."
  fi
fi

# Soft warnings for disk and VRAM
if LC_NUMERIC=C awk "BEGIN {exit !(${HF_FREE_GB} < 60)}"; then
  echo "[WARN] Free disk at ${HF_HOME} is ${HF_FREE_GB} GB (< 60 GB recommended; NVFP4 weights are ~44 GiB + caches)." >&2
fi
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')"
if [[ -n "${GPU_VRAM_MIB}" ]] && (( GPU_VRAM_MIB < 65536 )); then
  echo "[WARN] Detected ${GPU_VRAM_MIB} MiB VRAM (< 64 GiB). --no-ple-offload-embedding requires ~46.9 GiB weights + KV cache (designed for 96 GB RTX PRO 6000)." >&2
fi

# ------------------------------------------------------------------------------
# 2. Prepare /opt/sglang, install uv + Python 3.12 venv + Qwen4 SGLang + hf_transfer
# ------------------------------------------------------------------------------
${SUDO} mkdir -p "${SGLANG_DIR}"
if [[ ! -w "${SGLANG_DIR}" ]] || [[ "$(stat -c '%u' "${SGLANG_DIR}" 2>/dev/null || echo "")" != "$(id -u)" ]]; then
  ${SUDO} chown -R "$(id -u):$(id -g)" "${SGLANG_DIR}"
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

if [[ ! -x "${SGLANG_DIR}/bin/python" ]]; then
  echo "[*] Creating Python 3.12 virtual environment at ${SGLANG_DIR}..."
  uv venv --python 3.12 --allow-existing "${SGLANG_DIR}"
fi

export VIRTUAL_ENV="${SGLANG_DIR}"
export PATH="${SGLANG_DIR}/bin:${PATH}"

if [[ "${SKIP_INSTALL}" != "1" ]]; then
  UV_TORCH_ARGS=()
  if uv pip install --help 2>/dev/null | grep -q -- '--torch-backend'; then
    UV_TORCH_ARGS=(--torch-backend=auto)
  fi

  echo "[*] Installing build helpers + hf_transfer + huggingface_hub into ${SGLANG_DIR}..."
  uv pip install --python "${SGLANG_DIR}/bin/python" -U pip setuptools wheel ninja hf_transfer huggingface_hub

  if [[ -n "${SGLANG_WHEEL_SPEC}" ]]; then
    echo "[*] Installing SGLang from SGLANG_WHEEL_SPEC='${SGLANG_WHEEL_SPEC}'..."
    uv pip install --python "${SGLANG_DIR}/bin/python" ${UV_TORCH_ARGS[@]+"${UV_TORCH_ARGS[@]}"} -U "${SGLANG_WHEEL_SPEC}"
  else
    echo "[*] Checking out official Qwen4 SGLang day-0 source (${SGLANG_REF}) -> ${SGLANG_SRC}..."
    mkdir -p "$(dirname "${SGLANG_SRC}")"
    if [[ ! -d "${SGLANG_SRC}/.git" ]]; then
      git clone --filter=blob:none --no-checkout "${SGLANG_REPO}" "${SGLANG_SRC}"
    fi
    git -C "${SGLANG_SRC}" fetch --depth=1 origin "${SGLANG_REF}" \
      || git -C "${SGLANG_SRC}" fetch origin "${SGLANG_REF}"
    git -C "${SGLANG_SRC}" checkout --detach FETCH_HEAD
    echo "[*] SGLang commit: $(git -C "${SGLANG_SRC}" rev-parse --short HEAD) ($(git -C "${SGLANG_SRC}" log -1 --format='%s'))"

    echo "[*] Installing SGLang editable package ('-e python') via uv..."
    uv pip install --python "${SGLANG_DIR}/bin/python" ${UV_TORCH_ARGS[@]+"${UV_TORCH_ARGS[@]}"} -e "${SGLANG_SRC}/python"
  fi
else
  echo "[*] SKIP_INSTALL=1 set — skipping SGLang package installation."
fi

# ------------------------------------------------------------------------------
# 3. Runtime exports & API key (/opt/sglang/api_key.txt, chmod 600)
# ------------------------------------------------------------------------------
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME

if [[ -z "${SGLANG_API_KEY:-}" ]]; then
  if [[ -s "${API_KEY_FILE}" ]]; then
    SGLANG_API_KEY="$(tr -d '\r\n' < "${API_KEY_FILE}")"
    chmod 600 "${API_KEY_FILE}"
    echo "[*] Reusing existing API key from ${API_KEY_FILE}"
  else
    SGLANG_API_KEY="$(generate_api_key)"
    (
      umask 077
      printf '%s\n' "${SGLANG_API_KEY}" > "${API_KEY_FILE}"
    )
    chmod 600 "${API_KEY_FILE}"
    echo "[*] Generated random 32-byte API key -> ${API_KEY_FILE} (chmod 600)"
  fi
else
  (
    umask 077
    printf '%s\n' "${SGLANG_API_KEY}" > "${API_KEY_FILE}"
  )
  chmod 600 "${API_KEY_FILE}"
  echo "[*] Saved supplied SGLANG_API_KEY -> ${API_KEY_FILE} (chmod 600)"
fi

# ------------------------------------------------------------------------------
# 4. Stop any previous SGLang instance & generate launcher script
# ------------------------------------------------------------------------------
if [[ -s "${PID_FILE}" ]]; then
  OLD_PID="$(tr -d '\r\n' < "${PID_FILE}")"
  if is_pid_alive "${OLD_PID}"; then
    echo "[*] Stopping existing SGLang process (PID ${OLD_PID})..."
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
  printf 'export VIRTUAL_ENV=%q\n' "${SGLANG_DIR}"
  printf 'export PATH=%q:"${PATH}"\n' "${SGLANG_DIR}/bin"
  printf 'export HF_HOME=%q\n' "${HF_HOME}"
  echo 'export HF_HUB_ENABLE_HF_TRANSFER=1'
  echo 'export PYTHONUNBUFFERED=1'
  if [[ -n "${HF_TOKEN:-}" ]]; then
    printf 'export HF_TOKEN=%q\n' "${HF_TOKEN}"
  fi
  printf 'MODEL=%q\n' "${MODEL}"
  printf 'SERVED_MODEL_NAME=%q\n' "${SERVED_MODEL_NAME}"
  printf 'PORT=%q\n' "${PORT}"
  printf 'STRATEGY=%q\n' "${STRATEGY}"
  printf 'MEM_FRACTION_STATIC=%q\n' "${MEM_FRACTION_STATIC}"
  printf 'CHUNKED_PREFILL_SIZE=%q\n' "${CHUNKED_PREFILL_SIZE}"
  printf 'CONTEXT_LENGTH=%q\n' "${CONTEXT_LENGTH}"
  printf 'MOE_RUNNER_BACKEND=%q\n' "${MOE_RUNNER_BACKEND}"
  printf 'REASONING_PARSER=%q\n' "${REASONING_PARSER}"
  printf 'TOOL_CALL_PARSER=%q\n' "${TOOL_CALL_PARSER}"
  cat <<'RUNEOF'
SGLANG_API_KEY="$(tr -d '\r\n' < /opt/sglang/api_key.txt)"

# Start from /tmp so no local sglang/ checkout directory can shadow the installed package.
cd /tmp

# Official SGLang Qwen4 cookbook command for 1x RTX PRO 6000 (96 GB) NVFP4:
#   - Native NVFP4 KV cache is active by default on RadixArk/Qwen4-35B-A3B-NVFP4.
#   - RadixAttention prefix caching is active by default (do NOT pass --disable-radix-cache).
#   - Do NOT pass --enable-mixed-chunk (day-0 QSA assert bug at concurrency >= 2).
CMD=(
  /opt/sglang/bin/python -m sglang.launch_server
  --model-path "${MODEL}"
  --trust-remote-code
  --tp 1
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend flashinfer
  --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16
  --no-ple-offload-embedding
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --reasoning-parser "${REASONING_PARSER}"
  --tool-call-parser "${TOOL_CALL_PARSER}"
  --host 0.0.0.0
  --port "${PORT}"
  --api-key "${SGLANG_API_KEY}"
)

if [[ "${STRATEGY}" == "mtp" ]]; then
  CMD+=(
    --speculative-algorithm NEXTN
    --speculative-num-steps 3
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 4
  )
fi

if [[ -n "${SERVED_MODEL_NAME}" ]]; then
  CMD+=(--served-model-name "${SERVED_MODEL_NAME}")
fi

if [[ -n "${CONTEXT_LENGTH}" ]]; then
  CMD+=(--context-length "${CONTEXT_LENGTH}")
fi

if [[ -n "${MOE_RUNNER_BACKEND}" ]]; then
  CMD+=(--moe-runner-backend "${MOE_RUNNER_BACKEND}")
fi

echo $$ > /opt/sglang/sglang.pid
exec "${CMD[@]}"
RUNEOF
} > "${RUN_SCRIPT}"
chmod 700 "${RUN_SCRIPT}"

# ------------------------------------------------------------------------------
# 5. Launch SGLang in background (tmux if available, else nohup)
# ------------------------------------------------------------------------------
rm -f "${PID_FILE}"
: > "${LOG_FILE}"

if [[ "${USE_TMUX}" == "1" ]] && command -v tmux >/dev/null 2>&1; then
  tmux kill-session -t sglang 2>/dev/null || true
  tmux new-session -d -s sglang "bash -o pipefail -c '${RUN_SCRIPT} 2>&1 | tee -a ${LOG_FILE}'"
  LAUNCH_MODE="tmux (session: sglang)"
else
  nohup "${RUN_SCRIPT}" > "${LOG_FILE}" 2>&1 </dev/null &
  LAUNCH_MODE="nohup"
fi

# Wait briefly for PID file written by run_sglang.sh
for _ in $(seq 1 25); do
  [[ -s "${PID_FILE}" ]] && break
  sleep 0.2
done

if [[ ! -s "${PID_FILE}" ]]; then
  echo "[ERROR] SGLang failed to start (no PID file created). Last log lines:" >&2
  tail -n 60 "${LOG_FILE}" >&2 || true
  exit 1
fi

SGLANG_PID="$(tr -d '\r\n' < "${PID_FILE}")"
echo "[*] Launched SGLang via ${LAUNCH_MODE} (PID ${SGLANG_PID})"
echo "[*] Log file: ${LOG_FILE}"
echo "[*] Watch startup in another SSH session: tail -f ${LOG_FILE}"

# ------------------------------------------------------------------------------
# 6. Poll /health until ready (or timeout)
# ------------------------------------------------------------------------------
SERVER_READY=0
if [[ "${SKIP_WAIT}" == "1" ]]; then
  echo "[*] SKIP_WAIT=1 set — not waiting for http://127.0.0.1:${PORT}/health."
else
  echo "[*] Waiting up to ${WAIT_TIMEOUT}s for http://127.0.0.1:${PORT}/health (first run downloads ~44 GiB NVFP4 weights + captures CUDA graphs)..."
  ELAPSED=0
  while (( ELAPSED < WAIT_TIMEOUT )); do
    if curl -fsS -H "Authorization: Bearer ${SGLANG_API_KEY}" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      SERVER_READY=1
      break
    fi

    if ! is_pid_alive "${SGLANG_PID}"; then
      echo "[ERROR] SGLang process (PID ${SGLANG_PID}) exited unexpectedly during startup." >&2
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
    echo "[OK] SGLang is READY and healthy on http://127.0.0.1:${PORT}/health (${ELAPSED}s)."
  else
    echo "[WARN] Timed out after ${WAIT_TIMEOUT}s waiting for /health, but PID ${SGLANG_PID} is still running."
    echo "       Monitor progress with: tail -f ${LOG_FILE}"
  fi
fi

# ------------------------------------------------------------------------------
# 7. Print summary, API key, health/curl verification, and Packet.ai exposure guide
# ------------------------------------------------------------------------------
SERVER_STATUS="STARTING (check logs)"
if (( SERVER_READY == 1 )); then
  SERVER_STATUS="READY"
fi

EFFECTIVE_MODEL_ID="${SERVED_MODEL_NAME:-${MODEL}}"

cat <<EOF

==============================================================================
 SGLang Qwen4-35B-A3B-NVFP4 Server Summary
==============================================================================
  Status           : ${SERVER_STATUS}
  Model            : ${MODEL} (API model id: ${EFFECTIVE_MODEL_ID})
  PLE / KV / QSA   : PLE in GPU VRAM (--no-ple-offload-embedding, ~46.9 GiB peak)
                     Native NVFP4 KV (default) + FP8 QSA indexer (fp8_e4m3)
                     FlashInfer GDN prefill/decode + BF16 SSM state
  Speculative      : ${STRATEGY} (NEXTN 3 steps / top-k 1 / 4 draft tokens when mtp)
  Prefix Caching   : RadixAttention ENABLED (default)
  Parsers          : --reasoning-parser ${REASONING_PARSER} --tool-call-parser ${TOOL_CALL_PARSER} (Qwen4)
  Memory / Prefill : --mem-fraction-static ${MEM_FRACTION_STATIC} --chunked-prefill-size ${CHUNKED_PREFILL_SIZE}
  Endpoint         : http://0.0.0.0:${PORT}/v1
  HF_HOME          : ${HF_HOME}
  Launch Mode      : ${LAUNCH_MODE}
  PID / Log        : ${SGLANG_PID} (${PID_FILE}) / ${LOG_FILE}
  API Key File     : ${API_KEY_FILE} (chmod 600)
  API Key          : ${SGLANG_API_KEY}

Health check & model list (run on this pod):
  curl -fsS -H "Authorization: Bearer ${SGLANG_API_KEY}" http://127.0.0.1:${PORT}/health && echo " HEALTH_OK"
  curl -fsS -H "Authorization: Bearer ${SGLANG_API_KEY}" http://127.0.0.1:${PORT}/v1/models

Quick chat + reasoning verification (Qwen4 thinks by default; set reasoning_effort="off" to disable):
  curl -sS http://127.0.0.1:${PORT}/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -H "Authorization: Bearer ${SGLANG_API_KEY}" \\
    -d '{"model":"${EFFECTIVE_MODEL_ID}","messages":[{"role":"user","content":"Reply with OK and what 15% of 240 is."}],"temperature":1.0,"top_p":0.95,"max_tokens":256}'

Connect from your workstation / team:
  Option A (Packet.ai Public HTTPS):
    Packet.ai Dashboard -> Pod -> Exposed Services -> + Expose Port
    -> Port: ${PORT} | Protocol: TCP | Type: HTTP
    (Keep the Bearer API key above required on all requests.)

  Option B (Private SSH Tunnel — no public port):
    ssh -p <ssh_port> -N -L ${PORT}:127.0.0.1:${PORT} $(id -un)@<packet_ip>

Server management:
  Tail logs        : tail -f ${LOG_FILE}
  Attach tmux      : tmux attach -t sglang   (detach: Ctrl-b then d)
  Stop server      : kill \$(cat ${PID_FILE})
  Fast restart     : SKIP_INSTALL=1 bash setup_qwen4_sglang_nvfp4.sh
  High-c W4A4 MoE  : SKIP_INSTALL=1 MOE_RUNNER_BACKEND=flashinfer_cutlass bash setup_qwen4_sglang_nvfp4.sh
==============================================================================
EOF
