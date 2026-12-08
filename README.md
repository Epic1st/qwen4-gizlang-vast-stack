# Packet.ai `1× RTX PRO 6000` — Qwen4-35B-A3B-FP8 Deployment Kit

> **Production Architecture, Throughput Tuning & AI Agent Documentation (`docs/`):**
> For this self-hosted production **Gizlang `DP=16` + Multi-GPU CUDA MPS + Sticky Proxy + Direct TLS FRP + 2-Tier VRAM-Aware Auto-Failover + 24/7 Outbid Reclaimer** stack (`8× RTX PRO 6000 WS` primary + `8× RTX 5090` warm backup), start here:
> - **[`docs/INDEX.md`](docs/INDEX.md)** — "Read First" cheat sheet, Golden Configs (96 GB `DP=16`+MPS vs 32 GB `DP=8`), and Top 10 Never-Do-This rules
> - **[`docs/01-PRODUCTION-ARCHITECTURE.md`](docs/01-PRODUCTION-ARCHITECTURE.md)** — End-to-end diagrams, port map, sticky proxy S1/S2 hashing, VPS services, failover state machine, and pod layout
> - **[`docs/02-THROUGHPUT-EXPERIMENTS-AND-TUNING.md`](docs/02-THROUGHPUT-EXPERIMENTS-AND-TUNING.md)** — Controlled 31,554-request trial-and-error log (`--overload-delta 5`, `--kv 8 --rows 1024 --fuse conv,nv`, `DP=16`+CUDA MPS `98%` GPU util)
> - **[`docs/03-HARDWARE-ROOFLINE-AND-COST-ECONOMICS.md`](docs/03-HARDWARE-ROOFLINE-AND-COST-ECONOMICS.md)** — `Qwen4-35B-A3B` roofline physics, 25K TPS 1-GPU analysis, B300/B200/H200/PRO 6000/5090/ASIC cost showdown
> - **[`docs/04-OPERATIONS-BUGS-AND-AI-RUNBOOK.md`](docs/04-OPERATIONS-BUGS-AND-AI-RUNBOOK.md)** — Vast.ai bidding & ghost-pod pitfalls, cold-reboot & script bug fixes, copy-pasteable runbooks, and troubleshooting matrix
> - **[`vast_outbid_reclaimer.py`](vast_outbid_reclaimer.py)** — 24/7 Vast.ai outbid reclaimer & immediate price lowerer (`10s` detect, dynamic SSH recovery, anti-ping-pong floor)
> - **[`README_DEPLOY_GIZLANG.md`](README_DEPLOY_GIZLANG.md)** — 30-second Windows PowerShell deployer quickstart

---

## Live VPS & Pod Setup Backup (`deploy/`)

This repository includes a scrubbed, reproducible backup of the full production **Control-Plane VPS** and **GPU Pod** configuration under `deploy/`:

### Control-Plane VPS (`deploy/vps/`)
- **Systemd service units:** `new-api.service`, `sglang-sticky-proxy.service` (`--overload-delta 5`), `frps.service`, `vast-dynamic-bidder-pod4.service` (`vast_outbid_reclaimer.py`), `vast-auto-failover.service`, `tps-latency-monitor.service`, and `cloudflared` tunnel service definitions.
- **Cutover & proxy switch scripts:** Atomic VPS traffic cutover (`cutover_gizlang_dp8.sh`, keeping only New-API Channel `#4` active) and `DP=16` / `DP=8` sticky-proxy switcher (`switch_proxy_dp16.sh`).
- **2-Tier VRAM-Aware Failover Daemon:** `vast_auto_failover.py` and sanitized `config.json.example` (warm backup chain → `< $3.00/hr` Tier-2 auto-rent with automatic orphan cleanup).
- **FRP server template:** `frps.toml.example` (TLS enabled, `tcpMux = false`, `maxPoolCount = 512`, token auth).
- **Edge & Gateway wrappers:** Cloudflare Tunnel ingress/wrapper configs and New-API gateway wrappers/backup scripts.
- **Host tuning (`sysctl`):** Kernel TCP/socket tuning profiles for high-concurrency unbuffered SSE streaming and FRP tunnel pools.

### GPU Pod (`deploy/pod/`)
- **`onstart.sh`:** Idempotent cold-reboot self-heal script that initializes CUDA/MPS cleanly, boots GPU workers without bare-`wait` deadlocks, starts `frpc` detached via `setsid`, and verifies backend readiness.
- **`launch_gpu.sh`:** Per-GPU NUMA/CPU-pinned worker launcher featuring the verified **8× RTX 5090 CandA** production flags (`--reserve 268435456 --slots 32 --queue 128 --kv nv4 --rows 2048 --fuse conv,nv --recall 0 --context 262144`) plus a **`< 500 MiB` VRAM-clear launch guard** that refuses to start a worker on a GPU until lingering VRAM allocations drop below `500 MiB`.
- **`run_frpc.sh`:** `flock`-guarded auto-restart supervisor for `frpc` preventing duplicate tunnel processes.
- **`frpc.toml.example`:** Direct TLS FRP client configuration template (`transport.tls.enable = true`, `transport.tcpMux = false`).

### Security Note (Zero Secrets Stored)
This repository contains **zero real credentials, API keys, passwords, FRP tokens, SSH private keys, Cloudflare tunnel credentials, or production databases**. All IPs, Vast.ai instance IDs, domains, and host paths have been scrubbed to placeholders or RFC 5737 documentation addresses.

To restore or operate this stack on your own infrastructure, provide the following untracked (`chmod 600`) files out-of-band:
- **Local workstation:** `.env.deploy.local` (copied from `.env.deploy.example` with `VAST_API_KEY`, `VPS_HOST`, `VPS_PASSWORD` or `VPS_SSH_KEY`, `POD_SSH_KEY_PATH`), plus your SSH private keys (`~/.ssh/id_ed25519_vast`, `~/.ssh/id_ed25519_vps`).
- **Control-Plane VPS:** `/opt/frp/token.txt`, `/opt/sglang/api_key.txt`, `/opt/vast-bidder/.env` and `/opt/vast-failover/.env` (`VAST_API_KEY`), `/root/.ssh/id_ed25519_vast`, Cloudflare Tunnel token/credentials JSON, and `new-api` `.env` (`SESSION_SECRET`, `CRYPTO_SECRET`, database/Redis passwords).
- **GPU Pod:** `/opt/giz-ai/api_key.txt` and `/opt/frp/frpc.toml` (populated automatically in memory over SSH by `deploy_gizlang_dp8.py`, or rendered manually from `deploy/pod/frpc.toml.example` with your real `serverAddr` and `auth.token`).

Production starter kit to deploy **`Qwen/Qwen4-35B-A3B-FP8`** natively with vLLM on a **Packet.ai Dynamic `1× RTX PRO 6000`** pod, benchmark real parallel subagent throughput (`c = 1, 10, 32, 64`), and scale horizontally to 10+ employees via LiteLLM.

## Pod Specs & Kit Files

| Spec | Value |
| --- | --- |
| **GPU** | `1× NVIDIA RTX PRO 6000` — 96 GB GDDR7 ECC (Blackwell SM120) |
| **Host Resources** | 6 vCPU, 96 GB host RAM, 150 GB ephemeral NVMe |
| **Pricing** | `$0.76/hr` Dynamic (`~$133.76/mo` at 8 h/day × 22 workdays) |
| **Runtime** | Linux Kubernetes container (SSH + root/sudo, **no Docker-in-Docker**) — vLLM installed natively via `uv` into `/opt/vllm` (Python 3.12) |

| File | Purpose |
| --- | --- |
| `setup_qwen4_packet.sh` | Preflight hardware/CUDA check + native `uv`/vLLM nightly install + background server launcher |
| `benchmark_subagents.py` | Zero-dependency Python 3.10+ stress test (`c=1,10,32,64`) + 5B–15B tokens/day card-count estimator |
| `litellm_config.yaml` | LiteLLM `least-busy` router for `1–8+` independent `1×` GPU replicas + optional cloud failover |
| `docker-compose.team.yml` | Self-hosted team router (LiteLLM `:4000` + optional Open WebUI `:3000`) |
| `.env.example` | Environment template for `docker-compose.team.yml` |

---

## Step 1: Deploy a Bare GPU Pod on Packet.ai

1. Open the Packet.ai **Deploy** screen and select a **Bare GPU pod** (**no preinstalled app**).
   - **Skip** the TinyLlama and legacy vLLM templates — they bundle older CUDA/vLLM images that cannot run Qwen4 (`--tool-call-parser qwen4`, `--kv-cache-dtype nvfp4`, MTP, Engram).
2. Choose **`1× RTX PRO 6000`** on **Dynamic** pricing (`$0.76/hr`).
3. Ensure your SSH public key is attached before launching.
4. *(Optional — add once validated)* Attach a **100 GB persistent storage volume** mounted at `/mnt/storage`.
   - `setup_qwen4_packet.sh` auto-detects `/mnt/storage` and sets `HF_HOME=/mnt/storage/huggingface` so `~40 GB` of FP8 weights survive pod restarts instead of redownloading on every fresh 150 GB ephemeral NVMe.

---

## Step 2: Copy & Run `setup_qwen4_packet.sh` over SSH

From your Windows PowerShell (or terminal) inside `packet-qwen4-kit\`:

```powershell
# Upload the setup script (replace <ssh_port>, <user>, <ip> with values from Packet.ai)
scp -P <ssh_port> .\setup_qwen4_packet.sh <user>@<ip>:~/

# Connect to the pod (or use `packet ssh <pod-id>` if you use the Packet CLI)
ssh -p <ssh_port> <user>@<ip>
```

On the pod, make the script executable and run it:

```bash
chmod +x ~/setup_qwen4_packet.sh
~/setup_qwen4_packet.sh
```

### What the script does automatically
1. **Preflight check:** Prints GPU name/VRAM, System RAM, free disk GB, and **Host CUDA Version** from `nvidia-smi`.
   - vLLM nightly (`cu132`) expects a **CUDA 13.2-capable** host driver; vLLM `v0.34.0` requires at least **CUDA 13.0**.
   - If the host driver reports **CUDA 12.x**, the script prints an error and exits (containers share the host kernel driver, so redeploy on a CUDA 13.x node). Set `FORCE_INSTALL=1` only if you want to bypass this guard.
2. **Native install (no Docker):** Installs `uv`, creates a Python 3.12 venv at `/opt/vllm`, and installs `vllm` nightly (`--torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly`), `hf_transfer`, and `huggingface_hub`.
3. **API key & launch:** Generates a random 32-byte hex `VLLM_API_KEY` saved to `/opt/vllm/api_key.txt` (`chmod 600`), exports `VLLM_USE_RUST_FRONTEND=1` and `HF_HUB_ENABLE_HF_TRANSFER=1`, and launches `vllm serve` in the background (`tmux` if installed, else `nohup`) logging to `/opt/vllm/vllm.log` with PID in `/opt/vllm/vllm.pid`.
4. **Health wait:** Polls `http://127.0.0.1:8000/health` until ready (first run downloads weights + captures CUDA graphs), then prints the API key and a local `curl` smoke test.

### Common overrides & management

| Variable | Default | Notes |
| --- | --- | --- |
| `PROFILE` | `concurrency` | `concurrency` keeps PLE in 96 GB host RAM (`{"cpu_offload":true,"disk_offload":false}`) for maximum KV cache; `speed` keeps PLE on GPU (`{"cpu_offload":false}`) for lowest single-stream latency |
| `MAX_NUM_SEQS` | `64` | Avoids the vLLM `#72161` host-RAM pin bug triggered by the default `1024` |
| `MAX_MODEL_LEN` | `262144` | Full 256K context window (with `nvfp4` KV cache + `fp8` indexer KV) |
| `GPU_MEM_UTIL` | `0.92` | GPU VRAM fraction reserved by vLLM |
| `PORT` | `8000` | Listen port on `0.0.0.0` |
| `VLLM_API_KEY` | *(auto)* | Supply your own key or let the script generate & persist `/opt/vllm/api_key.txt` |
| `SKIP_INSTALL` | `0` | Set `SKIP_INSTALL=1` to restart or switch `PROFILE` without reinstalling vLLM |

```bash
# Watch startup or live logs
tail -f /opt/vllm/vllm.log

# Attach to tmux session (if tmux was installed; detach with Ctrl-b then d)
tmux attach -t vllm

# Print your generated API key
cat /opt/vllm/api_key.txt

# Stop vLLM cleanly
kill "$(cat /opt/vllm/vllm.pid)"

# Fast switch to speed profile (no reinstall)
SKIP_INSTALL=1 PROFILE=speed ~/setup_qwen4_packet.sh
```

---

## Step 3: Expose Port `8000` (Public Dashboard OR Private SSH Tunnel)

Pick **one** connection path:

### Option A — Packet.ai Exposed Service (required for LiteLLM / remote team access)
1. In the Packet.ai Dashboard, open your pod → **Exposed Services** → **+ Expose Port**.
2. Set **Port:** `8000`, **Protocol:** `TCP`, **Type:** `HTTP`.
3. Copy the generated HTTPS URL (e.g., `https://<pod-url>`) and keep the Bearer key from `/opt/vllm/api_key.txt` required on every request.

### Option B — Private SSH Tunnel (recommended for initial benchmarking from your PC)
Leave port `8000` unexposed and tunnel it locally from Windows PowerShell:

```powershell
ssh -p <ssh_port> -N -L 8000:127.0.0.1:8000 ubuntu@<ip>
```
*(Replace `ubuntu` with `root` if your Packet.ai pod uses `root`.)*

Verify from a second local PowerShell window:

```powershell
curl.exe -sS http://127.0.0.1:8000/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

## Step 4: Benchmark Subagents from Your Windows PC

`benchmark_subagents.py` uses only the Python 3.10+ standard library (zero `pip install` needed). It validates `/v1/models` and Qwen4 tool-call JSON, warms the prefix cache, sweeps `c = 1, 10, 32, 64` parallel streaming subagents, and prints a **5B–15B tokens/day card-count & monthly cost table** from measured peak throughput.

```powershell
# Against private SSH tunnel:
python .\benchmark_subagents.py `
  --base-url http://127.0.0.1:8000/v1 `
  --api-key "<API_KEY_FROM_/opt/vllm/api_key.txt>" `
  --json-out bench_concurrency.json

# Or directly against Packet.ai Exposed Service URL:
python .\benchmark_subagents.py `
  --base-url https://<your-packet-exposed-url>/v1 `
  --api-key "<API_KEY_FROM_/opt/vllm/api_key.txt>" `
  --json-out bench_concurrency.json
```

*(Optional)* Compare `PROFILE=speed` against `PROFILE=concurrency` to verify whether your agent workload benefits more from lower single-stream latency or larger concurrent KV cache.

---

## Step 5: Connect 10 Employees via LiteLLM & Scale to 2–8+ Replicas

Run the team router on any lightweight always-on VM/Docker host (or office server) using `litellm_config.yaml` and `docker-compose.team.yml`:

```powershell
# 1. Create .env from template
copy .env.example .env
# Edit .env and set:
#   PACKET_GPU1_URL=https://<pod1-exposed-url>/v1
#   PACKET_GPU1_API_KEY=<pod1-api-key>
#   LITELLM_MASTER_KEY=sk-team-<strong-random-key>

# 2. Start LiteLLM API router (:4000) + optional Open WebUI team chat (:3000)
docker compose -f docker-compose.team.yml up -d

#    Or start ONLY the OpenAI-compatible API router (no Open WebUI):
docker compose -f docker-compose.team.yml up -d litellm
```

Point all 10 employees' IDEs and subagents (Cursor, VS Code, Antigravity, Open WebUI) to a single stable endpoint:
- **Base URL:** `http://<router-host>:4000/v1`
- **API Key:** `<LITELLM_MASTER_KEY>` (or per-employee virtual keys via LiteLLM)
- **Model:** `qwen4-35b`

You can also benchmark through the LiteLLM proxy directly:
```powershell
python .\benchmark_subagents.py --base-url http://<router-host>:4000/v1 --api-key "<LITELLM_MASTER_KEY>" --model qwen4-35b
```

### Horizontal Scaling Rule: Independent `1×` Replicas (NOT `TP=2`)

Scale from 1 GPU to **2–8+ independent `1× RTX PRO 6000` pods** behind LiteLLM — **do NOT deploy multi-GPU `TP=2` on Packet.ai Dynamic**:

1. **Fits cleanly on 1 card (`TP=1`):** `Qwen4-35B-A3B-FP8` with NVFP4 KV cache and Engram host-RAM PLE fits inside a single 96 GB RTX PRO 6000 with headroom for 64 concurrent subagents.
2. **Linear aggregate throughput:** Adding `PACKET_GPU2_URL`, `PACKET_GPU3_URL`, `PACKET_GPU4_URL` (and duplicating blocks in `litellm_config.yaml` up to 8+ replicas) multiplies aggregate tok/s linearly with zero inter-GPU all-reduce overhead.
3. **Fault isolation on Dynamic instances:** `litellm_config.yaml` uses `routing_strategy: least-busy` with `num_retries: 2`, `allowed_fails: 3`, and `cooldown_time: 30`. If one Dynamic pod is preempted or congested, LiteLLM automatically routes around it instead of taking down the whole cluster (and can optionally fail over to DashScope or OpenRouter when uncommented in `litellm_config.yaml`).

Use your Step 4 `benchmark_subagents.py` output to pick the exact replica count for your team's daily token volume (e.g. 2 pods = `$1.52/hr`, 4 pods = `$3.04/hr`, 8 pods = `$6.08/hr` Dynamic).
