# Self-Hosted Qwen4 AI (`Qwen4-35B-A3B`) Stack — AI Agent & Operator Index

> **READ THIS FIRST.** This directory (`docs/`) is the single source of truth for any future AI agent or engineer operating, tuning, recovering, or upgrading YourOrg's production `Qwen4-35B-A3B` inference infrastructure. Every architectural decision, tuning flag, hardware roofline calculation, and bug fix below is grounded in live production telemetry (`31,554+` requests) and verified benchmarks—never guesses.

---

## 1. Two-Minute Production Topology Summary

```text
Employee IDEs (Claude Code / Anthropic & OpenAI SDKs)
   │  HTTPS  https://llm.example.com/v1/messages  (Bearer / x-api-key: <NEW_API_TOKEN>)
   ▼
Cloudflare Tunnel ──► Control-Plane VPS (<YOUR_VPS_IP>)
                        ├── New-API (:3005, /opt/new-api/data/one-api.db, Channel #4 ONLY; legacy #2/#3 disabled)
                        ├── sglang-sticky-proxy (:30000, 16/16 backends, blake2b HRW affinity, --overload-delta 5)
                        ├── frps (:7000, TLS=true, tcpMux=false, maxPoolCount=512; 16×24=384 active pool conns)
                        ├── vast-dynamic-bidder-pod4.service (vast_outbid_reclaimer.py: 10s outbid reclaim + immediate floor drop)
                        ├── vast-auto-failover.service (2-tier VRAM-aware HA: warm backup chain → <$2.99/hr auto-rent)
                        └── tps-latency-monitor (:30090, /opt/tps-monitor/)
                              │
                              ▼  Direct TLS FRP Tunnels (33–63 ms RTT, 17 proxies, zero SSH-jump hop)
GPU Pod — Primary #<YOUR_INSTANCE_ID> (Czechia, machine_id 160232, 8× RTX PRO 6000 WS, 768 GB VRAM, $4.53/hr)
   └── LIVE DP=16 under Multi-GPU CUDA MPS (v13050, 56 MiB/GPU) + 12-core NUMA/taskset pinning:
       • Slot a (:30001..30008 → VPS :30031..30038): --reserve 51539607552 (48 GiB), 1.89M KV, AI_GB=18
       • Slot b (:30051..30058 → VPS :30051..30058): --reserve 1073741824  (1 GiB),  1.98M KV, AI_GB=18
       • Shared: --slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv --context 262144 (30.93M VRAM KV, 512 cap)
       • SSH :22 → VPS :30025 | Model: gizai/Qwen4-35B-A3B-Gizlang-NV4 (33.65 GB NVFP4 + DFlash 2 + 11.5 GB PLE)

Warm Backup #1 — Pod #<YOUR_BACKUP_INSTANCE_ID> (Vietnam, machine_id 29875, 8× RTX 5090, 256 GB VRAM, STOPPED/EXITED: $0/hr GPU, $0.0463/hr disk)
   └── Pre-staged DP=8 Gizlang + 11/11 SHA-256 verified weights (32.0 GB) + frpc (:30011..30018, SSH :30023) + armed in vast-auto-failover
```

**Workload Profile:** 440–598 RPM, 12.8M–18.6M TPM (~528M–1.1B tokens/hr), 24K–65K token Claude Code coding contexts with high multi-turn prefix reuse (~67–90% when sticky-routed cleanly).

---

## 2. Golden Configuration Cheat Sheet

Use the exact profile matching the GPU VRAM tier. **Do NOT copy RTX 5090 flags onto 96 GB RTX PRO 6000 WS cards**—doing so caused a verified `-41%` prefill and `-50%` P90 TPS regression in production.

| Component / Tier | Golden Production Settings | Key Verified Outcome |
|---|---|---|
| **Primary Pod (LIVE IN PRODUCTION): `8× RTX PRO 6000 WS` — `DP=16` + Multi-GPU CUDA MPS** | **Multi-GPU CUDA MPS** (`v13050`, `CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps`, `56 MiB`/GPU)<br>Dedicated 12-core pinning: **`numactl --cpunodebind=$NODE taskset -c "$CPU_LIST"`** *(order critical!)*<br>Slot `a` (`:30001..08 → :30031..38`): `--reserve 51539607552` (`48 GiB`); Slot `b` (`:30051..58`): `--reserve 1073741824` (`1 GiB`)<br>Each: `--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv --context 262144`, `GIZLANG_AI_GB=18`, `GIZLANG_CACHE=/dev/shm/giz-cache/gpu${g}{a,b}`<br>Export `HOME=/root`, `GIZ_YES=1`, `unset PROFILE`, `GIZ_AI_API_KEY` env-only | **LIVE PRODUCTION CHAMPION (`2026-12-08T09:16Z+`):**<br>• **GPU Util:** `~40–56%` → **`88–98%` peaks (`70–98%` across all 8 GPUs!)**<br>• **Live `/metrics`:** **`116,162 tok/s` prefill (`5.57×`!)**, **`3,928.7 tok/s` decode**, `360.4 steps/s`<br>• **Live `one-api.db`:** **`18.63M TPM` (`+46%`)**, `541–598 RPM`, **`err5 = 0.00%`**, `stream_err -52%`, **P90 TPS `+81%` (`78.94 t/s`)**, **Cold `12.8K` TTFT `4.0×` faster (`1,833 ms`)**, `0 us` thermal/power throttling<br>• *Watch:* GPU 0 (`85.9–88.3°C`) & GPU 3 (`83.9–86.8°C`) at `520–561W` |
| **Alternative Low-Power / Unified-KV Mode: `DP=8` (`1` worker/GPU on 96 GB)** | `DP=8` (`1` worker/GPU), NUMA + `taskset` pinned<br>**`--slots 32 --queue 32 --kv 8 --rows 1024 --fuse conv,nv --context 262144`**<br>Default DFlash 2 drafter (omit `--drafts 64`), `GIZLANG_AI_GB=36` | Best for cooler thermals (`344W / 64°C`), max unified KV (`43.89M` total), & lowest single-worker TTFT (`161.4 ms`, `94.8–107.6 t/s` pure decode), capped at `~40%` GPU util |
| **Warm Backup Pod: `8× RTX 5090` (32 GB/GPU)** | `DP=8`, NUMA-pinned, `HOME=/root`, `GIZ_YES=1`<br>`--kv nv4` (or `--kv 4`) `--slots 32 --context 262144`<br>`GIZLANG_AI_GB=18` (auto-capped to `int(shm_gb * 0.75 / 8)`)<br>Pre-staged `11/11` SHA-256 verified weights (`32.0 GB`) + `.tune` | **Backup #1 `#<YOUR_BACKUP_INSTANCE_ID>` STAGED & STOPPED** (`exited`, `$0/hr` GPU, `$0.0463/hr` disk; `$2.9363/hr` running); armed in `vast-auto-failover` *(note: host `29875` can show `free=0` if another renter occupies it while stopped → Tier-2 auto-rent covers that gap)* |
| **VPS Sticky Proxy (`:30000`) & New-API (`:3005`)** | `sglang-sticky-proxy.service` (`16/16` backends via `/opt/sglang/switch_proxy_dp16.sh`, backup `.bak.dp8`), `--overload-delta 5`<br>New-API Channel `#4` ONLY (legacy `#2`/`#3` disabled `status=2`) | `16/16` healthy, `0` errors, `71.0%` affinity hit climbing; disabling bypass Channels `#2`/`#3` eliminated sticky-bypass & GPU 0/1 restart 500s |
| **VPS FRP Server (`:7000`) & Pod `frpc v0.61.1`** | `transport.tls.enable = true`, `transport.tcpMux = false`<br>**`frpc` `poolCount = 24`** (`16 × 24 = 384 <= 512` `frps maxPoolCount`), 17 proxies (`30031..38`, `30051..58`, SSH `30025`) | Zero SSE head-of-line blocking, `33–63 ms` RTT, `0` transport bottlenecks at `598 RPM` / `18.63M TPM` |
| **VPS Outbid Reclaimer (`vast-dynamic-bidder-pod4.service`)** | `/opt/vast-bidder/vast_outbid_reclaimer.py` (`8/8` self-tests PASS): `10s` outbid detect → `+6% + $0.10` reclaim (cap `$7.50/hr`, On-Demand lock detect) → dynamic SSH + `onstart.sh` → `15s` drop to `$4.35/hr` + `600s` anti-ping-pong floor (`competing + $0.05`) | **Live battle-tested (`09:59–10:03Z`):** Caught parked `$4.907` outbid in `9s` → won reclaim `$5.30` in `5s` → hands-free `16/16` MPS boot in `~2 min` → dropped `$5.30 → $4.96/hr` (`-$0.59/hr` saved!), `91–100%` GPU util, `0` errors |
| **VPS Auto-Failover (`vast-auto-failover.service`)** | VRAM-aware 2-tier HA (`15/15` self-tests PASS, `5/5` `bash -n`): `>=75,000 MiB` → auto `DP=16`+MPS; `<75,000 MiB` → auto `DP=8` (`--kv nv4 --rows 1024 --fuse conv,nv`, NO `--drafts 64`); `backup_instance_ids: [<YOUR_BACKUP_INSTANCE_ID>]`, `backup_max_bid = 2.95`, Tier-2 `<= $2.99/hr`, `blocked_machine_ids = [59247]`; `cutover_gizlang_dp8.sh` keeps ONLY Channel `#4` enabled (`#1/#2/#3` disabled) | Live `STANDBY: primary #<YOUR_INSTANCE_ID> running, proxy=16/16, backup_ids=[<YOUR_BACKUP_INSTANCE_ID>]`, automatic `_safe_stop_backup` & `_safe_delete_orphan_instance` leak protection |

> **VRAM-Aware Auto-Deploy (`deploy_gizlang_dp8.py` — `21/21` behavioral tests PASS, `8/8` `bash -n`):** Both `deploy_gizlang_dp8.py` and `vast_auto_failover.py` now **automatically detect GPU VRAM** (`>= 75,000 MiB` → `DP=16` + CUDA MPS + `--kv 8 --rows 1024 --fuse conv,nv --slots 16 --queue 16` + `frpc poolCount=24`; `< 75,000 MiB` → `DP=8` + `--kv nv4 --rows 1024 --fuse conv,nv --slots 32 --queue 32` without `--drafts 64` + `frpc poolCount=48`), both using `numactl`→`taskset`, `setsid` `frpc`, live `pgrep` MPS daemon checks, and `--overload-delta 5`. *(Note: `--reserve` accepts **integer bytes only** and rejects suffixes like `48G`!)*

---

## 3. Top 10 "NEVER DO THIS" Hard-Won Production Rules

1. **NEVER set `sglang-sticky-proxy --overload-delta 1` on a DP=8 cluster.** Under Poisson concurrency (`10–20` reqs/GPU), `P(preferred >= min + 1) ≈ 67%`. It caused `66.7%` cache-destroying overflows, crashed KV cache hit rate from `76.9% → 37.4%`, and doubled uncached prefill load (`3.0M → 8.0M TPM`). Keep `--overload-delta 5` (proven `4`–`5`).
2. **NEVER run `--kv nv4 --drafts 64` on 96 GB RTX PRO 6000 WS GPUs.** Direct head-to-head A/B proved `--kv 8` (default DFlash 2 drafter) beats `--kv nv4 --drafts 64` by **`+41%` median prefill** (`12,173` vs `8,619 tok/s`), **`+11%` decode** (`103.7` vs `93.7 t/s`), and keeps `P90 TPS` at `90–174 t/s` instead of `38–48 t/s`. `--kv 8` already holds `5.35M` KV tokens/GPU (`42.8M` total, >10× active working set).
3. **NEVER cap `GIZLANG_AI_GB=16` on a host with 377 GiB `/dev/shm`.** It triggered `1.38 GB/s` of tmpfs spill churn across `684,712` files with only `1.6%` reuse, burning `40–65%` kernel `sys` CPU per worker and dropping GPU util to `58.9%`. Setting `GIZLANG_AI_GB=36` + wiping stale `/dev/shm/giz-cache/gpuX/kv` cut spill from `105–229 MB/s → 0.00 MB/s`.
4. **NEVER try to force 100% GPU utilization by raising `--slots 64 --queue 0`, NEVER put `taskset` before `numactl`, and NEVER misread `lscpu`'s 384-thread average MHz as CPU throttling!** Under `DP=8`, `giz`'s single `task 0 (main)` thread genuinely saturates `100%` of one `3.69 GHz` EPYC core (active `PSR` cores ALREADY boost to `3,691.7–3,694.5 MHz` = `99.6%` max—`lscpu`'s `1,599 MHz` was merely the 376-idle-thread average!). Moving to **`DP=16` + Multi-GPU CUDA MPS** (`--rows 1024 --fuse conv,nv`) smashed the `40%` wall to **`88–98%` live GPU util** and `116K tok/s` prefill! Always invoke **`numactl --cpunodebind=$NODE taskset -c "$CPU_LIST"`** (`taskset` AFTER `numactl` so `numactl` doesn't clobber the 12-core mask!), and keep legacy New-API bypass Channels `#2`/`#3` disabled (`status=2`).
5. **NEVER run `TP=2` or `TP=8` for `Qwen4-35B-A3B` on PCIe-only Vast.ai rigs.** `nvidia-smi topo -m` shows `NODE`/`SYS` only (no NVLink, no PCIe switches). Model weights are only `~20 GB` (`3B` active MoE); TP adds 80 PCIe all-reduces/step, hurting single-request TPS and halving KV throughput. Always use `DP=8`.
6. **NEVER trust New-API `frt` (`0.1–0.3s`) as real LLM TTFT on `/v1/messages`.** Anthropic's `message_start` SSE header stamps `frt ≈ 0.2s` *before* prefill runs. Requests showing `0–5 t/s` in New-API were actually waiting `25s–586s` in SRPT prefill starvation and then decoding at `29–82 t/s` (`0` requests decoded at `0–5 t/s`). Always verify in `/var/log/gizlang/gpu*.log`.
7. **NEVER ignore Vast.ai HTTP 200 `{"success": false, "new_contract": <id>}` responses.** Vast.ai still creates a stopped ghost instance that silently bills container storage (`$0.046/hr` forever). Immediately call `DELETE /api/v0/instances/{id}/` whenever `success != True` or `intended_status == "stopped"`.
8. **NEVER run `gizlang` (`0.1.0-preview.20261208.10+`) non-interactively without `unset PROFILE`, `HOME=/root`, `GIZ_YES=1`, and the `giz -> gizlang` symlink.** A dirty `PROFILE` crashes `install.sh` on `/root/.zshrc`; missing `GIZ_YES=1` / `giz component add llm` crashes non-interactive startup with `@giz/llm (llm) is not installed and interactive approval is unavailable`; and newer builds ship `gizlang` instead of `giz`. Always export `HOME=/root GIZ_YES=1`, run `giz component add llm`, and maintain `/opt/giz-ai/bin/giz -> /opt/giz-ai/bin/gizlang`.
9. **NEVER pass `--api-key` on the `giz ai serve` command line or commit secrets to repo/docs.** Use `GIZ_AI_API_KEY` read from `chmod 600 /opt/giz-ai/api_key.txt` so keys never leak in `ps aux`. Keep local secrets strictly in gitignored `.env.deploy.local`.
10. **NEVER replace the `$4.53/hr` `8× RTX PRO 6000 WS` primary with `1× B300` (`$9.23–$10.63/hr`) or downgrade primary traffic to `8× RTX 5090` (`32 GB/card`).** `8× PRO 6000 WS` delivers `768 GB VRAM` (`2.7× B300`) and `14.34 TB/s` (`1.79× B300`) at `< 50%` the cost; `32 GB` RTX 5090 cards starve 24K–65K Claude Code prefix caching and belong strictly in failover/burst roles.

---

## 4. Documentation & Repository Map

### Production Documentation (`docs/`)

| Document | Contents | Read When... |
|---|---|---|
| **[01-PRODUCTION-ARCHITECTURE.md](./01-PRODUCTION-ARCHITECTURE.md)** | End-to-end Mermaid + ASCII topology, sticky proxy S1/S2 hashing, FRP TLS config, full port map, VPS systemd services, 2-tier auto-failover state machine, GPU pod disk/`/dev/shm`/`.tune` layout | Onboarding, debugging connectivity, adding a backup pod, or auditing failover |
| **[02-THROUGHPUT-EXPERIMENTS-AND-TUNING.md](./02-THROUGHPUT-EXPERIMENTS-AND-TUNING.md)** | Master 31,554-request trial-and-error matrix, A/B proofs for `--overload-delta 5`, `--kv 8` vs `nv4`, **`--rows 1024 --fuse conv,nv` winner**, **`DP=16` `97.8%` GPU util proof**, `3.69 GHz` vs `1.6 GHz` CPU myth-bust, `GIZLANG_AI_GB=36`, and New-API `frt` trap | Tuning TPS/TTFT/GPU util, deciding DP=8 vs DP=16, planning A/B tests, or diagnosing slow requests |
| **[03-HARDWARE-ROOFLINE-AND-COST-ECONOMICS.md](./03-HARDWARE-ROOFLINE-AND-COST-ECONOMICS.md)** | `Qwen4-35B-A3B` exact roofline math (DeltaNet + QSA + PLE), "25K TPS from 1 GPU" & "60K benchmark trap" proof, B300/B200/H200/MI355X/PRO 6000/5090/ASIC $/hr comparison, engine showdown | Evaluating GPU upgrades, vendor quotes, or engine migrations (Gizlang vs SGLang/vLLM/Basalt) |
| **[04-OPERATIONS-BUGS-AND-AI-RUNBOOK.md](./04-OPERATIONS-BUGS-AND-AI-RUNBOOK.md)** | Vast.ai bidding & ghost-pod mechanics, all `deploy_gizlang_dp8.py` bug fixes, copy-pasteable secret-free runbooks (staging, zero-downtime wave rollout, SQLite/metrics audit), troubleshooting table | Deploying a pod, running rolling upgrades, investigating outages, or fixing scripts |

### Key Repository Scripts (`../`)

| File | Role |
|---|---|
| [`deploy_gizlang_dp8.py`](../deploy_gizlang_dp8.py) & [`deploy_gizlang.ps1`](../deploy_gizlang.ps1) | VRAM-aware Windows/Linux deployer (`21/21` tests PASS): auto-`DP=16`+MPS (`>=75,000 MiB`) or auto-`DP=8` (`<75,000 MiB`) + direct TLS FRP + hardened `/root/onstart.sh` + optional cutover / `--stop-after-stage` |
| [`vast_outbid_reclaimer.py`](../vast_outbid_reclaimer.py) | 24/7 Vast.ai outbid reclaimer & immediate price lowerer (`8/8` self-tests PASS): `10s` detect, `+6%+$0.10` reclaim, dynamic SSH + `onstart.sh` recovery, `15s` drop + `600s` anti-ping-pong floor |
| [`sglang_sticky_proxy.py`](../sglang_sticky_proxy.py) | Zero-dependency Python reverse proxy (`:30000`) with `blake2b` HRW prefix affinity, `--overload-delta`, zero-buffer SSE streaming, circuit breaker, and timeout-only fail-open |
| [`vast_dynamic_bidder.py`](../vast_dynamic_bidder.py) | Legacy interruptible bid optimizer (superseded on live `vast-dynamic-bidder-pod4.service` by `vast_outbid_reclaimer.py`) |
| [`tps_latency_monitor.py`](../tps_latency_monitor.py) | 4-layer continuous telemetry collector (`:30090`, `/opt/tps-monitor/metrics_latest.json` + `history.jsonl`) |
| [`README_DEPLOY_GIZLANG.md`](../README_DEPLOY_GIZLANG.md) | 30-second Windows PowerShell quickstart for `deploy_gizlang.ps1` |
| [`new-api/EMPLOYEE_SETUP.md`](../new-api/EMPLOYEE_SETUP.md) | End-user IDE & Claude Code onboarding guide for `https://llm.example.com` |
