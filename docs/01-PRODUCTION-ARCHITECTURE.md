# 01 — Production Architecture & Control Plane

This document maps YourOrg's end-to-end self-hosted `Qwen4-35B-A3B` inference architecture, covering the request data path, prefix-affinity routing, direct TLS FRP tunneling, VPS control-plane services, 2-tier high-availability failover, and GPU pod disk/memory persistence.

---

## 1. End-to-End Architecture Diagrams

### 1.1 Mermaid Topology Diagram

```mermaid
flowchart TD
    subgraph Clients["Employee Workstations (Zero Config Changes on Failover)"]
        IDE["Claude Code / Cursor / OpenAI & Anthropic SDKs"]
    end

    subgraph Edge["Public Edge"]
        CF["Cloudflare Tunnel\nhttps://llm.example.com"]
    end

    subgraph VPS["Control-Plane VPS (<YOUR_VPS_IP>)"]
        NewAPI["New-API (:3005)\n/opt/new-api/data/one-api.db\nChannel #4 ONLY (legacy #2/#3 disabled)"]
        Proxy["sglang-sticky-proxy (:30000)\n16/16 Backends | blake2b HRW Affinity\n--overload-delta 5 | Fail-Open"]
        FRPS["frps (:7000)\nTLS=true | tcpMux=false | maxPoolCount=512"]
        Bidder["vast-dynamic-bidder-pod4.service\nIST Office-Hours Bid Guard"]
        Failover["vast-auto-failover.service\n2-Tier HA: Warm Backups -> Auto-Rent <$2.99/hr"]
        Monitor["tps-latency-monitor (:30090)\n/opt/tps-monitor/"]
    end

    subgraph Primary["Primary GPU Pod #<YOUR_INSTANCE_ID> — LIVE DP=16 + CUDA MPS (8x RTX PRO 6000 WS, $4.53/hr)"]
        FRPC1["frpc v0.61.1 (17 proxies, poolCount=24 -> 384/512)\nSlot a :30001..08 -> VPS :30031..38\nSlot b :30051..58 -> VPS :30051..58 | SSH -> :30025"]
        MPS["Multi-GPU CUDA MPS (v13050, 56 MiB/GPU)\nCUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps"]
        NUMA0["NUMA 0 (CPUs 0..95, 12 cores/worker): GPU 0..3 a+b\n--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv"]
        NUMA1["NUMA 1 (CPUs 96..191, 12 cores/worker): GPU 4..7 a+b\n--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv"]
        SHM1["/dev/shm/giz-cache/gpu{0..7}{a,b}\nGIZLANG_AI_GB=18 each (288/377 GiB cap)"]
    end

    subgraph Backup1["Warm Backup #1 Pod #<YOUR_BACKUP_INSTANCE_ID> (Vietnam, machine_id 29875, 8x RTX 5090, STOPPED $0/hr GPU | $0.0463/hr disk)"]
        FRPC2["frpc v0.61.1 (pre-staged)\n:30001..30008 -> VPS :30011..30018\nSSH :22 -> VPS :30023"]
        B1GPUs["DP=8 Gizlang Workers + /root/onstart.sh\n11/11 SHA-256 Verified NV4 (32.0 GB) | Armed in Failover"]
    end

    IDE -->|"HTTPS /v1/messages & /v1/chat/completions"| CF
    CF --> NewAPI
    NewAPI -->|"HTTP 127.0.0.1:30000"| Proxy
    Proxy -->|"Active DP=16 (:30031..38 + :30051..58)"| FRPS
    FRPS <-->|"Direct TLS TCP (33-63 ms RTT)"| FRPC1
    FRPC1 --> NUMA0
    FRPC1 --> NUMA1
    MPS --- NUMA0
    MPS --- NUMA1
    NUMA0 --- SHM1
    NUMA1 --- SHM1

    FRPS -.->|"Tier-1 Wake Cutover (:30011..30018)"| FRPC2
    FRPC2 -.-> B1GPUs

    Bidder -.->|"Vast API + :30031..30038 health"| Primary
    Failover -.->|"Monitors :30000/healthz & Vast API"| Proxy
    Failover -.->|"Tier-1 Wake / Tier-2 Auto-Rent"| Backup1
    Monitor -.->|"Scrapes :30000/proxy-stats & one-api.db"| Proxy
```

### 1.2 ASCII Data-Path & Control-Plane Schematic

```text
+-----------------------------------------------------------------------------+
|  Employee IDE (Claude Code / OpenAI / Anthropic Client)                     |
|  Endpoint: https://llm.example.com   Auth: <NEW_API_TOKEN>                |
+------------------------------------+----------------------------------------+
                                     | HTTPS (SSE unbuffered)
                                     v
+-----------------------------------------------------------------------------+
|  Cloudflare Tunnel  -->  VPS <YOUR_VPS_IP> (Control Plane)                 |
|  +-----------------------------------------------------------------------+  |
|  | New-API (:3005)  [SQLite: /opt/new-api/data/one-api.db]               |  |
|  |   Channel #4 ONLY -> http://127.0.0.1:30000 (legacy #2/#3 disabled)   |  |
|  +-----------------------------------+-----------------------------------+  |
|                                      v                                      |
|  +-----------------------------------------------------------------------+  |
|  | sglang-sticky-proxy (:30000) [16/16 healthy backends]                 |  |
|  |   1) Extract key: S1 (metadata.user_id / prompt_cache_key)            |  |
|  |                   S2 (system + msg0/msg1 + tools, strip cache_control)|  |
|  |   2) blake2b HRW rank across 16 DP workers                            |  |
|  |   3) Overflow iff preferred.in_flight >= min_in_flight + 5            |  |
|  |   4) Timeout-only fail-open (prevents synthetic 503 storms)           |  |
|  +-----------------------------------+-----------------------------------+  |
|                                      | 127.0.0.1:30031..38 & :30051..58     |
|                                      v                                      |
|  +-----------------------------------------------------------------------+  |
|  | frps (:7000) [TLS=true, tcpMux=false, maxPoolCount=512, token auth]   |  |
|  +-----------------------------------+-----------------------------------+  |
+--------------------------------------|--------------------------------------+
                                       | Internet Direct TLS (33-63 ms RTT)
                                       v
+-----------------------------------------------------------------------------+
|  Primary Pod #<YOUR_INSTANCE_ID> — DP=16 + Multi-GPU CUDA MPS v13050 (/tmp/nvidia-mps)|
|  +-----------------------------------------------------------------------+  |
|  | frpc v0.61.1 (17 proxies, poolCount=24 -> 384/512, flock supervisor)  |  |
|  +-------------------+-------------------------------+-------------------+  |
|                      |                               |                      |
|  NUMA 0 (12-core taskset: 0a=0-11..3b=84-95)   NUMA 1 (4a=96-107..7b=180-191)
|  GPU 0..3 Slot a -> :30001..04 (48 GiB res)    GPU 4..7 Slot a -> :30005..08
|  GPU 0..3 Slot b -> :30051..54 ( 1 GiB res)    GPU 4..7 Slot b -> :30055..58
|  Per-worker cache: /dev/shm/giz-cache/gpu{0..7}{a,b} (GIZLANG_AI_GB=18)     |
+-----------------------------------------------------------------------------+
```

---

## 2. Complete Port & Network Topology Table

All GPU worker ports are bound strictly to `127.0.0.1` on both the GPU pod and the VPS—zero inference ports are exposed directly on the public internet.

| Layer / Role | Pod Local Port | VPS Loopback Port | FRP Proxy Prefix | Protocol / Auth | Notes |
|---|---|---|---|---|---|
| **Public API Edge** | — | Cloudflare Tunnel → `:3005` | — | HTTPS / `<NEW_API_TOKEN>` | `https://llm.example.com` (Anthropic `/v1/messages` & OpenAI `/v1/chat/completions`) |
| **New-API Gateway** | — | `127.0.0.1:3005` | — | HTTP | SQLite DB `/opt/new-api/data/one-api.db`, Channel `#4` ONLY → `127.0.0.1:30000` (legacy bypass `#2`/`#3` disabled `status=2`) |
| **Sticky Affinity Proxy** | — | `127.0.0.1:30000` | — | HTTP (unbuffered SSE) | Routes across active **`DP=16`** backends (`16/16` healthy); exposes `/healthz` and `/proxy-stats` |
| **FRP Control Plane** | — | `0.0.0.0:7000` | — | TLS TCP / `<FRP_TOKEN>` | Direct pod-to-VPS TLS tunnel (`tcpMux=false`, `maxPoolCount=512`; `16 × 24 = 384` active pool conns) |
| **Primary Pod Slot `a` (`#<YOUR_INSTANCE_ID>`, 8× PRO 6000 WS)** | `127.0.0.1:30001..30008` | `127.0.0.1:30031..30038` | `giz-stage-gpu0..7` | HTTP / `<GIZ_AI_API_KEY>` | Active `DP=16` Slot `a` (`--reserve 51539607552`, `47.05 GiB` VRAM, `1,891,120` KV/worker) |
| **Primary Pod Slot `b` (`#<YOUR_INSTANCE_ID>`, 8× PRO 6000 WS)** | `127.0.0.1:30051..30058` | `127.0.0.1:30051..30058` | `giz-stage-gpu0b..7b` | HTTP / `<GIZ_AI_API_KEY>` | Active `DP=16` Slot `b` (`--reserve 1073741824`, `48.09 GiB` VRAM, `1,975,136–1,975,936` KV/worker) |
| **Primary Pod Recovery SSH** | `127.0.0.1:22` | `127.0.0.1:30025` | `giz-stage-ssh` | SSH (`id_ed25519_vast`) | Used by `vast-dynamic-bidder-pod4` recovery hook (17th FRP proxy) |
| **Backup #1 Pod (`#<YOUR_BACKUP_INSTANCE_ID>`, 8× RTX 5090)** | `127.0.0.1:30001..30008` | `127.0.0.1:30011..30018` | `giz-gpu0..7` | HTTP / `<GIZ_AI_API_KEY>` | Pre-staged warm backup slot; ready for Tier-1 cutover via `cutover_gizlang_dp8.sh` |
| **Backup #1 Recovery SSH** | `127.0.0.1:22` | `127.0.0.1:30023` | `giz-ssh` | SSH (`id_ed25519_vast`) | Reverse SSH tunnel for VPS control-plane wake & diagnostics |
| **Optional 1× On-Demand Backup** | `127.0.0.1:30001` | `127.0.0.1:30019` (SSH `:30024`) | `giz-backup-gpu0` | HTTP / `<GIZ_AI_API_KEY>` | Optional New-API fallback channel (`priority=15`, `type=63`, `vast-backup-gizlang-od`) |
| **Reserved Backup #2 Slot** | `127.0.0.1:30001..30008` | `127.0.0.1:30041..30048` | `giz-b2-gpu0..7` | HTTP / `<GIZ_AI_API_KEY>` | Reserved non-overlapping block for a second warm DP=8 pod |
| **TPS & Latency Monitor** | — | `127.0.0.1:30090` | — | HTTP (JSON status API) | Loopback observability endpoint (`/opt/tps-monitor/metrics_latest.json`) |

---

## 3. Sticky Proxy Routing Mechanics (`sglang_sticky_proxy.py`)

Because `DP=16` runs 16 independent Gizlang workers (`30,933,248` total VRAM KV positions across Slot `a` + Slot `b` + Qwen4 hybrid DeltaNet recurrent checkpoint `marks`; or `43.89M` across 8 unified workers in `DP=8`), sending consecutive turns of a Claude Code session to different workers forces catastrophic re-prefill. `sglang-sticky-proxy` (`:30000`, pure Python stdlib, `TCP_NODELAY`, `8 KiB` zero-buffer SSE chunks) preserves prefix locality via a deterministic 3-step pipeline:

1. **Affinity Key Extraction (`extract_affinity_key`, never mutates raw body):**
   - **Tier S1 (Explicit Session Affinity):**
     - Anthropic `/v1/messages` (Claude Code): `metadata.user_id` → `user_id:<uid>`.
     - OpenAI `/v1/chat/completions` & `/v1/responses`: `prompt_cache_key` → `cache_key:<pck>`.
   - **Tier S2 (Canonical Prefix Fingerprint):**
     - Strips ephemeral `cache_control` markers recursively (depth ≤ 6) so moving Claude Code cache breakpoints never breaks GPU stickiness.
     - For `/v1/responses`: hashes canonical `instructions` (≤4096 chars) + first `input` item (≤2048 chars) + ordered tool names (≤2048 chars).
     - For `/v1/messages` & `/v1/chat/completions`: hashes `system` / leading `system|developer` message (≤4096 chars) + first differentiating user message (≤2048 chars) + ordered tool names.
   - **Large Payload Guard (>16 MiB):** Skips full `json.loads()` to protect VPS RAM; scans first/last `64 KiB` via regex for `user_id`, falling back to `blake2b` of the first `8 KiB`.
2. **Highest Random Weight (HRW / Rendezvous Hashing) + Overload Guard:**
   - Ranks all 8 backends by `blake2b(key + \x00 + backend_url)` (8-byte digest). When one GPU restarts or goes down, only `1/8` of sessions move instead of reshuffling the entire ring.
   - Routes to the top healthy backend **unless** `top_healthy.in_flight >= min_in_flight + overload_delta` (production value: **`5`**). When overloaded, overflows to the least-loaded healthy backend (breaking ties by HRW rank).
3. **Health Probing, Circuit Breaker & Fail-Open Guard:**
   - Active background probe every `5s` (`15s` timeout, `3` consecutive failures to open circuit); automatically skips redundant probes when a healthy backend served an HTTP `< 500` live response within `2 × health_interval`.
   - **Timeout-Only Fail-Open:** If all 8 backends trip due *only* to HTTP timeouts (TCP still reachable, GPUs momentarily saturated by heavy prefill), the proxy refuses to emit synthetic `503`s and forwards to the least-loaded timeout-only backend (`reason="fail_open"`). Hard `ECONNREFUSED` still fails closed.

---

## 4. FRP Direct TLS Tunnel Configuration (`frpc v0.61.1`)

Direct `frpc` replaced earlier SSH-jump tunnels to eliminate single-TCP multiplexing bottlenecks and reduce jitter:

```toml
# /opt/frp/frpc.toml (chmod 0600 on GPU pod — generated by deploy_gizlang_dp8.py)
serverAddr = "<YOUR_VPS_IP>"
serverPort = 7000

auth.method = "token"
auth.token = "<FRP_TOKEN>"

transport.tcpMux = false
transport.tls.enable = true
transport.poolCount = 24      # Primary DP=16: 16×24=384 <= 512 frps maxPoolCount (DP=8 uses 48; 1x backup uses 16)

loginFailExit = false

[[proxies]]
name = "giz-gpu0"
type = "tcp"
localIP = "127.0.0.1"
localPort = 30001
remotePort = 30011
# ... repeated for gpu1..gpu7 and ssh (:22 -> :30023)
```

- **Why `transport.tcpMux = false`:** Disables Yamux stream multiplexing over a single TCP connection so a stalled packet or large 250 KB prompt upload on one request never head-of-line blocks concurrent SSE token streams on the other 7 GPUs.
- **Supervision:** `/opt/frp/run_frpc.sh` holds an exclusive `flock -n 9 /var/run/frpc.lock` lock and loops with a `2s` restart delay, preventing duplicate `frpc` processes while auto-recovering from transient network drops.

---

## 5. VPS Control-Plane Services Inventory (`<YOUR_VPS_IP>`)

| Service / Path | Type | Purpose & Key Configuration |
|---|---|---|
| `new-api.service` (`/opt/new-api/data/one-api.db`) | Systemd / App | Multi-user API gateway (`:3005`), employee token auth, usage accounting, Anthropic↔OpenAI routing; **Channel `#4` ONLY** → `http://127.0.0.1:30000`. Legacy bypass Channels `#2` (`vast-gpu0-gizlang` → `:30031`) and `#3` (`vast-gpu1-gizlang` → `:30032`) disabled (`status=2`, `abilities.enabled=0`, auto-synced via `SYNC_FREQUENCY=60` with zero restart) to stop sticky bypass & GPU 0/1 restart 500s. |
| `cloudflared` | Systemd daemon | Publishes `https://llm.example.com` → VPS New-API `:3005` without exposing origin ports directly. |
| `sglang-sticky-proxy.service` | Systemd (`/etc/systemd/system/...`) | Sticky prefix-affinity reverse proxy on `:30000` with `--overload-delta 5`, **`16/16` healthy backends** (`:30031..30038` + `:30051..30058`), managed by `/opt/sglang/switch_proxy_dp16.sh` (rollback backup `.bak.dp8` and `.bak.od1`). |
| `frps.service` (`/opt/frp/token.txt`) | Systemd | FRP v0.61.1 server on `:7000`, TLS enabled, `maxPoolCount = 512`, token auth (`17` proxies registered from Primary `#<YOUR_INSTANCE_ID>`). |
| `vast-dynamic-bidder-pod4.service` (`/opt/vast-bidder/vast_outbid_reclaimer.py`) | Systemd (`active`, `8/8` self-tests PASS) | 24/7 **Outbid Reclaimer & Immediate Price Lowerer**: `10s` outbid detect → immediate `+6% + $0.10` reclaim (cap `$7.50/hr`, On-Demand lock detect) → dynamic SSH discovery (`FRP :30025` → live `public_ip:22` → `ssh_host:ssh_port`) + `/root/onstart.sh` verification until `16/16` healthy → immediate `15s` drop to `--target-bid $4.35/hr` with anti-ping-pong circuit breaker (`learned_floor = competing + $0.05`, locked `600s`). Battle-tested live `09:59–10:03Z` (`$5.55 → $4.35 → $4.907 outbid caught in 9s → reclaimed $5.30 in 5s → hands-free 16/16 boot in ~2m → dropped to $4.96/hr`, saving `-$0.59/hr`). |
| `vast-auto-failover.service` | Systemd (`/opt/vast-failover/`, `15/15` self-tests PASS) | 24/7 autonomous **VRAM-aware** 2-tier failover daemon (`vast_auto_failover.py`, `config.json`, `state.json`), live `STANDBY: primary #<YOUR_INSTANCE_ID> running, proxy=16/16, backup_ids=[<YOUR_BACKUP_INSTANCE_ID>]`. Auto-selects `DP=16`+MPS (`>=75,000 MiB` VRAM) or optimized `DP=8` (`<75,000 MiB`). Hot-reloads `config.json` without restart. |
| `/opt/sglang/cutover_gizlang_dp8.sh` & `/opt/sglang/switch_proxy_dp16.sh` | Executable scripts (`5/5` `bash -n`) | Atomic VRAM-aware cutover (`cutover_gizlang_dp8.sh` supports both 8-port and 16-port proxy cutovers with `OVERLOAD_DELTA="5"`, enforces ONLY Channel `#4` enabled and keeps legacy Channels `#1/#2/#3` permanently disabled `status=2, enabled=0`) and live 16-backend switcher (`switch_proxy_dp16.sh`). |
| `/opt/tps-monitor/` (`tps_latency_monitor.py`) | Monitoring daemon (`:30090`) | 4-layer telemetry snapshots (`metrics_latest.json`, `history.jsonl`). *(Optional hygiene: `--sglang-urls` currently lists the 8 Worker-A ports only — zero false alerts, expand to all 16 ports + `gizai_*` parser for complete Layer 3/4 visibility.)* |
| `/opt/sglang/api_key.txt` | Secret file (`0600`) | Shared Gizlang backend Bearer key fetched in-memory over SSH by `deploy_gizlang_dp8.py`. |

---

## 6. Two-Tier High-Availability & Auto-Failover State Machine

`vast-auto-failover.service` eliminates manual intervention if the interruptible primary pod is preempted, loses connectivity, or suffers host hardware failure—with **zero employee IDE config changes** and a hard **`< $3.00/hr` budget ceiling**.

```mermaid
stateDiagram-v2
    [*] --> STANDBY
    STANDBY --> STANDBY : Poll every 30s (primary running & proxy > 0 healthy)\nEvery 5m refresh unbiased backups_readiness
    STANDBY --> TRIGGERED : Outage >= 90s sustained\n(0 healthy backends OR primary stopped/missing)

    TRIGGERED --> TIER1_WARM_CHAIN : Iterate ordered backup_instance_ids
    TIER1_WARM_CHAIN --> TIER1_NEXT : Host unrentable / SSH timeout / 0 healthy ports\nIMMEDIATELY PUT state=stopped (_safe_stop_backup)
    TIER1_NEXT --> TIER1_WARM_CHAIN : Next backup ID in list
    TIER1_WARM_CHAIN --> CUTOVER : Backup healthy on 30011..30018

    TIER1_NEXT --> TIER2_AUTORENT : All warm backups exhausted (or list empty)
    TIER2_AUTORENT --> TIER2_RETRY : success=false / Outbid / stopped\nIMMEDIATELY DELETE orphan pod (_safe_delete_orphan_instance)
    TIER2_RETRY --> TIER2_AUTORENT : Next candidate (up to top 5 < $2.99/hr,\nexcluding blocked_machine_ids=[59247])
    TIER2_AUTORENT --> CUTOVER : Fresh pod staged & healthy

    CUTOVER --> COOLDOWN : Run cutover_gizlang_dp8.sh --allow-partial\nUpdate bidder service + rotate config.json
    COOLDOWN --> STANDBY : 600s cooldown elapsed
```

### Key Failover Guardrails (Verified 15/15 Offline Self-Tests, 5/5 `bash -n`)
- **VRAM-Aware Auto-Profile (`deploy_gizlang_dp8.py` `21/21` tests & `vast_auto_failover.py` `15/15` tests):**
  - **`>= 75,000 MiB` VRAM (`RTX PRO 6000 WS 96 GB` / `H100` / `H200`):** Auto-deploys **`DP=16` + Multi-GPU CUDA MPS** (`--kv 8 --rows 1024 --fuse conv,nv --slots 16 --queue 16`, `numactl`→`taskset`, `frpc poolCount=24`, 16-backend proxy `--overload-delta 5`).
  - **`< 75,000 MiB` VRAM (`RTX 5090 32 GB`):** Auto-deploys optimized **`DP=8`** (`--kv nv4 --rows 1024 --fuse conv,nv --slots 32 --queue 32`, NO `--drafts 64`, `numactl`→`taskset`, `frpc poolCount=48`, 8-backend proxy `--overload-delta 5`).
  - `cutover_gizlang_dp8.sh` strictly enforces **ONLY Channel `#4` enabled** and permanently keeps legacy Channels `#1/#2/#3` disabled (`status=2, enabled=0`).
- **Unbiased Standby Readiness (`state.json` every 5 min):** Queries `GET /api/v1/instances/` + `POST /api/v0/bundles/` for every backup `machine_id`. Strictly counts `host_free_gpus` only where `rentable == True AND rented == False`, setting `ready_for_fast_wake: True` only if `host_free_gpus >= num_gpus`, `host_rentable == True`, and `host_min_bid <= backup_max_bid` (`$2.95`).
- **Tier 1 Wake, Automatic SSH Self-Heal & Leak Prevention:** Queries live `host_min`, bids `min(2.95, round(host_min + 0.15, 2))`, calls `PUT state=running`, polls up to `90s` for `running` + SSH. Connects via `/root/.ssh/id_ed25519_vast` and performs automatic **SSH self-heal** before launching—injecting `export GIZ_YES=1`, `export HOME=/root`, `unset PROFILE`, running `GIZ_YES=1 /opt/giz-ai/bin/giz component add llm || true` (preventing non-interactive `@giz/llm` approval crashes on `gizlang 0.1.0-preview.20261208.10+`), and ensuring hardened `/opt/frp/run_frpc.sh` (`setsid`) + `bash /root/onstart.sh` (live `pgrep` MPS reset + explicit `wait "${PIDS[@]}"`) are active. Once ports pass health checks, cuts over via `cutover_gizlang_dp8.sh --allow-partial` and rotates `config.json`. On *any* failure, `_safe_stop_backup` forces `PUT state=stopped` so Vast cannot silently queue-start it later.
- **Tier 2 Auto-Rent (`< $3.00/hr` Hard Cap):** Caps `auto_rent_max_price = 2.99`, excludes `blocked_machine_ids = [59247]`, bids `min(2.99, round(max(min_bid * 1.06, min_bid + 0.16), 2))`, bootstraps fresh pods with VRAM-aware `DP=16`/`DP=8` + `GIZ_YES=1` / `HOME=/root` / `component add llm`, and immediately calls `DELETE /api/v0/instances/{id}/` on any `success: false` / `Outbid` / `stopped` contract before trying the next candidate (up to 5).

### Live Fleet Status (Verified Post-Reclaim `2026-12-08T10:03Z`)
- **Primary (`#<YOUR_INSTANCE_ID>`) — LIVE `DP=16` + MULTI-GPU CUDA MPS (Hands-Free Cold Reboot Verified!):** `machine_id 160232`, Czechia CZ, `8× RTX PRO 6000 WS` (`768 GB` VRAM, `377 GiB` `/dev/shm`), running at **`$4.96/hr` base / `$5.066/hr` `dph_total`** (locked above competitor's `$4.907` parked bid by `vast_outbid_reclaimer.py`, down `-$0.59/hr` from `$5.55`). Holds `91–100%` GPU util with `0` errors across `16/16` healthy MPS workers (`v13050`, `56 MiB`/GPU), 12-core `numactl`→`taskset` pinning, `--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv --context 262144` (`30,933,248` total VRAM KV; `GIZLANG_AI_GB=18`), 17 FRP proxies (`poolCount=24`), and `sglang-sticky-proxy` (`16/16` healthy, `--overload-delta 5`).
- **Warm Backup #1 (`#<YOUR_BACKUP_INSTANCE_ID>` — `qwen4-backup-1-8x5090`) — STAGED, STOPPED & ARMED:**
  - **Host & Specs:** `machine_id 29875`, Vietnam VN, `8× RTX 5090` (`256 GB` VRAM), `378 GB` RAM, `188 GiB` `/dev/shm`, `100 GB` disk, `927 Mbps`, `rel=0.9928`.
  - **Staged Artifacts:** `aria2c -x 16 -s 16 -j 8` (`111 MiB/s`) model download with **`11/11` `sha256sum` VERIFIED** (`32.0 GB` used on disk); `frpc v0.61.1`, `/opt/frp/frpc.toml` (`30011..30018`, SSH `30023`), `/opt/frp/run_frpc.sh`, `/opt/giz-ai/bin/giz -> /opt/giz-ai/bin/gizlang`, `/opt/giz-ai/launch_gpu.sh`, and `/root/onstart.sh` all staged.
  - **Final Billing State:** **STOPPED & EXITED** (`intended_status: "stopped"`, `actual_status: "exited"`), costing **`$0.00/hr` GPU** + **`$0.0463/hr` container disk** while parked (`$2.89/hr` base / `$2.9363/hr` API total when active). Remaining Vast.ai account credit verified in healthy range.
  - **Failover Registration & Honest Occupancy Reality (VPS `<YOUR_VPS_IP>`):** `vast-auto-failover.service` (PID `151350`, `active`, `STANDBY: primary #<YOUR_INSTANCE_ID> running, proxy=16/16, backup_ids=[<YOUR_BACKUP_INSTANCE_ID>]`, `11/11` `--self-test` PASS) enforces `backup_max_bid: $2.95` and `auto_rent_max_price: $2.99`. Immediately after stop, `backups_readiness["<YOUR_BACKUP_INSTANCE_ID>"]` reported `host_free_gpus: 8, host_rentable: true, host_min_bid: $2.67, ready_for_fast_wake: true`; subsequently, when another Vast renter occupied host `29875` while `#<YOUR_BACKUP_INSTANCE_ID>` sat stopped, readiness honestly flipped to `free=0, rentable=False` — proving why continuous 5-min `backups_readiness` monitoring AND Tier-2 `< $2.99/hr` auto-rent are essential!
- **Backup #2:** Intentionally `0` pods rented—empirical audit verified no second `8× RTX 5090` (`>= 350 GB RAM`) is holdable stably under `< $3.00/hr` without immediate auction preemption (see [Doc 04](./04-OPERATIONS-BUGS-AND-AI-RUNBOOK.md#1-vastai-interruptible-market--api-pitfalls)).

---

## 7. GPU Pod Filesystem, `/dev/shm`, NUMA & `.tune` Persistence Layout

Container restarts on Vast.ai preserve the container overlay disk (`/opt/`, `/root/`) while wiping `/dev/shm/`. All persistent assets live on disk; ephemeral hot KV caches live in `/dev/shm/`.

```text
/
├── root/
│   └── onstart.sh                        # Idempotent boot: starts CUDA MPS -> boots 8x Slot a (wait 8/8 ready) -> boots 8x Slot b (zero VRAM race) + frpc + sshd
├── tmp/
│   └── nvidia-mps/                       # CUDA_MPS_PIPE_DIRECTORY for Multi-GPU CUDA MPS v13050 daemon
├── opt/
│   ├── giz-models/
│   │   └── Qwen4-35B-A3B-Gizlang-NV4/    # 33.65 GB model weights + DFlash 2 drafter + 11.52 GB Q4_0 PLE table
│   │       └── tune/
│   │           └── sm_120-*.tune         # Live kernel tuning cache written by Gizlang on flag/build changes
│   ├── giz-ai/
│   │   ├── bin/
│   │   │   ├── gizlang                   # Native 66 MB Gizlang runtime binary
│   │   │   └── giz -> gizlang            # Mandatory compatibility symlink
│   │   ├── tune/
│   │   │   └── sm_120-*.tune             # Persistent backup of compiled kernel .tune (copied into /dev/shm on boot)
│   │   ├── launch_gpu.sh                 # Per-worker launcher: launch_gpu.sh <gpu> <a|b> (NUMA + 12-core taskset + MPS)
│   │   └── api_key.txt                   # chmod 0600 — loaded into GIZ_AI_API_KEY env var (never argv)
│   └── frp/
│       ├── frpc                          # FRP v0.61.1 Linux amd64 binary (downloaded directly from GitHub)
│       ├── frpc.toml                     # chmod 0600 — 17 proxies, TLS=true, tcpMux=false, poolCount=24 (384/512)
│       └── run_frpc.sh                   # chmod 0755 — flock-guarded auto-restart supervisor
├── dev/shm/                              # Ephemeral tmpfs (377 GiB on Primary #<YOUR_INSTANCE_ID>; wiped on reboot)
│   └── giz-cache/
│       ├── weights/                      # Staged weight cache
│       ├── tune/                         # Restored .tune files for fast parallel startup
│       └── gpu{0..7}{a,b}/               # 16 isolated per-worker KV spill caches (GIZLANG_AI_GB=18 each; 288/377 GiB cap)
└── var/log/
    ├── gizlang/gpu{0..7}{a,b}.log        # Per-worker inference, prefill/decode timing, and stall logs
    └── frpc.log                          # FRP tunnel registration & reconnect log
```

### Critical Persistence, CUDA MPS & NUMA/CPU Pinning Details
- **Multi-GPU CUDA MPS & Ordered Two-Stage Boot (`/root/onstart.sh` — Cold-Reboot Hardened):**
  - Checks live daemon (`! pgrep -x nvidia-cuda-mps-control` — **NEVER** `[ ! -S /tmp/nvidia-mps/control ]`, which fails on stale container-restart sockets!), runs `rm -rf /tmp/nvidia-mps /tmp/nvidia-mps-log && mkdir -p /tmp/nvidia-mps /tmp/nvidia-mps-log`, and starts `nvidia-cuda-mps-control -d` (`v13050`, `56 MiB`/GPU) **before** Slot `a`.
  - Launches `frpc` detached in its own session (`(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)`) and tracks Slot `a`/`b` wait jobs via explicit `PIDS+=($!); wait "${PIDS[@]}"` (**ZERO bare `wait`** so `run_frpc.sh` never blocks Slot `b` startup!).
  - Boots all 8 **Slot `a`** workers (`--reserve 51539607552`, `47.05 GiB` VRAM) until **`8/8 ready: true`**, then boots all 8 **Slot `b`** workers (`--reserve 1073741824`, `48.09 GiB` VRAM) until `8/8 ready: true` — verified hands-free in `~2 min` during the `2026-12-08T10:00Z` live outbid reclaim reboot!
- **Dedicated 12-Core Physical CPU Pinning (CRITICAL `numactl` → `taskset` Ordering!):** Primary pod `#<YOUR_INSTANCE_ID>` has dual EPYC sockets (`384` threads): NUMA 0 workers `0a..3b` are pinned to disjoint 12-core slices (`0a=0-11`, `0b=12-23`, ..., `3b=84-95`) and NUMA 1 workers `4a..7b` to `4a=96-107`, ..., `7b=180-191`. **CRITICAL:** Always invoke **`numactl --cpunodebind=$NODE taskset -c "$CPU_LIST" ...`** (`taskset` MUST come **AFTER** `numactl`, otherwise `numactl` overwrites `taskset`'s CPU affinity mask!).
- **`.tune` Cache Location Trap:** Gizlang writes updated kernel tuning files into `/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4/tune/sm_120-*.tune` whenever serve flags change (e.g., `184` fused kernels for `--fuse conv,nv`). Always sync `/opt/giz-models/.../tune/*.tune` into `/opt/giz-ai/tune/` after warming the first worker *before* booting the rest or stopping a warm backup pod.
