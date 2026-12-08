# 04 — Operations, Hard-Won Bugs & AI Agent Runbook

This runbook captures every Vast.ai market trap, `deploy_gizlang_dp8.py` / Gizlang runtime bug already solved, copy-pasteable secret-free operational procedures, and a symptom-to-fix troubleshooting matrix.

> **Security Rule:** All commands below use placeholders (`<VAST_API_KEY>`, `<VPS_PASSWORD>`, `<GIZ_AI_API_KEY>`, `<POD_SSH_HOST>`, `<POD_SSH_PORT>`). Never paste real keys or tokens into shell history, markdown docs, or CLI `--api-key` arguments.

---

## 1. Vast.ai Interruptible Market & API Pitfalls

Empirical findings from auditing and bidding on every verified `8× RTX 5090` host `<= $3.60/hr` on Vast.ai (`2026-12-08`):

### 1.1 The Four Vast.ai Traps Every Agent Must Handle
1. **The `rented: False` Active-Bidder Trap:**
   - Vast.ai listings with `rented: False` and an attractive `min_bid` (e.g., `$1.96–$2.67/hr`) often have **aggressive competing auto-bidders** sitting on the machine.
   - Empirical proof: On Alberta `44733` (`$2.27 → $3.33/hr`), Vietnam `153851` (`$2.67 → $3.46/hr`), and Alberta `8133` (`$1.96 → $3.50/hr`), freshly booted `$2.90/hr` instances were **preempted in 5–12 seconds**!
2. **Exact Minimum Outbid Math (`1.05x + $0.005` + Disk Overhead):**
   - Outbidding an existing/contested interruptible offer requires at least **`>= 1.05 × min_bid + $0.005`** on base GPU bid—*before* adding container storage (`$0.015–$0.091/hr` for 100 GB).
   - Example: `machine_id 34223` (`min_bid = $2.933`) needs `~$3.08/hr`, and `44034` (`min_bid = $2.800` + `$0.0913` disk) needs `~$3.03/hr`—both fail under a strict `< $3.00/hr` total cap.
   - **Our Safe Bid Formula** (implemented in both `deploy_gizlang_dp8.py` and `vast_auto_failover.py`):
     ```python
     bid = min(float(max_price), round(max(min_bid * 1.06, min_bid + 0.16), 2))
     ```
3. **HTTP 200 `{"success": false, "new_contract": <id>}` Ghost-Pod Storage Leak (CRITICAL):**
   - Even when `PUT /api/v0/asks/{offer_id}/` returns **HTTP 200** with `{"success": false, "new_contract": <id>}` (or an instance flips immediately to `intended_status: "stopped"` / `"outbid"`), Vast.ai **still creates a stopped container that silently bills storage indefinitely**.
   - **Mandatory Rule:** Whenever `rent_resp.get("success") is not True`, or `intended_status == "stopped"`, or `"outbid"` appears in `status_msg`, **IMMEDIATELY call `DELETE /api/v0/instances/{new_contract}/`** before moving to the next offer!
4. **Known-Broken & Denylisted Hosts:**
   - **`machine_id 59247`** (Texas US, deverified/broken) is permanently hardcoded into `BLOCKED_MACHINE_IDS = frozenset({59247})` in `deploy_gizlang_dp8.py` and `blocked_machine_ids: [59247]` in `/opt/vast-failover/config.json`.
   - **Budget Enforcement:** Both `vast-auto-failover.service` (`backup_max_bid = 2.95`, `auto_rent_max_price = 2.99`) and backup staging workflows strictly enforce **`< $3.00/hr`**.

### 1.2 Verified `8× RTX 5090` Market Snapshot (Why Backup #2 Is Intentionally Empty)

| `machine_id` | Region | RAM / Down | Disk/hr (100GB) | Live `min_bid` | Empirical Outcome (`< $3.00/hr` cap) |
|---:|---|---:|---:|---:|---|
| **`29875`** | Vietnam VN | `378 GB` / `927 Mbps` | `$0.0457` | `$2.888` | **OWNED — Backup #1 (`#<YOUR_BACKUP_INSTANCE_ID>`, `$2.936/hr`)**, sole stable `< $3.00/hr` `8× 5090` host |
| `44733` | Alberta CA | `378 GB` / `2469 Mbps` | `$0.0457` | `$2.27 → $3.33` | Preempted in `12s` at `$2.90`, orphan deleted |
| `153851` | Vietnam VN | `755 GB` / `853 Mbps` | `$0.0457` | `$2.67 → $3.46` | Preempted in `6s` at `$2.90`, orphan deleted |
| `8133` | Alberta CA | `756 GB` / `2401 Mbps` | `$0.0457` | `$1.96 → $3.50` | Active auto-bidder preempted in `5s`, orphan deleted |
| `34223` | South Korea KR | `629 GB` / `4410 Mbps` | `$0.0146` | `$2.933` | `success: false` (`1.05x ≈ $3.08 > $3.00`), orphan deleted |
| `44034` | Washington US | `504 GB` / `820 Mbps` | `$0.0913` | `$2.800` | `resources_unavailable` (`1.05x + disk = $3.03 > $3.00`), deleted |
| `145403` | Alberta CA | `756 GB` / `2766 Mbps` | `$0.0457` | `$3.128` | Over `< $3.00/hr` cap, deleted |
| `48679` | Alberta CA | `315 GB` / `2640 Mbps` | `$0.0274` | `$2.408` | Rejected: `< 350 GB` RAM filter (`45 GB/GPU`) |
| `59247` | Texas US | `391 GB` / `783 Mbps` | `$0.0274` | `$2.133` | **Denylisted / deverified** |

> **Alternative `< $3.00/hr` Half-Capacity Backup Pool:** If a second `< $3.00/hr` warm backup is ever desired while `8× 5090` auctions stay > `$3.00/hr`, verified EU `4× RTX 5090` hosts (`sm_120`, `DP=4` half capacity) sit comfortably around `$2.03–$2.09/hr` (e.g., Czechia `136514`, Slovenia `154189`, Denmark `150181`, or Nebraska `57599` with `$0.0091/hr` disk = `$6.65/mo` stopped).

---

## 2. Gizlang & Deployment Script Pitfalls (Already Fixed in `deploy_gizlang_dp8.py`)

All of these bugs bit us in live production and are now permanently guarded against across `/root/onstart.sh`, `deploy_gizlang_dp8.py` (**`21/21` offline + live Git Bash behavioral tests PASS**, **`8/8` `bash -n`**, `0` secrets), `vast_auto_failover.py` + `cutover_gizlang_dp8.sh` (**`15/15` self-tests PASS**, **`5/5` `bash -n`**), and `vast_outbid_reclaimer.py` (**`8/8` self-tests PASS**, `0` secrets):

| Bug / Failure Mode | Root Cause | Permanent Fix |
|---|---|---|
| **Cold-Reboot Bug A: Bare `wait` hangs forever on `run_frpc.sh` (Slot B never starts!)** | Caught during the live `10:00Z` cold-reboot reclaim: launching `nohup /opt/frp/run_frpc.sh &` in the same shell caused a subsequent bare `wait` to wait forever on the infinite `frpc` supervisor loop, preventing Slot `b` (`30051..30058`) from ever launching! | Detach `frpc` cleanly via `(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)` and ALWAYS track child PIDs explicitly (`PIDS+=($!); wait "${PIDS[@]}"`) — **ZERO bare `wait`** anywhere in `/root/onstart.sh`, `deploy_gizlang_dp8.py`, or `vast_auto_failover.py`. |
| **Cold-Reboot Bug B: Stale `/tmp/nvidia-mps/control` socket skips CUDA MPS daemon** | Caught during the live `10:00Z` cold-reboot reclaim: `/tmp/nvidia-mps/control` persisted on container overlay disk across restarts, so `[ ! -S /tmp/nvidia-mps/control ]` evaluated false and skipped starting `nvidia-cuda-mps-control -d`, leaving Slot `a` non-MPS in broken mixed mode! | Check the **live daemon process** (`! pgrep -x nvidia-cuda-mps-control`), wipe stale pipes (`rm -rf /tmp/nvidia-mps /tmp/nvidia-mps-log && mkdir -p /tmp/nvidia-mps /tmp/nvidia-mps-log`), and start `nvidia-cuda-mps-control -d` BEFORE launching Slot `a`. |
| **24/7 Outbid Reclaim & Price Lowering (`vast_outbid_reclaimer.py`)** | Manual/slow bidding either overpaid (`$5.55/hr`) or risked ping-pong preemption loops against parked competitor bids (`$4.907/hr`). | Replaced legacy bidder on `vast-dynamic-bidder-pod4.service` with `/opt/vast-bidder/vast_outbid_reclaimer.py` (`10s` detect → `+6% + $0.10` reclaim up to `$7.50/hr` + On-Demand lock detect → dynamic SSH `FRP :30025 → public_ip:22 → ssh_host:ssh_port` + `onstart.sh` verify `16/16` → `15s` drop to `$4.35/hr` with `600s` anti-ping-pong `learned_floor = competing + $0.05`). Verified live `09:59–10:03Z` (`-$0.59/hr` saved, `~2 min` hands-free recovery). |
| **VRAM-Aware Auto-Deploy (`>=75,000 MiB` vs `<75,000 MiB`) & Legacy Channels `#1/#2/#3`** | Hardcoding 32 GB `--kv nv4 --drafts 64` hurt 96 GB cards, while hardcoding `DP=16` OOMs 32 GB RTX 5090s; legacy direct Channels `#1/#2/#3` bypassed sticky proxy. | `deploy_gizlang_dp8.py` + `vast_auto_failover.py` auto-detect VRAM (`>=75,000 MiB` → `DP=16`+MPS `--kv 8 --rows 1024 --fuse conv,nv`, `poolCount=24`; `<75,000 MiB` → `DP=8` `--kv nv4 --rows 1024 --fuse conv,nv` NO `--drafts 64`, `poolCount=48`). `cutover_gizlang_dp8.sh` permanently disables Channels `#1/#2/#3` (`status=2, enabled=0`) and keeps ONLY `#4` active. |
| **`numactl` silently overwrites `taskset` CPU affinity mask** | Caught during live `DP=16` 12-core pinning on `#<YOUR_INSTANCE_ID>`: running `taskset -c 0-11 numactl --cpunodebind=0 ...` lets `numactl` reset the CPU mask to the entire NUMA node (96 threads), defeating 12-core physical pinning! | **Always place `taskset` AFTER `numactl`:** `numactl --cpunodebind=$NODE taskset -c "$CPU_LIST" /opt/giz-ai/bin/giz ...` (NUMA 0: `0a=0-11`..`3b=84-95`; NUMA 1: `4a=96-107`..`7b=180-191`). |
| **Legacy New-API bypass Channels `#2`/`#3` causing sticky-bypass & 500s** | Old direct channels `#2` (`vast-gpu0-gizlang` → `:30031`) and `#3` (`vast-gpu1-gizlang` → `:30032`) remained enabled in `one-api.db`, bypassing `sglang-sticky-proxy` (`:30000`) and throwing 500s whenever GPUs 0/1 restarted. | Disabled `#2`/`#3` directly in `/opt/new-api/data/one-api.db` (`status=2`, `abilities.enabled=0`; online backup saved; auto-synced via `SYNC_FREQUENCY=60` with zero `new-api` restart). Only Channel `#4` (`127.0.0.1:30000`) stays active. |
| **`DP=16` concurrent VRAM boot race & FRP `poolCount` overflow** | Launching Slot `a` + Slot `b` simultaneously on the same 96 GB GPU races VRAM allocation; also `16 × 48 = 768` exceeds `frps` `maxPoolCount = 512`. | `/root/onstart.sh` starts CUDA MPS (`v13050`, `/tmp/nvidia-mps`), boots all 8 Slot `a` (`--reserve 51539607552`) until **`8/8 ready:true`**, then boots all 8 Slot `b` (`--reserve 1073741824`) until `8/8 ready:true`. Set `frpc` `transport.poolCount = 24` (`16 × 24 = 384 <= 512`). |
| **`@giz/llm` non-interactive approval crash (`gizlang 0.1.0-preview.20261208.10`)** | Caught live on Backup #1 `#<YOUR_BACKUP_INSTANCE_ID>`: first non-interactive `giz ai serve` aborts with `gizlang: @giz/llm (llm) is not installed and interactive approval is unavailable. Run giz component add llm or set GIZ_YES=1 / --yes to approve automatic installation.` | 1) `deploy_gizlang_dp8.py` now exports `HOME="${HOME:-/root}"` and `GIZ_YES=1` across bootstrap, `generate_onstart_sh()`, and `launch_gizlang_dp_workers()`, and explicitly runs `GIZ_YES=1 /opt/giz-ai/bin/giz component add llm \|\| true` right after symlinking.<br>2) VPS `vast-auto-failover.service` Tier-1 SSH self-heal (`/root/.ssh/id_ed25519_vast`) injects `export GIZ_YES=1` / `export HOME=/root` / `unset PROFILE` and runs `component add llm` automatically before `onstart.sh` (and Tier-2 auto-rent includes the same `GIZ_YES=1` bootstrap). |
| **`gizlang.com/install.sh` crashes on `/root/.zshrc`** | Vast.ai containers often export a `PROFILE` env var; the installer tries to append PATH to `$PROFILE`. | Always run `unset PROFILE` and invoke with `env GIZ_INSTALL="/opt/giz-ai" GIZ_PROFILE=ai GIZ_YES=1 NO_MODIFY_PATH=1 sh -s -- --profile ai --yes --no-modify-path`. |
| **`giz: command not found` & false rogue-process preflight aborts** | Newer Gizlang releases install the binary as `gizlang` instead of `giz`. | Search for both `giz` and `gizlang` under `/opt/giz-ai` and `/root/.giz`, create symlink `/opt/giz-ai/bin/giz -> /opt/giz-ai/bin/gizlang`, and allowlist both names in `run_pod_preflight()`, `pkill`, and `/root/onstart.sh`. |
| **Paramiko Windows↔VPS 17 MB SFTP hang** | Uploading the 17 MB `frpc` binary from VPS → Windows → Pod over Paramiko SFTP hung indefinitely without channel timeouts. | 1) Fetch 64-byte secrets (`/opt/frp/token.txt`, `/opt/sglang/api_key.txt`) via SSH `exec_command` (`timeout=15s`, zero SFTP).<br>2) Download `frpc v0.61.1` **directly on the GPU pod** from GitHub in parallel with `giz` install.<br>3) Enforce `256 KiB` chunked `60s` SFTP deadlines with `exec_command` stdin fallback (`umask 077`, zero secrets in argv). |
| **Kernel `.tune` cache lost on restart or stale after flag change** | `/dev/shm` wipes on container stop/start; also Gizlang writes updated `.tune` files to `/opt/giz-models/.../tune/sm_120-*.tune` (e.g., `14.1 KB → 20.8 KB` when switching `--kv nv4` → `--kv 8 --rows 4096`), not `/dev/shm`. | `persist_tune_files()` searches `/dev/shm/giz-cache/{tune,gpu0}` AND `/opt/giz-models/.../tune` and syncs `*.tune` into `/opt/giz-ai/tune/` **right after GPU 0 (or canary) warmup** before parallel GPU 1..7 launch, and runs `sync` before `--stop-after-stage` stop. |
| **Stopped pod verification missing in `--stop-after-stage`** | Issuing `stop_instance` without verifying state could leave a pod billing if Vast queued a transition. | `--stop-after-stage` now calls `persist_pod_tune_cache_and_sync(pod, sync_fs=True)` → closes pod SSH → `stop_instance()` → `wait_for_stopped()` asserting `intended_status == "stopped"`. |
| **API key leaked in `ps aux` / `cmdline`** | Passing `--api-key <key>` on `giz ai serve` exposes the key to any process listing. | Always export `GIZ_AI_API_KEY="$(tr -d '\r\n' < /opt/giz-ai/api_key.txt)"` (`chmod 600`) and verify `has_api_key_flag=False` in `/proc/<pid>/cmdline`. |
| **`giz` ignores `SIGTERM` while streaming active requests** | During zero-downtime wave restarts on live `#<YOUR_INSTANCE_ID>`, `SIGTERM` alone did not exit `giz` promptly under load. | Allow a brief drain (`~15s` while VPS sticky proxy retries/fails over cleanly), then send `SIGKILL`, wipe `/dev/shm/giz-cache/gpuX/kv` (`~4–5s` for 85K files), and relaunch cleanly. |

---

## 3. Copy-Pasteable, Secret-Free Operational Runbooks

### Runbook A — Stage a New Warm Backup Pod (`deploy_gizlang_dp8.py`)

```powershell
# 1. Verify local gitignored config exists (NEVER commit .env.deploy.local)
cd "./packet-qwen4-kit"
Test-Path .\.env.deploy.local

# 2. Offline dry-run preview (ZERO Vast API / SSH calls)
python .\deploy_gizlang_dp8.py `
  --auto-rent --role primary --gpus 8 --max-price 2.95 `
  --base-remote-port 30011 --ssh-remote-port 30023 --proxy-prefix giz `
  --stop-after-stage --dry-run

# 3. Stage an existing Vast pod (e.g. Backup #1 on ports 30011..30018, auto-stop when verified)
#    For 32 GB RTX 5090: keep --kv nv4 --slots 32 --cache-gb-per-gpu 18
#    For 96 GB RTX PRO 6000 WS: use --kv 8 --slots 32 --cache-gb-per-gpu 36 (and update launch flags for --rows 4096 --queue 32)
python .\deploy_gizlang_dp8.py `
  --instance-id <INSTANCE_ID> --role primary --gpus 8 `
  --kv nv4 --slots 32 --context 262144 --cache-gb-per-gpu 18 `
  --base-remote-port 30011 --ssh-remote-port 30023 --proxy-prefix giz `
  --stop-after-stage --yes
```

After `--stop-after-stage` confirms `intended_status=stopped`, register the backup ID on VPS `<YOUR_VPS_IP>` (auto-hot-reloaded by `vast-auto-failover.service` within 30s):
```bash
# On VPS <YOUR_VPS_IP>: add <INSTANCE_ID> to backup_instance_ids in /opt/vast-failover/config.json
jq '.backup_instance_ids = [<BACKUP1_ID>] | .backup_instance_id = <BACKUP1_ID>' \
  /opt/vast-failover/config.json > /opt/vast-failover/config.json.tmp \
  && mv /opt/vast-failover/config.json.tmp /opt/vast-failover/config.json

# Verify hot-reload and unbiased readiness probe in state.json
journalctl -u vast-auto-failover.service -n 20 --no-pager
cat /opt/vast-failover/state.json | jq '{last_action, last_proxy_healthy, backups_readiness}'
```

---

### Runbook B — Zero-Downtime Rolling Wave Upgrade on Live Primary (`8× PRO 6000 WS`)

Never restart all 8 GPUs at once on live production traffic. Use **4 gated waves** (`GPU 7` canary → `0,1` → `2,3` → `4,5,6`) so at least 5–7 GPUs stay `healthy=True` in `sglang-sticky-proxy` at all times:

```bash
# Step 1 (On Primary Pod): Back up & edit /opt/giz-ai/launch_gpu.sh, then syntax-check
cp -a /opt/giz-ai/launch_gpu.sh /opt/giz-ai/launch_gpu.sh.bak.$(date -u +%Y%m%dT%H%M%SZ)
bash -n /opt/giz-ai/launch_gpu.sh
# LIVE DP=16 + Multi-GPU CUDA MPS flags on 96 GB RTX PRO 6000 WS:
#   export HOME=/root GIZ_YES=1 CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps GIZLANG_AI_GB=18
#   export GIZLANG_CACHE="/dev/shm/giz-cache/gpu${G}${SLOT}"
#   export GIZ_AI_API_KEY="$(tr -d '\r\n' < /opt/giz-ai/api_key.txt)"
#   unset PROFILE
#   # Slot a (:30001..08): RESERVE=51539607552 (48 GiB integer bytes — rejects "48G"!)
#   # Slot b (:30051..58): RESERVE=1073741824  ( 1 GiB integer bytes)
#   # CRITICAL: taskset MUST come AFTER numactl so numactl doesn't overwrite CPU_LIST!
#   numactl --cpunodebind="$NODE" taskset -c "$CPU_LIST" \
#     /opt/giz-ai/bin/giz ai serve --host 127.0.0.1 --port "$PORT" \
#     --reserve "$RESERVE" --slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv --context 262144 \
#     gizai/Qwen4-35B-A3B-Gizlang-NV4=/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4
#   (Invoke via `/opt/giz-ai/launch_gpu.sh <gpu> <a|b>`; always boot Slot a to ready:true BEFORE Slot b!)

# Step 2 (Wave 0 — Canary GPU 7 Slot a/b ONLY): Stop worker, wipe stale /dev/shm kv dir, relaunch
PID7A=$(pgrep -f "port 30008" || true)
[ -n "$PID7A" ] && kill -TERM "$PID7A" && sleep 15 && kill -KILL "$PID7A" 2>/dev/null || true
rm -rf /dev/shm/giz-cache/gpu7a/kv
/opt/giz-ai/launch_gpu.sh 7 a

# Step 3: Wait for /health == ok (~45-60s) & verify GPU 7 metrics + zero errors for 30s
curl -fsS http://127.0.0.1:30008/health
curl -fsS http://127.0.0.1:30008/metrics | grep -E '^gizai_(requests|kv|spill|draft)'

# Step 4 (CRITICAL BEFORE WAVE 1): Sync newly compiled .tune file to /opt/giz-ai/tune/
cp -a /opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4/tune/*.tune /opt/giz-ai/tune/
ls -la /opt/giz-ai/tune/

# Step 5: Verify VPS proxy reports 8/8 healthy before EACH subsequent wave!
#   Wave 1: GPUs 0,1  -> wait 8/8 healthy
#   Wave 2: GPUs 2,3  -> wait 8/8 healthy
#   Wave 3: GPUs 4,5,6 -> wait 8/8 healthy
# Finally mirror the golden flags into /root/onstart.sh so container restarts preserve them.
```

---

### Runbook C — Live Telemetry & Performance Audit Commands (100% Read-Only)

**1. VPS Sticky Proxy Affinity & Health (`<YOUR_VPS_IP>`):**
```bash
curl -fsS http://127.0.0.1:30000/proxy-stats | jq '{
  overload_delta,
  healthy: ([.backends[] | select(.healthy)] | length),
  total: (.backends | length),
  total_requests, affinity_hits, overload_overflows, failover_retries, errors,
  affinity_pct: (if .total_requests > 0 then ((.affinity_hits / .total_requests) * 100 | round) else 0 end),
  backends: [.backends[] | {url, healthy, in_flight, total_requests, avg_ttfb_ms, errors}]
}'
```

**2. VPS `one-api.db` 5-Minute Rolling Throughput, Cache Hit% & Slow% Audit (Read-Only URI):**
```bash
python3 - <<'PY'
import sqlite3, json, time
conn = sqlite3.connect("file:/opt/new-api/data/one-api.db?mode=ro", uri=True, timeout=5.0)
since = int(time.time()) - 3600
rows = conn.execute("""
  SELECT (created_at / 300) * 300 AS bucket, prompt_tokens, completion_tokens, use_time, other
  FROM logs WHERE type = 2 AND created_at >= ?
""", (since,)).fetchall()
from collections import defaultdict
buckets = defaultdict(list)
for b, pt, ct, ut, oth in rows:
    cached = 0
    if oth:
        try:
            d = json.loads(oth)
            cached = int(d.get("cache_tokens") or d.get("cached_tokens") or 0)
        except Exception:
            pass
    buckets[b].append((pt or 0, ct or 0, max(ut or 0, 0.001), cached))
print("UTC_Bucket           Reqs   PrmM  UncM  Hit%  Out/s  MedTPS  P90TPS  Slow<5%")
for b in sorted(buckets):
    items = buckets[b]
    n = len(items)
    prm = sum(x[0] for x in items)
    cached = sum(x[3] for x in items)
    out = sum(x[1] for x in items)
    tps = sorted(x[1] / x[2] for x in items if x[1] >= 10)
    med = tps[len(tps)//2] if tps else 0
    p90 = tps[int(len(tps)*0.9)] if tps else 0
    slow = (sum(1 for v in tps if v < 5.0) / max(len(tps), 1)) * 100
    ts = time.strftime("%Y-%m-%d %H:%M", time.gmtime(b))
    print(f"{ts}  {n:4d}  {prm/1e6:5.2f} {(prm-cached)/1e6:5.2f} {100*cached/max(prm,1):5.1f}  {out/300:5.0f}  {med:6.1f}  {p90:6.1f}  {slow:6.1f}%")
PY
```

**3. GPU Pod Hardware, Thermal, Clock, Throttle & `/dev/shm` Spill Check:**
```bash
# GPU util, mem util, temp, power, SM clock, throttle bitmask
nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv

# Per-worker /dev/shm disk & file count check (DP=16 uses gpu{0..7}{a,b}; watch for >10K files = spill churn!)
df -h /dev/shm
for d in /dev/shm/giz-cache/gpu*; do
  [ -d "$d" ] && printf "%s: %s (%s files)\n" "$(basename "$d")" "$(du -sh "$d" 2>/dev/null | awk '{print $1}')" "$(find "$d" -type f 2>/dev/null | wc -l)"
done

# Verify Multi-GPU CUDA MPS daemon + all 16 worker PIDs attached to /tmp/nvidia-mps
pgrep -af nvidia-cuda-mps
for pid in $(pgrep -f 'giz(lang)? ai serve'); do
  tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -q 'CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps' || echo "MISSING_MPS: $pid"
done

# Check Gizlang single main-thread (task 0) CPU pinning & ACTUAL active-PSR core MHz
# (WARNING: Do NOT use whole-host lscpu/cpuinfo average — 376 idle EPYC threads at 1.5 GHz make active 3.69 GHz cores look like 1.6 GHz!)
ps -L -C giz,gizlang -o pid,tid,pcpu,psr,comm --sort=-pcpu | head -n 20
for cpu in $(ps -C giz,gizlang -o psr= | sort -nu); do
  printf "cpu%-3s: %s kHz\n" "$cpu" "$(cat /sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_cur_freq 2>/dev/null || echo N/A)"
done

# Verify zero API keys leaked in process cmdlines
ps -eo pid,cmd | grep -E 'giz(lang)? ai serve' | grep -c -- '--api-key' || true
```

**4. VPS Auto-Failover & Dynamic Bidder Status:**
```bash
systemctl is-active sglang-sticky-proxy.service vast-dynamic-bidder-pod4.service vast-auto-failover.service frps.service new-api.service
cat /opt/vast-failover/state.json | jq .
cat /opt/vast-bidder/state_pod4.json | jq .
```

---

### Runbook D — Emergency Manual Cutover & Rollback (VPS `<YOUR_VPS_IP>`)

```bash
# Switch live proxy between DP=16 (16 backends) and DP=8 (8 backends) on Primary:
/opt/sglang/switch_proxy_dp16.sh
# Or roll back DP=16 -> DP=8 immediately:
cp -p /etc/systemd/system/sglang-sticky-proxy.service.bak.dp8 /etc/systemd/system/sglang-sticky-proxy.service
systemctl daemon-reload && systemctl restart sglang-sticky-proxy.service

# Cut live traffic atomically to Backup #1 ports (30011..30018) or back to Primary DP=8 (30031..30038):
/opt/sglang/cutover_gizlang_dp8.sh --ports 30011,30012,30013,30014,30015,30016,30017,30018 --allow-partial
```

---

## 4. Troubleshooting Quick-Lookup Matrix

| Observed Symptom | Most Likely Root Cause | Verification Command | Exact Fix |
|---|---|---|---|
| **New-API shows `0–5 t/s` & `1–10 min` duration, yet `First token: 0.1–0.3s`** | `frt` is stamped on Anthropic `message_start` SSE header; real issue is **SRPT prefill starvation** caused by low cache hit rate or slow `--kv nv4` prefill. | Check `/var/log/gizlang/gpu0.log` `first piece` vs actual decode tok/s + check `/proxy-stats` `affinity_hits / total_requests`. | Ensure `--overload-delta 5` on proxy and **`--kv 8 --rows 1024 --fuse conv,nv --slots 32 --queue 32`** (default drafter) on 96 GB GPUs. |
| **Proxy `overload_overflows > 40%` & cache hit `< 55%`** | `--overload-delta` regressed to `1` (or `2`), causing ~67% Poisson overflow across GPUs. | `curl -s http://127.0.0.1:30000/proxy-stats \| jq '{overload_delta, affinity_hits, overload_overflows}'` | Set `--overload-delta 5` in BOTH `sglang-sticky-proxy.service` AND `/opt/sglang/cutover_gizlang_dp8.sh`; reload & restart proxy. |
| **GPU util capped at `~40%` (`54%` peak) even with `247` reqs (`32/32` slots full) & `0.0 MB/s` spill** | `giz`'s single `task 0 (main)` thread genuinely saturates **100% of one `3.69 GHz` EPYC core** (`108–113%` across 19 threads; active `PSR` cores ALREADY boost to `3.69 GHz` — ignore `lscpu`'s `1.6 GHz` 384-thread idle average, and note `scaling_governor` is `READ_ONLY` in Vast containers!). | `ps -L -C giz,gizlang -o pid,tid,pcpu,psr,comm --sort=-pcpu \| head` + check per-`PSR` `scaling_cur_freq`. | Do NOT raise `--slots`! Use **`--rows 1024 --fuse conv,nv`** (`184` fused kernels) for best single-user TPS (`95–108 t/s`) & `161 ms` TTFT; to smash `40% → 97.8%` GPU util, use **`DP=16` (`2` workers/GPU via integer-byte `--reserve 51539607552` & `1073741824`)** + watch `503W` thermals (and `taskset` core pinning to stop `1.48 GHz` migration dips). |
| **Interactive decode `P90 TPS` drops (`50` vs `76 t/s`) & `Steps/s` falls to `14–30/s` under heavy load** | `--rows 4096` step-latency trade-off: wider prefill batches raise step duration to `35–72 ms`. | Check `Steps/s` in `/metrics` delta and `P90Dur` in `one-api.db`. | Switch from `--rows 4096` to the proven winner **`--rows 1024 --fuse conv,nv`** (keeps `--kv 8 --slots 32 --queue 32`, `GIZLANG_AI_GB=36`): `+40.9%` decode TPS, `2.27×` faster TTFT (`161 ms`), `+137K` MORE KV/GPU! |
| **`giz ai serve --reserve 48G` fails argument parsing** | Gizlang `--reserve` accepts **integer bytes only** and rejects human units (`48G`, `1G`). | Check `giz ai serve --help` output for `--reserve`. | Pass exact integer bytes: `--reserve 51539607552` (`48 GiB` for Worker A) and `--reserve 1073741824` (`1 GiB` for Worker B). |
| **`@giz/llm (llm) is not installed and interactive approval is unavailable`** | `gizlang 0.1.0-preview.20261208.10+` blocks non-interactive component download unless `GIZ_YES=1` & `HOME=/root` are set. | Check `/var/log/gizlang/gpu0.log` or `/var/log/giz/gpu0.log`. | Export `HOME=/root GIZ_YES=1`, run `GIZ_YES=1 /opt/giz-ai/bin/giz component add llm`, and ensure both `deploy_gizlang_dp8.py` and `vast-auto-failover.service` (PID `151350+`) are up to date. |
| **GPU util stuck at `45%–65%` with high kernel `sys` CPU & massive `/dev/shm` writes** | `/dev/shm` KV-spill file churn (`GIZLANG_AI_GB=16` hitting LRU ceiling across `685K` files) + `--slots 64` dilution. | `find /dev/shm/giz-cache -type f \| wc -l` and `grep -c 'held its thread' /var/log/gizlang/gpu*.log` | Roll `--slots 32 --queue 32`, raise `GIZLANG_AI_GB=36` (on 377 GiB `/dev/shm`), and `rm -rf /dev/shm/giz-cache/gpuX/kv` during wave restart. |
| **GPU 0 (`85.9–88.3°C`) or GPU 3 (`83.9–86.8°C`) running hot under live `DP=16` (`520–561W`)** | Physical chassis airflow / slot position on NUMA Node 0 under `~4.0 kW` cluster load (`0 us` throttling yet, low margin). | `nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv` | Watch closely; if thermal slowdown triggers or temps exceed `90°C`, apply `nvidia-smi -i 0,3 -pl 500` (or revert to `DP=8` via `.bak.dp8` if host cooling degrades). |
| **12-core `taskset` CPU pinning appears ignored (`Cpus_allowed_list` shows 96 threads)** | `taskset` was placed *before* `numactl`, so `numactl --cpunodebind` overwrote the affinity mask. | `grep Cpus_allowed_list /proc/$(pgrep -f 'port 30001')/status` | Always put `taskset` **AFTER** `numactl`: `numactl --cpunodebind=$NODE taskset -c "$CPU_LIST" ...`. |
| **After pod reboot, only Slot `a` (`30001..08`) starts and Slot `b` (`30051..58`) never boots** | Bare `wait` in `/root/onstart.sh` hung waiting on `nohup /opt/frp/run_frpc.sh &` in the same shell. | `ps -ef \| grep -E 'onstart\|run_frpc\|port 3005'` | Launch `frpc` via `(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)` and use explicit `PIDS+=($!); wait "${PIDS[@]}"` (ZERO bare `wait`). |
| **After pod reboot, Slot `a` runs non-MPS / mixed mode despite `/tmp/nvidia-mps/control` existing** | Stale `/tmp/nvidia-mps/control` socket persisted on disk across container restart, fooling `[ ! -S ... ]`. | `pgrep -af nvidia-cuda-mps` & `ls -la /tmp/nvidia-mps` | Check `! pgrep -x nvidia-cuda-mps-control`, wipe `rm -rf /tmp/nvidia-mps /tmp/nvidia-mps-log && mkdir -p ...`, and start `nvidia-cuda-mps-control -d` before Slot `a`. |
| **Pod gets outbid or ping-pongs with competitor bid on Vast.ai** | Competitor parked a higher bid (`$4.907`); naive fixed step-down causes repeated preemptions. | `journalctl -u vast-dynamic-bidder-pod4.service -n 30 --no-pager` | Run `/opt/vast-bidder/vast_outbid_reclaimer.py` (`vast-dynamic-bidder-pod4.service`): auto-reclaims in `~14s` (`+6%+$0.10`), runs hands-free `onstart.sh` (`~2m`), and locks `learned_floor = competing + $0.05` for `600s`. |
| **Random HTTP 500s during GPU 0/1 restarts despite `sglang-sticky-proxy` health checks** | Legacy New-API direct bypass Channels `#1/#2/#3` re-enabled in `one-api.db`, bypassing `:30000`. | `sqlite3 "file:/opt/new-api/data/one-api.db?mode=ro" "SELECT id,name,status,base_url FROM channels;"` | Run `/opt/sglang/cutover_gizlang_dp8.sh` or disable `#1/#2/#3` (`status=2`, `abilities.enabled=0`, Channel `#4` → `:30000` ONLY); `SYNC_FREQUENCY=60` syncs live without restarting `new-api`. |
| **Fresh Vast.ai bid pod preempted in 5–12s or HTTP 200 `success: false`** | Competing auto-bidder pushed `min_bid` above `< $3.00/hr` or bid was `< 1.05x + $0.005`; Vast left a stopped ghost contract billing disk! | `GET /api/v1/instances/` → check for `intended_status == "stopped"` orphan IDs. | Immediately `DELETE /api/v0/instances/<id>/`; use `deploy_gizlang_dp8.py` (auto-deletes orphans + uses `max(min*1.06, min+0.16)`). |
| **`gizlang.com/install.sh` fails on `/root/.zshrc` or `giz` binary missing** | Container `PROFILE` env var conflict; newer builds ship `gizlang` instead of `giz`. | `ls -la /opt/giz-ai/bin/` | Run `unset PROFILE` + `--profile ai --yes --no-modify-path`; create symlink `ln -sf /opt/giz-ai/bin/gizlang /opt/giz-ai/bin/giz`. |
| **Parallel GPU 1..7 startup recompiles kernels slowly after a flag change** | Updated `sm_120-*.tune` was written under `/opt/giz-models/.../tune/`, not synced to `/opt/giz-ai/tune/`. | `ls -la --full-time /opt/giz-ai/tune /opt/giz-models/*/tune` | Warm 1 GPU first, then `cp -a /opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4/tune/*.tune /opt/giz-ai/tune/` before rolling remaining GPUs. |
| **VPS `127.0.0.1:30031..30038` returns `ECONNREFUSED`** | `frpc` died on GPU pod, or `frps` token/port mismatch. | On pod: `tail -n 50 /var/log/frpc.log`; on VPS: `ss -ltnp \| grep 3003` | Restart `/opt/frp/run_frpc.sh` on pod (verify `/opt/frp/frpc.toml` has `tcpMux=false`, `tls.enable=true`, valid `<FRP_TOKEN>`). |
| **All 8 GPUs momentarily time out health checks under huge prefill burst** | Normal during massive `100K–245K` uncached bursts; proxy enters `fail_open` instead of returning `503`. | `curl -s http://127.0.0.1:30000/proxy-stats \| jq '{fail_open: [.backends[].fail_open_requests]}'` | Expected resilience guard; verify GPUs recover once prefill drains (check `heavy-client-app` or power-user uncached spikes in `one-api.db`). |
| **`tps-latency-monitor` Layer 3 shows `0` running reqs** | Known gap: parser still matches legacy `sglang:*` Prometheus metric names instead of `gizai_*`. | `curl -s http://127.0.0.1:30031/metrics \| head -n 20` | Scrape `gizai_*` directly until `tps_latency_monitor.py` Layer 3 regex is updated (Doc 02 §4). |
