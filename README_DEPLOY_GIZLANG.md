# GizLang / Qwen4-NV4 One-Command Deploy (Windows PowerShell)

Use this 30-second guide whenever a Vast.ai pod is interrupted or you want to spin up a new primary or backup GPU pod.

## 1. One-Time Setup (30 Seconds)

1. Copy the template config file in `packet-qwen4-kit` (PowerShell):
   ```powershell
   Copy-Item .env.deploy.example .env.deploy.local
   ```
2. Open `.env.deploy.local` and fill in your credentials:
   - `VAST_API_KEY`
   - `VPS_PASSWORD` (or `VPS_SSH_KEY`)
   - `POD_SSH_KEY_PATH`

   > **Security note:** `.env.deploy.local` is gitignored and stays strictly on this PC. `FRP_TOKEN` and `GIZ_API_KEY` are fetched automatically from your VPS in memory—no need to store them locally.

3. Install the only external Python dependency:
   ```powershell
   pip install paramiko
   ```

## 2. Run in 1 Line (`.\deploy_gizlang.ps1`)

- **Preview first (changes nothing):**
  ```powershell
  .\deploy_gizlang.ps1 --auto-rent --dry-run
  ```
- **Scenario A — You already created a Vast.ai pod (e.g., ID `<YOUR_INSTANCE_ID>`):**
  ```powershell
  .\deploy_gizlang.ps1 --instance-id <YOUR_INSTANCE_ID>
  ```
- **Scenario B — Auto-rent & deploy a brand-new `8× RTX 5090` primary (if current pod got interrupted):**
  ```powershell
  .\deploy_gizlang.ps1 --auto-rent --role primary --gpus 8 --max-price 3.50
  ```
- **Scenario C — Auto-rent & wire a `1× RTX 5090` on-demand backup GPU (zero-downtime failover, `priority=15`):**
  ```powershell
  .\deploy_gizlang.ps1 --auto-rent --role backup --gpus 1 --rent-type on-demand --max-price 0.70
  ```
- **Interactive menu (just double-click or run with no flags):**
  ```powershell
  .\deploy_gizlang.ps1
  ```

## 3. Useful Optional Flags

- `--kv 4` — 2× VRAM KV cache for long prompts
- `--slots 32` — Set concurrent slot count
- `--context 262144` — Set context window length
- `--skip-cutover` — Provision and test without switching live VPS traffic
- `--yes` — Skip confirmation prompts

## 4. What the Script Does Automatically

1. **Preflight & NUMA check** — Verifies local config, SSH access, and host GPU/NUMA layout.
2. **Install `giz` & download model** — Installs `giz`, runs parallel download of `33.65 GB` `Qwen4-NV4`, and verifies SHA-256.
3. **Boot all GPUs** — Launches workers (`DP=8`) with a safe `/dev/shm` cap.
4. **Wire TLS FRP** — Connects secure tunnels (`30011..30018` for primary, or `30019` for backup).
5. **Save `/root/onstart.sh`** — Persists startup recovery on the pod so restarts self-heal.
6. **Cut over VPS & update dynamic bidder** — Routes traffic cleanly and updates `vast_dynamic_bidder`.
