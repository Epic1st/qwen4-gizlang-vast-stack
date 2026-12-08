# Self-Hosted Qwen4 AI Internal LLM Gateway (`new-api`) — Admin & Employee Setup Guide

Gateway URL: **`https://llm.example.com`**  
Primary Model: **`Qwen/Qwen4-35B-A3B-FP8`** (served via `vLLM` behind `QuantumNous/new-api`)

---

## Part 1: Admin 5-Minute First-Time Setup (`https://llm.example.com`)

Complete these 5 steps in order immediately after `new-api` comes online.

### Step 1: Complete the First-Boot Setup Wizard
1. Open **`https://llm.example.com`** in your browser.
2. Complete the **First-Boot Setup Wizard** to create the initial `root` administrator account:
   - **Root username:** Must be **`<= 12` characters** (e.g., `root` or `admin`).
   - **Password:** Generate a strong password and save it in the team password manager.
3. Log in with your new admin account.

---

### Step 2: Add the Primary vLLM Channel
Navigate to **Channels → Add Channel** and configure:

| Field | Value | Notes |
| --- | --- | --- |
| **Type** | **`vLLM`** (native type `62`) | Use native `vLLM`, not generic OpenAI. |
| **Name** | `packet-rtx6000-gpu1` | Clear per-GPU identifier for Sankey & logs. |
| **Base URL** | **`http://127.0.0.1:8000`** | **CRITICAL: NO `/v1` suffix!** `new-api` appends `/v1/...` automatically; adding `/v1` causes `/v1/v1/...` 404 errors. |
| **API Key** | *(paste value from `/opt/vllm/api_key.txt`)* | Read from the GPU pod via `cat /opt/vllm/api_key.txt`. Never commit to Git. |
| **Models** | `Qwen/Qwen4-35B-A3B-FP8` | Add alias names here too if you enable Model Mapping below. |
| **Priority** | `10` | Equal priority across active GPU nodes. |
| **Weight** | `100` | Equal load-balancing share per GPU. |
| **Auto-Ban** | **Disabled** | Prevents long-context prefill timeouts or pod restarts from auto-disabling the channel. |

#### Optional: Model Aliases (Model Mapping JSON)
If any IDE or tool expects Anthropic/OpenAI model IDs (e.g., `claude-sonnet-4-5` or `gpt-5-codex`), add those alias names to the **Models** field above and paste the following into **Model Mapping**:

```json
{
  "claude-sonnet-4-5": "Qwen/Qwen4-35B-A3B-FP8",
  "gpt-5-codex": "Qwen/Qwen4-35B-A3B-FP8"
}
```

#### Scaling Later to GPUs #2–#8 (Zero Client Changes)
When you expand to additional GPUs:
1. Move `new-api` off the ephemeral GPU pod onto a permanent VPS/host using [`docker-compose.new-api.yml`](./docker-compose.new-api.yml), [`Caddyfile`](./Caddyfile), and [`.env.example`](./.env.example) in this folder.
2. Add each new GPU as another **`vLLM`** (type `62`) channel (`packet-rtx6000-gpu2` … `packet-rtx6000-gpu8`) pointing to its private/VPC/WireGuard endpoint (e.g., `http://<gpu-node-ip>:8000`, again **NO `/v1` suffix**).
3. Set **Priority `10`** and **Weight `100`** on every equal-tier GPU channel (disable Auto-Ban). `new-api` automatically load-balances across all healthy GPUs with zero changes on employee laptops.

---

### Step 3: CRITICAL — Configure Model Pricing (Prevents HTTP 400 / `$75/1M` Fallback Trap!)

> **WARNING:** Do **NOT** skip this step.  
> If `Qwen/Qwen4-35B-A3B-FP8`, optional `RadixArk/Qwen4-35B-A3B-NVFP4`, or any configured alias is missing from `new-api`'s pricing table, requests will either fail with **HTTP 400** or silently fall back to the default high ratio (`$75 / 1M` tokens), instantly burning through employee quotas.

Go to **System Settings → Billing & Payments → Model Pricing** and configure the team's exact production rates (or choose Zero-Cost mode below):

#### Option A (Recommended — Production Standard): Team Configured Attribution Pricing
Configure **`Qwen/Qwen4-35B-A3B-FP8`**, optional **`RadixArk/Qwen4-35B-A3B-NVFP4`** (if running an SGLang NVFP4 node), and any enabled alias models (such as `claude-sonnet-4-5` and `gpt-5-codex`) with the team's exact configured rates:

| Token Type | Team Configured Rate | `new-api` Setting & Ratio | Calculation (`1.0` = `$2.00 / 1M`) |
| --- | --- | --- | --- |
| **Input tokens** | **`$4` / 1M input tokens** | **Model Ratio:** `2` | `2 × $2.00 = $4.00 / 1M` |
| **Output tokens** | **`$25` / 1M output tokens** | **Completion Ratio:** `6.25` | `6.25×` input ratio (`6.25 × $4.00 = $25.00 / 1M`) |
| **Cache read tokens** | **`$1` / 1M cache read tokens** | **Cache Ratio:** `0.25` | `25%` of input ratio (`0.25 × $4.00 = $1.00 / 1M`) |

- This is **purely internal accounting** (no external billing occurs); it tracks spend-equivalent usage and GPU ROI at the team's configured rates.
- Employee rankings and spend-equivalent charts in **User Statistics** work properly instead of flatlining at `$0`.
- Grant each employee **Unlimited** quota (or a high internal credit allowance such as `$5,000+`) so heavy coding-agent sessions never hit an artificial quota wall.

#### Option B: Zero-Cost / Free Model Mode
If you prefer `$0` internal attribution instead of the team rates above:
1. Set **Model Ratio** to `0` for `Qwen/Qwen4-35B-A3B-FP8` (plus optional `RadixArk/Qwen4-35B-A3B-NVFP4` and any aliases).
2. Set **`enable_free_model_pre_consume = false`** in billing settings so `new-api` skips pre-consumption balance checks on free models.

---

### Step 4: Enable SSE Keep-Alive Ping (Cloudflare Tunnel 100s Idle Timeout Protection)
Long reasoning/prefill prompts on `Qwen/Qwen4-35B-A3B-FP8` can pause for 60–120+ seconds before emitting the first token. Cloudflare Tunnel drops idle HTTP streams at **100 seconds** (`HTTP 524`).

Go to **System Settings → General Settings** and enable:
- **`ping_interval_enabled = true`**
- **`ping_interval_seconds = 30`**

This sends lightweight SSE heartbeat comments every 30 seconds so long streams stay open cleanly through Cloudflare and Caddy.

---

### Step 5: Provision 10 Employees, Per-Tool Tokens & Analytics
1. **Create 1 User per Employee (10 users total):**
   - Go to **Users → Add User** and create an individual account for each engineer (never share a single root key across the team).
   - Assign generous internal quota (or Unlimited quota when using Option A attribution pricing).
2. **Create Named Tokens Per Tool:**
   - Under **API Tokens → Add Token**, create separate named keys per tool for each employee, for example:
     - `alice-claude` (Claude Code)
     - `alice-codex` (Codex CLI)
     - `alice-cursor` (Cursor / Cline / OpenCode / Aider)
   - Separate per-tool tokens let you track tool adoption cleanly and revoke a single tool key without breaking other workflows.
3. **Where to Monitor Usage & Performance:**
   - **Data Dashboard → User Statistics:** Per-employee request counts, prompt/completion/cache token totals, and attribution rankings.
   - **Data Dashboard → Routing Sankey:** End-to-end traffic breakdown **`User -> Token -> Model -> Channel`** (ideal for verifying load distribution across GPUs #1–#8).
   - **Usage Logs + NDJSON Export:** Inspect per-request latency, token counts, channel routing, and errors, or click **Export (NDJSON)** for external auditing/analytics.

---

## Part 2: Employee Client Configurations (Copy-Paste Ready)

Replace `sk-<employee-key>` with your personal named token from **`https://llm.example.com`** (e.g., your `<name>-claude`, `<name>-codex`, or `<name>-cursor` key).

---

### 1. Claude Code (`v2.1.323+`)

> **IMPORTANT:**
> - `ANTHROPIC_BASE_URL` must have **NO `/v1` suffix**! Claude Code appends `/v1/messages` automatically.
> - **Context override is critical on Claude Code `v2.1.323+`:** Unrecognized/custom model IDs now default to a **1M-token context window**, which will blow past our `262144` vLLM `MAX_MODEL_LEN` limit unless capped via `CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144"`.

#### macOS / Linux (`~/.zshrc` or `~/.bashrc`)
```bash
export ANTHROPIC_BASE_URL="https://llm.example.com"
export ANTHROPIC_AUTH_TOKEN="sk-<employee-key>"
export ANTHROPIC_MODEL="Qwen/Qwen4-35B-A3B-FP8"
export ANTHROPIC_DEFAULT_SONNET_MODEL="Qwen/Qwen4-35B-A3B-FP8"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="Qwen/Qwen4-35B-A3B-FP8"
export ANTHROPIC_DEFAULT_OPUS_MODEL="Qwen/Qwen4-35B-A3B-FP8"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="230000"
```

#### Windows PowerShell (`$PROFILE` or current terminal)
```powershell
$env:ANTHROPIC_BASE_URL = "https://llm.example.com"
$env:ANTHROPIC_AUTH_TOKEN = "sk-<employee-key>"
$env:ANTHROPIC_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "262144"
$env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = "230000"
```

**Why these variables matter:**
- **`ANTHROPIC_DEFAULT_{SONNET,HAIKU,OPUS}_MODEL`:** Pins all internal tier/subagent calls (Haiku helpers, Sonnet defaults, Opus escalations) to `Qwen/Qwen4-35B-A3B-FP8`.
- **`CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144"`:** Caps Claude Code's assumed context window to our exact vLLM `262144` limit (overriding the `v2.1.323+` 1M-context default for unrecognized models).
- **`CLAUDE_CODE_AUTO_COMPACT_WINDOW="230000"`:** Triggers proactive auto-compaction with ~32K tokens of headroom before hitting `262144`. Missing `/v1/messages/count_tokens` on the gateway/vLLM backend is **officially optional**—Claude Code falls back cleanly to local character-based token estimates combined with exact usage counts returned in each API response.

Launch Claude Code from the same shell:
```bash
claude
```

---

### 2. Codex CLI (`~/.codex/config.toml` + `~/.codex/auth.json`)

Create or update **`~/.codex/config.toml`**:
```toml
model = "Qwen/Qwen4-35B-A3B-FP8"
model_provider = "qwen4"
model_context_window = 262144
model_auto_compact_token_limit = 230000

[model_providers.qwen4]
name = "Self-Hosted Qwen4 AI"
base_url = "https://llm.example.com/v1"
wire_api = "responses"
requires_openai_auth = true
```

**Why these settings matter (`Codex v0.30.0+`):**
- **`model_context_window = 262144`:** Required because Codex CLI defaults unknown model slugs to `272000` tokens, which exceeds vLLM's `262144` context limit.
- **`model_auto_compact_token_limit = 230000`:** Triggers proactive auto-compaction cleanly before `262144`. Because `[model_providers.qwen4]` is a custom provider with `name != "OpenAI"`, Codex CLI automatically uses **local compaction** over standard `/v1/responses`.
- **Do NOT set `disable_response_storage = true`:** Deprecated and removed in Codex `v0.30.0+` (`store: false` is now hardcoded). Leaving it in `config.toml` triggers an unrecognized-setting warning and fails under `--strict-config`.

Create or update **`~/.codex/auth.json`** (restrict permissions with `chmod 600 ~/.codex/auth.json` on macOS/Linux):
```json
{
  "OPENAI_API_KEY": "sk-<employee-key>"
}
```

> **Tip:** If your Codex CLI build requires an explicit shell environment variable for custom providers, also export `OPENAI_API_KEY="sk-<employee-key>"` (and optionally set `env_key = "OPENAI_API_KEY"` under `[model_providers.qwen4]`).

---

### 3. Cursor, Cline, OpenCode & Aider

All OpenAI-compatible coding tools share the exact same three values:

| Setting | Value |
| --- | --- |
| **Base URL** | `https://llm.example.com/v1` |
| **API Key** | `sk-<employee-key>` |
| **Model** | `Qwen/Qwen4-35B-A3B-FP8` |

#### Cursor
1. Open **Settings → Models**.
2. Toggle **Override OpenAI Base URL** and enter: `https://llm.example.com/v1`
3. Paste `sk-<employee-key>` into **OpenAI API Key** and enable it.
4. Click **+ Add Model** and add `Qwen/Qwen4-35B-A3B-FP8`.

#### Cline (VS Code Extension)
1. Open Cline **Settings** (gear icon).
2. Set **API Provider** to **OpenAI Compatible**.
3. **Base URL:** `https://llm.example.com/v1`
4. **API Key:** `sk-<employee-key>`
5. **Model ID:** `Qwen/Qwen4-35B-A3B-FP8`

#### OpenCode (`~/.config/opencode/opencode.json` or project `opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qwen4": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Self-Hosted Qwen4 AI",
      "options": {
        "baseURL": "https://llm.example.com/v1",
        "apiKey": "{env:QWEN4_API_KEY}"
      },
      "models": {
        "Qwen/Qwen4-35B-A3B-FP8": {
          "name": "Qwen4 35B A3B FP8"
        }
      }
    }
  },
  "model": "qwen4/Qwen/Qwen4-35B-A3B-FP8"
}
```
Set `export QWEN4_API_KEY="sk-<employee-key>"` (or `$env:QWEN4_API_KEY = "sk-<employee-key>"` in PowerShell) before running `opencode`.

#### Aider
```bash
export OPENAI_API_BASE="https://llm.example.com/v1"
export OPENAI_API_KEY="sk-<employee-key>"
aider --model openai/Qwen/Qwen4-35B-A3B-FP8
```

---

### Quick Connectivity Smoke Test
Run either command to verify your token and routing end-to-end:

```bash
# OpenAI-compatible check (/v1/chat/completions)
curl -sS https://llm.example.com/v1/chat/completions \
  -H "Authorization: Bearer sk-<employee-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16}'

# Anthropic-compatible check (/v1/messages)
curl -sS https://llm.example.com/v1/messages \
  -H "x-api-key: sk-<employee-key>" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16}'
```

---

## Part 3: Safe Backup Before Terminating Ephemeral Packet.ai GPU Pods

> **CRITICAL OPERATIONS WARNING:**  
> Packet.ai GPU pods are **ephemeral**. Stopping or terminating the pod destroys local disk state—including all `new-api` users, API tokens, pricing rules, and usage logs—unless backed up off-pod first.

Before terminating, reprovisioning, or migrating a Packet.ai pod running `new-api`:

1. **Run the on-pod database backup script:**
   ```bash
   /opt/new-api/backup_db.sh
   ```
2. **Copy the backup artifact AND your `CRYPTO_SECRET` off the pod immediately** (to encrypted S3/R2 storage or an admin workstation via `scp`/`rsync`).
   - Without the original `CRYPTO_SECRET`, channel API keys stored in the backed-up database cannot be decrypted after restore.
3. **Verify the backup archive is non-empty and readable** before clicking Terminate in the Packet.ai dashboard.
4. **Long-Term Migration:** When scaling beyond 1 GPU pod, deploy [`docker-compose.new-api.yml`](./docker-compose.new-api.yml) onto a permanent VPS/host, restore the database backup with the same `CRYPTO_SECRET`, and manage ephemeral GPU pods strictly as stateless `vLLM` worker channels.
