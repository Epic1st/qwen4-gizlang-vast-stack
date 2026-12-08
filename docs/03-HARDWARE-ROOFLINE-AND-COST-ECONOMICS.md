# 03 — Hardware Roofline, Engine Benchmarks & Cost Economics

This document provides the mathematical roofline proof for serving **`Qwen4-35B-A3B`** on 24K–65K Claude Code workloads, answers *"Can a single GPU hit 25,000 TPS?"*, compares all major Blackwell/Hopper/CDNA4 GPUs and inference ASICs, evaluates competing serving engines, and explains why YourOrg's **`$4.53/hr` `8× RTX PRO 6000 WS`** primary cluster beats both `1× B300` and `8× RTX 5090` on cost-adjusted throughput.

---

## 1. Disambiguating "25K TPS From 1 GPU" & Exact `Qwen4-35B-A3B` Physics

Whenever evaluating hardware claims ("25K TPS/GPU" or "60K TPS/GPU"), future agents MUST separate **Total Throughput (Prefill + Decode)** from **Pure Output Decode**:

| Definition of "25,000 TPS from 1 GPU" | Achievable for `Qwen4-35B-A3B` (24K–65K ctx)? | Hard Physics Reality |
|---|---|---|
| **A. Total Throughput (Input Prefill + Output Decode) = 25,000 tok/s** | **YES — Easily today** | **1× B200 / B300 / MI355X:** `50K–136K+ TOTAL tok/s`.<br>**1× RTX PRO 6000 WS / RTX 5090:** Gizlang/Basalt already achieve `24.3K–33.0K tok/s` prefill on 1× 1.79 TB/s card. |
| **B. Pure Output Decode = 25,000 OUTPUT tok/s** | **NO on RTX PRO 6000 / 5090 / H200.**<br>**Edge-of-physics on 1× B300 / B200 (decode-only, never mixed 24K–65K prefill+decode).** | Even at `8.0 TB/s` HBM3e, mixed 24K–65K coding decode on 1× B200/B300 lands at **`~8K–16K` output tok/s** (while doing `50K–120K` prefill). Reaching `25K` pure output on 1× B300 requires **disaggregated decode-only mode** (0% prefill cycles), `B = 256–512` concurrent streams, BF16 DeltaNet state + NVFP4 KV + MTP/DFlash spec decoding—or shrinking to a 1B–8B dense model. |

### 1.1 Exact `Qwen4-35B-A3B` Memory & Compute Roofline

Verified from `Qwen/Qwen4-35B-A3B` `config.json`, NVIDIA NeMo AutoModel, and vLLM Day-0 specs:

- **Model Parameters:** ~35B router-visible MoE (`256` routed experts, top-8 + 1 shared, `hidden_size = 2048`, **`~3.0B–3.8B` active/tok**) + **`~20.5B` N-gram PLE (Engram)** table (`16` rows/tok, kept in CPU RAM/SSD or FP8 HBM; `RadixArk/Qwen4-35B-A3B-NVFP4` = `46.8 GB` w/ FP8 PLE; `gizai/Qwen4-35B-A3B-Gizlang-NV4` = `33.65 GB` NVFP4 + DFlash 2 + `11.52 GB` Q4_0 PLE) + `~2B` MTP layer.
- **40 Hybrid Attention Layers (3:1 ratio — 10 blocks):**
  1. **30 × Gated DeltaNet (Linear Attention):** `32` V heads, `16` QK heads, `head_dim = 128`, `conv_kernel = 4`. Fixed per-sequence recurrent state (independent of context length):
     - State size: `30 × 32 × 128 × 128` elements = **`~63 MB/seq` (FP32)** or **`~31.5 MB/seq` (BF16)**.
     - **Unamortizable Bandwidth Tax:** Every non-speculative decode step reads AND writes this state for every active sequence `b ∈ {1..B}` → **`~126 MB/tok/seq` (FP32)** or **`~63 MB/tok/seq` (BF16)** of VRAM traffic that **does NOT amortize with batch size `B`**.
  2. **10 × Qwen Sparse Attention (QSA):** `16` Q heads, **`2` KV heads**, `head_dim = 256`, plus an MQA indexer compressing keys in groups of 4 tokens and selecting **top-512 blocks (`~2,048` active KV tokens)**:
     - Stored KV per token: `10 × 2 × 2 × 256 = 10,240` elements/tok = **`20.5 KB/tok` (BF16)**, **`10.2 KB/tok` (FP8)**, **`~5.76 KB/tok` (QAT NVFP4, 3.56× smaller than BF16)**.
     - **Memory Footprint per Request:** At 24K context: `138 MB` (NVFP4 KV) + `63 MB` (DeltaNet) = **`~201 MB/req`**. At 65K context: **`~437 MB/req`**.
     - **Decode Step Read Traffic (at 24K ctx with sparse QSA):** `2,048 × 5.76 KB (~11.5 MB)` + indexer scan (`~7.7 MB`) = **`~19 MB/seq/step`** (NVFP4 KV) or **`~28 MB/seq/step`** (FP8 KV). *(Without sparse QSA kernels, dense 24K KV reads jump to `138–246 MB/seq/step`.)*
- **Compute Cost (at 24K ctx w/ sparse QSA):** `2 × ~3.5B active` (`~7.0 GFLOPS`) + DeltaNet (`~0.06`) + QSA (`~0.40`) ≈ **`~7.5 GFLOPS/tok`**.

### 1.2 Hard Memory-Bandwidth Ceiling per Single GPU

At high concurrency (`B >= 128`, ~98% of 256 experts fire → full `~20 GB` NVFP4 or `~35 GB` FP8 MoE weights read per step), per-step VRAM traffic is `Weights + B × (DeltaNet_RW + QSA_KV)`:

| Single GPU | Peak BW (Eff ~85%) | Dense FP4 Compute | Theoretical BW Max Output (`B=256`, no spec, FP32 / BF16 DeltaNet) | Realistic Max Pure Output Decode (24K–65K, Decode-Only, w/ Spec) | Realistic Mixed Claude Code (24K–65K, Prefill + Decode) |
|---|---|---|---|---|---|
| **RTX 5090 (32 GB)** | `1.79 TB/s` (`~1.52`) | `1.68 PFLOPS` | **OOM at `B=256`** (max `B ≈ 18–35` at 24K–65K) | `~1.5K–3.5K out` *(short-ctx Gizlang c=32 w/ DFlash 2: `6,901`)* | `~1K–2K out` + `~15K–25K prefill` (**`~16K–27K total`**) |
| **RTX PRO 6000 WS (96 GB)** | `1.79 TB/s` (`~1.52`) | `2.00 PFLOPS` | `~7.2K / ~10.2K` *(no spec)* | `~4.5K–7.5K out` *(short-ctx)*; **`~2.5K–5K`** at 24K–65K | `~220–1.5K out` + `~10K–25K prefill` (**`~10K–27K total`**) |
| **H200 (141 GB, FP8 only)** | `4.80 TB/s` (`~4.08`) | **No FP4** (`1.98 PF` FP8) | `~14.0K / ~18.6K` *(FP8 weights 35 GB)* | `~6.5K–11K out` *(vLLM/SGLang c=64–128 verified: `2,600–6,510`)* | `~3K–6K out` + `~25K–40K prefill` (**`~28K–46K total`**) |
| **B200 (180–192 GB)** | `8.00 TB/s` (`~6.80`) | `9–10 PFLOPS` | `~30.5K / ~42.5K` *(no spec, 100% eff)* | **`~15K–23K out`** *(decode-only, `B=128–256`, NVFP4 + spec)* | **`~8K–14K out`** + `~50K–100K prefill` (**`~58K–114K total`**) |
| **B300 (268–288 GB)** | `8.00 TB/s` (`~6.80`) | `13.5–15 PFLOPS` | `~30.5K–38K / ~42.5K–55K` *(fits `B=512` + PLE in HBM)* | **`~18K–25K+ out`** *(ONLY decode-only, `B=256–512`, BF16 DeltaNet + NVFP4 + spec)* | **`~10K–16K out`** + `~60K–120K prefill` (**`~70K–136K total`**) |
| **AMD MI355X (288 GB)** | `8.00 TB/s` (`~6.80`) | `10.1 PFLOPS` (MXFP4) | Same `8.0 TB/s` envelope as B200/B300 | `~14K–22K out` *(depends on ROCm AITER/MoRI `qwen4_moe` kernels)* | `~8K–14K out` + `~50K–100K prefill` (**`~58K–114K total`**) |

> **Watch Out for the "60,000 tok/s/GPU" Benchmark Trap (Proven by Two Independent Checks):**
> NVIDIA and SemiAnalysis InferenceX headline **`44,489 tok/s/GPU`** (at 50 tok/s/user) and **`65,459 tok/s/GPU` peak** for `gpt-oss-120b` (MXFP4, 8K input / 1K output) on 1× B200. That figure is **TOTAL (Input + Output)** tokens, NOT output-only:
> 1. **TCO Proof:** SemiAnalysis reports `$0.011/M tokens` at hyperscaler B200 TCO `$1.73/hr`: `$1.73 / 3600 / 44,489 = $0.0108/M`, proving the denominator is total tokens.
> 2. **Bandwidth Contradiction:** At 8K/1K (8:1 ratio), `44,489` total = `~4,943` output tok/s + `~39,546` prefill tok/s. If `44,489` were output-only at 50 tok/s/user, it would require `890` concurrent 8K sequences (`~134 GB` FP8 KV + `60 GB` weights = `194 GB > 180 GB` B200 VRAM) and `~9.7 TB/s > 8.0 TB/s` HBM3e bandwidth—physically impossible.

---

## 2. Full Hardware & Cloud Pricing Showdown (2025–2026)

| Hardware / Cluster | VRAM & Bandwidth | FP4 Dense Compute | Cloud / Live Price (`$/hr`) | Verified Single/Cluster Benchmarks (`Qwen4-35B-A3B` or Comparable) | Workload Verdict (350–525 RPM / 8.8–16.7M TPM) |
|---|---|---|---|---|---|
| **`8× RTX PRO 6000 WS`** *(YourOrg Primary `#<YOUR_INSTANCE_ID>`)* | **`768 GB`** GDDR7 (`2.7× B300`)<br>**`14.34 TB/s`** (`1.79× B300`) | **`16.0 PFLOPS`** (`> B300`) | **`$4.53/hr`** (`$0.566/GPU/hr` Vast steal!)<br>*(Market Vast: `$0.66–$1.60/GPU`, RunPod: `$1.55–$2.69/GPU`)* | Live: `~80K prefill + ~2K out` even under Phase-3 bug; Phase 1 baseline: `16.7M TPM`, `P90 174 t/s`; tuned ceiling: **`~5K–15K+ out` + `120K–200K total`** | **#1 $/hr Champion.** More aggregate VRAM, bandwidth, and FP4 compute than `1× B300` at **`< 50%` of the price**. |
| **`1× NVIDIA B300` (Blackwell Ultra)** | `288 GB` (~268 usable) HBM3e<br>`8.0 TB/s` | `13.5–15 PFLOPS` | Vast: **`$9.23–$10.63/hr`**<br>RunPod: `$9.29/hr`<br>Aggregators: `$9.50–$11.40/hr` | vLLM Day-0 `Qwen4-35B-A3B` (FP8 + NVFP4 KV + MTP): **`514 tok/s`** single-req; mixed `70K–136K total` (`10K–16K out`) | **#1 Single-GPU King.** Fits entire 20.5B FP8 PLE + 256–512× KV in HBM3e, but costs **2.1–2.3×** YourOrg's 8× PRO 6000 cluster. |
| **`1× NVIDIA B200` (Blackwell)** | `180–192 GB` HBM3e<br>`8.0 TB/s` | `9–10 PFLOPS` | Vast: `$6.56–$8.13/hr` (med `$8.13–$9.38`)<br>RunPod: `$8.99/hr`<br>Rare spot neoclouds: `$3.69–$6.80/hr` | InferenceX `gpt-oss-120b`: `44.5K–65.5K total tok/s/GPU`; vLLM GB200 `Qwen4`: `6,322 tok/s` RL rollout; mixed `58K–114K total` | Best 1-GPU value **only if snagged `< $5/hr`**; still loses on aggregate VRAM & BW vs `$4.53/hr` `8× PRO 6000 WS`. |
| **`1× AMD MI355X` (CDNA 4)** | `288 GB` HBM3e<br>`8.0 TB/s` | `10.1 PFLOPS` (MXFP4) | OCI: `$8.60/hr`<br>Vultr/Cloud: `$7.19–$7.28/hr` *(mostly 8× nodes)* | InferenceX AgentX (8×): `42K–48K total tok/s/GPU`; single-req spec `1,100–1,470 tok/s` | Strong silicon on paper, poor 1-GPU rental liquidity and ROCm `qwen4_moe` kernel maturity lags CUDA Blackwell. |
| **`1× NVIDIA H200` (Hopper)** | `141 GB` HBM3e<br>`4.8 TB/s` | **No FP4** (`1.98 PF` FP8) | Vast: `$2.87–$3.82/hr` (med `$4.00–$4.96`)<br>RunPod: `$3.59–$5.29/hr` | `Qwen4-35B-A3B` FP8 + MTP: `310–354 tok/s` single; `2,600–6,510 tok/s` at `c=64–128` | No native FP4 → 2–4× slower than B200/B300 and loses badly to `8× PRO 6000 WS`. |
| **`1× RTX PRO 6000 WS`** | `96 GB` GDDR7<br>`1.792 TB/s` | `2.0 PFLOPS` | Vast: `$0.66–$1.20/hr` (`$0.566` inside 8× pod) | SGLang single: `435.7 tok/s`; Gizlang live GPU 7 canary: `10.7K` prefill + `219` gen at only `6` reqs | Best single-card VRAM/\$ ratio for 24K–65K Claude Code (`5.35M` KV pos/card at `--kv 8`). |
| **`8× RTX 5090`** *(YourOrg Warm Backup `#<YOUR_BACKUP_INSTANCE_ID>`)* | `256 GB` total (**only `32 GB`/card!**)<br>`14.34 TB/s` | `13.4 PFLOPS` | Vast: `$2.80–$3.20/hr`<br>**Backup #1 actual: `$2.936/hr`** running (`$0.046/hr` stopped) | 1× 5090 Gizlang short-ctx: `547–1,074` single (`4,273` Wide-64), `6,901` @ `c=32`, `24.3K–28.6K` prefill; Basalt: `800–1,100` dec / `33K+` prefill | **Ideal `< $3/hr` Warm Failover, BAD Primary for 24K–65K Claude Code:** `32 GB/card` leaves only `~6–8 GB` KV headroom → severe cache eviction under heavy long-context load. |

### 2.1 Non-GPU Inference ASICs & Hosted APIs vs. Self-Hosting (`8.8M TPM = 528M tok/hr`)

At YourOrg's typical sustained Claude Code volume (**`8.8M TPM = 528M tokens/hour`** ≈ `475M` cache-read + `40M` uncached input + `13M` output):

| Provider / Silicon | Single-Stream Speed | Unit Pricing | Effective Cost at `8.8M TPM` (`528M tok/hr`) | Multiplier vs. Self-Hosted (`$4.53/hr`) |
|---|---|---|---|---|
| **Self-Hosted Qwen4 AI (`8× PRO 6000 WS`)** | `100–270+ tok/s` (peak `426 t/s`) | Flat `$4.53/hr` | **`$4.53/hr`** | **1.0× (Baseline)** |
| **OpenRouter (`Qwen4-35B-A3B` via Alibaba/Opper)** | `231–254 tok/s` median | `$0.06/M` in / `$0.003/M` cache / `$0.36/M` out | `~$8.51/hr` *(assumes 90% cache hit)* | `~1.9×` (+ shared latency/rate-limit risk) |
| **SambaNova SN40L** | `280–350 tok/s` (`gpt-oss-120b`) | `$0.22/M` in / `$0.59/M` out | `~$121/hr` | **`~27×`** |
| **Cerebras WSE-3** | `2,000–3,000+ tok/s` (`gpt-oss-120b`) | `~$0.35/M` in / `$0.75/M` out *(no native Qwen4)* | `~$190/hr` | **`~42×`** |
| **Groq LPU** | `300–750 tok/s`, `<100 ms` TTFT | `$0.80/M` in / `$0.40/M` cache / `$0.40/M` out | `~$227/hr` *(+ strict TPM caps)* | **`~50×`** |

**Verdict:** Custom ASICs win single-user burst speed, but are **27×–50× more expensive** than self-hosting at sustained 8.8M TPM.

---

## 3. Serving Engine Showdown for `Qwen4-35B-A3B` on Blackwell

| Engine | `Qwen4-35B-A3B` NVFP4 Support | Verified Blackwell Speed | Key Strengths | Limitations / Risks |
|---|---|---|---|---|
| **Gizlang (`giz-ai`)** *(Production Winner on `sm_120`)* | **Native NV4 + DFlash 2 + `--kv 8`/`nv4`** | RTX 5090: `547–1,074` single (`4,273` Wide-64), `6,901` @ `c=32`, `24.3K–28.6K` prefill | Fastest `sm_120` binary (`66 MB`, zero Python overhead); DFlash 2 block drafter + Wide-64 recall crushes code edits; native host-RAM PLE gather. | Single-thread `task 0 (main)` stalls under excessive `--slots`; scarce public B200/B300 (`sm_100`/`sm_103`) benchmarks; no native PD disaggregation. |
| **Basalt (`v0.7.0+`)** | **Native NVFP4 + DFlash/MTP** | RTX 5090: `800–1,100` decode, `33,000+` prefill | Blazing single-card `sm_120` prefill/decode; strong candidate for future controlled A/B vs. Gizlang on PRO 6000 WS. | Smaller ecosystem & less multi-tenant operational tooling. |
| **SGLang** | **Yes (`qwen4_moe` FP8/NVFP4 + MTP/DFlash2)** | RTX 5090: `512.1 tok/s`; PRO 6000 WS: `435.7 tok/s` single | **RadixAttention** automatic tree prefix caching, `flashinfer_trtllm` MoE on B200/B300, HiCache, Prefill/Decode (PD) disaggregation. | `sm_120` NVFP4 MoE kernels lag FP8 slightly on brand-new `qwen4_moe` checkpoints. |
| **vLLM v1 (`v0.36.0+`)** | **Day-0 official `qwen4_moe` + QAT `--kv-cache-dtype nvfp4`** | 1× B300: `514 tok/s` single; 1× GB200: `6,322 tok/s` RL rollout | Most battle-tested high-concurrency server; native QAT NVFP4 KV (`3.6×` smaller), MTP-3, host-offloaded PLE, `flashinfer_trtllm` on B200/B300. | On `sm_120`, NVFP4 MoE frequently falls back to Marlin W4A16; MTP-3 drafts fewer tokens than DFlash 2 on code edits. |
| **TensorRT-LLM** | **Datacenter (`ModelOpt` NVFP4 on B200/B300)** | Leads B200/B300 peak throughput & lowest ITL in InferenceMAX | Peak `sm_100`/`sm_103` efficiency + PD disaggregation. | High build friction; poor fit for Vast.ai `sm_120` workstation rigs. |

---

## 4. Cost/Performance Decision Matrix (For Future Architecture Reviews)

1. **Stay on `8× RTX PRO 6000 WS` (`$4.53/hr`) + Gizlang `DP=8` + Sticky Proxy (`--overload-delta 5`) for YourOrg's 350–525 RPM Coding Workload:**
   - Why: `$4.53/hr` delivers **`14.34 TB/s` + `768 GB VRAM` + `16.0 PFLOPS`**—more silicon than `1× B300` at less than half the `$9.23–$10.63/hr` cost.
   - Fixing software bottlenecks (`od=5`, `--kv 8 --rows 4096 --slots 32 --queue 32`, `GIZLANG_AI_GB=36`) unlocks **2–4× higher effective output TPS** on existing hardware for **`$0` extra spend**.
2. **Use `8× RTX 5090` (`< $3.00/hr`, Backup #1 `$2.936/hr`) Strictly as Pre-Staged Warm Failover:**
   - Stopped storage cost is only `~$0.0457/hr` (`~$33/mo`), providing rapid Tier-1 recovery while respecting the `< $3.00/hr` backup cap. Do **not** promote `8× 5090` over `8× PRO 6000 WS` for primary 24K–65K coding traffic due to the `32 GB/card` KV ceiling.
3. **When to Consider `1× NVIDIA B300` (or Spot `< $5/hr` `1× B200`) + SGLang/vLLM:**
   - Only if YourOrg later wants a **dedicated low-concurrency "VIP fast lane"** needing `500–1,000+` single-user tok/s (physically unreachable on `1.79 TB/s` GDDR7) OR if `8× RTX PRO 6000 WS` market pricing rises above `~$9/hr`.
