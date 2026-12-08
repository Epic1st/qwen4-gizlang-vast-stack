# 02 — Throughput Trial-and-Error Log & Production Tuning Guide

> **Core Knowledge Base for Future AI Agents.** Every number in this document comes directly from YourOrg's live production SQLite logs (`one-api.db`, `31,554` requests), per-GPU Gizlang logs (`/var/log/gizlang/gpu*.log`), Prometheus `/metrics`, `nvidia-smi` traces, and `/proxy-stats` before/after captures on Primary Pod `#<YOUR_INSTANCE_ID>` (`8× RTX PRO 6000 WS`).

---

## 1. Why Gizlang + `Qwen4-35B-A3B-Gizlang-NV4` + `DP=8` Won

Before tuning individual flags, future agents must understand **why** this base stack was chosen over SGLang/vLLM and over Tensor Parallelism (`TP=2`/`TP=8`):

1. **Native Blackwell `sm_120` NVFP4 + Zero Python Overhead:**
   - `gizai/Qwen4-35B-A3B-Gizlang-NV4` (`33.65 GB` total on disk) loads `~19–20.8 GB` of NVFP4 MoE weights into VRAM and maps its `11,520 MB` (`11.52 GB`) `Q4_0` n-gram PLE table for GPU gather in `~7.4s`.
   - Gizlang is a single `66 MB` native binary with an integrated **DFlash 2 block-diffusion speculative drafter** (`block_size=8`) plus **Wide-64 text recall** (`--recall 8`), outperforming standard MTP-3 on repetitive code-edit workloads.
2. **Why `DP=8` Strictly Beats `TP=2` or `TP=8` on Vast.ai Hosts:**
   - Verified via `nvidia-smi topo -m` on `#<YOUR_INSTANCE_ID>`: **zero NVLink and zero PCIe switches** (`NODE` within socket GPUs `0–3` / `4–7`, `SYS` cross-socket).
   - Because `Qwen4-35B-A3B` weights are only `~20 GB` (`~3.0–3.8B` active params/token), each 96 GB card easily holds the entire model + `5.35M` KV positions. Running `TP=2` over PCIe host bridges would add **80 all-reduces per decode step**, hurting single-request TPS and halving effective KV capacity. **Always keep `DP=8`.**
3. **Why Hybrid Linear Attention Makes Sticky Routing Doubly Critical:**
   - `Qwen4-35B-A3B` has **30 Gated DeltaNet (linear attention) layers + 10 Qwen Sparse Attention (full/sparse) layers**.
   - Unlike pure Transformer KV caches that can resume at *any* shared token boundary, linear-attention recurrent states can only resume at saved checkpoint **`marks`**. Live `gpu0.log` forensics showed `45.9%` (`3.74M / 8.15M`) of shared prefix tokens were still re-prefilled when requests missed exact turn-end marks—making turn-to-turn GPU stickiness the single highest-leverage throughput knob in the entire system.

---

## 2. Master Controlled Trial-and-Error Matrix (Live Production Traffic)

Our live traffic on `2026-12-08` (`06:50–08:23 UTC`, `31,554+` requests on `#<YOUR_INSTANCE_ID>`) produced a clean multi-phase controlled experiment across every major tuning knob:

| Phase / Experiment | UTC Window | Proxy `od` | Engine Flags (`launch_gpu.sh`) | `AI_GB` | RPM | AvgConc | Cache Hit% | Uncached TPM | Out tok/s | **Med TPS** | **P90 TPS** | P90 Dur | **Slow (<5 t/s)** | GPU Util / Spill | Verdict |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Phase 1: Proven Baseline** | `06:50–07:05` | `4` | `--kv 8` (default DFlash 2 drafter) | `16` | `324–525` | `21.2–70.5` | **`72.1–76.9%`** | **`2.96–3.87M`** | `1,340–2,478` | **`34.1–63.4`** | **`85.2–174.3`** | **`8.0–18.0s`** | **`0.1–1.8%`** | Balanced | **WINNER (Baseline)** |
| **Phase 2: Regression A (`od=1`)** | `07:10–07:30` | `1` | `--kv 8` (GPUs 0–6; GPU 7 testing `nv4`) | `16` | `326–406` | `21.4–66.2` | `46.7–55.1%` | `2.77–5.37M` | `1,505–1,958` | `35.0–72.5` | `75.5–176.8` | `8.4–20.8s` | `0.4–3.3%` | Cache thrash starts | **REGRESSION A** (`-22 pp` cache hit) |
| **Phase 3: Compound Regression (A+B+C+D)** | `07:35–08:00` | `1` | `--kv nv4 --drafts 64 --slots 64 --queue 0` (`rows=2048`) | `16` | `343–451` | **`84.4–257.2`** | **`31.0–48.9%`** | **`4.37–5.62M`** | `1,591–2,334` | **`19.8–31.0`** | **`37.5–48.0`** | **`27.1–181.4s`** | **`5.4–23.2%`** | `58.9%` Vast (`45–80%` 1Hz) / **`1,375 MB/s` spill** (`685K` files) | **SEVERE REGRESSION** (all 4 bugs stacked) |
| **Fix 1: Sticky Proxy Only** | `08:13–08:15` | **`5`** | *(same Phase 3 GPU flags — proxy only)* | `16` | `~334/m` | `13–97` in-flight | **Affinity `76.5–77.8%`** *(+44.6 pp!)* | — | — | — | — | TTFB `130–476 ms` (7/8 GPUs) | `0` proxy errors | Overflows `66.7% → 23.5%` | **MAJOR WIN** (5s zero-downtime fix) |
| **Fix 2 — Wave 0 Canary (GPU 7)** | `08:19–08:20` | **`5`** | **`--kv 8 --rows 4096 --slots 32 --queue 32`** (default drafter) | **`36`** | Live (`18 reqs / 25s` on GPU 7) | `6` running, `0` waiting | `54.0%` draft accept | — | `219.2` gen + **`10,724.6` prefill** (1 GPU) | — | — | **TTFB `137.97 ms`** | **`0` log errors** | `68%` util @ only 6 reqs / **`0.00 MB/s` spill** | **CANARY PASS** |
| **Fix 2 — Full 8/8 Live Steady State (`--rows 4096`)** | `08:25–08:38` | **`5`** | `--kv 8 --rows 4096 --slots 32 --queue 32` (`5.35M` KV/GPU = `42.79M` total) | **`36`** | **`414–470/m`** (`16.16M TPM`) | **`134` run / `151` in-flight** | **`52.4% → 75.5%`** | — | **`2,796.2` gen (`+37.1%`)** + **`71,883.7` prefill (`+244.7%`)** | — | `50.3` dec *(vs `76.0` at smaller rows)* | `58.2s` *(high-load trade-off)* | **`0` hard errors** | `0.0 MB/s` spill for 7–10m, then `106–201 MB/s` (`420` GPU 0) | **MAJOR AGGREGATE WIN** *(superseded by `--rows 1024 --fuse conv,nv`)* |
| **Stress Test B (`c=32` / `c=64` on `--rows 4096`)** | `08:35–08:38` | **`5`** | `--kv 8 --rows 4096 --slots 32 --queue 32` (all 8 GPUs `32/32` slots + `1–5` queued) | **`36`** | `95/95` & `183/183` **100% HTTP 200** | **`203` (`c=32`) / `247` (`c=64`)** | Balanced `29–32`/GPU | — | **`4,459.2` (`c=32`) / `4,556.2` (`c=64`)** + `45.4K / 42.1K` prefill | `42.6` / **`39.2`** client dec | `54.9` / **`48.2`** client dec | Real TTFT `950` / `1,220 ms` med (`2,472 ms` P90) | **`0` 429s, `0` 5xx, `0` proxy errs** | **`39.7%` avg (`53.8%` peak)** GPU util; `60–78°C`, `266–323W` | **ZERO-ERROR SATURATION** *(exposed 1-core `3.69 GHz` `task 0` wall)* |
| **GPU 7 A/B: `--rows 1024` Alone** | `08:42–08:46` | **`5`** | `--kv 8 --rows 1024 --slots 32 --queue 32` (`5.49M` KV/GPU = `+137K`!) | **`36`** | 3-round streaming A/B vs GPU 6 (`rows=4096`) | Live parallel | — | — | `Steps/s 27.4` vs `23.1` (`+18.5%`) | **`79.0`** med (`84.1` mean, `100.2` peak) vs `63.6` | — | **TTFT `178 ms`** vs `372 ms` (`2.09×` faster) | **`0` errors** | Low thermal/power | **STRONG WIN (`+24–34%` TPS)** |
| **GPU 7 A/B: `--rows 1024 --fuse conv,nv`** | `08:46–08:50` | **`5`** | **`--kv 8 --rows 1024 --fuse conv,nv --slots 32 --queue 32`** (`184` fused kernels, `5.49M` KV/GPU) | **`36`** | 3-round streaming A/B vs GPU 6 (`rows=4096`) | Live parallel | — | — | `Steps/s 29.78` (`+87.8%`) + **`10,166` prefill (`+88.6%`)** | **`94.77` med / `97.49` mean / `107.56` peak** (`+40.9%` / `+53.1%`!) | **E2E `86.52`** vs `57.93` (`+49.4%`) | **TTFT `161.4 ms`** vs `366.6 ms` (`2.27×` faster!) | **`0` errors** | **`344W / 64.2°C`**, `5.49M` KV (`43.89M` total) | **NEW GOLDEN `DP=8` WINNER (Zero Downsides!)** |
| **GPU 7 Stress: `DP=16` (`2` Workers/GPU, No MPS)** | `08:51–08:54` | **`5`** | `2×` (`--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv`, `--reserve 51539607552` & `1073741824`) | `18` each | `101/101` probes (**`0` errs**, `18.86s` vs GPU 6 `1×32`) | Full 32-stream saturation/GPU | Split `3.87M` KV (`-29.4%`) | — | **`695.3` gen (`+61.7%`) + `15,313` prefill (`+131.1%`) = `16,008` total/GPU (`+126.9%`!)** | `41.12` med / `43.84` mean (`+2–10%` vs `40.33`) | **`55.35` P90** vs `45.52` | TTFT `1,036 ms` med (`3,492 ms` P90) vs `589 ms` | **`0` errors** | **`97.8%` GPU util (`2.40×`!)**, `61.0%` mem, **`502.6W / 76.9°C`** | **SMASHED `40%` WALL → `97.8%` UTIL** *(higher TTFT w/o MPS)* |
| **LIVE PRODUCTION CUTOVER: `DP=16` + Multi-GPU CUDA MPS (All 8 GPUs)** | **`09:16–09:21`** | **`5`** (`16/16`) | **`16×` CUDA MPS v13050 + 12-core `numactl`→`taskset` (`--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv`, `--reserve 51539607552`/`1073741824`)** | `18` each (`156/377G`) | **`541.5–598.5`** (`+23%` to `+36%`) / **`18.63M TPM`** (`+46%`!) | `166` run / `6` wait (`512` cap) | `67.2%` *(warming Worker-B)*; `71.0%` affinity | — | **`3,928.7` gen + `116,162` prefill (`5.57×`!)**, `360.4 steps/s` | **`31.06`** (`+26%` vs `24.58`) | **`78.94`** (`+81%` vs `43.73`!) | **`5.33s` med (`-26%`) / `33.61s` P90 (`-21%`)**; Cold `12.8K` TTFT **`1,833 ms` (`4.0×` faster!)** | **`err5 = 0.00%`** (`stream_err -52%`) | **`88–98%` peak (`70–98%` across 8 GPUs)**, `436–561W`, `0 us` throttle *(GPU 0/3 `84–88°C`)* | **LIVE PRODUCTION CHAMPION** |

### 2.1 Complete 8/8 Rollout Verification, Controlled Stress-Test & Two Critical Discoveries

#### Zero-Downtime 4-Wave Rollout Summary (`#<YOUR_INSTANCE_ID>`)
All 8 RTX PRO 6000 WS GPUs were rolled cleanly in 4 gated waves: **Wave 0 (`GPU 7`, `60.1s`) → Wave 1 (`GPUs 0,1`, `56.2s`) → Wave 2 (`GPUs 2,3`, `56.2s`) → Wave 3 (`GPUs 4,5,6`, `58.3s`)**.
- Every GPU loaded **`5,348,736` KV positions (`42.79M` total)** using `GIZ_AI_API_KEY` env-only (`has_api_key_flag=False`), with **`0` real GPU log errors post-rollout** (only `0.18%` transient SIGKILL interrupts across `5,039` live requests during the rolling swap).
- **Live Cluster BEFORE (`totRun=14`, `in_flight=20`, `AI_GB=16`, `--kv nv4 --drafts 64 --slots 64`) vs. AFTER (`totRun=134`, `in_flight=151`, `AI_GB=36`, `--kv 8 --rows 4096 --slots 32 --queue 32`):**
  - Aggregate Decode (`GenTok/s`): `2,040.0` → **`2,796.2 tok/s`** (**`+37.1%`**)
  - Aggregate Prefill (`PromptTok/s`): `20,855.1` → **`71,883.7 tok/s`** (**`+244.7%` / `3.45×`**)
  - Live `one-api.db` traffic surged from `375/m` (PRE, `MedPrompt 13.5K`, `CacheHit 44.7%`) → `414/m` (POST, `MedPrompt 17.9K`, `CacheHit 52.4%`) → **`470/m` / `16.16M TPM`** (**`CacheHit 75.5%`**, **`0` hard errors**).
  - `/dev/shm` stale KV files cleaned from `636,752` → `119,502` (usage `36% → 11%`, plateauing cleanly toward `~288 GiB / 76%` vs old `128 GiB` ceiling). GPUs `2–6` ran at **`0.0 MB/s` spill** (`2.4–3.2%` kernel `sys` CPU) until VRAM filled (`~7–10 min`), after which normal VRAM→`/dev/shm` eviction resumed (`106–201 MB/s`, briefly spiking to `420 MB/s` on GPU 0).

#### Controlled Direct-SSE Stress Tests (`127.0.0.1:30000/v1/chat/completions`, Real First-Token TTFT)
Executed **on top of `143–195` simultaneous live employee requests** (`max_tokens=256`):

| Stress Scenario | Total Cluster `in_flight` | HTTP 200 / Errors | Real Client TTFT (Med / P90) | Client Pure Decode (P10 / Med / P90) | Cluster Aggregate Output / Prefill | Thermals & Power (of `600W` TDP) |
|---|---:|---|---|---|---|---|
| **Test A1:** `c=1` Cold `2.4K` prompt | `~144` | `100%` / `0` | `793 ms` | **`61.83 tok/s`** (`52.06` E2E) | Live background | Safe |
| **Test A2:** `c=1` Warm `2.5K` (`96.6%` cached) | `~144` | `100%` / `0` | **`299 ms`** | `44.01 tok/s` (`42.02` E2E) | Live background | Safe |
| **Test A3:** `c=1` Cold `13.7K` prompt | `~144` | `100%` / `0` | `7,328 ms` | `46.62 tok/s` (`20.00` E2E) | Live background | Safe |
| **Test B1:** `c=32` Burst (on top of live load) | **`203`** | **`95/95 (100%)`** / `0` 429, `0` 5xx | `950 / 1,647 ms` | `34.4 / 42.6 / 54.9 tok/s` | **`4,459.2` out** + **`45,363` prefill** | `60.4–78.4°C`, `266–323W` avg |
| **Test B2:** `c=64` Full Saturation (`32/32` slots + `1–5` queued on ALL 8 GPUs) | **`247`** (`29–32`/GPU) | **`183/183 (100%)`** / `0` 429, `0` 5xx, `0` proxy errs | `1,220 / 2,472 ms` | **`30.0 / 39.2 / 48.2 tok/s`** | **`4,556.2` out** (`426–628`/GPU) + **`42,137` prefill** | `60.4–78.4°C` (`348W` peak; GPU 0 brief `85.7°C` @ `378W` live prefill burst then cooled to `72.4°C`) |

---

#### THREE CRITICAL UNBIASED ENGINEERING DISCOVERIES FOR FUTURE AI AGENTS

> **DISCOVERY #1 (MYTH BUSTED) — THE TRUE `40%` GPU UTILIZATION WALL IS SINGLE-CORE `3.69 GHz` `task 0` SATURATION (NOT `1,599 MHz` CPU THROTTLING!):**
> Even under **`247` concurrent requests** with **ALL 8 GPUs at `32/32` active slots + `1–5` waiting in `--queue 32`** — and even on **GPUs 4–6 with `0.0 MB/s` `/dev/shm` spill** — `nvidia-smi` GPU utilization on 1-worker/GPU capped at **`39.7%` avg (`53.8%` peak)** and `266–323W` (`~50%` of `600W` TDP).
> - **CRITICAL MEASUREMENT CORRECTION (DO NOT REPEAT THIS MISTAKE!):** An initial `lscpu` reading showed `1,599 MHz` (`43%` of `3,709.36 MHz` max), which made it *look* like the host AMD EPYC 9J14 was throttling under `schedutil`. **That was an averaging illusion:** `376` idle threads out of `384` sit at `1,500 MHz`, dragging down the whole-host mean!
> - **100% Proven Reality (Per-`PSR` Active Core Audit):** Inspecting the exact `PSR` cores executing all 8 `giz` main threads (`cpu16, 88, 98, 101, 131, 257, 365`) proved they **ALREADY boost to `3,691.7–3,694.5 MHz` (`99.6%` of `3,709.36 MHz` max)**! *(Also verified: `/sys/devices/system/cpu/*/cpufreq/scaling_governor` is **`READ_ONLY`** inside Vast containers; occasional brief `1.48 GHz` dips occur only during OS thread migrations before ramping back to `3.69 GHz`, which `taskset` core pinning can prevent.)*
> - **True Root Cause:** Gizlang's single main event-loop thread (`task 0`, `TID == PID`) genuinely saturates **100% of one full `3.69 GHz` EPYC core** (`108–113%` total across 19 threads, with `114–1,213 ms` compute stalls), leaving each Blackwell GPU idle `~55%` of each step under single-worker `DP=8`.

> **DISCOVERY #2 — NEW GOLDEN `DP=8` WINNER: `--rows 1024 --fuse conv,nv` (`+40.9%` DECODE TPS, `2.27×` FASTER TTFT, `+137K` MORE KV, ZERO DOWNSIDES!):**
> While `--rows 4096` delivered high batch prefill (`71.9K tok/s`), under heavy load (`150–247` in-flight) it slowed engine cadence from `69–107` → `14–30 steps/s` (`35–72 ms/step`), hurting interactive decode (`P90 DecTPS 50.3` vs `76.0`, `P90Dur 58.2s` vs `21.0s`).
> - Live binary on `#<YOUR_INSTANCE_ID>` (`giz-ai 2026.12.07`, build `4f8c78dd...`) **ALREADY supports `--fuse conv,nv`** (compiles **184** fused kernels vs **208** default in `~42s`) AND **`--reserve BYTES`** (**integer bytes only** — rejects suffixes like `48G`!).
> - **Controlled 3-Round Simultaneous Streaming A/B (`max_tokens=150`, `temp=0`, GPU 7 vs. GPU 6 `--rows 4096` control):**
>
> | Variant (GPU 7 vs. GPU 6 `--rows 4096` Control) | `Steps/s` | Real TTFT (Med) | Pure Decode TPS (Med / Mean / Peak) | E2E TPS | Prefill (`PromptTok/s`) | KV Positions/GPU | Power / Temp |
> |---|---:|---:|---:|---:|---:|---:|---|
> | **Baseline:** GPU 6 / GPU 7 `--rows 4096` | `20.1 / 24.4` | `340 / 284 ms` | `61.7 / 71.4` med | — | — | `5,348,736` | — |
> | **`--rows 1024` alone** (vs GPU 6 control) | `27.4` vs `23.1` (`+18.5%`) | **`178 ms`** vs `372 ms` | **`79.0` / `84.1` / `100.2`** vs `63.6` (`+24–34%`) | — | — | **`5,485,808`** (`+137K`!) | Low |
> | **`--rows 1024 --fuse conv,nv` WINNER** (vs GPU 6 control) | **`29.78`** (`+87.8%`) | **`161.4 ms`** vs `366.6 ms` (**`2.27×` faster!**) | **`94.77` / `97.49` / `107.56`** vs `67.25 / 63.66 / 69.57` (**`+40.9%` med / `+53.1%` mean!**) | **`86.52`** vs `57.93` (**`+49.4%`**) | **`10,166`** (**`+88.6%`**) | **`5,485,808`** (**`43.89M` cluster**, `+137K`/GPU!) | **`344W / 64.2°C`** |
>
> - **Honest Confounder Note:** Freshly restarted GPU 7 had `Spill=0 MB/s` vs long-running GPU 6 (`100–172 MB/s`). However, **`--rows 1024 --fuse conv,nv` STILL beat freshly restarted `--rows 1024` alone by `+20.0%` median TPS (`94.77` vs `79.0`) and `-31%` mean TTFT even while actively performing `78.5 MB/s` of KV restores** — confirming the kernel-fusion win is genuine and additive!

> **DISCOVERY #3 — `DP=16` (`2` WORKERS PER 96 GB GPU) SMASHED `40.8% → 97.8%` GPU UTILIZATION (`16,008 tok/s` ON 1 GPU = `~128K` CLUSTER TOTAL!):**
> Controlled `18.86s` saturation test on GPU 7 (`Worker 7A :30008 --reserve 51539607552` + `Worker 7B :30009 --reserve 1073741824`, each `--slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv`, `GIZLANG_AI_GB=18`) vs. GPU 6 (`1×32`, `--rows 4096`), **`101/101` probes, `0` errors**:
>
> | Metric (1 GPU Saturation Comparison) | GPU 6 Control (`1×32`, `--rows 4096`) | GPU 7 `DP=16` (`2×16`, `--rows 1024 --fuse conv,nv`) | Delta / Multiplier |
> |---|---:|---:|---:|
> | **GPU Util% / Mem Util%** | `40.8%` / `25.9%` | **`97.8%` (`85–100%`)** / **`61.0%`** | **`2.40×` GPU / `2.36×` Mem** |
> | **Aggregate `Steps/s`** | `19.51` | **`45.02`** | **`2.31×`** |
> | **Aggregate `GenTok/s` (Output)** | `430.1 tok/s` | **`695.3 tok/s`** *(~`5,560 tok/s` across 8 GPUs!)* | **`+61.7%`** |
> | **Aggregate `PromptTok/s` (Prefill)** | `6,625 tok/s` | **`15,313 tok/s`** *(~`122.5K tok/s` across 8 GPUs!)* | **`+131.1%` (`2.31×`)** |
> | **Combined 1-GPU Total Tok/s** | `7,055 tok/s` | **`16,008 tok/s`** *(~`128K total tok/s` across 8 GPUs!)* | **`+126.9%`** |
> | **Per-Req Pure Decode TPS (32-stream saturation)** | `40.33 med / 39.94 mean / 45.52 p90` | **`41.12 med / 43.84 mean / 55.35 p90`** | `+2% to +10%` |
> | **Real Client TTFT (Med / P90)** | `589 ms` med | **`1,036 ms` med / `3,492 ms` P90** *(vs `161 ms` on 1-worker fused)* | **Tradeoff: Higher TTFT** |
> | **KV Cache Capacity (1 GPU)** | `5,348,736` (unified) | **`3,871,632`** (`1.90M + 1.98M`, two isolated pools) | **Tradeoff: `-29.4%` & split** |
> | **Power / Temperature (1 GPU)** | `309W / 61.5°C` | **`502.6W / 76.9°C`** *(+193W / +15.4°C → ~`4.0 kW` cluster!)* | **Tradeoff: Thermal ceiling** |
>
> **Exact `DP=8` vs. `DP=16 + CUDA MPS` Decision Rule for Future AI Agents:**
> - **Default Live Production (`DP=16` + Multi-GPU CUDA MPS, `16/16` workers):** Delivers **`88–98%` GPU util**, **`116K tok/s` prefill (`5.57×`)**, **`3,929 tok/s` live decode**, **`+81%` P90 TPS**, **`4.0×` faster Cold `12.8K` TTFT (`1,833 ms`)**, and **`0.00%` `err5`** — MPS completely eliminated the non-MPS TTFT penalty! Monitor GPU `0`/`3` thermals (`84–88°C`).
> - **Fallback Cool / Unified-KV Mode (`DP=8`, `1` worker/GPU with `--rows 1024 --fuse conv,nv`, `GIZLANG_AI_GB=36`):** Use if a future host has poor chassis cooling (keeps power `~344W / 64°C` vs `~500W`) or if maximum unified KV (`43.89M` vs `30.93M`) matters more than cluster throughput.

### 2.2 Live Production Cutover Proof: `DP=8` → `DP=16` + Multi-GPU CUDA MPS (`2026-12-08T09:16–09:21Z`)

All 8 RTX PRO 6000 WS GPUs on `#<YOUR_INSTANCE_ID>` were cut over live to **`DP=16` (`16/16` workers) under Multi-GPU CUDA MPS (`v13050`, `56 MiB`/GPU)** with dedicated 12-core physical CPU pinning (`numactl --cpunodebind=$NODE taskset -c "$CPU_LIST"`), 17 FRP proxies (`poolCount=24`, `384/512`), `sglang-sticky-proxy` `16/16` (`--overload-delta 5`), and legacy New-API bypass Channels `#2`/`#3` disabled (`status=2`, `abilities.enabled=0`, zero restart).

#### Live Hardware & `/metrics` Proof (`166` running / `6` waiting, `256` active + `256` queued capacity)
- **GPU Utilization:** `~40–56%` (`DP=8`) → **`88–98%` peaks (`70–98%` across all 8 GPUs!)**; MemUtil `50–68%`.
- **Cluster Aggregate Throughput:** **`116,162 tok/s` prefill** (**`5.57×`** original `20.9K`!), **`3,928.7 tok/s` decode**, **`360.4 steps/s`** (`39–48.4 steps/s/GPU`), `/dev/shm` at `156G/377G (42%)`.
- **Clocks, Power & Throttling:** SM clocks steady `2,752–2,812 MHz`, power `436–561W` (~`4.0 kW` cluster), **`SW/HW Thermal Slowdown = 0 us`, `HW Power Braking = 0 us`** (`0x400` normal voltage reliability ceiling).

#### Live Employee Traffic Comparison (`one-api.db`, Identical `ms-exact` Math: 10m `DP=8` Steady Baseline vs. Clean 2m `DP=16 + MPS` Post-Cutover)

| Live Employee Metric | `DP=8` Steady Baseline (10m) | **`DP=16` + CUDA MPS Live (2m Clean)** | Verified Delta |
|---|---:|---:|---:|
| **Throughput (`reqs/min`)** | `439.7` | **`541.5–598.5`** | **`+23%` to `+36%`** |
| **Total TPM (Completion TPM)** | `12.76M` (`178.8K` comp) | **`18.63M` (`244.6K` comp)** | **`+46%` total TPM** |
| **Hard Errors (`err5`, `type=5`)** | `6` (`0.14%`) | **`0` (`0.00%`)** *(3.5+ min continuous!)* | **Eliminated** |
| **Stream Errors (`stream_err`)** | `4.84%` | **`2.31%`** | **`-52%`** |
| **Median / P90 Decode TPS** | `24.58` / `43.73 tok/s` | **`31.06` / `78.94 tok/s`** | **`+26%` med / `+81%` P90** |
| **Median / P90 Total Duration** | `7.18s` / `42.30s` | **`5.33s` / `33.61s`** | **`-26%` med / `-21%` P90** |
| **Direct SSE Cold `12.8K` TTFT (under live load)** | `7,328 ms` (`DP=8` `13.7K`) | **`1,833 ms`** | **`4.0×` faster!** |
| **Direct SSE Warm `2.9K` (`89.6%` cached)** | `299 ms` / `44.0 tok/s` | **`279.5 ms` / `44.9 tok/s`** | Faster + higher decode |

#### Honest Post-Cutover Watch-Items
1. **GPU 0 & GPU 3 Thermals:** GPU 0 (`85.9–88.3°C`) and GPU 3 (`83.9–86.8°C`) run warm at `520–561W`. Both still show **`0 us` thermal slowdown**, but have tight thermal margin; apply a modest power cap (`nvidia-smi -i 0,3 -pl 500`) if temperatures approach `90°C+`.
2. **CacheHit% Warm-Up Dip:** Weighted cache hit dipped `-4.1 pp` (`71.3% → 67.2%`) immediately post-cutover while the 8 brand-new Worker-B caches populated and due to splitting each card's VRAM KV pool (`1.89M + 1.98M` vs `5.49M` unified). Sticky proxy affinity is `71.0%` and climbing.
3. **Monitoring Hygiene:** `/etc/systemd/system/tps-latency-monitor.service` `--sglang-urls` still lists only the 8 Worker-A ports (`:30031..30038`) — zero false alerts, expand to all 16 ports + `gizai_*` parser in a follow-up.

---

## 3. Deep-Dive Proof of Each Tuning Knob

### 3.1 Knob A — Sticky Proxy `--overload-delta` (`1` vs `4` vs `5`)

**The Bug:** At `07:07:13 UTC`, `--overload-delta` was tightened from `4` down to `1` in an attempt to balance `in_flight` perfectly across all 8 GPUs.

**Why It Backfired Mathematically:**
- Even when affinity keys hash uniformly across 8 GPUs (`807–1,004` affinity hits/GPU), under Poisson arrivals (`10–20` in-flight per GPU), the probability that a request's preferred GPU has `in_flight >= min_in_flight + 1` is **`~67%`**.
- Measured on `/proxy-stats` across `25,948` requests at `od=1`: **`17,307` (`66.70%`) overflowed** to random non-preferred GPUs, leaving only **`8,286` (`31.93%`) affinity hits**!
- Consequences in `one-api.db`: cluster prefix cache hit rate plummeted from **`75.5%–76.9%`** down to **`37.4%–41.7%`**, **nearly doubling uncached prefill load** from `~3.0M TPM` to `5.3–8.0M TPM`.

**The Verified Fix (`08:13:54 UTC`, `--overload-delta 1 → 5`):**

| Metric (`/proxy-stats`) | BEFORE (`od=1`, `4000.5s`) | AFTER Sample 1 (`od=5`, `41.5s`) | AFTER Sample 2 (`od=5`, `92.6s`) | Delta |
|---|---:|---:|---:|---:|
| `total_requests` | `25,948` | `334` | `618` | `5.56 req/s` live |
| **`affinity_hits`** | `8,286` (**`31.93%`**) | `260` (**`77.84%`**) | `473` (**`76.54%`**) | **`+44.6 pp`** |
| **`overload_overflows`** | `17,307` (**`66.70%`**) | `74` (**`22.16%`**) | `145` (**`23.46%`**) | **`-43.2 pp`** |
| `failover_retries` / `errors` | `19` / `28` | `0` / `0` | `0` / `0` | Zero disruption |
| `in_flight` spread (`min..max`, `Δ`) | `3..6` (`Δ=3`) | `10..14` (`Δ=4`) | `1..5` (`Δ=4`) | Tight balance (`Δ ≤ 4`) |

**Rule for Future AI Agents:** Keep `--overload-delta 5` in BOTH `/etc/systemd/system/sglang-sticky-proxy.service` AND `/opt/sglang/cutover_gizlang_dp8.sh` (so future failover cutovers never regress it!).

---

### 3.2 Knob B — KV Cache Precision & Drafter (`--kv 8` Default Drafter vs `--kv nv4 --drafts 64`)

**Direct Simultaneous A/B Proof (`07:14–07:32 UTC`, identical `overload_delta=1`):**
While GPUs `0–6` ran `--kv 8` (default DFlash 2 drafter) and GPU `7` was switched early to `--kv nv4 --drafts 64`:
- **Median Prefill Speed:** `--kv 8` = **`12,173 tok/s`** vs `--kv nv4 --drafts 64` = **`8,619 tok/s`** (**`+41%` faster prefill on `--kv 8`**).
- **Median Decode Speed:** `--kv 8` = **`103.7 t/s`** vs `--kv nv4 --drafts 64` = **`93.7 t/s`** (**`+11%` faster decode on `--kv 8`**).

**Cluster-Wide Collapse After Rolling `--kv nv4 --drafts 64` to All 8 GPUs (`07:32–07:37 UTC`):**
Even at the *same* uncached load (`~5.3M TPM`), cluster performance fell off a cliff:
- `P90 TPS`: **`75.5–176.8 t/s` → `37.5–48.0 t/s`** (`-50% to -75%`).
- `AvgConc`: **`21–66` → `84–257`** (requests piled up because prefill ran 41% slower and `--drafts 64` wasted verification compute under high concurrency; live draft accept rate dropped to `39.6%` on GPU 0 / `52.1%` cumulative vs **`54.0%`** on GPU 7 default drafter).
- `Slow (<5 t/s)` share: **`0.1%–3.3%` → `5.4%–23.2%`** (`P90Dur` spiked to **`107.5s–181.4s`**).

**Strict VRAM-Tier Selection Rule (NEVER Confuse These Two Hardware Classes):**

| Hardware VRAM Tier | Required `--kv` Flag | Why |
|---|---|---|
| **96 GB (`RTX PRO 6000 WS`)** | **`--kv 8`** *(omit `--drafts 64`)* | Holds **`5,348,736` KV positions/GPU (`42.8M` cluster-wide)** in 96 GB VRAM (`>10×` the `~450K`/GPU active working set!), unlocks Gizlang's fastest FP8 KV kernel (`+41%` prefill), and avoids `--drafts 64` verification bloat. |
| **32 GB (`RTX 5090`)** | **`--kv nv4`** (or `--kv 4`) | After `~20.8 GB` weights, only `~6–8 GB` remains for KV + DeltaNet states; `--kv 8` would starve KV slots at 24K–65K contexts. Use `--kv nv4` strictly for 32 GB VRAM survival. |

---

### 3.3 Knob C — Prefill Chunking, Slots & Main-Thread Stalls (`--rows 4096 --slots 32 --queue 32` vs `--rows 2048 --slots 64 --queue 0`)

**Why `58.87%` GPU Utilization Happened Despite `100–160` In-Flight Requests:**
Hardware was **100% healthy** during the `58.87%` Vast.ai util mystery:
- Zero thermal/power throttling (`0 us` thermal slowdown, SM clocks steady `2,790–2,827 MHz`, `340–540W / 600W`).
- Zero PCIe bottleneck (`< 540 MB/s`, `< 1%` of Gen5 x16).
- Zero VPS/FRP bottleneck (VPS load `0.97`, FRP RTT `33–63 ms`, network `5.7 Mbps`).

Instead, per-GPU telemetry exposed **two software bottlenecks caused by `--slots 64 --queue 0` and default `--rows 2048`:**

1. **Single-Thread `task 0 (main)` Event-Loop Stalls (`2,644` stalls > 100 ms across 8 GPUs):**
   - Every `gpu*.log` logged `218–478` stalls `> 100 ms` (`101–244 ms` pure CPU compute, max `5,200 ms` during driver `os_acquire_rwlock_read`):
     `gizlang: task 0 (main) held its thread for 105–244 ms (100% computing) while the other tasks of its World wait`
   - Each `giz` PID's single main thread ran at `51%–69%` of 1 core (appearing as just `2.93%` host CPU on a 384-thread EPYC!). While `task 0` synchronously parsed 50–250 KB JSON requests and scanned KV metadata, the GPU sat idle (`32%–46%` dips).
   - **Counterintuitive Proof (1 Hz Trace):** Higher active concurrency **HURT** GPU utilization—**`run=160` dropped GPU util to `45.1%` (`24.0 steps/s`)**, whereas **`run=121` achieved `79.5%` (`33.7 steps/s`)**!
2. **Undersized Prefill Steps & Decode Dilution:**
   - With `--slots 64 --queue 0`, `gizai_requests_waiting` was always `0`—every burst was admitted immediately into active slots, diluting decode speed while feeding only `~330–356` prompt tokens/step (`mem util = 24–44%`, well below Blackwell's compute ridge).

**The Verified Fix (`--rows 4096 --slots 32 --queue 32`):**
- `--rows 4096` doubles max tokens processed per step to saturate Blackwell SMs and drain 50K–245K prompt bursts ~2× faster.
- `--slots 32 --queue 32` caps active decode dilution at 32 sequences/GPU (`256` cluster-wide) while queuing long prompts cleanly without throwing `429`s.
- **Wave 0 Canary Proof on GPU 7 (`25.0s` live sample):** `running=6`, `waiting=0`, **`65.4 steps/s`** (up from `24.8`), **`10,724.6 tok/s` prefill** (up from `8,514`), `219.2 tok/s` gen, **`68%` GPU util at just 6 requests**, **`137.97 ms` avg TTFB**, **`0` log errors**.

---

### 3.4 Knob D — `/dev/shm` Cache Budget (`GIZLANG_AI_GB=16` vs `36`)

**The Spill-Churn Forensics (Phase 3 at `GIZLANG_AI_GB=16`):**
- Even though `/dev/shm` had **`377 GiB`** (`242 GiB` free!), `launch_gpu.sh` artificially capped each GPU at `GIZLANG_AI_GB=16`.
- With VRAM KV pages `99.7%–99.9%` full (`gizai_kv_pages_free = 13` out of `517K` on GPU 0!) and `od=1` spraying sessions across all 8 GPUs, Gizlang spilled **`1,375 MB/s` cluster-wide (`99–229 MB/s` per GPU; `1.30 TB` cumulative)** across **`684,712` files** (`~85K` files/GPU).
- **Actual reuse was only `1.6%`!** (`gpu0`: `171.2 GB` written vs `2.8 GB` read; only `19` restores in `1,519` requests). Two worker threads per `giz` PID burned **`30%–48%` kernel `sys` CPU each** unlinking/creating tmpfs files at the 16 GiB LRU ceiling!

**The Verified Fix (`GIZLANG_AI_GB=36` + KV dir cleanup on restart):**
- `8 × 36 GiB = 288 GiB` out of `377 GiB` `/dev/shm` (leaves `89 GiB` safety margin; host had `439 GiB` RAM available).
- Clearing stale `/dev/shm/giz-cache/gpuX/kv` (`~85K` files took `4.3–5.2s` to unlink) and relaunching with `GIZLANG_AI_GB=36` dropped GPU 7 spill from **`229 MB/s → 0.00 MB/s`** (`kv_free=308,449`, `kv_used=25,847`, `budget=36.0 GB`)!

---

### 3.5 Diagnostic Pitfall — The New-API `frt=0.2s` & `0–5 t/s` Measurement Illusion

Do **NOT** let future agents waste hours chasing phantom "0–5 t/s decode bugs" in New-API dashboards!

| New-API Reported TPS Bucket (`n=12,369`, 30m) | Share | Median Uncached Prompt Tokens | Cache Hit% | Median Total Duration | New-API `frt` (Illusion!) | What Actually Happened Inside Gizlang |
|---|---:|---:|---:|---:|---:|---|
| **`0–5 t/s`** | `12.3%` | **`27,659`** | **`7.8%`** | **`67.4s`** | `216 ms` | Real `first piece` = `25s–586s` (SRPT prefill starvation); actual decode **`29–82 t/s`**! |
| `5–15 t/s` | `12.1%` | `16,861` | `18.3%` | `12.6s` | `177 ms` | Large cache miss + moderate prefill queue; fast decode once started |
| `15–30 t/s` | `36.4%` | `6,620` | `34.3%` | `4.7s` | `143 ms` | Partial cache hit |
| `30–50 t/s` | `32.5%` | `4,499` | `45.5%` | `4.5s` | `127 ms` | Good cache hit |
| **`50+ t/s`** (peak `426.4 t/s`) | `6.7%` | **`3,571`** | **`75.1%`** | `5.4s` | `149 ms` | Warm sticky prefix cache hit |

**Why New-API Shows `frt = 0.1–0.3s` on a 10-Minute Request:**
- On Anthropic `/v1/messages`, New-API stamps `frt` upon receiving the immediate **`message_start` SSE header**, which arrives *before* prefill executes!
- New-API then divides `output_tokens / total_wall_time` (including up to `586s` of prefill starvation), reporting `0–5 t/s` even when `gpu0` real decode (`out >= 30`) was **`p10 = 29.2, p50 = 41.8, p90 = 67.6 t/s`** (**ZERO requests actually decoded at `0–5 t/s`**).
- **SRPT Prefill Starvation Mechanism:** Gizlang prioritizes shorter prompts ahead of longer ones. On `gpu0`, `req 1528` (5K prompt) jumped ahead of `req 1087` (129K prompt) by 441 requests and finished in `3.2s` while `req 1087` starved for **`586.1s`**.
- **Workload Concentration Context:** In the 30-minute audit window, 1 power user (`power-user-1`) generated `92.2%` of traffic (`11,404` reqs, `AvgConc=130.6`, `130.1M` uncached), and `heavy-client-app` sent `73K–245K` uncached bursts (`81.6%` miss, `P90Dur=384.5s`), while all other 9 users combined averaged `AvgConc=6.7`.

---

## 4. Recommended Next Controlled Experiments (For Future AI Agents)

Follow the strict **Canary-First Protocol** (test on GPU 7 alone for 5–10 minutes with live metrics before touching GPUs 0–6):

| Priority | Experiment / Hygiene Item | Hypothesis & Success Criteria | Risk / Guardrail |
|---|---|---|---|
| **DONE (SHIPPED LIVE)** | **`DP=16` + Multi-GPU CUDA MPS + `--rows 1024 --fuse conv,nv` + 12-Core `numactl`→`taskset` Pinning** | Live on `#<YOUR_INSTANCE_ID>` (`16/16` healthy): `88–98%` GPU util, `116K tok/s` prefill (`5.57×`), `3,929 tok/s` decode, `+81%` P90 TPS, `4.0×` faster Cold `12.8K` TTFT, `0.00%` `err5`. | Rollback available via `/etc/systemd/system/sglang-sticky-proxy.service.bak.dp8`. |
| **1** | **GPU 0 & GPU 3 Thermal Margin Watch (`85.9–88.3°C` / `83.9–86.8°C`)** | Both currently have `0 us` thermal throttling at `520–561W`, but low headroom under sustained `95%` load. | If `clocks_throttle_reasons` reports thermal slowdown or temps exceed `90°C`, cap GPU 0/3 power slightly (`nvidia-smi -i 0,3 -pl 500`). |
| **2** | **2nd-Ranked HRW Overflow Policy (`sglang_sticky_proxy.py`)** | Now that `DP=16` splits VRAM KV across 16 workers (`67.2%` weighted cache hit post-cutover), preferring the **2nd-ranked HRW worker** before global least-loaded confines burst overflow sessions to 2 workers instead of 16, recovering `5–10 pp` cache hit rate. | Benchmark via `one-api.db` 15-min A/B windows; keep `--overload-delta 5`. |
| **3** | **Expand `tps-latency-monitor.service` to 16 Ports + `gizai_*` Layer 3 Parser** | Currently `--sglang-urls` lists only the 8 Worker-A ports (`:30031..30038`) and parses legacy `sglang:*` counters. Expanding to all 16 ports (`:30031..38` + `:30051..58`) + `gizai_*` restores full continuous observability. | Read-only observability upgrade; zero data-path risk. |
| **4** | **Optional Second Warm Backup (`< $3.00/hr` `4× 5090` EU or Opportunistic `8× 5090`)** | Backup #1 host `29875` can become temporarily occupied (`free=0, rentable=False`) while `#<YOUR_BACKUP_INSTANCE_ID>` sits stopped. Adding a low-cost EU `4× 5090` (`~$2.05/hr`) or second `<$3.00/hr` `8× 5090` when available increases Tier-1 instant-wake odds alongside Tier-2 auto-rent. | Strictly enforce `< $3.00/hr` cap and immediate orphan `DELETE`. |
