# RDNA-QuantKit (`v2.18.2`)

> Native **AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2** HIP LLM inference engine (`rdna9070.exe`), **native MiniCPM5-15B-A2.5B MoE + Hybrid Concurrent CPU+GPU MoE & Dynamic Expert Cache**, **native PrismML 1.58-bit `PTQ1_0` Ternary-Bonsai 2.5 27B + embedded `Q4_0` MTP3 + 65K FR-Spec** (**`85.1 tok/s` K=1 / `172.5 tok/s` MTP3 / `2,073 tok/s` pp512** on RX 9070), **native RDNA 4 HIP DFlash block-diffusion speculative decoding** (up to **`2.83×` / `302–446 tok/s`** lossless in CLI & OpenAI Server), **pure-CPU native AVX-512 VNNI / AVX2 embedding engine (`rdna_embed_cpu.exe`)**, zero-calibration local quantizer (`rdna_fast_quant.py`), and resident OpenAI-compatible server (`rdna_server.py`) with `llguidance` constrained tool calling, `--device auto` discrete-GPU auto-selection, `--cpu-embd` zero-copy Host-RAM embedding offload, 8-slot coalesced-pinned CoW prefix caching, and customizable decoding-time phrase banning & on-the-fly TTS vocal tag redirection.
>
> **繁體中文簡介**：專為 AMD RDNA GPU（RX 9070 等 Windows ROCm HIP 環境）與現代 x86-64 CPU 打造的自研推論引擎、純 CPU 原生 AVX-512 VNNI / AVX2 向量引擎、免校準快速量化器與 OpenAI 相容常駐伺服器；`v2.18.0–v2.18.2` 新增**原生 MiniCPM5-15B-A2.5B MoE + CPU/GPU 並行動態專家快取**、**批次固定記憶體 CoW KV DMA（將多輪快取與伺服器額外開銷自 `453–534 ms` 降至 `4–60 ms`、最高減幅 `53.5×`）**、**自動避開 2-CU 內顯選取獨顯（`--device auto`，免手動設定 `HIP_VISIBLE_DEVICES`）**、可選 HMAC 雙向認證（`RDNA_API_KEY`／`/v1/rdna-proof`）與 Win32 Job Object 孤兒行程防護，並完整承襲 `v2.17.0` PrismML `PTQ1_0` Bonsai 27B、`v2.16.0` 原生 DFlash 與 `v2.15.0` `--cpu-embd` / 純 CPU Embedding 引擎。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Prebuilt Engine Release (GitHub Releases)** | [`RDNA-QuantKit v2.18.2 (Latest)`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/latest) | Self-contained Windows x64 `rdna9070.exe` (13-arch fat binary, `9,438` kernels, `0` spills) + **all 7 matched AMD ROCm 7 runtime DLLs** + native CPU **`rdna_embed_cpu.exe`** + server & DFlash scripts + `SHA256SUMS.txt` |
| **Pre-Quantized 9B Weights (Hugging Face)** | [`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) | Three RDNA-GGUF v3 tiers: **`Q4_M`** (`5.243 GiB`), **`Q5_M-E8`** (`6.312 GiB`), **`Q6-E8`** (`6.769 GiB`) + `phrase_rules.example.json` + `SHA256SUMS.txt` |
| **Pre-Quantized 27B Weights (Hugging Face)** | [`Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA`](https://huggingface.co/Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA) | Calibrated 27B RDNA-GGUF v3 champions: **`Q3G-PERM`** (`9.88 GiB`), **`S4-8b`** (`7.05 GiB`) + shared **`MTP-Q4I`** (`208.9 MiB`) sidecar |
| **Source Code & Docs (GitHub)** | [`ruina37520198-a11y/RDNA-QuantKit`](https://github.com/ruina37520198-a11y/RDNA-QuantKit) | Full HIP/C++20 LLM + MiniCPM5 MoE + `PTQ1_0` Bonsai + DFlash engine (`rdna9070_engine/`), pure-CPU AVX-512 VNNI / AVX2 embedding engine (`cpu_embed_engine/`), Python OpenAI server, local quantizer, DFlash packer/trainer, unit & E2E suites |

---

## What's New in `v2.18.2` (`v2.18.0` – `v2.18.2`) / 版本亮點

1. **Auto-dGPU Selection & Fail-Fast iGPU Guard (`v2.18.2`, `rdna_isa.cuh`, `rdna9070.hip`, `rdna_server.py`)**:
   - **Zero-config discrete GPU selection (`--device auto`, default)**: probes every visible HIP device via `hipFuncGetAttributes` on `rdna_probe_noop_kernel` to verify compiled binary compatibility and compute capability, automatically selecting the strongest executable discrete AMD RDNA GPU even when `HIP_VISIBLE_DEVICES` is unset and a Ryzen 2-CU `gfx1036` iGPU sits at device `0`.
   - **Legacy `--device 0` auto-promotion + `--strict-device` override**: automatically promotes legacy `--device 0` off an incompatible/2-CU iGPU onto the discrete RDNA GPU while preserving pure-APU single-GPU machines (e.g. Strix Halo `gfx1151`), and honors `--strict-device` when explicit pinning is required.
   - **Structured Fail-Fast Diagnostics**: if explicitly pinned to an unsupported iGPU (e.g. `HIP_VISIBLE_DEVICES=0` on `gfx1036`), exits immediately with a clear privacy-safe `[RDNA-GPU]` error instead of silently crashing mid-allocation.
2. **Coalesced Pinned CoW KV DMA + Server Fast-Paths (`v2.18.1`, `rdna_cow_kv.cuh`, `rdna_daemon.cuh`, `rdna_server.py`)**:
   - **Coalesced Pinned CoW Runs (`save_snapshot_runs` / `restore_snapshot_runs`)**: batches contiguous CoW KV pages through a lazy `<= 16 MiB` pinned staging buffer (`h_cow_pin`) across GDN, FlashAttention, MTP, and DFlash states, verified by a 2,500-op randomized CPU oracle ([`test_cow_ckpt_cpu.cpp`](rdna9070_engine/test_cow_ckpt_cpu.cpp)).
   - **`LLMatcher.deep_copy()` Template Cache & Single-Pass `_sys_tok_cache`**: reuses pre-instantiated grammar matchers and caches tokenized system prefixes (16-slot LRU) inside `_encode_prompt_with_cuts`.
   - **Real-Silicon Impact (RX 9070)**: drops per-request CoW + server extra overhead from **`453–534 ms → 4–60 ms`** (up to **`53.5×` reduction**), cutting MiniCPM5 cold TTFT from **`1.42 s → 0.78–1.13 s`** (faster than `llama.cpp` ROCm `1.25 s`) with **`0/177` MiniCPM5 diffs** and **`0/59` Ornith 9B diffs**.
   - **Production Server Enhancements**: optional `RDNA_API_KEY` + `/v1/rdna-proof` HMAC mutual authentication, `hist_prefix_len` exact chat-history cut tracking, `cache_class="auxiliary"` prefix-slot pool isolation, and `strict_ban_bounds`.
3. **Native MiniCPM5-15B-A2.5B MoE + Hybrid Concurrent CPU+GPU MoE (`v2.18.0`, `rdna_minicpm5.cuh`, `rdna_moe_cpu.cuh`)**:
   - **Zero-conversion direct GGML `Q4_K` + `Q6_K` Wave32 SoA**: natively executes `general.architecture="minicpm5_moe"` (Layer 0 dense + Layers 1–27 MoE with 160 routed experts top-16 + 1 shared expert, gated 16:1 GQA `head_dim=128`, NEOX split-half RoPE, fused 17-expert Gate+Up+SwiGLU, deterministic 17-expert Down+Residual with `0` `atomicAdd`, and GPU counting-sort grouped MoE INT8 WMMA prefill).
   - **Hybrid Concurrent CPU+GPU MoE & Dynamic Expert Cache (`--moe-cpu-experts`, `--moe-cpu-threads`, `--moe-cache 0|1`)**: splits routed experts between GPU VRAM and Host-RAM CPU workers (runtime-dispatched AVX-512 VNNI / AVX2+FMA) over a coherent pinned mailbox (`0` per-layer `hipStreamSynchronize`, `100%` static `hipGraph` safe), with dynamic hot-expert GPU caching.
   - **Win32 Job Object Orphan-Process Guard**: binds daemon child processes to a `KILL_ON_JOB_CLOSE` job object so GPU memory is always released cleanly if the server process exits unexpectedly.
4. **Carried Forward from `v2.17.0` — Native PrismML 1.58-bit `PTQ1_0` (Ternary-Bonsai 2.5 27B) + Embedded `Q4_0` MTP3 (`rdna_ptq1.cuh`)**:
   - **Zero-conversion direct GGUF execution**: runs PrismML `Ternary-Bonsai-2.5-27B-*PTQ1_0-mtp.gguf` directly with automatic detection of `prism.hadamard.block_size=1024`, `prism.hadamard.gdn_v_grouped=true`, and embedded `blk.64` (`Q4_0` / `Q8_0`) MTP layer (`--cpu-embd` keeps total GPU delta at `~6.1 GiB`!).
   - **Hardware-limit RDNA 4 kernels**: single-barrier LDS FWHT-1024 + fused GDN Norm+Perm+FWHT-1024, 0-ULP `PTQ1_0`/`Q4_0` multi-token decode GEMVs + 65K FR-Spec draft LM head, and D1 fused INT8 WMMA prefill (`<SPLIT_K=1/2, N_MAT=1/2/3>`) hitting **`85.07 tok/s` K=1 / `172.50 tok/s` MTP3+FR65K / `2,073.0 tok/s` pp512** on RX 9070.
5. **Carried Forward from `v2.16.0` & `v2.15.0`**:
   - Native RDNA 4 HIP **DFlash** block-diffusion sidecar (`rdna_dflash.cuh`, `32M × 16N` 4-Wave Split-K INT8 WMMA, confidence-gated Adaptive-K + `--dflash-auto-k1` circuit breaker, [`pack_dflash_rdna.py`](pack_dflash_rdna.py), [`train_dflash_zhtw.py`](train_dflash_zhtw.py)).
   - Per-Page CoW Prefix Cache (`rdna_cow_kv.cuh`), Incremental Rollback-Safe N-gram Index (`B6`), Sampler Fast-Paths (`B1`–`B3`), `--cpu-embd` zero-copy Host-RAM `token_embd` offload, and pure-CPU native AVX-512 VNNI / AVX2 `Qwen3-Embedding` engine (`cpu_embed_engine/`, `0 MiB` GPU VRAM).

---

## Core Features / 核心特色

- **Native RDNA HIP Engine (`rdna9070.exe` v2.18.2)**:
  - 10 custom 256w SoA **RDNA-GGUF v3** quantization formats (`150..159`, including `g=32` Pareto formats `Q6I`, `Q5A`, `Q4A`, `Q3A`, plus `Q8I`, `Q3G_PERM`, `S4_8B`), **native MiniCPM5-15B-A2.5B MoE (`Q4_K`/`Q6_K` + hybrid CPU/GPU dynamic expert cache)**, and **native PrismML 1.58-bit `PTQ1_0` + embedded `Q4_0`/`Q8_0` MTP** (Ternary-Bonsai 2.5 27B).
  - RDNA 4 fused INT8 / FP8 WMMA prefill (incl. `PTQ1_0` D1 `<SPLIT_K=1/2, N_MAT=1/2/3>` and grouped MoE INT8 WMMA), 3-kernel Chunkwise WY GDN prefill, 0-ULP unified K1/K2/K3 split-KV FlashAttention.
  - **Auto-dGPU Selection (`--device auto`)**: skips incompatible/2-CU iGPUs (`gfx1036`) without manual `HIP_VISIBLE_DEVICES`, with `--strict-device` and fail-fast diagnostics.
  - **Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF** speculation, optional native **DFlash** block-diffusion sidecar, and lossless Leviathan **MTP3 + FR-Spec** for models with external or embedded MTP.
  - **8-Slot Multi-Locale Host-RAM Full Prefix Cache** (coalesced-pinned CoW per-page snapshots of GDN + FA KV + MTP/DFlash KV into Host RAM with `+0.00 MiB` extra GPU VRAM).
  - **`--cpu-embd`** zero-copy Host-RAM `token_embd` mapping (`D_CMD_INFO` `caps & 8`) and full-vocab logit readback (`D_CMD_GET_LOGITS = 18`).
- **Resident OpenAI Server (`rdna_server.py` v2.18.2)**:
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/embeddings/prefixes`, `/v1/models`, `/health`, `/v1/rdna-proof` (optional `RDNA_API_KEY` HMAC mutual auth), and live `/v1/phrase-rules`.
  - Real-time SSE streaming with UTF-8 multi-byte safety, `<think>` reasoning split, and native Qwen3.5/3.8 `<tool_call>` XML parsing into OpenAI `delta.tool_calls` (zero XML leak).
  - **`llguidance` Constrained Grammar**: `json_schema`, `json_object`, `gbnf`, `lark`, `regex`, native tool calling (`auto` / `required` / `named` / `none`), JSON whitespace-loop guard, and numeric `minimum`/`maximum` enforcement.
  - **Customizable Decoding-Time `phrase_rules` (Zero Recompile)**:
    - `ban`: `llguidance` native boolean regex complement (`& ~(...)`) supporting plain text, top-level XML params, and **nested JSON array/object fields** (e.g. `segments[].reply`, `replacements[].segment.reply`) with `0` prefill overhead.
    - `replace`: On-the-fly phrase-to-TTS-tag redirection (e.g. `哈哈哈 → [laughs]`, `嘆了口氣 → [sighs]`) with split-UTF-8-safe prefix holdback, Host-RAM KV+GDN rollback (`0x7FFF0001`, isolated from prefix-cache slots `0..7`), JSON string escaping, and single-step anti-echo masking.
    - 3 live configuration methods: mtime auto-hot-reloaded JSON file (`-PhraseRules`), live `GET/PUT /v1/phrase-rules`, or per-request `"phrase_rules"` override.
- **Zero-Calibration Local Quantizer (`rdna_fast_quant.py`)**:
  - Streams Hugging Face `.safetensors` directly into RDNA-GGUF v3 with official `q8`, `q6`, `q5_m`, `q4_m`, `q4_s`, `q3_m`, `q3_s`, `q2_m` presets plus `--embd-fmt rdna_q8i` (`~86s` for 9B on RX 9070).

---

## 30-Second Quickstart (Windows x64) / 快速上手

### Prerequisites / 事前需求
- **GPU**: AMD Radeon RX 9070 (`gfx1201`) real-silicon verified. The prebuilt 13-arch fat binary also compiles with `0` VGPR/SGPR spills for RDNA 4 (`gfx1200`, `gfx1201`), RDNA 3.5 (`gfx1150–1152`), RDNA 3 (`gfx1100–1103`), and RDNA 2 (`gfx1030–1035`) *(non-`gfx1201` targets are ISA-audited only, not hardware-tested)*.
- **CPU (for optional `/v1/embeddings`)**: Any x86-64 CPU with AVX2 (with automatic fast path for AVX-512 VNNI such as AMD Zen 4 / Zen 5).
- **Python**: Python `3.10+` (`python` on `PATH`).
- **AMD ROCm Runtime DLLs**: **Already bundled** in GitHub Release `v2.18.2` across two standard Windows ZIPs — `RDNA-QuantKit-v2.18.2-Windows-x64.zip` (`rdna9070.exe` + `rdna_embed_cpu.exe` + 6 core ROCm DLLs) and `RDNA-QuantKit-v2.18.2-ROCm7-Comgr-DLL.zip` (`amd_comgr.dll`, auto-downloaded by `.\quickstart.ps1`, or extract both ZIPs into the same folder for offline use). Zero external ROCm SDK installation required!

### Option A — One-Click Quickstart (Recommended / 推薦一鍵啟動)

1. Download and extract [`RDNA-QuantKit-v2.18.2-Windows-x64.zip`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/latest) *(or `git clone https://github.com/ruina37520198-a11y/RDNA-QuantKit.git`)*.
2. Open PowerShell in the extracted folder and choose your precision tier:

```powershell
# Default: Ornith-1.5-9B Q4_M (~5.24 GiB, fastest 106+ tok/s)
.\quickstart.ps1

# Optional: enable Native RDNA 4 DFlash sidecar acceleration (up to 300+ tok/s lossless!)
.\quickstart.ps1 -DFlash ".\dflash_models\Ornith-1.5-9B-DFlash-RDNA-Q4A.gguf"

# Higher quality + Host-RAM token_embd (--cpu-embd auto-enabled):
.\quickstart.ps1 -Quant Q5_M-E8     # 6.31 GiB file, ~6.29 GiB GPU VRAM, -29% Mean KLD
.\quickstart.ps1 -Quant Q6-E8       # 6.77 GiB file, ~6.76 GiB GPU VRAM, -51% Mean KLD (20/20 Top-5)

# Optional: enable hot-reloaded phrase ban & TTS tag redirection
Copy-Item .\phrase_rules.example.json .\phrase_rules.json
.\quickstart.ps1 -Quant Q6-E8 -PhraseRules .\phrase_rules.json

# Optional: also enable pure-CPU Qwen3-Embedding-0.6B (/v1/embeddings, 0 MiB GPU VRAM; default 6 threads reserves 2 cores for GPU HIP)
.\quickstart.ps1 -Quant Q6-E8 -EmbedModel ".\models_embed\Qwen3-Embedding-0.6B-INT8.remb" -EmbedThreads 6
```

### Option B — Manual Launch (Already Downloaded Weights / 手動啟動)

```powershell
python -m venv server_venv
.\server_venv\Scripts\pip install -r requirements.txt

.\start_rdna_server.ps1 `
  -Model ".\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q6-E8.gguf" `
  -Port 8090 -MaxCtx 16384 -CpuEmbd -NoMtp `
  -PhraseRules ".\phrase_rules.example.json" `
  -EmbedModel ".\models_embed\Qwen3-Embedding-0.6B-INT8.remb" `
  -EmbedThreads 6

# Or run PrismML Ternary-Bonsai 2.5 27B PTQ1_0 directly (embedded Q4_0 MTP3 + 65K FR-Spec auto-detected!)
.\start_rdna_server.ps1 `
  -Model ".\models_bonsai\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf" `
  -Port 8090 -MaxCtx 16384 -CpuEmbd -MtpK 3 -FrSpec 1

# Or run MiniCPM5-15B-A2.5B MoE directly (optional hybrid CPU+GPU offload with dynamic hot-expert cache)
.\start_rdna_server.ps1 `
  -Model ".\models_minicpm5\MiniCPM5-15B-A2.5B-Q4_K_M.gguf" `
  -Port 8090 -MaxCtx 16384 -NoMtp -MoeCpuExperts auto
```

---

## Using the OpenAI API, Phrase Rules & CPU Embeddings / 使用範例

### Chat Completions (`POST /v1/chat/completions`)

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ornith-1.5-9B-uncensored-RDNA-Q6-E8",
    "messages": [{"role": "user", "content": "用繁體中文簡短打個招呼！"}],
    "max_tokens": 128,
    "temperature": 0.6
  }'
```

### Pure-CPU Embeddings (`POST /v1/embeddings`, 0 MiB GPU VRAM)

First pack `Qwen3-Embedding-0.6B` ONNX INT8 (`model_int8.onnx`) into `.remb` (takes `~2.6s`, zero `onnx`/`protobuf` pip dependency):

```powershell
python .\cpu_embed_engine\pack_qwen3_embed_cpu.py `
  --onnx "path\to\Qwen3-Embedding-0.6B-ONNX-INT8\model_int8.onnx" `
  --out  ".\models_embed\Qwen3-Embedding-0.6B-INT8.remb"
```

Place `tokenizer.json` (or `tokenizer.data`) beside the `.remb` file, start the server with `-EmbedModel`, and call OpenAI `/v1/embeddings`:

```bash
curl http://127.0.0.1:8090/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-Embedding-0.6B-INT8",
    "input": [
      "Instruct: Retrieve relevant documents for the given query.\nQuery: AMD RDNA 4 HIP inference",
      "Instruct: Retrieve relevant documents for the given query.\nQuery: AVX-512 VNNI CPU embeddings"
    ]
  }'
```

### Live Phrase Rules Hot-Update (`PUT /v1/phrase-rules`)

```powershell
Invoke-RestMethod http://127.0.0.1:8090/v1/phrase-rules

Invoke-RestMethod -Method Put -Uri http://127.0.0.1:8090/v1/phrase-rules `
  -ContentType "application/json" -Body '{
    "enabled": true,
    "fields": ["reply", "spoken_text", "text"],
    "ban": ["[cues"],
    "replace": {"哈哈哈": "[laughs]", "嘆了口氣": "[sighs]", "咳咳咳": "[coughs]"},
    "save": true
  }'
```

---

## Real-Silicon Benchmarks (RX 9070 16 GB + Ryzen 7 9800X3D, Windows x64)

### 0a. Native PrismML 1.58-bit `PTQ1_0` (`v2.17.0`, Ternary-Bonsai 2.5 27B + Embedded `Q4_0` MTP, `--cpu-embd`, `~6.1 GiB` GPU VRAM)

| Mode | Speed | Acceptance / Parity | Notes |
|---|---:|---|---|
| **Graphed `K=1` (`tg128`)** | **`85.07 tok/s`** | `0` ULP `K1==K2==K3` | `5,395 MiB` GPU weights + `265 MiB` Host-RAM embd |
| **Embedded `MTP2 + FR65K`** | **`134.53 tok/s`** | `acc=98.5%` | Bit-exact lossless verification |
| **Embedded `MTP3 + FR65K`** | **`172.50 tok/s`** | `d1=93.5%`, `d2_cond=93.0%` | Full-vocab `MTP3`: `161.1 tok/s` |
| **Fused INT8 WMMA Prefill (`pp512`)** | **`2,073.0 tok/s`** | `PP_VERIFY` PASS (`N=24/128/556`) | `246.99 ms`, `N_MAT=2/3` + deterministic `SPLIT_K=2` on `ffn_down` |
| **Fused INT8 WMMA Prefill (`pp1024`)** | **`2,036.8 tok/s`** | `mean_diff=0.013–0.050` | `0` VGPR/SGPR spills across all 7 RDNA generations |

### 0b. Native RDNA 4 HIP DFlash (`v2.16.0`, Ornith-1.5-9B `Q4_M` + `RDNA-Q4A` Sidecar, `+0.91–1.19 GiB` VRAM)

| Workload (Held-Out Prompts) | Baseline Graphed `K=1` | CLI DFlash `32×16` + Auto-K1 | Live HTTP OpenAI Server (`rdna_server.py`) | Speedup / Notes |
|---|---:|---:|---:|---|
| **`json_tool` / Structured JSON** | `106.8 tok/s` | **`302.0 tok/s`** (`τ=4.60`) | **`238.0 tok/s`** (`json_schema`, `τ=4.0`) | **`2.83×`** (`100%` exact parity) |
| **Native Qwen3.5 Tool Calling** | `~105 tok/s` | — | **`446.5 tok/s`** (`tool_choice=required`) | `llguidance` bitmasks + DFlash |
| **Python Code** | `88.2–104.7 tok/s` | **`205.9 tok/s`** (`τ=3.74`) | **`299.0 tok/s`** (`τ=5.77`) | **`2.3–2.8×`** (`0` false K=1 trips) |
| **Structured Traditional Chinese** (`zh_tw_markdown`) | `107.8 tok/s` | **`166.0 tok/s`** (`τ=2.59`) | **`136.0 tok/s`** (Turn-2 CoW cache `92/122`) | **`1.54×–1.57×`** |
| **Traditional Chinese Chat** (`zh_tw_chat`) | `83.8–106.1 tok/s` | **`110.9–127.2 tok/s`** (`τ=1.95`) | — | **`1.27×–1.32×`** |
| **High-Entropy Casual ZH-TW** (`zh_tw_companion`) | `105.0 tok/s` | **`102.1 tok/s`** (`k1_cb=96`) | **`95.8 tok/s`** (`k1_cb=90`) | Auto-K1 eliminates slowdown (`0.75× → 0.97×`) |

### 1. Ornith-1.5-9B Quantization Tiers & `--cpu-embd` Showdown (vs Lossless `Q8_REF`)

| Variant | File Size | GPU Weights (+Host Embd) | Total GPU Delta (`ctx=8192`) | Raw Decode | 20-Prompt Mean KLD | Median KLD | Tool KLD | Top-5 Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q4_M`** (GPU embd) | `5.243 GiB` | `5,346.1 MiB` (`+0`) | `5,969.9 MiB` | `106.07 tok/s` | `0.3207` | `0.1680` | `0.4308` | `19/20` |
| **`Q4_M`** (`--cpu-embd`) | `5.243 GiB` | `4,800.4 MiB` (`+545.6`) | `5,636.5 MiB` | `106.34 tok/s` | `0.3207` (`0` bit diffs) | `0.1680` | `0.4308` | `19/20` |
| **`Q5_M-E8`** (`--cpu-embd`) | `6.312 GiB` | `5,455.9 MiB` (`+985.2`) | `6,292.4 MiB` | `94.36 tok/s` | **`0.2274` (`-29.1%`)** | **`0.0559` (`-66.7%`)** | **`0.3169` (`-26.4%`)** | `19/20` |
| **`Q6-E8`** (`--cpu-embd`) | `6.769 GiB` | `5,923.9 MiB` (`+985.2`) | `6,760.4 MiB` | `88.30 tok/s` (`98.6` live No-MTP K=3) | **`0.1566` (`-51.2%`)** | **`0.0288` (`-82.9%`)** | `0.3295` | **`20/20`** |

- **Independent 58-Task Tool Calling Audit (3 Seeds: `42 / 7 / 1`)**:
  - **`Q6-E8` (`--cpu-embd`)**: **`55 / 55 / 55`** (`0` format rejections, zero cross-seed variance; `88.1 tok/s` warm decode).
  - **`Q4_M`**: **`55 / 54 / 55`** clean (`95.5–106 tok/s`, fastest daily driver; prefill `3,000–4,755 tok/s`, warm prefix cache `19–45 ms`, Direct-FF structured tool calls `153–260 tok/s`).
  - **`Q5_M-E8` (`--cpu-embd`)**: `52 / 56 / 53` (`91.3–94.4 tok/s`).

### 2. Pure-CPU `rdna_embed_cpu.exe` (`Qwen3-Embedding-0.6B-INT8.remb`, Ryzen 7 9800X3D)

| Metric | ONNX Runtime CPU (`model_int8.onnx`) | `rdna_embed_cpu.exe` (Zen 5 AVX-512 VNNI) | Improvement |
|---|---:|---:|---|
| **GPU VRAM Usage** | `0 MiB` | **`0 MiB`** | Zero GPU contention |
| **Cold Load Time** | `546–1,250 ms` | **`6.3–28.8 ms`** (mmap) | **`19–86×` faster** |
| **Fidelity vs Exact FP32 Activations** | `0.8581` (per-seq quant) | **`0.9868`** (per-token quant) | **`10.7×` lower error** |
| **Independent 20-Query Retrieval Top-1** | `17/20` (`15.2 ms` single) | **`20/20`** (`8.9–9.7 ms` single w/ Prefix-KV) | **Higher accuracy & `1.6–2.1×` faster** |
| **Batch Throughput** | `583 ms` (`batch=32`, `18.2 ms/item`) | **`201.8 ms` (`batch=32`), `803 ms` (`batch=1024`)** | **`2.89×` faster** (`0.00e+00` single-vs-batch diff) |
| **Concurrent w/ RX 9070 LLM (`6` threads, Keep-Alive)** | — | **`9.5 ms` median (`10.7 ms` max) + `0` LLM slowdown** | **Zero GPU/CPU stall** |

> **Migration Note**: Because `rdna_embed_cpu.exe` uses higher-precision per-token dynamic activation quantization (whereas ONNX `model_int8.onnx` uses per-sequence quantization), its embeddings lie closer to exact FP32 but in a distinct vector space (`~0.87` avg cosine vs ONNX; `~0.935` with `--per-seq-compat`). **Re-index existing ONNX vector databases** when switching to `rdna_embed_cpu.exe`.

- **Automated Verification (`v2.18.2`)**: `42/42` server unit/property tests (incl. Auto-dGPU normalization, CoW KV, B6 incremental N-gram, B13 matcher cache, HMAC mutual auth, `strict_ban_bounds`, and zero-hardcoded-path deliverable guard) + `94/94` HIP kernel `--unit-test` (all 10 RDNA-GGUF v3 formats + MiniCPM5 `Q4_K`/`Q6_K`/MoE + `PTQ1_0`/`Q4_0` + Auto-dGPU selector) + `0` VGPR/SGPR spills across all **`9,438`** kernel instantiations (13 RDNA archs, audited `726` kernels × 7 generations `gfx1010..gfx1201`) + `check_engine_health.py` ALL PASS (with `HIP_VISIBLE_DEVICES` unset!) + `v2.18.1` CoW pinned DMA parity (`0/177` MiniCPM5 & `0/59` Ornith 9B diffs, extra overhead `453–534 ms → 4–60 ms`).

---

## Local Quantization & Build from Source / 自訂量化與從原始碼編譯

### Quantize Any Qwen3.5 / Qwen3.8 Hugging Face Model Locally
```powershell
python rdna_fast_quant.py `
  --src "path\to\hf_safetensors_dir" `
  --tokenizer-gguf "path\to\reference_tokenizer.gguf" `
  --out "models_9b\my-model-RDNA-Q6-E8.gguf" `
  --preset q6 --embd-fmt rdna_q8i --device auto
```
Available presets: `q8`, `q6`, `q5_m`, `q4_m`, `q4_s`, `q3_m`, `q3_s`, `q2_m`. Add `--embd-fmt rdna_q8i` when pairing with `--cpu-embd`.

### Build `rdna9070.exe` & `rdna_embed_cpu.exe` from Source
```powershell
# GPU Engine — single arch (fast dev build for RX 9070)
.\rdna9070_engine\build.ps1 -RocmSdk "C:\Path\To\ROCmSDK" -Arch gfx1201 -OutExe rdna9070.exe

# GPU Engine — official 13-arch fat binary (RDNA 2 / 3 / 3.5 / 4)
.\rdna9070_engine\build.ps1 -RocmSdk "C:\Path\To\ROCmSDK" -Arch all -OutExe rdna9070.exe

# Pure-CPU Embedding Engine — portable x86-64 (runtime AVX-512 VNNI + AVX2 dispatch)
.\cpu_embed_engine\build_cpu_embed.ps1 -Clang "C:\Path\To\clang++.exe"
```

### Run Verification Suites
```powershell
.\server_venv\Scripts\python.exe test_rdna_server_unit.py
.\server_venv\Scripts\python.exe test_rdna_server.py --model .\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf --mtp= --port 18094
python check_engine_health.py --model .\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf
```

---

## License / 授權

- **Engine, CPU Embedding Engine, Server & Quantizer**: Apache License 2.0 (see [`LICENSE`](LICENSE)).
- **Model Weights**: Hosted separately on Hugging Face ([`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M), [`Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA`](https://huggingface.co/Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA)) preserving the upstream Apache-2.0 license.
