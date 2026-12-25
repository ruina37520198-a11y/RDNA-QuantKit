# RDNA-QuantKit (`v2.20.0`)

> Native **AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2** HIP LLM inference engine (`rdna9070.exe`), **RDNA 4 WMMA GQA FlashDecoding (`K=1/2/3`, `GQA=2/4/6`, `0`-ULP bit-exact)**, **Fused 2-Way / 3-Way QKV & SwiGLU across all 10 RDNA-GGUF v3 formats (`150..159`) + MiniCPM5 `K=3`**, **Logit-Free short delta HIP Graphs + Burst RPC (`D_CMD_BURST_DECODE` / `D_CMD_BURST_MTP3`)**, **DFlash WMMA FA-2 (`N=512`) + MiniCPM5 Ping-Pong Hybrid CPU/GPU Prefill**, **zero-memcpy `CowHostPagePool` async DMA**, **hardened PASTA System Prompt Attention Steering (`min_q_pos` + causal prefix cache filtering)**, **bounded `asyncio.Semaphore` backpressure + daemon crash auto-restart**, **native PrismML 1.58-bit `PTQ1_0` Ternary-Bonsai 2.5 27B + embedded `Q4_0` MTP3 + 65K FR-Spec**, **pure-CPU native AVX-512 VNNI / AVX2 embedding engine (`rdna_embed_cpu.exe`)**, zero-calibration local quantizer (`rdna_fast_quant.py`), and resident OpenAI-compatible server (`rdna_server.py`) with `llguidance` constrained tool calling, `--device auto` discrete-GPU selection, `--cpu-embd` zero-copy Host-RAM embedding offload, 8-slot CoW prefix caching, and customizable decoding-time phrase banning & on-the-fly TTS vocal tag redirection.
>
> **繁體中文簡介**：專為 AMD RDNA GPU（RX 9070 等 Windows ROCm HIP 環境）與現代 x86-64 CPU 打造的自研推論引擎、純 CPU 原生 AVX-512 VNNI / AVX2 向量引擎、免校準快速量化器與 OpenAI 相容常駐伺服器；`v2.20.0` 進一步導入 **RDNA 4 WMMA GQA FlashDecoding**、**全 10 種格式（`150..159`）與 MiniCPM5 `K=3` 融合 2W/3W QKV + SwiGLU**、**免 Logit 短增量 HIP Graph 與批次 Burst RPC（`D_CMD_BURST_DECODE`/`MTP3`）**、**DFlash WMMA FA-2（`N=512`）與 MiniCPM5 Ping-Pong 混合 Prefill**、**`CowHostPagePool` 非同步固定頁池 DMA**、**PASTA `min_q_pos` 邊界與因果前綴快取過濾**，以及**`asyncio.Semaphore` 背壓排隊與守護進程崩潰自動重啟**（13 架構 `10,829` 個核心實例、`0` VGPR/SGPR 溢出），同時完整承襲 `v2.19.0` 統一 INT8 WMMA FlashAttention／PASTA 注意力強化、`v2.18.x` MiniCPM5 MoE／自動選獨顯、`v2.17.0` `PTQ1_0` Bonsai 27B、`v2.16.0` 原生 DFlash 與 `v2.15.0` `--cpu-embd`／純 CPU Embedding 引擎。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Prebuilt Engine Release (GitHub Releases)** | [`RDNA-QuantKit v2.20.0 (Latest)`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/latest) | Self-contained Windows x64 `rdna9070.exe` (13-arch fat binary, `10,829` kernels, `0` spills) + **all 7 matched AMD ROCm 7 runtime DLLs** + native CPU **`rdna_embed_cpu.exe`** + server & DFlash scripts + `SHA256SUMS.txt` |
| **Pre-Quantized 9B Weights (Hugging Face)** | [`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) | Three RDNA-GGUF v3 tiers: **`Q4_M`** (`5.243 GiB`), **`Q5_M-E8`** (`6.312 GiB`), **`Q6-E8`** (`6.769 GiB`) + `phrase_rules.example.json` + `SHA256SUMS.txt` |
| **Pre-Quantized 27B Weights (Hugging Face)** | [`Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA`](https://huggingface.co/Roland2531/Huihui-Qwen3.8-27B-abliterated-RDNA) | Calibrated 27B RDNA-GGUF v3 champions: **`Q3G-PERM`** (`9.88 GiB`), **`S4-8b`** (`7.05 GiB`) + shared **`MTP-Q4I`** (`208.9 MiB`) sidecar |
| **Source Code & Docs (GitHub)** | [`ruina37520198-a11y/RDNA-QuantKit`](https://github.com/ruina37520198-a11y/RDNA-QuantKit) | Full HIP/C++20 LLM + MiniCPM5 MoE + `PTQ1_0` Bonsai + DFlash engine (`rdna9070_engine/`), pure-CPU AVX-512 VNNI / AVX2 embedding engine (`cpu_embed_engine/`), Python OpenAI server, local quantizer, DFlash packer/trainer, unit & E2E suites |

---

## What's New in `v2.20.0` / 版本亮點

1. **RDNA 4 WMMA GQA FlashDecoding (`rdna_kernels.cuh`, `rdna_mtp_k3.cuh`, `rdna9070.hip`)**:
   - Native RDNA 4 (`gfx12xx`) INT8 `Q·Kᵀ` + FP16 `P·V` WMMA Split-KV FlashDecoding (`fa_decode_splitkv_wmma_rdna4_multi_kernel`) across `K=1/2/3`, all 3 KV formats (`q8_0`, `rdna2`, `rdna2_k4`), and `GQA=2/4/6`, with dynamic `*d_pos0` early-exit, PASTA `min_q_pos` gating, 100% HIP-Graph safety, and `0`-ULP `K1==K2==K3` bit identity.
2. **Fused 2-Way / 3-Way QKV + SwiGLU Across All 10 Formats (`150..159`) + MiniCPM5 `K=3` (`rdna_kernels.cuh`, `rdna_mtp_k2.cuh`, `rdna_mtp_k3.cuh`, `rdna_minicpm5.cuh`, `rdna9070.hip`)**:
   - Single-activation-read fused 2W/3W QKV (and QKV+Gate) projections and fused `(Gate, Up) + SwiGLU` decode kernels covering all 10 RDNA-GGUF v3 formats (`150..159`), plus single-weight-read MiniCPM5 `K=3` fused dense Layer-0 `(Gate, Up) + SwiGLU -> Q8Blk128` and `Q4_K`/`Q6_K` `K=3` verification (`0`-ULP bit identity).
3. **Logit-Free Short Delta HIP Graphs & Burst RPC (`rdna_daemon.cuh`, `rdna9070.hip`, `rdna_server.py`)**:
   - Dedicated logit-free `K=1` (`graph_nologit_exec`) and `K=3` (`graph_k3_nologit_exec`) HIP Graphs eliminate redundant 248K `output_head` projections on intermediate tokens during short delta prefills.
   - New batched binary RPC commands **`D_CMD_BURST_DECODE = 22`** (`caps & 512`) and **`D_CMD_BURST_MTP3 = 23`** (`caps & 1024`) execute up to `--burst-steps` (default `4`, max `8`) unconstrained decode / MTP3 steps per pipe round-trip, cutting Python↔C++ IPC latency.
4. **DFlash WMMA FA-2 `N=512` & MiniCPM5 Ping-Pong Hybrid Prefill (`rdna_dflash.cuh`, `rdna_minicpm5.cuh`, `rdna_moe_cpu.cuh`, `rdna_prefill.cuh`)**:
   - DFlash context projection chunking (`FC_CHUNK = 512`, `<= 64 MiB` WDDM-safe slabs) paired with strict OOB bounds guards and RDNA 4 WMMA FA-2 prefill (`N=512`), plus DFlash draft-cancel CoW safety.
   - MiniCPM5 hybrid CPU+GPU prefill upgraded with dual ping-pong pinned mapped Host-RAM buffers (`pp_slot_busy[2]`) that overlap asynchronous AVX-512/AVX2 CPU MoE execution with GPU shared + routed WMMA kernels, plus atomic mailbox error propagation and safe reset on faults.
5. **Zero-Memcpy `CowHostPagePool` Async DMA (`rdna_cow_kv.cuh`, `rdna_daemon.cuh`, `rdna_mtp_k2.cuh`, `rdna_dflash.cuh`, `test_cow_ckpt_cpu.cpp`)**:
   - Fixed Host-RAM page pools (`fa_pool`, `mtp_pool`, `df_pool`, `gdn_pool`, `lasth_pool`) backed by WDDM-safe `<= 32 MiB` pinned slabs (with transparent pageable fallback & OOM slot preservation) perform zero-memcpy direct async DMA on a dedicated non-blocking `dma_stream` with zero-race compute/restore/drop barriers.
6. **Hardened PASTA `min_q_pos` & Causal Prefix Cache Filtering (`rdna_kernels.cuh`, `rdna_prefill.cuh`, `rdna_mtp_k3.cuh`, `rdna_daemon.cuh`, `rdna_server.py`)**:
   - Extended 16-byte/span `D_CMD_SET_ATTN_FOCUS` v2 wire format (`caps & 256`, `<3if`: `start, end, min_q_pos, boost_ln`, backward-compatible with legacy 12B v2.19.0 daemons) enforces `q_pos >= max(span.end, span.min_q_pos)` so System Prompt ChatML footer tokens inside `[end, min_q_pos)` are never contaminated.
   - Causal prefix cache tagging filters only spans active at or before the checkpoint boundary, restoring multi-turn prefix slot hits across varying boost settings.
7. **Server Backpressure & Resilience (`rdna_server.py`)**:
   - Bounded `asyncio.Semaphore` request queuing (`--max-queued-requests`, default `16`; `--queue-timeout`, default `30.0s`) returns HTTP `503` + `Retry-After` before request prep on overload, with leak-free SSE disconnect and cancellation permit accounting.
   - Automatic rate-limited daemon crash recovery (`ensure_alive_or_restart`, up to `3` respawns per `60s` window) cleanly clears stale prefix/focus state and guards against hung child handshakes.
8. **13-Arch Zero-Spill Fat Binary**:
   - **`10,829`** kernel instantiations compiled across all **13 RDNA architectures** (`gfx1030..gfx1201`) with **`0` VGPR / `0` SGPR spills**.
9. **Carried Forward from `v2.19.0` / `v2.18.x` / `v2.17.0` / `v2.16.0` / `v2.15.0`**:
   - Unified RDNA 4 INT8 WMMA FlashAttention prefill & fused Split-KV Reduce+FWHT decode (`6,038.8 tok/s` pp512 on 9B `Q4_M`), Universal System Prompt PASTA Attention Steering (`+0.00 MiB` VRAM, live `GET/PUT /v1/attention-focus`), `--device auto` discrete-GPU selection, `LLMatcher.deep_copy()` template cache, Win32 Job Object orphan guard, native MiniCPM5-15B-A2.5B MoE (`Q4_K`/`Q6_K`) + dynamic hot-expert cache, native PrismML 1.58-bit `PTQ1_0` Ternary-Bonsai 2.5 27B + embedded `Q4_0` MTP3 + 65K FR-Spec, native RDNA 4 HIP DFlash sidecar, `--cpu-embd`, and pure-CPU native AVX-512 VNNI / AVX2 `Qwen3-Embedding` engine (`0 MiB` GPU VRAM).

---

## Core Features / 核心特色

- **Native RDNA HIP Engine (`rdna9070.exe` v2.20.0)**:
  - 10 custom 256w SoA **RDNA-GGUF v3** quantization formats (`150..159`, including `g=32` Pareto formats `Q6I`, `Q5A`, `Q4A`, `Q3A`, plus `Q8I`, `Q3G_PERM`, `S4_8B`), **native MiniCPM5-15B-A2.5B MoE (`Q4_K`/`Q6_K` + hybrid ping-pong CPU/GPU prefill & dynamic expert cache)**, and **native PrismML 1.58-bit `PTQ1_0` + embedded `Q4_0`/`Q8_0` MTP** (Ternary-Bonsai 2.5 27B).
  - RDNA 4 WMMA GQA FlashDecoding (`K=1/2/3`, `GQA=2/4/6`), fused 2W/3W QKV + SwiGLU decode across all 10 formats, fused INT8 / FP8 WMMA prefill (incl. `PTQ1_0` D1 `<SPLIT_K=1/2, N_MAT=1/2/3>` and grouped MoE INT8 WMMA), 3-kernel Chunkwise WY GDN prefill, logit-free short delta HIP Graphs, and batched Burst RPC (`D_CMD_BURST_DECODE` / `D_CMD_BURST_MTP3`).
  - **Auto-dGPU Selection (`--device auto`)**: skips incompatible/2-CU iGPUs (`gfx1036`) without manual `HIP_VISIBLE_DEVICES`, with `--strict-device` and fail-fast diagnostics.
  - **Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF** speculation, optional native **DFlash** block-diffusion sidecar, and lossless Leviathan **MTP3 + FR-Spec** for models with external or embedded MTP.
  - **8-Slot Multi-Locale Host-RAM Full Prefix Cache** (`CowHostPagePool` zero-memcpy async DMA per-page snapshots of GDN + FA KV + MTP/DFlash KV into Host RAM with `+0.00 MiB` extra GPU VRAM).
  - **`--cpu-embd`** zero-copy Host-RAM `token_embd` mapping (`D_CMD_INFO` `caps & 8`) and full-vocab logit readback (`D_CMD_GET_LOGITS = 18`).
- **Resident OpenAI Server (`rdna_server.py` v2.20.0)**:
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/embeddings/prefixes`, `/v1/models`, `/health`, `/v1/rdna-proof` (optional `RDNA_API_KEY` HMAC mutual auth), live `/v1/attention-focus`, and live `/v1/phrase-rules`.
  - Bounded `asyncio.Semaphore` request queue backpressure (`--max-queued-requests`, `--queue-timeout`), Burst RPC decoding (`--burst-steps`), and rate-limited automatic daemon crash recovery.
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
- **AMD ROCm Runtime DLLs**: **Already bundled** in GitHub Release `v2.20.0` across two standard Windows ZIPs — `RDNA-QuantKit-v2.20.0-Windows-x64.zip` (`rdna9070.exe` + `rdna_embed_cpu.exe` + 6 core ROCm DLLs) and `RDNA-QuantKit-v2.20.0-ROCm7-Comgr-DLL.zip` (`amd_comgr.dll`, auto-downloaded by `.\quickstart.ps1`, or extract both ZIPs into the same folder for offline use). Zero external ROCm SDK installation required!

### Option A — One-Click Quickstart (Recommended / 推薦一鍵啟動)

1. Download and extract [`RDNA-QuantKit-v2.20.0-Windows-x64.zip`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/latest) *(or `git clone https://github.com/ruina37520198-a11y/RDNA-QuantKit.git`)*.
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

### 0a. Native PrismML 1.58-bit `PTQ1_0` (`v2.17.0+`, Ternary-Bonsai 2.5 27B + Embedded `Q4_0` MTP, `--cpu-embd`, `~6.1 GiB` GPU VRAM)

| Mode | Speed | Acceptance / Parity | Notes |
|---|---:|---|---|
| **Graphed `K=1` (`tg128`)** | **`85.07 tok/s`** | `0` ULP `K1==K2==K3` | `5,395 MiB` GPU weights + `265 MiB` Host-RAM embd |
| **Embedded `MTP2 + FR65K`** | **`134.53 tok/s`** | `acc=98.5%` | Bit-exact lossless verification |
| **Embedded `MTP3 + FR65K`** | **`172.50 tok/s`** | `d1=93.5%`, `d2_cond=93.0%` | Full-vocab `MTP3`: `161.1 tok/s` |
| **Fused INT8 WMMA Prefill (`pp512`)** | **`2,073.0 tok/s`** | `PP_VERIFY` PASS (`N=24/128/556`) | `246.99 ms`, `N_MAT=2/3` + deterministic `SPLIT_K=2` on `ffn_down` |
| **Fused INT8 WMMA Prefill (`pp1024`)** | **`2,036.8 tok/s`** | `mean_diff=0.013–0.050` | `0` VGPR/SGPR spills across all 7 RDNA generations |

### 0b. Native RDNA 4 HIP DFlash (`v2.16.0+`, Ornith-1.5-9B `Q4_M` + `RDNA-Q4A` Sidecar, `+0.91–1.19 GiB` VRAM)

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
  - **`Q4_M`**: **`55 / 54 / 55`** clean (`95.5–106 tok/s`, fastest daily driver; prefill `6,038.8 tok/s` pp512, warm prefix cache `19–45 ms`, Direct-FF structured tool calls `153–260 tok/s`).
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

- **Automated Verification (`v2.20.0`)**: `61/61` server unit/property tests (`test_rdna_server_unit.py`, incl. 9 `TestV220FixesAndOptimizations` tests covering PASTA `min_q_pos`, causal prefix focus tags, bounded `asyncio.Semaphore` backpressure & leak-free SSE/cancel permits, daemon auto-restart & hung-handshake kill, and `D_CMD_BURST_DECODE`/`D_CMD_BURST_MTP3` RPCs + 10 `TestAttentionFocusSteering` tests + deliverable path-hygiene guard) + full HIP kernel `--unit-test` (incl. `I1` RDNA 4 WMMA FlashDecoding `K=1/2/3`, `GQA=2/4/6`, `pos=0..1024`, PASTA `min_q_pos` & HIP-Graph replay + `I2` Fused 2W/3W QKV + SwiGLU across all 10 formats `150..159` + MiniCPM5 `Q4_K`/`Q6_K` `K=3` `0`-ULP parity + `H1a/H1b/H1c` + `G1` + `F1–F4` + `M1–M6`) + `test_cow_ckpt_cpu.cpp` (`CowHostPagePool` slab reuse, 2,500 pooled oracle ops, DFlash draft-cancel, `>32 MiB` pageable fallback & OOM rollback) + **`0` VGPR / `0` SGPR spills across all `10,829` kernel instantiations** across 13 RDNA architectures (`gfx1030..gfx1201`).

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
.\rdna9070_engine\build.ps1 -RocmSdk "path\to\ROCmSDK" -Arch gfx1201 -OutExe rdna9070.exe

# GPU Engine — official 13-arch fat binary (RDNA 2 / 3 / 3.5 / 4)
# (Also supports env vars: RDNA_ROCM_DEVEL / ROCM_SDK_DEVEL / ROCM_PATH, or split RDNA_ROCM_CORE + RDNA_ROCM_LIBS)
.\rdna9070_engine\build.ps1 -RocmSdk "path\to\ROCmSDK" -Arch all -OutExe rdna9070.exe

# Pure-CPU Embedding Engine — portable x86-64 (runtime AVX-512 VNNI + AVX2 dispatch)
.\cpu_embed_engine\build_cpu_embed.ps1 -Clang "path\to\clang++.exe"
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
