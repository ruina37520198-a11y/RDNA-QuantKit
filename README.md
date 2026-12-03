# RDNA-QuantKit (`v2.17.0`)

> Native **AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2** HIP LLM inference engine (`rdna9070.exe`), **native PrismML 1.58-bit `PTQ1_0` Ternary-Bonsai 2.5 27B + embedded `Q4_0` MTP3 + 65K FR-Spec** (**`85.1 tok/s` K=1 / `172.5 tok/s` MTP3 / `2,073 tok/s` pp512** on RX 9070), **native RDNA 4 HIP DFlash block-diffusion speculative decoding** (up to **`2.83×` / `302–446 tok/s`** lossless in CLI & OpenAI Server), **pure-CPU native AVX-512 VNNI / AVX2 embedding engine (`rdna_embed_cpu.exe`)**, zero-calibration local quantizer (`rdna_fast_quant.py`), and resident OpenAI-compatible server (`rdna_server.py`) with `llguidance` constrained tool calling, `--cpu-embd` zero-copy Host-RAM embedding offload, 8-slot CoW prefix caching, and customizable decoding-time phrase banning & on-the-fly TTS vocal tag redirection.
>
> **繁體中文簡介**：專為 AMD RDNA GPU（RX 9070 等 Windows ROCm HIP 環境）與現代 x86-64 CPU 打造的自研推論引擎、純 CPU 原生 AVX-512 VNNI / AVX2 向量引擎、免校準快速量化器與 OpenAI 相容常駐伺服器；`v2.17.0` 新增**原生 PrismML `PTQ1_0` 三值 1.58-bit（Ternary-Bonsai 2.5 27B）極限壓榨後端**（單屏障 FWHT-1024、融合 GDN Norm+Perm+FWHT、0-ULP `PTQ1_0` / `Q4_0` 內嵌 MTP3 + 65K FR-Spec、D1 融合 INT8 WMMA `N_MAT=2/3` 與確定性 `SPLIT_K=2` 預填充，RX 9070 實測 `K=1 85.1 t/s`、`MTP3 172.5 t/s`、`pp512 2,073 t/s`、僅占 `~6.1 GiB` VRAM），並完整承襲 `v2.16.0` 原生 DFlash、CoW 分頁 KV 快取（B12）、增量 N-gram 索引（B6）與 `_CachedLLMatcher`（B13）。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Prebuilt Engine Release (GitHub Releases)** | [`RDNA-QuantKit v2.17.0`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.17.0) | Self-contained Windows x64 `rdna9070.exe` (13-arch fat binary, `7,904` kernels, `0` spills) + **all 7 matched AMD ROCm 7 runtime DLLs** + native CPU **`rdna_embed_cpu.exe`** + server & DFlash scripts + `SHA256SUMS.txt` |
| **Pre-Quantized Model Weights (Hugging Face)** | [`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) | Three RDNA-GGUF v3 tiers: **`Q4_M`** (`5.243 GiB`), **`Q5_M-E8`** (`6.312 GiB`), **`Q6-E8`** (`6.769 GiB`) + `phrase_rules.example.json` + `SHA256SUMS.txt` |
| **Source Code & Docs (GitHub)** | [`ruina37520198-a11y/RDNA-QuantKit`](https://github.com/ruina37520198-a11y/RDNA-QuantKit) | Full HIP/C++20 LLM + `PTQ1_0` Bonsai + DFlash engine (`rdna9070_engine/`), pure-CPU AVX-512 VNNI / AVX2 embedding engine (`cpu_embed_engine/`), Python OpenAI server, local quantizer, DFlash packer/trainer, unit & E2E suites |

---

## What's New in `v2.17.0` / 版本亮點

1. **Native PrismML 1.58-bit `PTQ1_0` (Ternary-Bonsai 2.5 27B) + Embedded `Q4_0` MTP3 Backend (`rdna_ptq1.cuh`)**:
   - **Zero-conversion direct GGUF execution**: runs PrismML `Ternary-Bonsai-2.5-27B-*PTQ1_0-mtp.gguf` directly with automatic detection of `prism.hadamard.block_size=1024`, `prism.hadamard.gdn_v_grouped=true`, and embedded `blk.64` (`Q4_0` / `Q8_0`) MTP layer (`--cpu-embd` keeps total GPU delta at `~6.1 GiB`!).
   - **Hardware-limit RDNA 4 kernels (`0` VGPR/SGPR spills across all 7 RDNA gens `gfx1010..gfx1201`)**:
     - Single-barrier LDS **FWHT-1024** + fused **GDN Norm + Permute + FWHT-1024** (`1` kernel launch instead of `3`).
     - Bit-exact (`0`-ULP `K1==K2==K3`) **`PTQ1_0`** and **`Q4_0`** multi-token decode GEMVs (`PTQ1_MULTI_KWARPS=4`, full `hipGraph` capture) + **FR-Spec 65K tile-subset draft LM head** (`+0` extra weight VRAM).
     - **D1 Fused INT8 WMMA Prefill (`<SPLIT_K=1/2, N_MAT=1/2/3>`)**: `float4` (`ds_load_b128`) double-buffered LDS scales, fused multi-matrix `QKV+Gate` (`N_MAT=2`) and `Q+K+V` (`N_MAT=3`), plus deterministic `SPLIT_K=2` on `ffn_down` (`K=17408`) reusing the idle staging slab — hitting **`2,073.0 tok/s` (`246.99 ms`)** on `pp512` (`pp1024`: `2,036.8 tok/s`).
   - **RX 9070 Real-Silicon Highlights (Bonsai 2.5 27B `PTQ1_0` + Embedded `Q4_0` MTP)**:
     - Graphed `K=1` (`tg128`): **`85.07 tok/s`** | `MTP2+FR65K`: **`134.53 tok/s`** (`acc=98.5%`) | **`MTP3+FR65K`**: **`172.50 tok/s`** (`d1=93.5%, d2_cond=93.0%`) | Full-vocab `MTP3`: **`161.1 tok/s`** | `pp512`: **`2,073.0 tok/s`** (`PP_VERIFY` PASS at `N=24/128/556`, `mean_diff=0.013–0.050`).
   - **Full OpenAI Server Feature Parity**: `zh-TW`/`en` SSE streaming, embedded `MTP3 + 65K FR-Spec`, 8-slot CoW prefix cache, `T=0.6` Leviathan stochastic verification, `llguidance` JSON Schema & tool calling, `phrase_rules` ban & redirect, and `--cpu-embd`.
2. **Carried Forward from `v2.16.0` (Native DFlash & Algorithmic Speedups)**:
   - Full native `RDNA-DFLASH` GGUF v3 sidecar support (`rdna_dflash.cuh`, `D_CMD_DFLASH_DRAFT=19`, `D_CMD_DFLASH_VERIFY=20`, `D_CMD_INFO` `caps & 16`) with shared target `embed_tokens` + `lm_head`, 8-layer target hidden capture, 6-layer mixed sliding-causal/bidirectional Draft Transformer, `O(1)`-croppable FP16 Draft KV, and bit-exact GDN + FA rollback.
   - **New `32M × 16N` 4-Wave Split-K INT8 WMMA GEMM & SwiGLU kernels (`rdna_wmma_i8.cuh`)**: private 1 KB LDS per wave (`0` `__syncthreads()` in K-loop), `4×` more CTAs saturating all 56 CUs on RX 9070, `4×` fewer WMMAs for `N ≤ 16`, cutting verify latency from `20.3 ms → 11.6 ms` (`1.74×` step speedup, `0` VGPR/SGPR spills across all 7 RDNA generations).
   - **Confidence-Gated Adaptive-K + Automatic Graphed `K=1` Circuit Breaker (`--dflash-auto-k1`)**: when rolling acceptance drops below breakeven (`df_streak >= 6`, EMA `τ < 1.50` — e.g. high-entropy casual Traditional Chinese chat), seamlessly switches to Graphed `K=1` (`~102–110 tok/s`) while capturing target hidden states inside the `hipGraph` for zero-recompute Draft KV sync.
   - **Full OpenAI Server Integration (`rdna_server.py` + `start_rdna_server.ps1 -DFlash`)**: supports exact greedy (`T=0`), lossless point-mass rejection sampling for `T>0` with live penalties, `llguidance` constrained `json_schema` & native tool calling (with per-position grammar bitmasks and `matcher.rollback`), per-page CoW Draft KV snapshots (`df_cow`) for 8-slot prefix caching, and `phrase_rules` compatibility.
   - **Standalone Local DFlash Packer & ZH-TW Distillation Kit**: [`pack_dflash_rdna.py`](pack_dflash_rdna.py) (zero-`transformers` safetensors → `RDNA-Q4A` GGUF, native BF16 writer) and [`train_dflash_zhtw.py`](train_dflash_zhtw.py) (uses `rdna9070.exe --dflash-dump-seq` at `3,513 tok/s` + `< 7 GB VRAM` packed multi-anchor LoRA distillation on RX 9070).
2. **Engine & Server Algorithmic Speedups (B1–B3, B6, B12)**:
   - **Per-Page Copy-on-Write (CoW) Prefix Cache (`rdna_cow_kv.cuh`)**: shares immutable 16-token KV pages across all 8 Host-RAM prefix slots and skips redundant D2H/H2D transfers on cache hits (`~50–84%` page copies eliminated across multi-turn E2E workloads).
   - **Incremental Rollback-Safe N-gram Index (`B6`)**: maintains O(1) truncatable trigram state across turns/rollbacks for zero-VRAM No-MTP `K=3` speculation.
   - **Sampler Fast-Paths (`B1`–`B3`)**: expected `O(|P|+|Q|)` open-addressing residual lookup, `nth_element` partial top-k selection, and zero-overhead host compaction telemetry.
3. **Carried Forward from `v2.15.0`**:
   - `--cpu-embd` zero-copy Host-RAM `token_embd` offload (`-546` to `-985 MiB` VRAM, `0` bit diffs, `0%` decode loss) + `Q5_M-E8` / `Q6-E8` tiers.
   - Pure-CPU native Zen 5 AVX-512 VNNI / AVX2 `Qwen3-Embedding` engine (`cpu_embed_engine/`, `0 MiB` GPU VRAM, concurrent OpenAI `/v1/embeddings`).

---

## Core Features / 核心特色

- **Native RDNA HIP Engine (`rdna9070.exe` v2.17.0)**:
  - 10 custom 256w SoA **RDNA-GGUF v3** quantization formats (`150..159`, including `g=32` Pareto formats `Q6I`, `Q5A`, `Q4A`, `Q3A`, plus `Q8I`, `Q3G_PERM`, `S4_8B`) **plus native PrismML 1.58-bit `PTQ1_0` + embedded `Q4_0`/`Q8_0` MTP** (Ternary-Bonsai 2.5 27B).
  - RDNA 4 fused INT8 / FP8 WMMA prefill (incl. `PTQ1_0` D1 `<SPLIT_K=1/2, N_MAT=1/2/3>`), 3-kernel Chunkwise WY GDN prefill, 0-ULP unified K1/K2/K3 split-KV FlashAttention.
  - **Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF** speculation, optional native **DFlash** block-diffusion sidecar, and lossless Leviathan **MTP3 + FR-Spec** for models with external or embedded MTP.
  - **8-Slot Multi-Locale Host-RAM Full Prefix Cache** (CoW per-page snapshots of GDN + FA KV + MTP/DFlash KV into Host RAM with `+0.00 MiB` extra GPU VRAM).
  - **`--cpu-embd`** zero-copy Host-RAM `token_embd` mapping (`D_CMD_INFO` `caps & 8`) and full-vocab logit readback (`D_CMD_GET_LOGITS = 18`).
- **Resident OpenAI Server (`rdna_server.py` v2.17.0)**:
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/embeddings/prefixes`, `/v1/models`, `/health`, and live `/v1/phrase-rules`.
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
- **AMD ROCm Runtime DLLs**: **Already bundled** in GitHub Release `v2.17.0` across two standard Windows ZIPs — `RDNA-QuantKit-v2.17.0-Windows-x64.zip` (`rdna9070.exe` + `rdna_embed_cpu.exe` + 6 core ROCm DLLs) and `RDNA-QuantKit-v2.17.0-ROCm7-Comgr-DLL.zip` (`amd_comgr.dll`, auto-downloaded by `.\quickstart.ps1`, or extract both ZIPs into the same folder for offline use). Zero external ROCm SDK installation required!

### Option A — One-Click Quickstart (Recommended / 推薦一鍵啟動)

1. Download and extract [`RDNA-QuantKit-v2.17.0-Windows-x64.zip`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.17.0) *(or `git clone https://github.com/ruina37520198-a11y/RDNA-QuantKit.git`)*.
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

- **Automated Verification (`v2.17.0`)**: `32/32` server unit/property tests (incl. B6 incremental N-gram, B13 matcher cache, `maxLength=200/500` ban & `GrammarMatcherError` isolation) + `87/87` HIP kernel `--unit-test` (all 10 RDNA-GGUF v3 formats + `PTQ1_0` / `Q4_0` / `N137_gemm` / `N137_sk2` / `Fused N16 WMMA`) + `0` VGPR/SGPR spills across all **`7,904`** kernel instantiations (13 RDNA archs, audited across all 7 generations `gfx1010..gfx1201`) + `check_engine_health.py` ALL PASS + 9B DFlash `32/32` exact parity + Bonsai 27B `PP_VERIFY` (`N=24/128/556`) & live OpenAI E2E PASS.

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
- **Model Weights**: Hosted separately on Hugging Face ([`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M)) preserving the upstream Apache-2.0 license.
