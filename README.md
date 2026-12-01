# RDNA-QuantKit (`v2.15.0`)

> Native **AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2** HIP LLM inference engine (`rdna9070.exe`), **pure-CPU native AVX-512 VNNI / AVX2 embedding engine (`rdna_embed_cpu.exe`)**, zero-calibration local quantizer (`rdna_fast_quant.py`), and resident OpenAI-compatible server (`rdna_server.py`) with `llguidance` constrained tool calling, `--cpu-embd` zero-copy Host-RAM embedding offload, 8-slot zero-VRAM prefix caching, and customizable decoding-time phrase banning & on-the-fly TTS vocal tag redirection.
>
> **繁體中文簡介**：專為 AMD RDNA GPU（RX 9070 等 Windows ROCm HIP 環境）與現代 x86-64 CPU 打造的自研推論引擎、純 CPU 原生 AVX-512 VNNI / AVX2 向量引擎、免校準快速量化器與 OpenAI 相容常駐伺服器；`v2.15.0` 新增 `--cpu-embd` 零拷貝 Host-RAM 嵌入卸載（釋放 `546–985 MiB` GPU 顯存、零降速、逐位元一致）、更高精度 `Q5_M-E8` / `Q6-E8` 權重支援，以及零顯存並發 OpenAI `POST /v1/embeddings` 端點。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Prebuilt Engine Release (GitHub Releases)** | [`RDNA-QuantKit v2.15.0`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.15.0) | Self-contained Windows x64 `rdna9070.exe` (13-arch fat binary, `0` spills) + **all 7 matched AMD ROCm 7 runtime DLLs** + native CPU **`rdna_embed_cpu.exe`** + server scripts + `SHA256SUMS.txt` |
| **Pre-Quantized Model Weights (Hugging Face)** | [`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) | Three RDNA-GGUF v3 tiers: **`Q4_M`** (`5.243 GiB`), **`Q5_M-E8`** (`6.312 GiB`), **`Q6-E8`** (`6.769 GiB`) + `phrase_rules.example.json` + `SHA256SUMS.txt` |
| **Source Code & Docs (GitHub)** | [`ruina37520198-a11y/RDNA-QuantKit`](https://github.com/ruina37520198-a11y/RDNA-QuantKit) | Full HIP/C++20 LLM engine (`rdna9070_engine/`), pure-CPU AVX-512 VNNI / AVX2 embedding engine (`cpu_embed_engine/`), Python OpenAI server, local quantizer, unit & E2E suites |

---

## What's New in `v2.15.0` / 版本亮點

1. **Zero-Copy Host-RAM `token_embd` Offload (`--cpu-embd`)**:
   - Maps `token_embd` into pinned, zero-copy `hipHostMallocMapped` Host RAM (`0` bit diffs across all `248,320` logits, `0%` decode slowdown because only `~16 KB/token` is read over PCIe).
   - Frees **`545.6 MiB`** GPU VRAM on `Q4_M` and **`985.2 MiB`** GPU VRAM on lossless-embedding `Q5_M-E8` / `Q6-E8` — letting **`Q6-E8`** fit comfortably inside `~6.76 GiB` GPU VRAM while cutting 20-prompt Mean KLD by **`-51.2%`** (Median KLD **`-82.9%`**, Top-5 **`20/20`**) vs `Q4_M`.
2. **Pure-CPU Native Zen 5 AVX-512 VNNI / AVX2 `Qwen3-Embedding` Engine (`cpu_embed_engine/`)**:
   - Standalone `114 KB` portable x86-64 binary (`rdna_embed_cpu.exe`, runtime AVX-512 VNNI + AVX2 dispatch, zero GPU VRAM, zero ONNX Runtime dependency) + zero-dependency ONNX-to-`.remb` packer (`pack_qwen3_embed_cpu.py`) + thread-safe Python wrapper (`cpu_embed_engine.py`).
   - Built-in **read-only instruction-prefix KV cache** (up to 32 reusable prompt slots), **varlen zero-padding packed batching**, and **per-token dynamic quantization** (improving FP32 activation fidelity from `0.8581` under ONNX Runtime's per-sequence quant to `0.9868`).
   - On Ryzen 7 9800X3D: **`6–29 ms`** mmap cold load (vs `546 ms` ORT), **`8.86 ms`** single-query latency with Prefix-KV (`2.06×`), **`6.31 ms/item`** on `batch=32` (`2.89×`), and **zero stall** running concurrently while RX 9070 streams LLM tokens at `98.6 tok/s`.
3. **Unified OpenAI `/v1/embeddings` & `/v1/embeddings/prefixes` in `rdna_server.py` (`v2.15.0`)**:
   - Pass `-EmbedModel path\to\Qwen3-Embedding-0.6B-INT8.remb` (and optional `-EmbedTokenizer`) to serve both GPU LLM (`/v1/chat/completions`) and pure-CPU embeddings (`/v1/embeddings`) concurrently from one server with zero GPU lock contention.

---

## Core Features / 核心特色

- **Native RDNA HIP Engine (`rdna9070.exe` v2.15.0)**:
  - 10 custom 256w SoA **RDNA-GGUF v3** quantization formats (`150..159`, including `g=32` Pareto formats `Q6I`, `Q5A`, `Q4A`, `Q3A`, plus `Q8I`, `Q3G_PERM`, `S4_8B`).
  - RDNA 4 fused INT8 / FP8 WMMA prefill, 3-kernel Chunkwise WY GDN prefill, 0-ULP unified K1/K2/K3 split-KV FlashAttention.
  - **Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF** speculation (and optional lossless Leviathan **MTP3 + FR-Spec** for models with MTP sidecars).
  - **8-Slot Multi-Locale Host-RAM Full Prefix Cache** (snapshots GDN + FA KV + MTP KV into Host RAM with `+0.00 MiB` extra GPU VRAM).
  - **`--cpu-embd`** zero-copy Host-RAM `token_embd` mapping (`D_CMD_INFO` `caps & 8`) and full-vocab logit readback (`D_CMD_GET_LOGITS = 18`).
- **Resident OpenAI Server (`rdna_server.py` v2.15.0)**:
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
- **AMD ROCm Runtime DLLs**: **Already bundled** in GitHub Release `v2.15.0` across two standard Windows ZIPs — `RDNA-QuantKit-v2.15.0-Windows-x64.zip` (`rdna9070.exe` + `rdna_embed_cpu.exe` + 6 core ROCm DLLs) and `RDNA-QuantKit-v2.15.0-ROCm7-Comgr-DLL.zip` (`amd_comgr.dll`, auto-downloaded by `.\quickstart.ps1`, or extract both ZIPs into the same folder for offline use). Zero external ROCm SDK installation required!

### Option A — One-Click Quickstart (Recommended / 推薦一鍵啟動)

1. Download and extract [`RDNA-QuantKit-v2.15.0-Windows-x64.zip`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.15.0) *(or `git clone https://github.com/ruina37520198-a11y/RDNA-QuantKit.git`)*.
2. Open PowerShell in the extracted folder and choose your precision tier:

```powershell
# Default: Ornith-1.5-9B Q4_M (~5.24 GiB, fastest 106+ tok/s)
.\quickstart.ps1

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

- **Automated Verification**: `30/30` server unit/property tests (including `maxLength=200/500` ban regression & `GrammarMatcherError` isolation) + `73/73` HIP kernel `--unit-test` + `0` VGPR/SGPR spills across all `6,526` kernel instantiations (13 RDNA archs) + live concurrent GPU/CPU HTTP E2E PASS.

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
