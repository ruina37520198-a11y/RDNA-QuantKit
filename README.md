# RDNA-QuantKit (`v2.14.6`)

> Native **AMD RDNA 4 / RDNA 3.5 / RDNA 3 / RDNA 2** HIP LLM inference engine (`rdna9070.exe`), zero-calibration local quantizer (`rdna_fast_quant.py`), and resident OpenAI-compatible server (`rdna_server.py`) with `llguidance` constrained tool calling, 8-slot zero-VRAM Host-RAM prefix caching, and customizable decoding-time phrase banning & on-the-fly TTS vocal tag redirection.
>
> **繁體中文簡介**：專為 AMD RDNA GPU（RX 9070 等 Windows ROCm HIP 環境）打造的自研推論引擎、免校準快速量化器與 OpenAI 相容常駐伺服器；支援原生工具呼叫文法約束、8 槽零顯存 Host-RAM 前綴快取，以及可自訂解碼期禁詞（`ban`）與擬聲詞即時轉 TTS 語音標籤（`replace`）。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Prebuilt Engine Release (GitHub Releases)** | [`RDNA-QuantKit v2.14.6`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.14.6) | Self-contained Windows x64 `rdna9070.exe` (13-arch fat binary, `0` spills) + **all 7 matched AMD ROCm 7 runtime DLLs** + server scripts + `SHA256SUMS.txt` |
| **Pre-Quantized Model Weights (Hugging Face)** | [`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) | `Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf` (`5.243 GiB`, `g=32` `Q4A`/`Q6I` mixed precision) + example `phrase_rules.example.json` |
| **Source Code & Docs (GitHub)** | [`ruina37520198-a11y/RDNA-QuantKit`](https://github.com/ruina37520198-a11y/RDNA-QuantKit) | Full HIP/C++20 engine source (`rdna9070_engine/`), Python OpenAI server, local quantizer, unit & E2E test suites |

---

## Key Features / 核心特色

- **Native RDNA HIP Engine (`rdna9070.exe` v2.13.1)**:
  - 10 custom 256w SoA **RDNA-GGUF v3** quantization formats (`150..159`, including `g=32` Pareto formats `Q6I`, `Q5A`, `Q4A`, `Q3A`, plus `Q8I`, `Q3G_PERM`, `S4_8B`).
  - RDNA 4 fused INT8 / FP8 WMMA prefill, 3-kernel Chunkwise WY GDN prefill, 0-ULP unified K1/K2/K3 split-KV FlashAttention.
  - **Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF** speculation (and optional lossless Leviathan **MTP3 + FR-Spec** for models with MTP sidecars).
  - **8-Slot Multi-Locale Host-RAM Full Prefix Cache** (snapshots GDN + FA KV + MTP KV into Host RAM with `+0.00 MiB` extra GPU VRAM).
- **Resident OpenAI Server (`rdna_server.py` v2.14.6)**:
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, and live `/v1/phrase-rules`.
  - Real-time SSE streaming with UTF-8 multi-byte safety, `<think>` reasoning split, and native Qwen3.5/3.8 `<tool_call>` XML parsing into OpenAI `delta.tool_calls` (zero XML leak).
  - **`llguidance` Constrained Grammar**: `json_schema`, `json_object`, `gbnf`, `lark`, `regex`, native tool calling (`auto` / `required` / `named` / `none`), JSON whitespace-loop guard, and numeric `minimum`/`maximum` enforcement.
  - **Customizable Decoding-Time `phrase_rules` (Zero Recompile)**:
    - `ban`: `llguidance` native boolean regex complement (`& ~(...)`) supporting plain text, top-level XML params, and **nested JSON array/object fields** (e.g. `segments[].reply`, `replacements[].segment.reply`) with `0` prefill overhead.
    - `replace`: On-the-fly phrase-to-TTS-tag redirection (e.g. `哈哈哈 → [laughs]`, `嘆了口氣 → [sighs]`) with split-UTF-8-safe prefix holdback, Host-RAM KV+GDN rollback (`0x7FFF0001`, isolated from prefix-cache slots `0..7`), JSON string escaping, and single-step anti-echo masking.
    - 3 live configuration methods: mtime auto-hot-reloaded JSON file (`-PhraseRules`), live `GET/PUT /v1/phrase-rules`, or per-request `"phrase_rules"` override.
- **Zero-Calibration Local Quantizer (`rdna_fast_quant.py`)**:
  - Streams Hugging Face `.safetensors` directly into RDNA-GGUF v3 with official `q8`, `q6`, `q5_m`, `q4_m` (recommended), `q4_s`, `q3_m`, `q3_s`, `q2_m` presets (`~86s` for 9B on RX 9070).

---

## 30-Second Quickstart (Windows x64) / 快速上手

### Prerequisites / 事前需求
- **GPU**: AMD Radeon RX 9070 (`gfx1201`) real-silicon verified. The prebuilt 13-arch fat binary also compiles with `0` VGPR/SGPR spills for RDNA 4 (`gfx1200`, `gfx1201`), RDNA 3.5 (`gfx1150–1152`), RDNA 3 (`gfx1100–1103`), and RDNA 2 (`gfx1030–1035`) *(non-`gfx1201` targets are ISA-audited only, not hardware-tested)*.
- **Python**: Python `3.10+` (`python` on `PATH`).
- **AMD ROCm Runtime DLLs**: **Already bundled** in the GitHub Release (`v2.14.6`) across two standard Windows ZIPs — `RDNA-QuantKit-v2.14.6-Windows-x64.zip` (`rdna9070.exe` + `amdhip64_7.dll`, `rocblas.dll`, `libhipblaslt.dll`, `rocm_kpack.dll`, `libtensilelite-host.dll`, `origami.dll`) and `RDNA-QuantKit-v2.14.6-ROCm7-Comgr-DLL.zip` (`amd_comgr.dll`, auto-downloaded by `.\quickstart.ps1`, or extract both ZIPs into the same folder for offline use). Zero external ROCm SDK installation required — only standard AMD Adrenalin GPU driver needed! *(If building from source without the Release ZIPs, pass `-RocmBin <dir>` or set `$env:RDNA_ROCM_BIN`.)*

### Option A — One-Click Quickstart (Recommended / 推薦一鍵啟動)

1. Download and extract [`RDNA-QuantKit-v2.14.6-Windows-x64.zip`](https://github.com/ruina37520198-a11y/RDNA-QuantKit/releases/tag/v2.14.6) *(or `git clone https://github.com/ruina37520198-a11y/RDNA-QuantKit.git`)*.
2. Open PowerShell in the extracted folder and run:

```powershell
# Auto-creates server_venv, installs requirements.txt, auto-fetches matched amd_comgr.dll + Ornith-1.5-9B Q4_M (~5.24 GiB) from Hugging Face, and starts http://127.0.0.1:8090
.\quickstart.ps1

# Optional: enable customizable phrase ban & TTS tag redirection (hot-reloaded on file edit!)
Copy-Item .\phrase_rules.example.json .\phrase_rules.json
.\quickstart.ps1 -PhraseRules .\phrase_rules.json

# Optional: specify ROCm runtime DLL folder if not already on PATH
.\quickstart.ps1 -RocmBin "C:\Path\To\ROCm\bin"
```

### Option B — Manual Launch (Already Downloaded Weight / 手動啟動)

Download [`Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M) from Hugging Face, then run:

```powershell
python -m venv server_venv
.\server_venv\Scripts\pip install -r requirements.txt

.\start_rdna_server.ps1 `
  -Model ".\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf" `
  -Port 8090 -MaxCtx 16384 `
  -PhraseRules ".\phrase_rules.example.json" `
  -NoMtp
```

---

## Using the OpenAI API & Custom Phrase Rules / 使用範例

### Standard Chat Completion (`curl` / OpenAI Python SDK)

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ornith-1.5-9B-uncensored-RDNA-Q4_M",
    "messages": [{"role": "user", "content": "用繁體中文簡短打個招呼！"}],
    "max_tokens": 128,
    "temperature": 0.6
  }'
```

### Live Phrase Rules Hot-Update (`PUT /v1/phrase-rules`)

Edit `phrase_rules.json` (auto-reloads on next request via file `mtime`) **or** update live via REST API without restarting:

```powershell
# Inspect active rules
Invoke-RestMethod http://127.0.0.1:8090/v1/phrase-rules

# Hot-update rules (add "save": true to persist back to your -PhraseRules JSON file)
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

## Real-Silicon Benchmarks (AMD Radeon RX 9070 16 GB, Windows x64)

Measured with `Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf` (`5.243 GiB`, `kv=q8_0`, No-MTP K=3 N-gram + Direct-FF):

| Metric | Result |
|---|---|
| **VRAM Footprint (`max_ctx=8192`)** | `~6.0–6.2 GiB` total GPU delta (`5,346 MiB` weights) |
| **Prefill Throughput** | `3,000–4,755 tok/s` (WMMA INT8 fused prefill) |
| **Warm Prefix Cache (8-slot Host-RAM)** | `19–45 ms` prefill on `2,625`-token system prompt (`96.9%` hit) |
| **Decode Speed (Chat / Tool Calling)** | `101–118 tok/s` chat, `153–260 tok/s` structured tool calling with Direct-FF |
| **20-Prompt BF16 Reference KLD** | `mean=0.632` / `median=0.254` / `tool=0.846` (`-35.2%` vs legacy `Q4I-Q8MH`) |
| **Independent 58-Task Tool Calling Audit** | **`55/58` (`0` format/validation rejections; Baseline `27/27`, Scenarios `28/31`)** |
| **Automated Verification** | `28/28` unit/property tests + `17/17` live GPU E2E + `73/73` kernel `--unit-test` |

---

## Local Quantization & Build from Source / 自訂量化與從原始碼編譯

### Quantize Any Qwen3.5 / Qwen3.8 Hugging Face Model Locally
```powershell
python rdna_fast_quant.py `
  --hf-dir "path\to\hf_safetensors_dir" `
  --out "models_9b\my-model-RDNA-Q4_M.gguf" `
  --preset q4_m --device auto
```
Available presets: `q8`, `q6`, `q5_m`, `q4_m` *(recommended)*, `q4_s`, `q3_m`, `q3_s`, `q2_m`.

### Build `rdna9070.exe` from Source (Windows ROCm LLVM/HIP)
```powershell
# Single arch (fast dev build for RX 9070)
.\rdna9070_engine\build.ps1 -RocmSdk "C:\Path\To\ROCmSDK" -Arch gfx1201 -OutExe rdna9070.exe

# Official 13-arch fat binary (RDNA 2 / 3 / 3.5 / 4)
.\rdna9070_engine\build.ps1 -RocmSdk "C:\Path\To\ROCmSDK" -Arch all -OutExe rdna9070.exe
```

### Run Verification Suites
```powershell
.\server_venv\Scripts\python.exe test_rdna_server_unit.py
.\server_venv\Scripts\python.exe test_rdna_server.py --model .\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf --mtp= --port 18094
python check_engine_health.py --model .\models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf
```

---

## License / 授權

- **Engine, Server & Quantizer**: Apache License 2.0 (see [`LICENSE`](LICENSE)).
- **Model Weights**: Hosted separately on Hugging Face ([`Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M`](https://huggingface.co/Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M)) preserving the upstream Apache-2.0 license.
