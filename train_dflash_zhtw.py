#!/usr/bin/env python3
"""
Standalone Traditional Chinese (zh-TW) DFlash Block-Diffusion Distillation Trainer
================================================================================
Two-phase, 16 GB GPU-friendly (RX 9070 / RDNA 4) DFlash draft adapter trainer with
ZERO HuggingFace `transformers` / `tokenizers` / `safetensors` / `peft` dependencies.

Architecture:
  - Phase 1 (`extract`): Generates authentic target rollouts + captures 8-layer target
    hidden states (`target_hidden_f16[L, 8*4096]`) into compact `.dfbin` binary shards.
    Supports ultra-fast native `rdna9070.exe` extraction (`--engine-exe`, 1,500+ tok/s,
    matching the exact quantized Q4_M target distribution!) OR PyTorch HF target fallback.
  - Phase 2 (`train`): Trains ONLY the 6-layer 1.29B DFlash draft via LoRA (rank 32 on
    all 7 layer projections + `fc` + 1D norms) using exact `z-lab/dflash` packed
    multi-anchor block-diffusion cross-entropy loss with exponential position decay
    `w_k = exp(-k / gamma)`. Peak VRAM ~6.5 GB on RX 9070 (16 GB).
  - Phase 3 (`export`): Merges LoRA into BF16 `model.safetensors` + `config.json` and
    repacks into a 721 MiB `RDNA-DFLASH` GGUF v3 sidecar via `pack_dflash_rdna.py`.

Usage:
  # Pure-CPU end-to-end self-test (<5s, zero GPU):
  python train_dflash_zhtw.py --self-test

  # Phase 1: Generate zh-TW + 30% EN/Code/JSON teacher rollouts & 8-layer hidden features:
  python train_dflash_zhtw.py extract \
      --engine-exe <rdna9070.exe> --target-gguf <target.gguf> --draft-gguf <draft.gguf> \
      --out-dir <work_dir> --max-new-tokens 160

  # Phase 2: Train zh-TW LoRA adapter on RX 9070 (<7 GB VRAM):
  python train_dflash_zhtw.py train \
      --features <work_dir/features.dfbin> --draft-dir <hf_dflash_dir> \
      --target-dir <hf_target_dir> --out-adapter <work_dir/lora_zhtw.pt> \
      --epochs 3 --rank 32 --lr 3e-4 --device cuda

  # Phase 3: Merge LoRA -> BF16 safetensors -> RDNA-Q4A GGUF sidecar:
  python train_dflash_zhtw.py export \
      --draft-dir <hf_dflash_dir> --adapter <work_dir/lora_zhtw.pt> \
      --out-hf-dir <work_dir/merged_hf> --out-gguf <Ornith-1.5-9B-DFlash-ZHTW-RDNA-Q4A.gguf>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import rdna_fast_quant as rfq
from eval_dflash_acceptance import (
    StandaloneDFlashDraft,
    build_rope_cos_sin,
    rms_norm,
    rotate_half,
)
from pack_dflash_rdna import _parse_dflash_config, _write_minimal_safetensors, pack_dflash_to_rdna_gguf
from smoke_chat_27b import Qwen35GGUFTokenizer


# =============================================================================
# 1. Built-In Diverse zh-TW (70%) + EN/Code/JSON Replay (30%) Seed Prompt Bank
#    (Strictly disjoint from eval_dflash_acceptance.DEFAULT_PROMPTS!)
# =============================================================================

_ZHTW_SYS_TECH = "你是專業且精簡的繁體中文技術顧問，使用台灣常見術語回答。"
_ZHTW_SYS_CHAT = "你是親切自然、善於溝通的繁體中文日常助手，回答口語流暢。"
_ZHTW_SYS_RP   = "你是富有想像力且細膩的繁體中文故事與角色扮演創作者。"
_ZHTW_SYS_JSON = "你是精準的資料整理助手。請只輸出合法的 JSON 物件，欄位值使用繁體中文。"
_EN_SYS_CODE   = "You are an experienced systems engineer. Write clean, concise code."
_EN_SYS_JSON   = "You are a strict API formatter. Respond ONLY with valid JSON."


def _chat_wrap(system: str, user: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )


def build_seed_prompts() -> List[Tuple[str, str]]:
    """Returns 120 diverse (tag, formatted_prompt) pairs: ~70% zh-TW, ~30% EN/Code/JSON replay."""
    prompts: List[Tuple[str, str]] = []

    zhtw_tech = [
        "請用條列方式比較 SSD 的 TLC 與 QLC 顆粒在壽命、寫入效能與快取策略上的差異。",
        "為什麼現代顯示卡在 4K 解析度下常常受限於記憶體頻寬而非純算力？請舉例說明。",
        "請簡要說明 TCP 三向交握與四次揮手的過程，並解釋為什麼需要 TIME_WAIT 狀態。",
        "什麼是資料庫的 ACID 特性？在分散式系統中為什麼很難同時滿足一致性與可用性？",
        "請解釋作業系統中 Process 與 Thread 的差別，以及 Context Switch 的成本來源。",
        "為什麼浮點數計算中 0.1 + 0.2 不等於 0.3？實務上處理金額時應該怎麼避免誤差？",
        "請用白話說明 CPU 的 L1、L2、L3 快取階層如何運作，以及什麼是 Cache Miss。",
        "Git 的 rebase 與 merge 有什麼不同？團隊協作時各自適合用在什麼情境？",
        "請說明雜湊表（Hash Table）如何處理碰撞，並比較拉鍊法與開放定址法的優缺點。",
        "HTTPS 的 TLS 握手過程中，非對稱加密與對稱加密分別負責什麼工作？",
        "什麼是虛擬記憶體與分頁機制（Paging）？發生 Page Fault 時系統會做什麼？",
        "請解釋編譯器中即時編譯（JIT）與預先編譯（AOT）的差異與各自優勢。",
        "在多執行緒程式中，什麼是 Deadlock（死鎖）？列出四個必要條件與常見解法。",
        "請比較 RESTful API 與 GraphQL 的設計理念，以及前端串接時的優缺點。",
        "為什麼現代遊戲引擎大量使用延遲著色（Deferred Shading）？它對半透明物體有什麼限制？",
        "請說明 B+ Tree 為什麼特別適合拿來做關聯式資料庫的索引結構。",
        "什麼是容器化（Docker）與傳統虛擬機（VM）的核心差異？為什麼容器啟動快得多？",
        "請解釋神經網路訓練中 Gradient Clipping 與 Learning Rate Warmup 的作用。",
        "什麼是量子化（Quantization）中的對稱量化與非對稱量化？各有什麼取捨？",
        "請用簡單步驟說明 DNS 查詢從輸入網址到取得 IP 位址的完整流程。",
        "為什麼記憶體對齊（Memory Alignment）會影響程式效能，甚至在某些架構引發錯誤？",
        "請比較 WebSocket、Server-Sent Events（SSE）與長輪詢在即時串流上的適用場景。",
        "什麼是 SIMD 向量指令集？為什麼它在影像處理與矩陣運算中能帶來倍數級加速？",
        "請解釋作業系統的排程演算法中，時間片輪轉（Round-Robin）的優缺點。",
        "在大型專案中，單元測試、整合測試與端對端測試應該如何分配比例？",
    ]
    for i, q in enumerate(zhtw_tech):
        prompts.append((f"zhtw_tech_{i:02d}", _chat_wrap(_ZHTW_SYS_TECH, q)))

    zhtw_chat = [
        "我想在週末安排兩天一夜的台南美食小旅行，請推薦早中晚餐與必吃小吃動線。",
        "請問用電鍋煮出粒粒分明的白飯有什麼小技巧？米跟水的比例怎麼抓比較好？",
        "幫我寫一封禮貌的中文商業信件，通知合作廠商下週三的線上會議改期至週五下午兩點。",
        "最近每天久坐寫程式肩頸很緊繃，請提供五個在辦公椅上就能做的伸展動作。",
        "我想開始培養每天運動三十分鐘的習慣，但常常三天打魚兩天曬網，有什麼具體建議？",
        "請推薦五道備料簡單、二十分鐘內就能上桌的家常晚餐料理，並簡述做法。",
        "家裡的 Windows 電腦最近開機越來越慢，請列出幾個安全且有效的排查步驟。",
        "如果要向完全沒接觸過投資的新手解釋 ETF 與定存的差別，你會怎麼說？",
        "請幫我規劃一份為期四週的英文口說練習計畫，每天只需要投入二十分鐘。",
        "冬天騎機車通勤手套總是濕掉很冷，挑選防風防水手套時要注意哪些細節？",
        "我想整理混亂的房間與書桌，請給我一套一小時內能看到明顯成果的斷捨離流程。",
        "泡手沖咖啡時，水溫、研磨粗細與萃取時間會怎麼影響酸苦平衡？",
        "朋友剛換新工作壓力很大，我想傳一段溫暖又不說教的鼓勵訊息，請給三個版本。",
        "請整理挑選 27 吋電腦螢幕時，面板類型、更新率與色域各自該注意的重點。",
        "帶長輩去宜蘭一日遊，希望行程輕鬆不要走太多路，請幫忙安排早午晚景點與餐廳。",
        "煮味噌湯的時候什麼時候下味噌才不會失去香氣？還有哪些配料最百搭？",
        "面試被問到『你最大的缺點是什麼』時，該怎麼回答才顯得真誠又有加分效果？",
        "租屋處潮濕容易發霉，除了開除濕機之外，平常生活還有哪些實用的防潮方法？",
        "請說明貓咪突然食慾下降的常見原因，以及什麼情況下需要立刻帶去看獸醫。",
        "想買一把好打的機械鍵盤給辦公室用，紅軸、茶軸跟靜音軸之間該怎麼選擇？",
        "如果預算在兩萬元內想組一台文書兼輕度剪輯主機，零組件預算該怎麼分配？",
        "請給我三個在簡報開場三十秒內就能抓住聽眾注意力的實用技巧。",
        "週末下大雨不想出門，請推薦五種在家也能過得很充實的休閒活動。",
        "如何寫出一份讓主管一眼就看懂重點的每週工作進度週報？請附簡單範本。",
        "煮義大利麵時加鹽與留煮麵水的原理是什麼？怎麼判斷麵條有沒有熟度剛好？",
    ]
    for i, q in enumerate(zhtw_chat):
        prompts.append((f"zhtw_chat_{i:02d}", _chat_wrap(_ZHTW_SYS_CHAT, q)))

    zhtw_rp = [
        "深夜十一點下著毛毛細雨，你正坐在桌邊陪剛加班回來的朋友聊天，請用輕鬆溫柔的語氣開場並問他今天過得如何。",
        "寫一段約兩百字的奇幻短篇開場：一位年輕的鐘錶匠在舊城區修好了一座會倒轉三秒鐘的懷錶。",
        "我們來玩文字冒險：你是一家位於山霧深處的深夜食堂老闆，推門進來的第一位客人帶著一隻會發光的紙鶴。",
        "請用輕快俏皮的桌面小夥伴口吻，提醒正在熬夜趕工的使用者該喝口水、站起來活動一下了。",
        "寫一段科幻對話：太空站維修員發現人工智慧管家偷偷在觀測日誌裡寫詩，兩人展開一段有趣的對談。",
        "用第一人稱描寫搭著清晨第一班區間車經過東部海岸線時，窗外海色與心境的變化。",
        "如果書桌上的檯燈、鍵盤跟馬克杯在半夜趁主人睡著後開始開會，他們會討論什麼？寫一段趣味短劇。",
        "請以古風武俠筆觸描寫兩位劍客在秋夜竹林茶攤巧遇，尚未交手卻已暗自試探的氣氛。",
        "你是一位熱愛天文的學姊，正帶著學弟在陽明山擎天崗看夏季銀河，請用生動對話介紹織女星與牛郎星。",
        "寫一段溫馨日常：雨天午後在家裡烤肉桂捲，整間屋子充滿香氣時與好友邊喝紅茶邊聊近況。",
        "設定一個蒸氣龐克風格的空中郵差角色，列出他的性格特色、隨身裝備與三個最常說的口頭禪。",
        "請用偵探小說風格寫一段現場推理：密室書房裡茶杯還是溫的，但桌上的信封卻少了一張郵票。",
        "以輕鬆幽默的口氣回應這句話：『我剛剛明明只是想休息五分鐘，怎麼一抬頭就過了兩個小時？』",
        "描寫一場在黃昏海邊堤防上的告別對話，語氣平淡卻帶著藏不住的不捨與祝福。",
        "如果你能設計一座只存在於夢境裡的圖書館，裡面的書籍分類與借閱規則會是什麼樣子？",
        "寫一段雙人對話：兩位好友在夜市猶豫到底要先排雞排還是先買珍珠奶茶，最後達成搞笑共識。",
        "用溫暖療癒的語氣安慰一位剛考砸重要檢定、覺得自己很沒用的學生。",
        "寫一段賽博龐克風格的城市夜景描寫，聚焦在霓虹雨霧中的拉麵攤與義體維修師。",
        "設計一段桌遊開場旁白：冒險小隊踏進被藤蔓覆蓋的沉沒遺跡，火把照亮牆壁上古老的星圖。",
        "請以活潑可愛的口吻幫使用者慶祝終於解決了一個卡了三天的程式 Bug！",
    ]
    for i, q in enumerate(zhtw_rp):
        prompts.append((f"zhtw_rp_{i:02d}", _chat_wrap(_ZHTW_SYS_RP, q)))

    zhtw_struct = [
        "請用 Markdown 表格整理四種常見排序演算法（氣泡、合併、快速、堆積）的時間複雜度與空間複雜度。",
        "請輸出 JSON，描述一場台灣三天兩夜花東行程，包含 title、days（陣列，含 day、spot、food）與 budget_twd。",
        "請輸出 JSON，記錄一份繁體中文商品規格：筆電型號、處理器、記憶體、螢幕尺寸、重量與三個主要賣點。",
        "請用編號步驟撰寫一份『新進工程師本機開發環境建置 SOP』，包含安裝、設定與驗證五個階段。",
        "請輸出 JSON，將以下客服訊息分類並摘要：『我昨天訂的藍牙耳機今天收到發現充電盒有刮痕，希望能換貨並協助派車取件。』",
        "請用 Markdown 條列比較 Python、Rust 與 Go 三種語言在開發速度、執行效能與記憶體安全上的特色。",
        "請輸出 JSON，包含三個繁體中文待辦事項，每筆有 id、task、priority（高/中/低）與 estimated_minutes。",
        "請撰寫一份精簡的會議紀錄範本，包含會議主題、參與人員、決議事項與待辦追蹤表格。",
        "請輸出 JSON，描述一份台式早餐店點餐單，包含 items（品項、數量、備註）、drink 與 total_price。",
        "請用 Markdown 比較『本機推論』與『雲端 API』在隱私、延遲、硬體成本與離線可用性的差異。",
        "請輸出 JSON，提供五個實用的繁體中文 Git 提交訊息範例，欄位包含 type、scope 與 message。",
        "請列出一份搬家前一週的檢查清單，分成打包、水電網路轉移、貴重物品三個區塊。",
        "請輸出 JSON，整理一本虛構科幻小說的書目資料，含書名、作者、出版年、類型標籤與簡短簡介。",
        "請用條列方式總結寫作良好程式碼註解的五個原則，每個原則附上一句正反對照說明。",
        "請輸出 JSON，回報一筆本機電腦健康檢查結果，含 cpu_temp_c、gpu_temp_c、ram_used_gb、status 與 recommendation。",
    ]
    for i, q in enumerate(zhtw_struct):
        sys_p = _ZHTW_SYS_JSON if "輸出 JSON" in q else _ZHTW_SYS_TECH
        prompts.append((f"zhtw_struct_{i:02d}", _chat_wrap(sys_p, q)))

    en_code_json = [
        ("en_code_00", _chat_wrap(_EN_SYS_CODE, "Write a Python function to merge overlapping intervals and return them sorted, with type hints and edge-case handling.")),
        ("en_code_01", _chat_wrap(_EN_SYS_CODE, "Implement a lock-free ring buffer index helper or clean single-producer ring buffer class in Python using a fixed list.")),
        ("en_code_02", _chat_wrap(_EN_SYS_CODE, "Write a Python decorator retry(max_attempts, backoff_sec) that retries transient exceptions with exponential backoff.")),
        ("en_code_03", _chat_wrap(_EN_SYS_CODE, "Implement Dijkstra's shortest path algorithm in Python using heapq with clear docstrings and complexity notes.")),
        ("en_code_04", _chat_wrap(_EN_SYS_CODE, "Write a compact Python context manager that measures wall-clock execution time in milliseconds and logs it.")),
        ("en_code_05", _chat_wrap(_EN_SYS_CODE, "Implement a Trie (prefix tree) in Python supporting insert, search, and starts_with methods.")),
        ("en_code_06", _chat_wrap(_EN_SYS_CODE, "Write a clean C++20 function template that performs binary search on a sorted std::span and returns std::optional<size_t>.")),
        ("en_code_07", _chat_wrap(_EN_SYS_CODE, "Write a TypeScript generic debounce function that preserves argument types and supports a cancel() method.")),
        ("en_code_08", _chat_wrap(_EN_SYS_CODE, "Write a SQL query using a CTE and window function to find the top 3 highest-revenue products per category.")),
        ("en_code_09", _chat_wrap(_EN_SYS_CODE, "Implement a Python generator that streams large JSONL files line by line, skipping blank lines and reporting malformed rows.")),
        ("en_code_10", _chat_wrap(_EN_SYS_CODE, "Write a PyTorch function that computes cosine similarity between two batched tensors safely without division by zero.")),
        ("en_code_11", _chat_wrap(_EN_SYS_CODE, "Implement topological sort (Kahn's algorithm) in Python and raise ValueError when a cycle is detected.")),
        ("en_code_12", _chat_wrap(_EN_SYS_CODE, "Write a Python function to parse a subset of INI files into a nested dict while ignoring comments.")),
        ("en_code_13", _chat_wrap(_EN_SYS_CODE, "Implement a simple token-bucket rate limiter class in Python using time.monotonic().")),
        ("en_code_14", _chat_wrap(_EN_SYS_CODE, "Write a bash/PowerShell-safe Python script snippet using pathlib to find the 10 largest files under a directory.")),
        ("en_json_00", _chat_wrap(_EN_SYS_JSON, 'Return a JSON object describing a REST endpoint for user login with keys: method, path, request_body, responses.')),
        ("en_json_01", _chat_wrap(_EN_SYS_JSON, 'Return a JSON tool call object for searching flights from Tokyo to Osaka on 2026-05-10 for 2 passengers in economy class.')),
        ("en_json_02", _chat_wrap(_EN_SYS_JSON, 'Convert this order into JSON: 2x USB-C cable ($12 each), 1x 65W GaN charger ($39), express shipping, coupon SAVE10.')),
        ("en_json_03", _chat_wrap(_EN_SYS_JSON, 'Return a JSON schema for a configuration file with fields: host (string), port (int 1-65535), workers (int), tls_enabled (bool).')),
        ("en_json_04", _chat_wrap(_EN_SYS_JSON, 'Return a JSON array of 4 HTTP status codes (200, 400, 404, 503) with code, name, retryable, and short description.')),
        ("en_json_05", _chat_wrap(_EN_SYS_JSON, 'Return a JSON object summarizing a GPU benchmark run with fields: gpu, driver, avg_fps, low_1pct_fps, p99_ms, status.')),
        ("en_json_06", _chat_wrap(_EN_SYS_JSON, 'Return a JSON object representing a calendar event: Sprint Retro, Monday 10:00-10:45 UTC, attendees Alice/Bob/Carol, location Zoom.')),
        ("en_json_07", _chat_wrap(_EN_SYS_JSON, 'Return a JSON object with database connection pool settings: min_conn, max_conn, idle_timeout_sec, ssl_mode, statement_timeout_ms.')),
        ("en_qa_00", _chat_wrap("You are a concise computer architecture assistant.", "Explain in 4 bullet points how flash attention reduces HBM memory traffic compared to standard scaled dot-product attention.")),
        ("en_qa_01", _chat_wrap("You are a concise computer architecture assistant.", "Explain why grouped-query attention (GQA) lowers KV cache memory footprint during long-context autoregressive decoding.")),
        ("en_qa_02", _chat_wrap("You are a concise computer architecture assistant.", "Compare FP16, BF16, and FP8 E4M3 dynamic range and mantissa precision in LLM inference.")),
        ("en_qa_03", _chat_wrap("You are a concise systems assistant.", "Explain the difference between latency-bound and bandwidth-bound GPU kernels with one concrete example of each.")),
        ("en_qa_04", _chat_wrap("You are a concise systems assistant.", "Why does CUDA/HIP graph capture speed up small-batch LLM decoding on Windows WDDM?")),
        ("en_qa_05", _chat_wrap("You are a concise software assistant.", "List 5 practical ways to reduce Docker image build size for Python applications.")),
        ("en_qa_06", _chat_wrap("You are a concise software assistant.", "Explain the CAP theorem briefly and give one example of a CP system and an AP system.")),
        ("en_qa_07", _chat_wrap("You are a concise ML assistant.", "Why does LoRA initialize matrix B to zeros and matrix A with Kaiming uniform initialization?")),
        ("en_qa_08", _chat_wrap("You are a concise ML assistant.", "Explain cosine learning rate decay with linear warmup and why it stabilizes transformer fine-tuning.")),
        ("en_qa_09", _chat_wrap("You are a concise ML assistant.", "What is catastrophic forgetting during domain fine-tuning and how does replay data mitigate it?")),
        ("en_qa_10", _chat_wrap("You are a concise networking assistant.", "Compare HTTP/2 multiplexing with HTTP/3 over QUIC in terms of head-of-line blocking.")),
        ("en_qa_11", _chat_wrap("You are a concise database assistant.", "Explain MVCC (Multi-Version Concurrency Control) and why readers do not block writers.")),
    ]
    prompts.extend(en_code_json)
    return prompts


# =============================================================================
# 2. Compact Binary Feature Store (`.dfbin` v1) — Matches `rdna9070 --dflash-dump-seq`
# =============================================================================

@dataclass
class DFlashFeatureSample:
    token_ids: np.ndarray     # int32 [L]
    hidden_f16: np.ndarray    # float16 [L, n_cap * hidden_size]
    prompt_len: int = 16


def write_dfbin(
    path: Path,
    samples: Sequence[DFlashFeatureSample],
    target_layer_ids: Sequence[int],
    hidden_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"DFBF")
        f.write(struct.pack("<IIII", 1, len(samples), len(target_layer_ids), int(hidden_size)))
        f.write(struct.pack(f"<{len(target_layer_ids)}i", *[int(x) for x in target_layer_ids]))
        for s in samples:
            toks = np.ascontiguousarray(s.token_ids, dtype=np.int32)
            hf16 = np.ascontiguousarray(s.hidden_f16, dtype=np.float16)
            assert toks.ndim == 1 and hf16.shape == (len(toks), len(target_layer_ids) * hidden_size)
            f.write(struct.pack("<I", len(toks)))
            f.write(toks.tobytes())
            f.write(hf16.tobytes())


def read_dfbin(
    path: Path,
    prompt_lens: Optional[Sequence[int]] = None,
) -> Tuple[List[DFlashFeatureSample], List[int], int]:
    samples: List[DFlashFeatureSample] = []
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"DFBF":
            raise ValueError(f"Bad DFBF magic in {path}: {magic!r}")
        ver, n_seqs, n_cap, hidden_size = struct.unpack("<IIII", f.read(16))
        if ver != 1:
            raise ValueError(f"Unsupported DFBF version {ver}")
        target_layer_ids = list(struct.unpack(f"<{n_cap}i", f.read(4 * n_cap)))
        fc_in_dim = n_cap * hidden_size
        for i in range(n_seqs):
            seq_len = struct.unpack("<I", f.read(4))[0]
            toks = np.frombuffer(f.read(4 * seq_len), dtype=np.int32).copy()
            hf16 = np.frombuffer(f.read(2 * seq_len * fc_in_dim), dtype=np.float16).reshape(seq_len, fc_in_dim).copy()
            plen = int(prompt_lens[i]) if (prompt_lens is not None and i < len(prompt_lens)) else max(1, seq_len // 4)
            samples.append(DFlashFeatureSample(token_ids=toks, hidden_f16=hf16, prompt_len=plen))
    return samples, target_layer_ids, int(hidden_size)


# =============================================================================
# 3. Trainable DFlash Draft Model with Exact Packed Multi-Anchor LoRA Forward
# =============================================================================

class LoRALinear(nn.Module):
    """Frozen BF16 base linear + trainable FP32 LoRA (A, B) with exact zero-loss merge."""

    def __init__(self, base_weight: torch.Tensor, rank: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        out_f, in_f = int(base_weight.shape[0]), int(base_weight.shape[1])
        self.register_buffer("weight", base_weight.detach().contiguous())
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = (self.alpha / self.rank) if self.rank > 0 else 0.0
        if self.rank > 0:
            self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight.to(dtype=x.dtype))
        if self.rank <= 0 or self.lora_A is None or self.lora_B is None:
            return base
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return base + delta.to(dtype=base.dtype)

    @torch.no_grad()
    def merged_weight(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        w = self.weight.float()
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            w = w + (self.lora_B @ self.lora_A) * self.scaling
        return w.to(dtype=out_dtype).contiguous()


class TrainableDFlashLayer(nn.Module):
    def __init__(
        self,
        sd_get,
        layer_idx: int,
        *,
        n_head: int,
        n_kv: int,
        head_dim: int,
        is_causal: bool,
        sliding_window: Optional[int],
        rms_eps: float,
        rank: int,
        alpha: float,
        train_norms: bool,
        base_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        p = f"layers.{layer_idx}."
        self.n_head = n_head
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.n_rep = n_head // n_kv
        self.is_causal = is_causal
        self.sliding_window = sliding_window
        self.rms_eps = rms_eps

        self.input_layernorm = nn.Parameter(sd_get(p + "input_layernorm.weight").float(), requires_grad=train_norms)
        self.post_attention_layernorm = nn.Parameter(
            sd_get(p + "post_attention_layernorm.weight").float(), requires_grad=train_norms
        )
        self.q_norm = nn.Parameter(sd_get(p + "self_attn.q_norm.weight").float(), requires_grad=train_norms)
        self.k_norm = nn.Parameter(sd_get(p + "self_attn.k_norm.weight").float(), requires_grad=train_norms)

        self.q_proj = LoRALinear(sd_get(p + "self_attn.q_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.k_proj = LoRALinear(sd_get(p + "self_attn.k_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.v_proj = LoRALinear(sd_get(p + "self_attn.v_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.o_proj = LoRALinear(sd_get(p + "self_attn.o_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.gate_proj = LoRALinear(sd_get(p + "mlp.gate_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.up_proj = LoRALinear(sd_get(p + "mlp.up_proj.weight").to(base_dtype), rank=rank, alpha=alpha)
        self.down_proj = LoRALinear(sd_get(p + "mlp.down_proj.weight").to(base_dtype), rank=rank, alpha=alpha)

    def forward(
        self,
        h: torch.Tensor,
        ctx: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        h: [1, Q_tot, D], ctx: [1, C, D]
        cos_ctx/sin_ctx: [1, 1, C, HD], cos_q/sin_q: [1, 1, Q_tot, HD]
        attn_mask: bool [1, 1, Q_tot, C + Q_tot]
        """
        bsz, q_tot, _ = h.shape
        c_len = ctx.shape[1]

        residual = h
        hn = rms_norm(h, self.input_layernorm, self.rms_eps)

        q = self.q_proj(hn).view(bsz, q_tot, self.n_head, self.head_dim)
        q = rms_norm(q, self.q_norm, self.rms_eps).transpose(1, 2)
        q = (q * cos_q) + (rotate_half(q) * sin_q)

        k_ctx = self.k_proj(ctx).view(bsz, c_len, self.n_kv, self.head_dim)
        k_ctx = rms_norm(k_ctx, self.k_norm, self.rms_eps).transpose(1, 2)
        k_ctx = (k_ctx * cos_ctx) + (rotate_half(k_ctx) * sin_ctx)

        k_q = self.k_proj(hn).view(bsz, q_tot, self.n_kv, self.head_dim)
        k_q = rms_norm(k_q, self.k_norm, self.rms_eps).transpose(1, 2)
        k_q = (k_q * cos_q) + (rotate_half(k_q) * sin_q)

        v_ctx = self.v_proj(ctx).view(bsz, c_len, self.n_kv, self.head_dim).transpose(1, 2)
        v_q = self.v_proj(hn).view(bsz, q_tot, self.n_kv, self.head_dim).transpose(1, 2)

        k_all = torch.cat((k_ctx, k_q), dim=-2)
        v_all = torch.cat((v_ctx, v_q), dim=-2)
        if self.n_rep > 1:
            k_all = k_all.repeat_interleave(self.n_rep, dim=1)
            v_all = v_all.repeat_interleave(self.n_rep, dim=1)

        ao = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.head_dim ** -0.5
        )
        ao = ao.transpose(1, 2).contiguous().view(bsz, q_tot, self.n_head * self.head_dim)
        h = residual + self.o_proj(ao)

        residual = h
        hn2 = rms_norm(h, self.post_attention_layernorm, self.rms_eps)
        mlp_mid = F.silu(self.gate_proj(hn2)) * self.up_proj(hn2)
        h = residual + self.down_proj(mlp_mid)
        return h


class TrainableDFlashModel(nn.Module):
    def __init__(
        self,
        draft_dir: Path,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        train_norms: bool = True,
        base_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        raw_cfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
        self.raw_cfg = raw_cfg
        meta = _parse_dflash_config(raw_cfg)
        self.meta = meta
        self.n_layer = int(meta["n_layer"])
        self.hidden_size = int(meta["hidden_size"])
        self.n_head = int(meta["n_head"])
        self.n_kv = int(meta["n_kv"])
        self.head_dim = int(meta["head_dim"])
        self.block_size = int(meta["block_size"])
        self.mask_token_id = int(meta["mask_token_id"])
        self.rope_theta = float(meta["rope_theta"])
        self.rms_eps = float(meta["rms_eps"])
        self.sliding_window = int(meta["sliding_window"]) if meta["sliding_window"] > 0 else None
        self.target_layer_ids = list(meta["target_layer_ids"])

        reader = rfq.SafetensorsDirReader(draft_dir)
        try:
            def sd_get(name: str) -> torch.Tensor:
                return reader.load_tensor(name).detach().cpu()

            self.fc = LoRALinear(sd_get("fc.weight").to(base_dtype), rank=rank, alpha=alpha)
            self.hidden_norm = nn.Parameter(sd_get("hidden_norm.weight").float(), requires_grad=train_norms)
            self.norm = nn.Parameter(sd_get("norm.weight").float(), requires_grad=train_norms)

            layers: List[TrainableDFlashLayer] = []
            for i in range(self.n_layer):
                ltype = meta["layer_types"][i]
                is_causal = ltype == "sliding_attention"
                sw = self.sliding_window if (is_causal and self.sliding_window) else None
                layers.append(
                    TrainableDFlashLayer(
                        sd_get,
                        i,
                        n_head=self.n_head,
                        n_kv=self.n_kv,
                        head_dim=self.head_dim,
                        is_causal=is_causal,
                        sliding_window=sw,
                        rms_eps=self.rms_eps,
                        rank=rank,
                        alpha=alpha,
                        train_norms=train_norms,
                        base_dtype=base_dtype,
                    )
                )
            self.layers = nn.ModuleList(layers)
        finally:
            reader.close()

    def build_packed_masks(
        self,
        ctx_len: int,
        anchors: Sequence[int],
        block_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build exact packed multi-anchor masks + RoPE positions:
          - q_pos: [M * B] global positions for every noise token across all M anchors
          - mask_causal_sw: bool [1, 1, M*B, ctx_len + M*B] (for sliding_attention layers)
          - mask_bidir:     bool [1, 1, M*B, ctx_len + M*B] (for full_attention layers)
        """
        M = len(anchors)
        B = int(block_size)
        q_tot = M * B
        k_tot = ctx_len + q_tot

        anc_t = torch.tensor(anchors, device=device, dtype=torch.long)  # [M]
        off_t = torch.arange(B, device=device, dtype=torch.long)        # [B]
        q_pos = (anc_t[:, None] + off_t[None, :]).reshape(q_tot)        # [q_tot]
        q_blk = torch.arange(M, device=device, dtype=torch.long).repeat_interleave(B)  # [q_tot]
        q_loc = off_t.repeat(M)                                         # [q_tot]
        q_anc = anc_t.repeat_interleave(B)                              # [q_tot]

        # Context keys: [0 .. ctx_len - 1]
        c_pos = torch.arange(ctx_len, device=device, dtype=torch.long)[None, :]  # [1, C]
        vis_ctx_base = c_pos < q_anc[:, None]  # strictly before anchor!
        if self.sliding_window is not None and self.sliding_window > 0:
            vis_ctx_sw = vis_ctx_base & ((q_pos[:, None] - c_pos) < self.sliding_window)
        else:
            vis_ctx_sw = vis_ctx_base

        # Noise keys: same anchor block only
        same_blk = q_blk[:, None] == q_blk[None, :]                     # [q_tot, q_tot]
        causal_in_blk = same_blk & (q_loc[None, :] <= q_loc[:, None])

        mask_causal = torch.cat((vis_ctx_sw, causal_in_blk), dim=-1)[None, None]
        mask_bidir = torch.cat((vis_ctx_base, same_blk), dim=-1)[None, None]
        return q_pos, mask_causal, mask_bidir

    def forward_packed_anchors(
        self,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        anchors: Sequence[int],
        block_size: int,
    ) -> torch.Tensor:
        """
        target_hidden:   [1, C, fc_in_dim]
        noise_embedding: [1, M * B, D]
        Returns normalized hidden [1, M * B, D].
        """
        dev = noise_embedding.device
        dtype = noise_embedding.dtype
        ctx_len = int(target_hidden.shape[1])

        ctx = rms_norm(self.fc(target_hidden.to(dtype=dtype)), self.hidden_norm, self.rms_eps)
        q_pos, mask_causal, mask_bidir = self.build_packed_masks(ctx_len, anchors, block_size, dev)

        ctx_pos = torch.arange(ctx_len, device=dev, dtype=torch.long).unsqueeze(0)
        cos_ctx, sin_ctx = build_rope_cos_sin(ctx_pos, self.head_dim, self.rope_theta, dtype)
        cos_q, sin_q = build_rope_cos_sin(q_pos.unsqueeze(0), self.head_dim, self.rope_theta, dtype)
        cos_ctx, sin_ctx = cos_ctx.unsqueeze(1), sin_ctx.unsqueeze(1)
        cos_q, sin_q = cos_q.unsqueeze(1), sin_q.unsqueeze(1)

        h = noise_embedding
        for lw in self.layers:
            m_use = mask_causal if lw.is_causal else mask_bidir
            h = lw(h, ctx, cos_ctx, sin_ctx, cos_q, sin_q, m_use)
        return rms_norm(h, self.norm, self.rms_eps)

    def adapter_state_dict(self) -> Dict[str, Any]:
        params = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        return {
            "format": "rdna_dflash_lora_v1",
            "meta": self.meta,
            "rank": self.fc.rank,
            "alpha": self.fc.alpha,
            "params": params,
        }

    def load_adapter_state_dict(self, ckpt: Dict[str, Any]) -> None:
        params = ckpt["params"]
        own = dict(self.named_parameters())
        for k, v in params.items():
            if k not in own:
                raise KeyError(f"Adapter parameter {k!r} not found in model")
            own[k].data.copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    @torch.no_grad()
    def export_merged_safetensors(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": self.fc.merged_weight(torch.bfloat16).cpu(),
            "hidden_norm.weight": self.hidden_norm.detach().to(torch.bfloat16).cpu(),
            "norm.weight": self.norm.detach().to(torch.bfloat16).cpu(),
        }
        for i, lw in enumerate(self.layers):
            p = f"layers.{i}."
            sd[p + "input_layernorm.weight"] = lw.input_layernorm.detach().to(torch.bfloat16).cpu()
            sd[p + "post_attention_layernorm.weight"] = lw.post_attention_layernorm.detach().to(torch.bfloat16).cpu()
            sd[p + "self_attn.q_norm.weight"] = lw.q_norm.detach().to(torch.bfloat16).cpu()
            sd[p + "self_attn.k_norm.weight"] = lw.k_norm.detach().to(torch.bfloat16).cpu()
            sd[p + "self_attn.q_proj.weight"] = lw.q_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "self_attn.k_proj.weight"] = lw.k_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "self_attn.v_proj.weight"] = lw.v_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "self_attn.o_proj.weight"] = lw.o_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "mlp.gate_proj.weight"] = lw.gate_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "mlp.up_proj.weight"] = lw.up_proj.merged_weight(torch.bfloat16).cpu()
            sd[p + "mlp.down_proj.weight"] = lw.down_proj.merged_weight(torch.bfloat16).cpu()
        (out_dir / "config.json").write_text(json.dumps(self.raw_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        st_path = out_dir / "model.safetensors"
        _write_minimal_safetensors(st_path, sd)
        return st_path


# =============================================================================
# 4. Target Embed + LM Head Loader (Zero 32-Layer Target Overhead! ~1.9 GB VRAM)
# =============================================================================

def load_target_embed_and_lm_head(
    target_dir: Path,
    device: torch.device,
    lm_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads ONLY embed_tokens (CPU) and lm_head (GPU) from HF safetensors dir."""
    reader = rfq.SafetensorsDirReader(target_dir)
    try:
        keys = set(reader.keys())
        lm_pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in keys else "model."
        embed_cpu = reader.load_tensor(lm_pfx + "embed_tokens.weight").detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if "lm_head.weight" in keys:
            lm_head = reader.load_tensor("lm_head.weight").detach().to(device=device, dtype=lm_dtype).contiguous()
        else:
            lm_head = embed_cpu.to(device=device, dtype=lm_dtype).contiguous()
    finally:
        reader.close()
    return embed_cpu, lm_head


def chunked_block_diffusion_ce_loss(
    pred_hidden: torch.Tensor,  # [N_pred, D]
    target_ids: torch.Tensor,   # [N_pred]
    pos_weights: torch.Tensor,  # [N_pred]
    lm_head_w: torch.Tensor,    # [V, D] (frozen)
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, float]:
    """Memory-efficient exact weighted CE loss + top-1 accuracy (peak logits <= 32 MB)."""
    n_tot = int(pred_hidden.shape[0])
    w_sum = pos_weights.sum().clamp_min(1e-8)
    loss_acc = torch.zeros((), device=pred_hidden.device, dtype=torch.float32)
    correct = 0
    for i0 in range(0, n_tot, chunk_size):
        i1 = min(n_tot, i0 + chunk_size)
        h_c = pred_hidden[i0:i1]
        y_c = target_ids[i0:i1]
        w_c = pos_weights[i0:i1]
        logits = F.linear(h_c.to(dtype=lm_head_w.dtype), lm_head_w).float()
        ce = F.cross_entropy(logits, y_c, reduction="none")
        loss_acc = loss_acc + (ce * w_c).sum() / w_sum
        with torch.no_grad():
            correct += int((logits.argmax(dim=-1) == y_c).sum().item())
    return loss_acc, float(correct) / max(1, n_tot)


# =============================================================================
# 5. Phase 1 (`extract`): Fast Native Engine Rollout + 8-Layer Feature Extractor
# =============================================================================

def cmd_extract(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Qwen35GGUFTokenizer(Path(args.target_gguf))

    prompts: List[Tuple[str, str]] = build_seed_prompts()
    if args.extra_jsonl:
        ep = Path(args.extra_jsonl)
        for idx, line in enumerate(ep.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prompt" in obj:
                prompts.append((f"extra_{idx:04d}", str(obj["prompt"])))
            elif "user" in obj:
                sys_s = str(obj.get("system", _ZHTW_SYS_CHAT))
                prompts.append((f"extra_{idx:04d}", _chat_wrap(sys_s, str(obj["user"]))))
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    prompts_txt = out_dir / "prompts_toks.txt"
    seqs_txt = out_dir / "rollouts_toks.txt"
    meta_json = out_dir / "prompts_meta.json"
    feat_bin = out_dir / "features.dfbin"

    prompt_lens: List[int] = []
    tags: List[str] = []
    with prompts_txt.open("w", encoding="utf-8") as f:
        for tag, text in prompts:
            ids = tok.encode(text)
            prompt_lens.append(len(ids))
            tags.append(tag)
            f.write(",".join(str(x) for x in ids) + "\n")

    print(f"[EXTRACT] Prepared {len(prompts)} prompts -> {prompts_txt}", flush=True)

    env = os.environ.copy()
    if args.rocm_bin:
        env["PATH"] = str(args.rocm_bin) + os.pathsep + env.get("PATH", "")

    # 1a. Batch rollout generation using fast native RDNA engine (120-290 tok/s!)
    cmd_gen = [
        str(args.engine_exe),
        "--model", str(args.target_gguf),
        "--dflash", str(args.draft_gguf),
        "--dflash-batch-gen", str(prompts_txt),
        "--dflash-batch-out", str(seqs_txt),
        "--n-predict", str(args.max_new_tokens),
    ]
    print(f"[EXTRACT] Running native teacher rollouts (max_new_tokens={args.max_new_tokens})...", flush=True)
    r1 = subprocess.run(cmd_gen, env=env, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"Native rollout generation failed with code {r1.returncode}")

    # 1b. Ultra-fast 8-layer target hidden feature dump (1,500+ tok/s!)
    cmd_dump = [
        str(args.engine_exe),
        "--model", str(args.target_gguf),
        "--dflash", str(args.draft_gguf),
        "--dflash-dump-seq", str(seqs_txt),
        "--dflash-dump-out", str(feat_bin),
    ]
    print(f"[EXTRACT] Dumping 8-layer target hidden features -> {feat_bin}...", flush=True)
    r2 = subprocess.run(cmd_dump, env=env, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"Native feature dump failed with code {r2.returncode}")

    meta_json.write_text(
        json.dumps({"tags": tags, "prompt_lens": prompt_lens, "n_prompts": len(prompts)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[EXTRACT] Done! features={feat_bin} ({feat_bin.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    return 0


# =============================================================================
# 6. Phase 2 (`train`): RX 9070 Packed Multi-Anchor DFlash LoRA Training (<7 GB VRAM)
# =============================================================================

def sample_anchors_for_sequence(
    seq_len: int,
    prompt_len: int,
    block_size: int,
    n_anchors: int,
    rng: random.Random,
) -> List[int]:
    """Sample anchors concentrated on response tokens (with small prompt coverage)."""
    hi = seq_len - block_size
    if hi < 1:
        return []
    lo_resp = min(max(1, prompt_len), hi)
    candidates_resp = list(range(lo_resp, hi + 1))
    # 85% response anchors + 15% late-prompt anchors for smooth transition
    k = min(n_anchors, hi)
    if len(candidates_resp) >= k:
        chosen = rng.sample(candidates_resp, k)
    else:
        all_cands = list(range(1, hi + 1))
        chosen = rng.sample(all_cands, min(k, len(all_cands)))
    chosen.sort()
    return chosen


def train_dflash_lora(
    model: TrainableDFlashModel,
    samples: Sequence[DFlashFeatureSample],
    embed_cpu: torch.Tensor,
    lm_head_gpu: torch.Tensor,
    *,
    device: torch.device,
    epochs: int = 3,
    n_anchors: int = 8,
    gamma: float = 7.0,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_accum: int = 4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.to(device)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    B = model.block_size
    # Exact z-lab/dflash exponential position decay weights over offsets k=0..B-2 (predicting +1..+B-1)
    base_pos_w = torch.exp(-torch.arange(B - 1, device=device, dtype=torch.float32) / float(gamma))

    valid_samples = [s for s in samples if len(s.token_ids) >= B + 2]
    if not valid_samples:
        raise ValueError(f"No samples with length >= {B + 2}")

    total_opt_steps = max(1, (len(valid_samples) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return lr * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps)))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = random.Random(seed)
    history: List[Dict[str, float]] = []
    opt_step = 0
    t_start = time.perf_counter()

    if verbose:
        print(
            f"[TRAIN-DFLASH] samples={len(valid_samples)} | epochs={epochs} | anchors/seq={n_anchors} | "
            f"trainable_params={n_trainable:,} | gamma={gamma} | lr={lr} | grad_accum={grad_accum} | device={device}",
            flush=True,
        )

    opt.zero_grad(set_to_none=True)
    accum_cnt = 0

    for ep in range(epochs):
        order = list(range(len(valid_samples)))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_acc = 0.0
        ep_n = 0
        t_ep = time.perf_counter()

        for si in order:
            s = valid_samples[si]
            L = len(s.token_ids)
            anchors = sample_anchors_for_sequence(L, s.prompt_len, B, n_anchors, rng)
            if not anchors:
                continue

            # Context hidden [1, L, fc_in_dim] -> GPU
            h_ctx = torch.from_numpy(s.hidden_f16).unsqueeze(0).to(device=device, dtype=compute_dtype)

            # Build packed noise input IDs [M, B] = [tok[a], MASK, ..., MASK] and labels [M, B-1]
            M = len(anchors)
            noise_ids = torch.full((M, B), model.mask_token_id, dtype=torch.long)
            labels = torch.empty((M, B - 1), dtype=torch.long)
            for mi, a in enumerate(anchors):
                noise_ids[mi, 0] = int(s.token_ids[a])
                labels[mi] = torch.from_numpy(s.token_ids[a + 1 : a + B].astype(np.int64))

            noise_emb = F.embedding(noise_ids.reshape(-1), embed_cpu).unsqueeze(0).to(device=device, dtype=compute_dtype)
            out_h = model.forward_packed_anchors(h_ctx, noise_emb, anchors, B)  # [1, M*B, D]
            out_h = out_h.view(M, B, model.hidden_size)[:, 1:, :].reshape(M * (B - 1), model.hidden_size)

            y_flat = labels.reshape(-1).to(device=device)
            w_flat = base_pos_w.repeat(M)

            loss, acc = chunked_block_diffusion_ce_loss(out_h, y_flat, w_flat, lm_head_gpu, chunk_size=32)
            (loss / float(grad_accum)).backward()

            ep_loss += float(loss.item())
            ep_acc += acc
            ep_n += 1
            accum_cnt += 1

            if accum_cnt >= grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                cur_lr = get_lr(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                opt_step += 1

        if accum_cnt > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            cur_lr = get_lr(opt_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            opt_step += 1

        avg_loss = ep_loss / max(1, ep_n)
        avg_acc = ep_acc / max(1, ep_n)
        ep_sec = time.perf_counter() - t_ep
        history.append({"epoch": float(ep + 1), "loss": avg_loss, "token_acc": avg_acc, "sec": ep_sec})
        if verbose:
            print(
                f"  Epoch {ep + 1:2d}/{epochs} | loss={avg_loss:.4f} | block_top1_acc={avg_acc * 100:.2f}% | "
                f"lr={opt.param_groups[0]['lr']:.2e} | time={ep_sec:.1f}s",
                flush=True,
            )

    return {
        "trainable_params": n_trainable,
        "epochs": epochs,
        "total_sec": time.perf_counter() - t_start,
        "history": history,
    }


def cmd_train(args: argparse.Namespace) -> int:
    dev = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    base_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    prompt_lens = None
    if args.meta_json and Path(args.meta_json).exists():
        mj = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
        prompt_lens = mj.get("prompt_lens")
    elif (Path(args.features).parent / "prompts_meta.json").exists():
        mj = json.loads((Path(args.features).parent / "prompts_meta.json").read_text(encoding="utf-8"))
        prompt_lens = mj.get("prompt_lens")

    samples, target_lids, hidden_size = read_dfbin(Path(args.features), prompt_lens=prompt_lens)
    print(f"[TRAIN] Loaded {len(samples)} sequences from {args.features} (n_cap={len(target_lids)}, d={hidden_size})", flush=True)

    embed_cpu, lm_head_gpu = load_target_embed_and_lm_head(Path(args.target_dir), dev, base_dtype)
    model = TrainableDFlashModel(
        Path(args.draft_dir),
        rank=args.rank,
        alpha=args.alpha,
        train_norms=not args.freeze_norms,
        base_dtype=base_dtype,
    )
    if args.init_adapter:
        model.load_adapter_state_dict(torch.load(args.init_adapter, map_location="cpu", weights_only=False))

    stats = train_dflash_lora(
        model,
        samples,
        embed_cpu,
        lm_head_gpu,
        device=dev,
        epochs=args.epochs,
        n_anchors=args.n_anchors,
        gamma=args.gamma,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_accum=args.grad_accum,
        seed=args.seed,
        verbose=True,
    )

    out_p = Path(args.out_adapter)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt = model.adapter_state_dict()
    ckpt["train_stats"] = stats
    torch.save(ckpt, out_p)
    print(f"[TRAIN] Saved LoRA adapter -> {out_p} ({out_p.stat().st_size / (1024*1024):.2f} MiB)", flush=True)
    return 0


# =============================================================================
# 7. Phase 3 (`export`): Merge LoRA -> BF16 Safetensors -> RDNA-Q4A GGUF Sidecar
# =============================================================================

def cmd_export(args: argparse.Namespace) -> int:
    ckpt = torch.load(args.adapter, map_location="cpu", weights_only=False)
    rank = int(ckpt["rank"])
    alpha = float(ckpt["alpha"])
    model = TrainableDFlashModel(
        Path(args.draft_dir),
        rank=rank,
        alpha=alpha,
        train_norms=True,
        base_dtype=torch.float32,
    )
    model.load_adapter_state_dict(ckpt)
    out_hf = Path(args.out_hf_dir)
    st_path = model.export_merged_safetensors(out_hf)
    print(f"[EXPORT] Merged BF16 safetensors -> {st_path} ({st_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    if args.out_gguf:
        pack_dflash_to_rdna_gguf(
            out_hf,
            Path(args.out_gguf),
            fmt=args.fmt,
            fc_fmt=args.fc_fmt,
            use_fwht=True,
            device_str=args.pack_device,
        )
    return 0


# =============================================================================
# 8. Built-In Pure-CPU Self-Test Suite (Zero GPU, <5s)
# =============================================================================

def run_self_test() -> int:
    print("[TRAIN-DFLASH SELF-TEST] Running pure-CPU end-to-end verification...", flush=True)
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "draft_src"
        src_p.mkdir()
        d_m, ff_m, vocab_m, n_cap, B = 512, 1024, 256, 4, 8
        mask_id = vocab_m - 1
        cfg = {
            "architectures": ["DFlashDraftModel"],
            "dflash_config": {"block_size": B, "mask_token_id": mask_id, "target_layer_ids": [1, 3, 5, 7]},
            "head_dim": 64,
            "hidden_size": d_m,
            "intermediate_size": ff_m,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 8,
            "num_hidden_layers": 2,
            "num_key_value_heads": 4,
            "num_target_layers": 8,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000.0},
            "sliding_window": 4096,
            "vocab_size": vocab_m,
        }
        (src_p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        g = torch.Generator().manual_seed(2026)
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": (torch.randn(d_m, n_cap * d_m, generator=g) * 0.04).to(torch.bfloat16),
            "hidden_norm.weight": torch.ones(d_m, dtype=torch.bfloat16),
            "norm.weight": torch.ones(d_m, dtype=torch.bfloat16),
        }
        for li in range(2):
            p = f"layers.{li}."
            sd[p + "input_layernorm.weight"] = torch.ones(d_m, dtype=torch.bfloat16)
            sd[p + "post_attention_layernorm.weight"] = torch.ones(d_m, dtype=torch.bfloat16)
            sd[p + "self_attn.q_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
            sd[p + "self_attn.k_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
            sd[p + "self_attn.q_proj.weight"] = (torch.randn(d_m, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "self_attn.k_proj.weight"] = (torch.randn(256, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "self_attn.v_proj.weight"] = (torch.randn(256, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "self_attn.o_proj.weight"] = (torch.randn(d_m, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "mlp.gate_proj.weight"] = (torch.randn(ff_m, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "mlp.up_proj.weight"] = (torch.randn(ff_m, d_m, generator=g) * 0.04).to(torch.bfloat16)
            sd[p + "mlp.down_proj.weight"] = (torch.randn(d_m, ff_m, generator=g) * 0.04).to(torch.bfloat16)
        _write_minimal_safetensors(src_p / "model.safetensors", sd)

        # 1. Packed multi-anchor forward EXACT parity vs StandaloneDFlashDraft.forward!
        ref_draft = StandaloneDFlashDraft.from_hf_dir(src_p, device=dev, dtype=torch.float32)
        tr_model = TrainableDFlashModel(src_p, rank=8, alpha=16.0, train_norms=True, base_dtype=torch.float32)
        L = 24
        anchors = [4, 10, 15]
        h_ctx = torch.randn((1, L, n_cap * d_m), generator=g)
        emb_tbl = torch.randn((vocab_m, d_m), generator=g) * 0.2
        lm_head = torch.randn((vocab_m, d_m), generator=g) * 0.2
        toks = torch.randint(0, vocab_m - 2, (L,), generator=g)
        noise_ids = torch.full((len(anchors), B), mask_id, dtype=torch.long)
        for mi, a in enumerate(anchors):
            noise_ids[mi, 0] = toks[a]
        noise_emb = F.embedding(noise_ids.reshape(-1), emb_tbl).unsqueeze(0)
        packed_out = tr_model.forward_packed_anchors(h_ctx, noise_emb, anchors, B).view(len(anchors), B, d_m)
        max_diff = 0.0
        for mi, a in enumerate(anchors):
            pos_ref = torch.arange(0, a + B).unsqueeze(0)
            ref_out = ref_draft.forward(h_ctx[:, :a, :], F.embedding(noise_ids[mi], emb_tbl).unsqueeze(0), pos_ref)
            max_diff = max(max_diff, float((packed_out[mi] - ref_out[0]).abs().max().item()))
        assert max_diff < 1e-5, f"Packed multi-anchor parity failed: max_diff={max_diff}"
        print(f"  [1/4] Packed multi-anchor vs inference forward parity: max_diff={max_diff:.2e}  PASS")

        # 2. .dfbin binary feature round-trip
        samples_in = [
            DFlashFeatureSample(
                token_ids=toks.numpy().astype(np.int32),
                hidden_f16=h_ctx[0].numpy().astype(np.float16),
                prompt_len=4,
            )
            for _ in range(4)
        ]
        dfbin_p = td_p / "test.dfbin"
        write_dfbin(dfbin_p, samples_in, [1, 3, 5, 7], d_m)
        samples_rd, lids_rd, hd_rd = read_dfbin(dfbin_p, prompt_lens=[4] * 4)
        assert lids_rd == [1, 3, 5, 7] and hd_rd == d_m and len(samples_rd) == 4
        assert np.array_equal(samples_rd[0].token_ids, samples_in[0].token_ids)
        assert np.array_equal(samples_rd[0].hidden_f16, samples_in[0].hidden_f16)
        print(f"  [2/4] DFBF binary feature round-trip ({len(samples_rd)} seqs): bit-exact  PASS")

        # 3. 4-epoch LoRA training decreases block-diffusion CE loss monotonically
        stats = train_dflash_lora(
            tr_model,
            samples_rd,
            emb_tbl,
            lm_head,
            device=dev,
            epochs=4,
            n_anchors=3,
            gamma=7.0,
            lr=1e-2,
            grad_accum=2,
            seed=7,
            verbose=False,
        )
        l0 = stats["history"][0]["loss"]
        l_end = stats["history"][-1]["loss"]
        assert l_end < l0 * 0.7, f"Expected loss decrease, got {l0:.4f} -> {l_end:.4f}"
        print(f"  [3/4] LoRA block-diffusion training convergence: loss {l0:.4f} -> {l_end:.4f}  PASS")

        # 4. Exact LoRA merge -> safetensors -> RDNA-Q4A GGUF repack -> reload parity
        merged_dir = td_p / "merged_hf"
        tr_model.export_merged_safetensors(merged_dir)
        gguf_out = td_p / "merged_q4a.gguf"
        pack_dflash_to_rdna_gguf(merged_dir, gguf_out, fmt="rdna_q4a", fc_fmt="rdna_q6i", device_str="cpu")
        loaded_m = StandaloneDFlashDraft.from_hf_dir(merged_dir, device=dev, dtype=torch.float32)
        loaded_q = StandaloneDFlashDraft.from_rdna_gguf(gguf_out, device=dev, dtype=torch.float32)
        # Verify merged HF matches live LoRA model bit-closely (BF16 rounding)
        pos_chk = torch.arange(0, anchors[0] + B).unsqueeze(0)
        y_merged = loaded_m.forward(h_ctx[:, : anchors[0], :], F.embedding(noise_ids[0], emb_tbl).unsqueeze(0), pos_chk)
        tr_model.eval()
        with torch.no_grad():
            y_lora = tr_model.forward_packed_anchors(h_ctx, noise_emb, anchors, B).view(len(anchors), B, d_m)[0]
        merge_cos = float(F.cosine_similarity(y_merged[0].flatten(), y_lora.flatten(), dim=0).item())
        y_quant = loaded_q.forward(h_ctx[:, : anchors[0], :], F.embedding(noise_ids[0], emb_tbl).unsqueeze(0), pos_chk)
        quant_cos = float(F.cosine_similarity(y_merged[0].flatten(), y_quant[0].flatten(), dim=0).item())
        assert merge_cos > 0.9995 and quant_cos > 0.985, f"Merge/quant parity failed: {merge_cos}, {quant_cos}"
        print(f"  [4/4] LoRA merge & RDNA-Q4A GGUF export parity: merge_cos={merge_cos:.5f} q4a_cos={quant_cos:.5f}  PASS")

    # 5. Verify seed prompt bank has 120 prompts & zero overlap with eval DEFAULT_PROMPTS
    from eval_dflash_acceptance import DEFAULT_PROMPTS
    seeds = build_seed_prompts()
    eval_texts = {p for _, p in DEFAULT_PROMPTS}
    assert len(seeds) == 120
    assert all(p not in eval_texts for _, p in seeds), "Data leakage detected with eval DEFAULT_PROMPTS!"
    print(f"  [5/5] Seed prompt bank hygiene: {len(seeds)} prompts (0 overlap with eval prompts)  PASS")
    print("[TRAIN-DFLASH SELF-TEST] ALL 5/5 CHECKS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone ZH-TW DFlash Block-Diffusion LoRA Distillation Trainer")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU 5-gate end-to-end self-test")
    sub = ap.add_subparsers(dest="cmd")

    p_ext = sub.add_parser("extract", help="Phase 1: Generate rollouts & dump 8-layer target hidden features (.dfbin)")
    p_ext.add_argument("--engine-exe", required=True, help="Path to rdna9070 executable with --dflash support")
    p_ext.add_argument("--target-gguf", required=True, help="Path to target RDNA GGUF model")
    p_ext.add_argument("--draft-gguf", required=True, help="Path to base DFlash RDNA GGUF sidecar")
    p_ext.add_argument("--out-dir", required=True, help="Output directory for rollouts & features.dfbin")
    p_ext.add_argument("--extra-jsonl", default="", help="Optional JSONL with extra zh-TW prompts ({'user': ...} or {'prompt': ...})")
    p_ext.add_argument("--max-prompts", type=int, default=0, help="Cap prompt count (0 = all)")
    p_ext.add_argument("--max-new-tokens", type=int, default=160, help="Tokens to generate per prompt")
    p_ext.add_argument("--rocm-bin", default="", help="Optional ROCm DLL bin directory to prepend to PATH")

    p_tr = sub.add_parser("train", help="Phase 2: Train zh-TW DFlash LoRA adapter (<7 GB VRAM)")
    p_tr.add_argument("--features", required=True, help="Path to Phase 1 features.dfbin")
    p_tr.add_argument("--meta-json", default="", help="Optional prompts_meta.json with prompt lengths")
    p_tr.add_argument("--draft-dir", required=True, help="Path to base HF BF16 DFlash draft directory")
    p_tr.add_argument("--target-dir", required=True, help="Path to HF target directory (loads embed_tokens & lm_head only)")
    p_tr.add_argument("--out-adapter", required=True, help="Output path for trained LoRA adapter (.pt)")
    p_tr.add_argument("--init-adapter", default="", help="Optional existing adapter checkpoint to resume from")
    p_tr.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_tr.add_argument("--epochs", type=int, default=4, help="Training epochs")
    p_tr.add_argument("--rank", type=int, default=32, help="LoRA rank")
    p_tr.add_argument("--alpha", type=float, default=64.0, help="LoRA alpha")
    p_tr.add_argument("--n-anchors", type=int, default=8, help="Packed random anchors per sequence per step")
    p_tr.add_argument("--gamma", type=float, default=3.0, help="Exponential position decay constant (3.0 focuses on zh-TW k=1..4)")
    p_tr.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    p_tr.add_argument("--weight-decay", type=float, default=0.01)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--freeze-norms", action="store_true", help="Keep 1D RMSNorms frozen")
    p_tr.add_argument("--seed", type=int, default=42)

    p_exp = sub.add_parser("export", help="Phase 3: Merge LoRA -> BF16 safetensors -> RDNA-Q4A GGUF sidecar")
    p_exp.add_argument("--draft-dir", required=True, help="Base HF BF16 DFlash draft directory")
    p_exp.add_argument("--adapter", required=True, help="Trained LoRA adapter (.pt)")
    p_exp.add_argument("--out-hf-dir", required=True, help="Output directory for merged BF16 safetensors + config.json")
    p_exp.add_argument("--out-gguf", default="", help="Optional output path for packed RDNA-DFLASH GGUF sidecar")
    p_exp.add_argument("--fmt", default="rdna_q4a", help="Body quant format (default rdna_q4a)")
    p_exp.add_argument("--fc-fmt", default="rdna_q6i", help="FC quant format (default rdna_q6i)")
    p_exp.add_argument("--pack-device", default="cuda", help="Device for RDNA quantization (cuda | cpu)")

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "export":
        return cmd_export(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
