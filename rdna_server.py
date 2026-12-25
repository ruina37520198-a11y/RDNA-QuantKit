#!/usr/bin/env python3
"""
RDNA-QuantKit Resident OpenAI-Compatible Server (v2.20.0)
  - Persistent rdna9070.exe --daemon (0 model reload, 0 per-request hipMalloc!)
  - Real-time Token-by-Token SSE Streaming (UTF-8 multi-byte safe + stop strings + delta.tool_calls)
  - Native OpenAI Tool Calling (tools, tool_choice=auto/none/required/named, role=tool, parallel_tool_calls)
    using Qwen3.5/3.8 native XML <tool_call><function=...><parameter=...> + llguidance enforcement
  - Full GPU Sampler (temperature, top_p, top_k, min_p, repeat/freq/pres penalties, seed)
  - Lossless MTP3 (K=3 unconstrained + grammar/tool-calling + Direct FF Injection) — exact greedy & Leviathan stochastic!
  - Zero-VRAM No-MTP Lossless K=3 N-gram + Direct-FF Speculative Decoding (greedy & Leviathan stochastic!)
  - FR-Spec 65K Tile-Subset Draft LM Head (+0.00 MiB weight VRAM, script/prompt/grammar-aware + automatic full-vocab fallback)
  - Native RDNA 4 Fused FP8 & INT8 WMMA Prefill (Fused SwiGLU + 0-Bank-Conflict XOR LDS + Single-X GDN AB) + Batched WMMA MTP KV Warmup
  - 0-ULP Unified Single-KV-Read Multi-Token Split-KV FlashAttention (K=1/K=2/K=3 bit-exact!)
  - llguidance Constrained Grammar (JSON Schema, json_object, GBNF, Lark, Regex)
    with 31 KB GPU bitmask, grammar IR cache, and compute_ff_tokens() fast-forward!
  - Multi-Slot (8-Slot LRU) Self-Contained Host-RAM Full Prefix Cache (GDN + FA KV + MTP KV, 0.00 MiB extra GPU VRAM!)
"""
from __future__ import annotations

import argparse
import asyncio
import codecs
import collections
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import llguidance
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))
from smoke_chat_27b import Qwen35GGUFTokenizer, qwen35_pretokenize

# Binary RPC opcodes (must match rdna_daemon.cuh!)
D_CMD_INFO             = 1
D_CMD_RESET            = 2
D_CMD_CKPT_SAVE        = 3
D_CMD_CKPT_RESTORE     = 4
D_CMD_PREFILL          = 5
D_CMD_SAMPLE_LAST      = 6
D_CMD_STEP_K1          = 7
D_CMD_MTP_INIT_DRAFT   = 8
D_CMD_MTP_VERIFY_STEP  = 9
D_CMD_MTP_COMMIT_DRAFT = 10
D_CMD_SHUTDOWN         = 11
D_CMD_MTP3_INIT_DRAFT   = 12
D_CMD_MTP3_VERIFY_STEP  = 13
D_CMD_MTP3_COMMIT_DRAFT = 14
D_CMD_SET_DRAFT_TILES   = 15
D_CMD_TRUNK_VERIFY_K3   = 16
D_CMD_CKPT_DROP         = 17
D_CMD_GET_LOGITS        = 18
D_CMD_DFLASH_DRAFT      = 19
D_CMD_DFLASH_VERIFY     = 20
D_CMD_SET_ATTN_FOCUS    = 21
D_CMD_BURST_DECODE      = 22
D_CMD_BURST_MTP3        = 23
DRAFT_SUB_TILES         = 2048
MAX_HOST_CKPT_BYTES     = int(2.5 * 1024 * 1024 * 1024)  # 2.5 GiB soft Host-RAM prefix-cache cap
ATTN_FOCUS_MAX_SPANS    = 16
ATTN_FOCUS_MAX_BOOST    = 4.0
ATTN_FOCUS_MAX_GAMMA    = 2.0
_ATTN_FOCUS_INIT_LOCK   = threading.Lock()
_CKPT_FOCUS_UNBOOSTED: Tuple[bytes, int] = (b"", 0)


def parse_attn_focus_layers(
    spec: Union[str, Sequence[int], None],
    n_fa_layers: int,
) -> Tuple[int, int, str]:
    """Parse FA layer selection preset or explicit index list into (mask_lo, mask_hi, normalized_spec).

    Presets (relative to the model's Full Attention layers 0..n_fa_layers-1):
      - 'mid-late' (default): skip earliest 25% syntax FA layers ([n_fa // 4 .. n_fa - 1])
      - 'all': all FA layers ([0 .. n_fa - 1])
      - 'late': upper half ([n_fa // 2 .. n_fa - 1])
      - 'mid': middle 50% ([n_fa // 4 .. max(n_fa // 4 + 1, 3*n_fa // 4) - 1])
      - 'none': no layers (0, 0)
      - '2,3,4,5' or [2, 3, 4, 5]: explicit FA layer indices
    """
    n_fa = max(1, min(64, int(n_fa_layers)))
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        spec = "mid-late"

    indices: List[int]
    norm_spec: str
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s == "none":
            return 0, 0, "none"
        if s == "all":
            indices = list(range(n_fa))
            norm_spec = "all"
        elif s == "mid-late":
            start = (n_fa // 4) if n_fa >= 4 else 0
            indices = list(range(start, n_fa))
            norm_spec = "mid-late"
        elif s == "late":
            start = n_fa // 2
            indices = list(range(start, n_fa))
            norm_spec = "late"
        elif s == "mid":
            start = (n_fa // 4) if n_fa >= 4 else 0
            end = max(start + 1, (3 * n_fa) // 4)
            indices = list(range(start, min(n_fa, end)))
            norm_spec = "mid"
        else:
            parts = [p.strip() for p in s.split(",") if p.strip()]
            if not parts:
                raise ValueError("Invalid attention focus layers: empty specification")
            parsed: List[int] = []
            for part in parts:
                try:
                    idx = int(part)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid attention focus layers '{spec}': expected preset "
                        "(mid-late/all/late/mid/none) or comma-separated integers"
                    ) from exc
                if idx < 0 or idx >= n_fa:
                    raise ValueError(f"Attention focus FA layer index {idx} out of range [0, {n_fa})")
                parsed.append(idx)
            indices = sorted(set(parsed))
            norm_spec = ",".join(str(i) for i in indices)
    elif isinstance(spec, (list, tuple)):
        parsed = []
        for x in spec:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError("Invalid attention focus layers: list elements must be integers")
            if x < 0 or x >= n_fa:
                raise ValueError(f"Attention focus FA layer index {x} out of range [0, {n_fa})")
            parsed.append(x)
        indices = sorted(set(parsed))
        norm_spec = ",".join(str(i) for i in indices) if indices else "none"
    else:
        raise ValueError("Invalid attention focus layers: expected preset string or list of integers")

    mask = 0
    for idx in indices:
        mask |= (1 << idx)
    return mask & 0xFFFFFFFF, (mask >> 32) & 0xFFFFFFFF, norm_spec


def _parse_strict_float_field(raw: Dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    val = raw.get(key, default)
    if val is None:
        val = default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid attention focus '{key}': expected number in [{lo}, {hi}]")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"Invalid attention focus '{key}': numeric overflow") from exc
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"Invalid attention focus '{key}': must be finite in [{lo}, {hi}], got {val!r}")
    return fv


def normalize_attn_focus_config(
    raw: Optional[Dict[str, Any]],
    n_fa_layers: int = 8,
) -> Dict[str, Any]:
    """Validate and normalize universal System Prompt Attention Focus configuration."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Invalid attention_focus config: expected JSON object or null")

    boost = _parse_strict_float_field(raw, "system_prompt_boost", 0.0, 0.0, ATTN_FOCUS_MAX_BOOST)
    gamma = _parse_strict_float_field(raw, "gamma", 0.0, 0.0, ATTN_FOCUS_MAX_GAMMA)
    ref_len = _parse_strict_float_field(raw, "ref_len", 1024.0, 1.0, 1e7)
    max_boost = _parse_strict_float_field(raw, "max_boost", 2.5, 0.0, ATTN_FOCUS_MAX_BOOST)
    if boost > max_boost:
        raise ValueError(
            f"Invalid attention focus config: system_prompt_boost ({boost}) exceeds max_boost ({max_boost})"
        )

    skip_raw = raw.get("skip_sink_tokens", 4)
    if skip_raw is None:
        skip_raw = 4
    if isinstance(skip_raw, bool) or not isinstance(skip_raw, int) or skip_raw < 0 or skip_raw > 32:
        raise ValueError("Invalid attention focus 'skip_sink_tokens': expected integer in [0, 32]")

    en_raw = raw.get("enabled")
    if en_raw is None:
        enabled = boost > 0.0
    elif isinstance(en_raw, bool):
        enabled = en_raw
    else:
        raise ValueError("Invalid attention focus 'enabled': expected boolean")

    mask_lo, mask_hi, norm_layers = parse_attn_focus_layers(raw.get("layers", "mid-late"), n_fa_layers)
    return {
        "enabled": bool(enabled),
        "system_prompt_boost": boost,
        "gamma": gamma,
        "ref_len": ref_len,
        "max_boost": max_boost,
        "layers": norm_layers,
        "layer_mask_lo": mask_lo,
        "layer_mask_hi": mask_hi,
        "skip_sink_tokens": int(skip_raw),
    }


def _span_min_q_pos(span: Sequence[Any]) -> int:
    """Return effective min_q_pos for a 3-tuple (start, end, boost) or 4-tuple (start, end, boost, min_q_pos)."""
    if len(span) == 4:
        return max(int(span[1]), int(span[3]))
    return int(span[1])


def _serialize_attn_focus_wire(
    spans: Sequence[Union[Tuple[int, int, float], Tuple[int, int, float, int]]] = (),
    layer_mask_lo: int = 0,
    layer_mask_hi: int = 0,
    gamma_ln: float = 0.0,
    ref_len: float = 1024.0,
    max_boost_ln: float = 2.5,
    *,
    include_min_q_pos: Optional[bool] = None,
) -> bytes:
    """Validate and serialize D_CMD_SET_ATTN_FOCUS wire payload (b'' when disabled).

    Accepts both 3-tuple spans (start, end, boost) and v2 4-tuple spans (start, end, boost, min_q_pos)
    where min_q_pos >= end prevents premature boosting of footer tokens inside [end, min_q_pos).
    Emits compact legacy 12B/span (<2if) when all min_q_pos == end (unless include_min_q_pos=True),
    and extended 16B/span (<3if: start, end, min_q_pos, boost) when any min_q_pos > end
    (unless include_min_q_pos=False for legacy v2.19.0 daemons without caps&256).
    """
    if len(spans) > ATTN_FOCUS_MAX_SPANS:
        raise ValueError(
            f"Attention focus exceeds maximum {ATTN_FOCUS_MAX_SPANS} spans (got {len(spans)})"
        )
    valid_spans: List[Tuple[int, int, float, int]] = []
    for idx, item in enumerate(spans):
        if not isinstance(item, (tuple, list)) or len(item) not in (3, 4):
            raise ValueError(
                f"Invalid attention focus span[{idx}]: expected 3-tuple (start, end, boost) "
                "or 4-tuple (start, end, boost, min_q_pos)"
            )
        if len(item) == 3:
            s_raw, e_raw, b_raw = item
            mq_raw = e_raw
        else:
            s_raw, e_raw, b_raw, mq_raw = item
        if (
            isinstance(s_raw, bool) or not isinstance(s_raw, int)
            or isinstance(e_raw, bool) or not isinstance(e_raw, int)
            or isinstance(mq_raw, bool) or not isinstance(mq_raw, int)
        ):
            raise ValueError(f"Invalid attention focus span[{idx}]: start/end/min_q_pos must be integers")
        if isinstance(b_raw, bool) or not isinstance(b_raw, (int, float)):
            raise ValueError(f"Invalid attention focus span[{idx}]: boost must be a finite number")
        try:
            b_val = float(b_raw)
        except OverflowError as exc:
            raise ValueError(f"Invalid attention focus span[{idx}]: boost overflow") from exc
        if s_raw < 0 or e_raw <= s_raw or e_raw > 0x7FFFFFFF:
            raise ValueError(
                f"Invalid attention focus span[{idx}]: require 0 <= start < end <= 2147483647, got [{s_raw}, {e_raw})"
            )
        if mq_raw < e_raw or mq_raw > 0x7FFFFFFF:
            raise ValueError(
                f"Invalid attention focus span[{idx}]: require end <= min_q_pos <= 2147483647, got min_q_pos={mq_raw} < end={e_raw}"
            )
        if not math.isfinite(b_val) or b_val <= 0.0 or b_val > ATTN_FOCUS_MAX_BOOST:
            raise ValueError(
                f"Invalid attention focus span[{idx}]: boost must be finite in (0, {ATTN_FOCUS_MAX_BOOST}], got {b_raw!r}"
            )
        b_f32 = struct.unpack("<f", struct.pack("<f", b_val))[0]
        if not math.isfinite(b_f32) or b_f32 <= 0.0:
            raise ValueError(
                f"Invalid attention focus span[{idx}]: boost {b_raw!r} underflows float32 to 0"
            )
        valid_spans.append((s_raw, e_raw, b_f32, mq_raw))

    if isinstance(layer_mask_lo, bool) or not isinstance(layer_mask_lo, int) or isinstance(layer_mask_hi, bool) or not isinstance(layer_mask_hi, int):
        raise ValueError("Invalid attention focus layer mask: expected integer bitmasks")
    if layer_mask_lo < 0 or layer_mask_lo > 0xFFFFFFFF or layer_mask_hi < 0 or layer_mask_hi > 0xFFFFFFFF:
        raise ValueError("Invalid attention focus layer mask: each 32-bit word must be in [0, 0xFFFFFFFF]")
    m_lo = layer_mask_lo
    m_hi = layer_mask_hi
    if not valid_spans or (m_lo == 0 and m_hi == 0):
        return b""

    for s_name, s_val in (("gamma", gamma_ln), ("ref_len", ref_len), ("max_boost", max_boost_ln)):
        if isinstance(s_val, bool) or not isinstance(s_val, (int, float)):
            raise ValueError(f"Invalid attention focus '{s_name}': expected finite number")
    try:
        g_v = float(gamma_ln)
        r_v = float(ref_len)
        mx_v = float(max_boost_ln)
    except OverflowError as exc:
        raise ValueError("Invalid attention focus scalar: numeric overflow") from exc
    if not math.isfinite(g_v) or g_v < 0.0 or g_v > ATTN_FOCUS_MAX_GAMMA:
        raise ValueError(f"Invalid attention focus gamma: {gamma_ln!r}")
    if not math.isfinite(r_v) or r_v < 1.0 or r_v > 1e7:
        raise ValueError(f"Invalid attention focus ref_len: {ref_len!r}")
    if not math.isfinite(mx_v) or mx_v < 0.0 or mx_v > ATTN_FOCUS_MAX_BOOST:
        raise ValueError(f"Invalid attention focus max_boost: {max_boost_ln!r}")
    mx_f32 = struct.unpack("<f", struct.pack("<f", mx_v))[0]
    for idx, (_, _, b_val, _) in enumerate(valid_spans):
        if b_val > mx_f32:
            raise ValueError(
                f"Invalid attention focus span[{idx}]: boost ({b_val}) exceeds max_boost ({mx_f32})"
            )

    hdr = struct.pack("<3I3f", len(valid_spans), m_lo, m_hi, g_v, r_v, mx_v)
    any_ext = any(mq > e for _, e, _, mq in valid_spans)
    use_v2 = bool(include_min_q_pos) if include_min_q_pos is not None else any_ext
    if use_v2:
        span_bytes = b"".join(struct.pack("<3if", s, e, mq, b) for s, e, b, mq in valid_spans)
    else:
        span_bytes = b"".join(struct.pack("<2if", s, e, b) for s, e, b, _ in valid_spans)
    return hdr + span_bytes


def _causal_focus_tag_for_prefix(
    payload: Optional[Tuple[Sequence[Any], int, int, float, float, float]],
    eff_enable_pos: int,
    pos: int,
) -> Tuple[bytes, int]:
    """[P1-4] Compute the causal checkpoint focus tag for prefix [0..pos).

    A focus span only alters queries at q_pos >= max(span.min_q_pos, eff_enable_pos).
    Inside prefix [0..pos) (queries 0..pos-1), ONLY spans with span_mq < pos are causally active!
    Filtering out post-prefix spans (e.g. per-turn user/RAG spans after hist_prefix_len)
    restores 100% _turn_slots multi-turn KV cache hits while preserving exact causal soundness.
    """
    if payload is None or pos <= eff_enable_pos:
        return _CKPT_FOCUS_UNBOOSTED
    spans, m_lo, m_hi, gamma_ln, ref_len, max_boost_ln = payload
    active_spans = []
    min_active_en = 1 << 62
    for sp in spans:
        sp_mq = max(_span_min_q_pos(sp), int(eff_enable_pos))
        if sp_mq < pos:
            active_spans.append(sp)
            if sp_mq < min_active_en:
                min_active_en = sp_mq
    if not active_spans:
        return _CKPT_FOCUS_UNBOOSTED
    wire = _serialize_attn_focus_wire(
        spans=active_spans,
        layer_mask_lo=m_lo,
        layer_mask_hi=m_hi,
        gamma_ln=gamma_ln,
        ref_len=ref_len,
        max_boost_ln=max_boost_ln,
    )
    if not wire:
        return _CKPT_FOCUS_UNBOOSTED
    return (wire, int(min_active_en))


def _find_subsequence_kmp(haystack: Sequence[int], needle: Sequence[int]) -> int:
    """Linear-time O(N + M) exact token subsequence search with zero slice allocations."""
    n = len(haystack)
    m = len(needle)
    if m == 0 or m > n:
        return -1
    if m == 1:
        target = needle[0]
        for idx, tok in enumerate(haystack):
            if tok == target:
                return idx
        return -1
    lps = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and needle[i] != needle[j]:
            j = lps[j - 1]
        if needle[i] == needle[j]:
            j += 1
            lps[i] = j
    j = 0
    for i in range(n):
        while j > 0 and haystack[i] != needle[j]:
            j = lps[j - 1]
        if haystack[i] == needle[j]:
            j += 1
            if j == m:
                return i - m + 1
    return -1


def _get_ckpt_focus_map(daemon: Any) -> Dict[int, Tuple[bytes, int]]:
    fmap = getattr(daemon, "checkpoint_focus", None)
    if fmap is None:
        fmap = {}
        daemon.checkpoint_focus = fmap
    return fmap


def normalize_request_attn_focus_spans(raw: Any, max_ctx: int) -> List[Dict[str, Any]]:
    """Validate optional per-request explicit attention_focus span entries."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("Invalid 'attention_focus': expected list of span objects or config object")
    if len(raw) > ATTN_FOCUS_MAX_SPANS:
        raise ValueError(f"Invalid 'attention_focus': at most {ATTN_FOCUS_MAX_SPANS} spans supported")
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid 'attention_focus[{idx}]': expected object")
        boost = _parse_strict_float_field(item, "boost", 1.0, 0.0, ATTN_FOCUS_MAX_BOOST)
        has_text = "text" in item and item["text"] is not None
        has_pos = ("start" in item and item["start"] is not None) or ("end" in item and item["end"] is not None)
        if has_text and has_pos:
            raise ValueError(f"Invalid 'attention_focus[{idx}]': specify either 'text' or ('start','end'), not both")
        if has_text:
            txt = item["text"]
            if not isinstance(txt, str) or not txt:
                raise ValueError(f"Invalid 'attention_focus[{idx}].text': expected non-empty string")
            out.append({"text": txt, "boost": boost})
        elif has_pos:
            st = item.get("start")
            en = item.get("end")
            if isinstance(st, bool) or not isinstance(st, int) or isinstance(en, bool) or not isinstance(en, int):
                raise ValueError(f"Invalid 'attention_focus[{idx}]': 'start' and 'end' must be integers")
            if st < 0 or en <= st or en > max_ctx:
                raise ValueError(
                    f"Invalid 'attention_focus[{idx}]': require 0 <= start < end <= {max_ctx}, got [{st}, {en})"
                )
            out.append({"start": st, "end": en, "boost": boost})
        else:
            raise ValueError(f"Invalid 'attention_focus[{idx}]': require 'text' or ('start','end')")
    return out


def compute_system_prompt_focus_span(
    prompt_text: str,
    prompt_ids: Sequence[int],
    sys_end_char: int,
    sys_prefix_len: int,
    encode_fn: Callable[[str], List[int]],
    skip_sink_tokens: int = 4,
) -> Optional[Tuple[int, int]]:
    """Compute semantic [start_tok, end_tok) covering the System Prompt while skipping Attention Sinks & ChatML markers."""
    if sys_prefix_len <= 0 or sys_prefix_len > len(prompt_ids):
        return None
    header_len = 0
    for hdr in ("<s><|im_start|>system\n", "<|im_start|>system\n"):
        if prompt_text.startswith(hdr):
            h_ids = encode_fn(hdr)
            if h_ids and len(h_ids) <= sys_prefix_len and list(prompt_ids[: len(h_ids)]) == h_ids:
                header_len = len(h_ids)
            break
    start_tok = max(int(skip_sink_tokens), header_len)

    footer_len = 0
    if 0 < sys_end_char <= len(prompt_text) and prompt_text[:sys_end_char].endswith("<|im_end|>\n"):
        f_ids = encode_fn("<|im_end|>\n")
        if f_ids and len(f_ids) < sys_prefix_len and list(prompt_ids[sys_prefix_len - len(f_ids) : sys_prefix_len]) == f_ids:
            footer_len = len(f_ids)
    end_tok = sys_prefix_len - footer_len
    if start_tok >= end_tok:
        return None
    return (start_tok, end_tok)


def _pack_sampler(
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    top_k: int = 0,
    rep_penalty: float = 1.0,
    freq_penalty: float = 0.0,
    pres_penalty: float = 0.0,
    seed: int = 42,
) -> bytes:
    return struct.pack(
        "<fffifffQ",
        float(temperature),
        float(top_p),
        float(min_p),
        int(top_k),
        float(rep_penalty),
        float(freq_penalty),
        float(pres_penalty),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
    )


def _hist_arrays(recent_tokens: collections.deque) -> Tuple[bytes, bytes, int]:
    if not recent_tokens:
        return b"", b"", 0
    cnt = collections.Counter(recent_tokens)
    ids = list(cnt.keys())
    cnts = [cnt[k] for k in ids]
    n = len(ids)
    return struct.pack(f"<{n}i", *ids), struct.pack(f"<{n}i", *cnts), n


def _mask_to_u32_bytes(bm: Optional[bytes], max_words: int = 0) -> Tuple[bytes, int]:
    if not bm:
        return b"", 0
    rem = len(bm) & 3
    if rem:
        bm = bm + (b"\x00" * (4 - rem))
    n_words = len(bm) // 4
    if max_words > 0 and n_words > max_words:
        bm = bm[: max_words * 4]
        n_words = max_words
    return bm, n_words


class GrammarMatcherError(RuntimeError):
    """Raised when llguidance enters an internal lexer/parser error state mid-generation."""


def _assert_matcher_ok(matcher: Any) -> None:
    """Fail loudly (privacy-safe) if llguidance entered an error state instead of faking finish_reason='stop'."""
    if matcher is not None and matcher.is_error():
        try:
            reason = str(matcher.stop_reason())
        except Exception:
            reason = "GrammarError"
        raise GrammarMatcherError(f"Grammar matcher error ({reason})")


def _mask_allows(bm: Optional[bytes], tok: int) -> bool:
    """Check if tok is permitted by llguidance little-endian bitmask BEFORE calling consume_token()."""
    if bm is None:
        return True
    if tok < 0:
        return False
    bi = tok >> 3
    return bi < len(bm) and bool(bm[bi] & (1 << (tok & 7)))


def _mask_ban_tokens(bm: Optional[bytes], n_vocab: int, ban_ids: Set[int]) -> Optional[bytes]:
    """Return a little-endian bitmask with ban_ids cleared (preserving bm if clearing would empty it)."""
    if not ban_ids or n_vocab <= 0:
        return bm
    n_words = (n_vocab + 31) // 32
    ba = bytearray(b"\xff" * (n_words * 4)) if bm is None else bytearray(bm)
    n_bytes = len(ba)
    for tid in ban_ids:
        if 0 <= tid < n_vocab:
            bi = tid >> 3
            if bi < n_bytes:
                ba[bi] &= ~(1 << (tid & 7))
    if not any(ba):
        return bm
    return bytes(ba)


class IncrementalNgramIndex:
    """B6: Persistent, truncatable, rollback-safe trigram index for zero-VRAM K=3 N-gram speculation.
    Invariant: after any sequence of push/truncate/fork/sync operations, `seq`, `ng3`, and `propose()`
    are 100% identical to rebuilding from scratch on `committed_tokens + [cur_tok]`."""

    def __init__(self, max_scan_cands: int = 12) -> None:
        self.max_scan_cands = max(1, int(max_scan_cands))
        self.seq: List[int] = []
        self.ng3: Dict[Tuple[int, int, int], List[int]] = {}
        self.total_pushed: int = 0
        self.total_truncated: int = 0
        self.total_reused: int = 0

    def reset(self) -> None:
        self.seq.clear()
        self.ng3.clear()

    def push(self, tok: int) -> None:
        idx = len(self.seq)
        self.seq.append(tok)
        self.total_pushed += 1
        if idx >= 3:
            k = (self.seq[idx - 3], self.seq[idx - 2], self.seq[idx - 1])
            lst = self.ng3.get(k)
            if lst is None:
                self.ng3[k] = [idx]
            else:
                lst.append(idx)

    def truncate(self, new_len: int) -> None:
        target = max(0, int(new_len))
        cur_len = len(self.seq)
        if target >= cur_len:
            return
        if target == 0:
            self.total_truncated += cur_len
            self.seq.clear()
            self.ng3.clear()
            return
        for idx in range(cur_len - 1, target - 1, -1):
            if idx >= 3:
                k = (self.seq[idx - 3], self.seq[idx - 2], self.seq[idx - 1])
                lst = self.ng3.get(k)
                if lst:
                    lst.pop()
                    if not lst:
                        del self.ng3[k]
            self.seq.pop()
            self.total_truncated += 1

    def _lcp_len(self, committed: List[int]) -> int:
        seq = self.seq
        n = min(len(seq), len(committed))
        if n == 0:
            return 0
        if seq[:n] == committed[:n]:
            return n
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if seq[:mid] == committed[:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def sync(self, committed_tokens: List[int], target_cur: Optional[int] = None) -> None:
        comm_n = len(committed_tokens)
        if target_cur is not None and len(self.seq) == comm_n + 1 and self.seq[-1] == target_cur:
            if comm_n == 0 or self.seq[:comm_n] == committed_tokens:
                self.total_reused += len(self.seq)
                return
        lcp = self._lcp_len(committed_tokens)
        if lcp < len(self.seq):
            self.truncate(lcp)
        self.total_reused += lcp
        for i in range(lcp, comm_n):
            self.push(committed_tokens[i])
        if target_cur is not None:
            self.push(target_cur)

    def propose(self, extra_tok: Optional[int] = None) -> Tuple[Optional[int], Optional[int]]:
        seq = self.seq
        n_cur = len(seq)
        if extra_tok is None:
            if n_cur < 4:
                return None, None
            k = (seq[n_cur - 3], seq[n_cur - 2], seq[n_cur - 1])
            cands = self.ng3.get(k)
            if not cands:
                return None, None
            tail = cands[-self.max_scan_cands :] if len(cands) > self.max_scan_cands else cands
            best_pos = -1
            best_mlen = 0
            for pos in reversed(tail):
                if pos >= n_cur:
                    continue
                mlen = 3
                while mlen < 8 and pos - mlen - 1 >= 0 and n_cur - mlen - 1 >= 0:
                    if seq[pos - mlen - 1] == seq[n_cur - mlen - 1]:
                        mlen += 1
                    else:
                        break
                if mlen > best_mlen:
                    best_mlen = mlen
                    best_pos = pos
                    if mlen >= 6:
                        break
            if best_pos < 0:
                return None, None
            c1 = seq[best_pos]
            c2 = seq[best_pos + 1] if (best_pos + 1 < n_cur) else None
            return c1, c2
        if n_cur < 3:
            return None, None
        k = (seq[n_cur - 2], seq[n_cur - 1], extra_tok)
        cands = self.ng3.get(k)
        if not cands:
            return None, None
        pos = cands[-1]
        return (seq[pos] if pos < n_cur else None), None


class _MatcherCacheNode:
    __slots__ = ("parent", "children", "bm", "ff")

    def __init__(self, parent: Optional["_MatcherCacheNode"] = None) -> None:
        self.parent = parent
        self.children: Dict[int, "_MatcherCacheNode"] = {}
        self.bm: Optional[bytes] = None
        self.ff: Optional[Tuple[int, ...]] = None


class _CachedLLMatcher:
    """B13: State-keyed bounded bitmask & forced-token cache wrapping llguidance.LLMatcher.
    Eliminates duplicate bitmask/FF recomputations across speculative lookahead + rollback + commit
    while guaranteeing identical allowed token sets on consume_token, rollback, reset, EOS, and errors."""

    def __init__(self, inner: Any, max_payload_entries: int = 32, max_parent_depth: int = 64) -> None:
        self._inner = inner
        self._max_payload_entries = max(4, int(max_payload_entries))
        self._max_parent_depth = max(8, int(max_parent_depth))
        self._cur = _MatcherCacheNode()
        self._depth = 0
        self._payload_lru: "collections.OrderedDict[int, _MatcherCacheNode]" = collections.OrderedDict()
        self.bm_hits: int = 0
        self.bm_misses: int = 0
        self.ff_hits: int = 0
        self.ff_misses: int = 0

    def _clear_cache(self) -> None:
        self._cur = _MatcherCacheNode()
        self._depth = 0
        self._payload_lru.clear()

    def _touch_payload(self, node: _MatcherCacheNode) -> None:
        nid = id(node)
        self._payload_lru[nid] = node
        self._payload_lru.move_to_end(nid)
        while len(self._payload_lru) > self._max_payload_entries:
            _, victim = self._payload_lru.popitem(last=False)
            if victim is not self._cur:
                victim.bm = None
                victim.ff = None

    def _advance_node(self, tok: int) -> None:
        nxt = self._cur.children.get(tok)
        if nxt is None:
            nxt = _MatcherCacheNode(parent=self._cur)
            self._cur.children[tok] = nxt
        self._cur = nxt
        self._depth += 1
        if self._depth > self._max_parent_depth * 2:
            anc: Optional[_MatcherCacheNode] = self._cur
            steps = 0
            while anc is not None and steps < self._max_parent_depth:
                anc = anc.parent
                steps += 1
            if anc is not None:
                anc.parent = None
                self._depth = self._max_parent_depth

    def compute_bitmask(self) -> bytes:
        if self._inner.is_error():
            return self._inner.compute_bitmask()
        cached = self._cur.bm
        if cached is not None:
            self.bm_hits += 1
            self._touch_payload(self._cur)
            return cached
        bm = self._inner.compute_bitmask()
        self.bm_misses += 1
        if not self._inner.is_error():
            self._cur.bm = bm
            self._touch_payload(self._cur)
        return bm

    def compute_ff_tokens(self) -> List[int]:
        if self._inner.is_error():
            return self._inner.compute_ff_tokens()
        cached = self._cur.ff
        if cached is not None:
            self.ff_hits += 1
            self._touch_payload(self._cur)
            return list(cached)
        ff = self._inner.compute_ff_tokens()
        self.ff_misses += 1
        if not self._inner.is_error():
            self._cur.ff = tuple(ff)
            self._touch_payload(self._cur)
        return list(ff)

    def consume_token(self, tok: int) -> bool:
        ok = self._inner.consume_token(tok)
        if ok and not self._inner.is_error():
            self._advance_node(int(tok))
        elif self._inner.is_error():
            self._clear_cache()
        return ok

    def consume_tokens(self, toks: List[int]) -> bool:
        ok = self._inner.consume_tokens(toks)
        if ok and not self._inner.is_error():
            for t in toks:
                self._advance_node(int(t))
        else:
            self._clear_cache()
        return ok

    def try_consume_tokens(self, toks: List[int]) -> int:
        n = self._inner.try_consume_tokens(toks)
        if n > 0 and not self._inner.is_error():
            for t in toks[:n]:
                self._advance_node(int(t))
        elif self._inner.is_error():
            self._clear_cache()
        return n

    def rollback(self, n: int) -> bool:
        ok = self._inner.rollback(n)
        if ok and not self._inner.is_error() and n >= 0:
            cur: Optional[_MatcherCacheNode] = self._cur
            for _ in range(int(n)):
                if cur is None:
                    break
                cur = cur.parent
            if cur is None:
                self._clear_cache()
            else:
                self._cur = cur
                self._depth = max(0, self._depth - int(n))
        else:
            self._clear_cache()
        return ok

    def reset(self) -> Any:
        res = self._inner.reset()
        self._clear_cache()
        return res

    def deep_copy(self) -> "_CachedLLMatcher":
        return _CachedLLMatcher(
            self._inner.deep_copy(),
            max_payload_entries=self._max_payload_entries,
            max_parent_depth=self._max_parent_depth,
        )

    def cache_stats(self) -> Dict[str, int]:
        return {
            "bm_hits": self.bm_hits,
            "bm_misses": self.bm_misses,
            "ff_hits": self.ff_hits,
            "ff_misses": self.ff_misses,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# ============================================================================
# Native OpenAI Tool Calling Helpers (Qwen3.5/3.8 XML + llguidance Lark)
# ============================================================================

_QWEN_TOOL_INSTRUCTIONS = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)

_MINICPM5_TOOL_INSTRUCTIONS = (
    '\n</tools>\n\nTool usage guidelines:\n'
    '- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n'
    '- When calling a function, return an XML object within <function ... </function> using:\n'
    '<function name="function-name"><param name="param-name">param-value</param></function>\n'
    '- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: '
    '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
)


def _render_msg_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _normalize_tools(tools_raw: Any) -> List[Dict[str, Any]]:
    if tools_raw is None:
        return []
    if not isinstance(tools_raw, list):
        raise ValueError("tools must be a list of tool definitions")
    out: List[Dict[str, Any]] = []
    for item in tools_raw:
        if not isinstance(item, dict):
            raise ValueError("Each item in 'tools' must be a JSON object")
        if "function" in item:
            fn_raw = item["function"]
            if not isinstance(fn_raw, dict):
                raise ValueError("Each tool.function must be a JSON object")
            fn = dict(fn_raw)
            fn_name = fn.get("name")
            if not isinstance(fn_name, str) or not fn_name.strip() or any(c.isspace() or c in "<>" for c in fn_name):
                raise ValueError("Each tool.function must specify a non-empty valid string 'name'")
            params_obj = fn.get("parameters")
            if params_obj is not None and not isinstance(params_obj, dict):
                raise ValueError("Each tool.function.parameters must be a JSON object")
            if isinstance(params_obj, dict) and isinstance(params_obj.get("properties"), dict):
                for p_name in params_obj["properties"].keys():
                    if not isinstance(p_name, str) or not p_name.strip() or any(c.isspace() or c in "<>" for c in p_name):
                        raise ValueError("Each tool parameter name must be a non-empty string without whitespace or angle brackets")
            out.append({"type": "function", "function": fn})
        elif isinstance(item.get("name"), str) and item["name"].strip():
            fn_name = item["name"]
            if any(c.isspace() or c in "<>" for c in fn_name):
                raise ValueError("Each tool definition must specify a valid string 'name'")
            params_obj = item.get("parameters", {"type": "object", "properties": {}})
            if params_obj is not None and not isinstance(params_obj, dict):
                raise ValueError("Each tool definition 'parameters' must be a JSON object")
            if isinstance(params_obj, dict) and isinstance(params_obj.get("properties"), dict):
                for p_name in params_obj["properties"].keys():
                    if not isinstance(p_name, str) or not p_name.strip() or any(c.isspace() or c in "<>" for c in p_name):
                        raise ValueError("Each tool parameter name must be a non-empty string without whitespace or angle brackets")
            fn = {
                "name": fn_name,
                "description": item.get("description", ""),
                "parameters": params_obj if params_obj is not None else {"type": "object", "properties": {}},
            }
            out.append({"type": "function", "function": fn})
        else:
            raise ValueError("Each tool definition must specify a non-empty 'function.name'")
    return out


def _resolve_tool_choice(tools: List[Dict[str, Any]], tool_choice_raw: Any) -> Tuple[str, Optional[str]]:
    tool_names = {t["function"]["name"] for t in tools}
    if not tools:
        if tool_choice_raw in (None, "none", "auto"):
            return "none", None
        raise ValueError("tool_choice cannot force a tool when 'tools' is empty")
    if tool_choice_raw is None or tool_choice_raw == "auto":
        return "auto", None
    if tool_choice_raw == "none":
        return "none", None
    if tool_choice_raw == "required":
        return "required", None
    if isinstance(tool_choice_raw, dict):
        fn_obj = tool_choice_raw.get("function")
        name = fn_obj.get("name") if isinstance(fn_obj, dict) else tool_choice_raw.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"Invalid tool_choice object: {tool_choice_raw!r}")
        if name not in tool_names:
            raise ValueError(f"tool_choice function {name!r} is not present in 'tools'")
        return "function", name
    if isinstance(tool_choice_raw, str) and tool_choice_raw in tool_names:
        return "function", tool_choice_raw
    raise ValueError(f"Unsupported tool_choice: {tool_choice_raw!r}")


def _format_xml_param_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _format_minicpm5_param_value(val: Any) -> str:
    s = _format_xml_param_value(val)
    if isinstance(val, str) and ("<" in s or "&" in s or "\n" in s):
        return "<![CDATA[" + s.replace("]]>", "]]]]><![CDATA[>") + "]]>"
    return s


_RE_CDATA_SEG = re.compile(r"<!\[CDATA\[([\s\S]*?)\]\]>")


def _strip_cdata(raw_val: str) -> str:
    s = raw_val.strip()
    if s.startswith("<![CDATA[") and s.endswith("]]>"):
        parts = _RE_CDATA_SEG.findall(s)
        if parts and "".join(f"<![CDATA[{p}]]>" for p in parts) == s:
            return "".join(parts)
    return raw_val


def _coerce_param_value(
    raw_val: str, schema: Optional[Dict[str, Any]], root_defs: Optional[Dict[str, Any]] = None
) -> Any:
    if not isinstance(schema, dict):
        schema = {}
    s_strip = raw_val.strip()
    _, non_null, nullable = _unwrap_nullable_schema(schema, root_defs or {})
    if nullable and s_strip == "null":
        return None
    t: Optional[str] = non_null[0] if len(non_null) == 1 else ("null" if (nullable and not non_null) else None)
    if t == "string":
        return raw_val
    if t == "integer":
        try:
            return int(s_strip)
        except ValueError:
            try:
                f = float(s_strip)
                return int(f) if f.is_integer() else raw_val
            except ValueError:
                return raw_val
    if t == "number":
        try:
            v = json.loads(s_strip)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        except Exception:
            pass
        try:
            return float(s_strip)
        except ValueError:
            return raw_val
    if t == "boolean":
        low = s_strip.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return raw_val
    if t == "null":
        return None if s_strip.lower() == "null" else raw_val
    if t in ("object", "array"):
        try:
            return json.loads(s_strip)
        except Exception:
            return raw_val
    # Untyped schema: parse obvious JSON containers/scalars, otherwise keep string
    if s_strip in ("true", "false", "null") or (
        len(s_strip) >= 2 and ((s_strip[0] == "{" and s_strip[-1] == "}") or (s_strip[0] == "[" and s_strip[-1] == "]"))
    ):
        try:
            return json.loads(s_strip)
        except Exception:
            pass
    return raw_val


def _strip_single_edge_newline(s: str) -> str:
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


_RE_TOOL_CALL_BLOCK = re.compile(r"<tool_call>([\s\S]*?)</tool_call>")
_RE_FUNC_BLOCK = re.compile(r"<function=([^\s>]+)>([\s\S]*?)</function>")
_RE_PARAM_BLOCK = re.compile(r"<parameter=([^\s>]+)>([\s\S]*?)</parameter>")
_RE_MCPM_FUNC_OPEN = re.compile(r'<function\s+name="([^"]+)">')
_RE_MCPM_PARAM_OPEN = re.compile(r'<param\s+name="([^"]+)">')


def _find_outside_cdata(text: str, needle: str, start: int = 0) -> int:
    """Find `needle` in `text[start:]` ignoring occurrences inside `<![CDATA[...]]>` (O(N), no regex backtracking)."""
    pos = start
    n = len(text)
    while pos < n:
        idx = text.find(needle, pos)
        if idx < 0:
            return -1
        cd = text.find("<![CDATA[", pos, idx)
        if cd < 0:
            return idx
        cd_end = text.find("]]>", cd + 9)
        if cd_end < 0:
            return -1
        pos = cd_end + 3
    return -1


def _parse_single_minicpm5_func(
    block: str, tool_schemas: Dict[str, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    fm = _RE_MCPM_FUNC_OPEN.search(block)
    if not fm:
        return None
    fn_end = _find_outside_cdata(block, "</function>", fm.end())
    if fn_end < 0:
        return None
    fn_name = fm.group(1).strip()
    fn_body = block[fm.end() : fn_end]
    params_schema = tool_schemas.get(fn_name) or {}
    props = params_schema.get("properties") if isinstance(params_schema, dict) else None
    props = props if isinstance(props, dict) else {}
    root_defs: Dict[str, Any] = {}
    if isinstance(params_schema, dict):
        if isinstance(params_schema.get("$defs"), dict):
            root_defs["$defs"] = params_schema["$defs"]
        if isinstance(params_schema.get("definitions"), dict):
            root_defs["definitions"] = params_schema["definitions"]
    args: Dict[str, Any] = {}
    pos = 0
    while pos < len(fn_body):
        pm = _RE_MCPM_PARAM_OPEN.search(fn_body, pos)
        if pm is None:
            break
        p_end = _find_outside_cdata(fn_body, "</param>", pm.end())
        if p_end < 0:
            break
        p_name = pm.group(1).strip()
        raw_val = _strip_cdata(fn_body[pm.end() : p_end])
        args[p_name] = _coerce_param_value(raw_val, props.get(p_name), root_defs=root_defs)
        pos = p_end + len("</param>")
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": fn_name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def parse_minicpm5_tool_calls(
    raw_text: str, tools: List[Dict[str, Any]]
) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse MiniCPM5 <function name="..."><param name="...">...</param></function> XML blocks."""
    tool_schemas = {
        t["function"]["name"]: (t["function"].get("parameters") or {})
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    calls: List[Dict[str, Any]] = []
    out_parts: List[str] = []
    last_end = 0
    pos = 0
    while pos < len(raw_text):
        fm = _RE_MCPM_FUNC_OPEN.search(raw_text, pos)
        if fm is None:
            break
        fn_end = _find_outside_cdata(raw_text, "</function>", fm.end())
        if fn_end < 0:
            break
        block_end = fn_end + len("</function>")
        tc = _parse_single_minicpm5_func(raw_text[fm.start() : block_end], tool_schemas)
        if tc is not None:
            out_parts.append(raw_text[last_end : fm.start()])
            calls.append(tc)
            last_end = block_end
        pos = block_end
    out_parts.append(raw_text[last_end:])
    clean_content = "".join(out_parts)
    if calls:
        clean_content = clean_content.strip()
    return clean_content, calls


def parse_tool_calls(
    raw_text: str, tools: List[Dict[str, Any]], xml_style: str = "qwen35"
) -> Tuple[str, List[Dict[str, Any]]]:
    if xml_style == "minicpm5":
        return parse_minicpm5_tool_calls(raw_text, tools)
    return parse_qwen35_tool_calls(raw_text, tools)


def _parse_single_tool_call_inner(
    inner: str, tool_schemas: Dict[str, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    fm = _RE_FUNC_BLOCK.search(inner)
    if fm:
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        params_schema = tool_schemas.get(fn_name) or {}
        props = params_schema.get("properties") if isinstance(params_schema, dict) else None
        props = props if isinstance(props, dict) else {}
        root_defs: Dict[str, Any] = {}
        if isinstance(params_schema, dict):
            if isinstance(params_schema.get("$defs"), dict):
                root_defs["$defs"] = params_schema["$defs"]
            if isinstance(params_schema.get("definitions"), dict):
                root_defs["definitions"] = params_schema["definitions"]
        args: Dict[str, Any] = {}
        for pm in _RE_PARAM_BLOCK.finditer(fn_body):
            p_name = pm.group(1).strip()
            raw_val = _strip_single_edge_newline(pm.group(2))
            args[p_name] = _coerce_param_value(raw_val, props.get(p_name), root_defs=root_defs)
        return {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
    # Fallback: Qwen2.5-style JSON object inside <tool_call>...</tool_call>
    s = inner.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except Exception:
                        pass
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                return {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": obj["name"], "arguments": args_str},
                }
        except Exception:
            pass
    return None


def parse_qwen35_tool_calls(
    raw_text: str, tools: List[Dict[str, Any]]
) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse Qwen3.5 <tool_call> XML blocks into OpenAI tool_calls, stripping them from content."""
    tool_schemas = {
        t["function"]["name"]: (t["function"].get("parameters") or {})
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    calls: List[Dict[str, Any]] = []
    out_parts: List[str] = []
    last_end = 0
    for m in _RE_TOOL_CALL_BLOCK.finditer(raw_text):
        tc = _parse_single_tool_call_inner(m.group(1), tool_schemas)
        if tc is not None:
            out_parts.append(raw_text[last_end : m.start()])
            calls.append(tc)
            last_end = m.end()
    rem = raw_text[last_end:]
    # Recover a complete <function=...>...</function> inside an unclosed trailing <tool_call>
    if "<tool_call>" in rem and "</tool_call>" not in rem:
        idx = rem.find("<tool_call>")
        tc = _parse_single_tool_call_inner(rem[idx + len("<tool_call>") :], tool_schemas)
        if tc is not None:
            out_parts.append(rem[:idx])
            calls.append(tc)
            rem = ""
    out_parts.append(rem)
    clean_content = "".join(out_parts)
    if calls:
        clean_content = clean_content.strip()
    return clean_content, calls


class ToolCallStreamRouter:
    """Real-time SSE router: streams normal text live, intercepts Qwen3.5 or MiniCPM5 XML tool calls into delta.tool_calls."""

    OPEN_TAG = "<tool_call>"
    CLOSE_TAG = "</tool_call>"

    def __init__(self, tools: List[Dict[str, Any]], xml_style: str = "qwen35") -> None:
        self.xml_style = xml_style
        self._open_tag = "<function " if xml_style == "minicpm5" else self.OPEN_TAG
        self._close_tag = "</function>" if xml_style == "minicpm5" else self.CLOSE_TAG
        self.tool_schemas = {
            t["function"]["name"]: (t["function"].get("parameters") or {})
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        self._buf = ""
        self._in_call = False
        self._call_idx = 0
        self.has_tool_calls = False

    def _parse_block(self, inner: str) -> Optional[Dict[str, Any]]:
        if self.xml_style == "minicpm5":
            return _parse_single_minicpm5_func(self._open_tag + inner + self._close_tag, self.tool_schemas)
        return _parse_single_tool_call_inner(inner, self.tool_schemas)

    def feed(self, piece: str) -> List[Tuple[str, Any]]:
        if not piece:
            return []
        self._buf += piece
        events: List[Tuple[str, Any]] = []
        while self._buf:
            if not self._in_call:
                pos = self._buf.find(self._open_tag)
                if pos >= 0:
                    before = self._buf[:pos]
                    if before:
                        # Avoid emitting stray whitespace-only separator between consecutive tool calls
                        if not (self.has_tool_calls and before.strip() == ""):
                            events.append(("content", before))
                    self._buf = self._buf[pos + len(self._open_tag) :]
                    self._in_call = True
                    continue
                # Hold back ONLY if the tail is a literal prefix of open_tag
                hold = 0
                max_k = min(len(self._buf), len(self._open_tag) - 1)
                for k in range(max_k, 0, -1):
                    if self._buf.endswith(self._open_tag[:k]):
                        hold = k
                        break
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    chunk = self._buf[:emit_len]
                    self._buf = self._buf[emit_len:]
                    if not (self.has_tool_calls and chunk.strip() == ""):
                        events.append(("content", chunk))
                break
            else:
                end_pos = (
                    _find_outside_cdata(self._buf, self._close_tag)
                    if self.xml_style == "minicpm5"
                    else self._buf.find(self._close_tag)
                )
                if end_pos < 0:
                    break
                inner = self._buf[:end_pos]
                self._buf = self._buf[end_pos + len(self._close_tag) :]
                self._in_call = False
                tc = self._parse_block(inner)
                if tc is not None:
                    idx = self._call_idx
                    self._call_idx += 1
                    self.has_tool_calls = True
                    events.append((
                        "tool_call_delta",
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["function"]["name"], "arguments": ""},
                        },
                    ))
                    events.append((
                        "tool_call_delta",
                        {
                            "index": idx,
                            "function": {"arguments": tc["function"]["arguments"]},
                        },
                    ))
                else:
                    # Malformed block: emit raw text rather than silently dropping
                    events.append(("content", self._open_tag + inner + self._close_tag))
        return events

    def finish(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        if self._in_call:
            tc = self._parse_block(self._buf)
            if tc is not None:
                idx = self._call_idx
                self._call_idx += 1
                self.has_tool_calls = True
                events.append((
                    "tool_call_delta",
                    {
                        "index": idx,
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["function"]["name"], "arguments": ""},
                    },
                ))
                events.append((
                    "tool_call_delta",
                    {
                        "index": idx,
                        "function": {"arguments": tc["function"]["arguments"]},
                    },
                ))
            elif self._buf:
                events.append(("content", self._open_tag + self._buf))
            self._buf = ""
            self._in_call = False
        elif self._buf:
            if not (self.has_tool_calls and self._buf.strip() == ""):
                events.append(("content", self._buf))
            self._buf = ""
        return events


_JSON_WS_GUARD_REGEX = r"(?:[ \t]{0,12}|\r?\n[ \t]{0,12})"
PHRASE_ROLLBACK_SLOT = 0x7FFF0001
_LARK_REGEX_SPECIAL = set(r"\.+*?()|[]{}^$/")
_MAX_PHRASE_BAN_ITEMS = 128
_MAX_PHRASE_REPLACE_ITEMS = 256
_MAX_PHRASE_ITEM_LEN = 128


def _escape_lark_regex(s: str) -> str:
    """Escape literal text safely for Rust regex-automata inside Lark /.../ literals."""
    out: List[str] = []
    for ch in s:
        if ch == "\n":
            out.append(r"\n")
        elif ch == "\r":
            out.append(r"\r")
        elif ch == "\t":
            out.append(r"\t")
        elif ord(ch) < 0x20:
            out.append(f"\\x{ord(ch):02x}")
        elif ch in _LARK_REGEX_SPECIAL:
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _is_int_not_bool(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def normalize_phrase_rules(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and normalize customizable decoding-time phrase ban / tag-replacement rules."""
    if raw is None:
        return {
            "enabled": False,
            "ban": [],
            "replace": {},
            "fields": [],
            "apply_to_plain_text": True,
            "max_replacements": 16,
        }
    if not isinstance(raw, dict):
        raise ValueError("phrase_rules must be a JSON object or null")

    enabled_raw = raw.get("enabled", True)
    if not isinstance(enabled_raw, bool):
        raise ValueError("phrase_rules.enabled must be a boolean")
    enabled = enabled_raw

    ban_raw = raw.get("ban")
    if ban_raw is None:
        ban_raw = []
    if not isinstance(ban_raw, list) or not all(isinstance(x, str) for x in ban_raw):
        raise ValueError("phrase_rules.ban must be an array of strings")
    ban_clean = sorted({x for x in ban_raw if x})
    if len(ban_clean) > _MAX_PHRASE_BAN_ITEMS:
        raise ValueError(f"phrase_rules.ban exceeds limit of {_MAX_PHRASE_BAN_ITEMS} entries")
    if any(len(x) > _MAX_PHRASE_ITEM_LEN for x in ban_clean):
        raise ValueError(f"phrase_rules.ban entries must be <= {_MAX_PHRASE_ITEM_LEN} chars")

    rep_raw = raw.get("replace")
    if rep_raw is None:
        rep_raw = {}
    if not isinstance(rep_raw, dict):
        raise ValueError("phrase_rules.replace must be an object mapping source phrase -> target text")
    rep_clean: Dict[str, str] = {}
    for k, v in rep_raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("phrase_rules.replace keys and values must be strings")
        if len(k) > _MAX_PHRASE_ITEM_LEN or len(v) > _MAX_PHRASE_ITEM_LEN:
            raise ValueError(f"phrase_rules.replace keys/values must be <= {_MAX_PHRASE_ITEM_LEN} chars")
        if k and v and v != k:
            rep_clean[k] = v
    if len(rep_clean) > _MAX_PHRASE_REPLACE_ITEMS:
        raise ValueError(f"phrase_rules.replace exceeds limit of {_MAX_PHRASE_REPLACE_ITEMS} entries")

    fields_raw = raw.get("fields")
    if fields_raw is None:
        fields_raw = []
    if not isinstance(fields_raw, list) or not all(isinstance(x, str) for x in fields_raw):
        raise ValueError("phrase_rules.fields must be an array of strings")
    fields_clean = sorted({x.strip() for x in fields_raw if x.strip()})

    apply_plain_raw = raw.get("apply_to_plain_text", True)
    if not isinstance(apply_plain_raw, bool):
        raise ValueError("phrase_rules.apply_to_plain_text must be a boolean")
    apply_plain = apply_plain_raw

    max_rep_raw = raw.get("max_replacements", 16)
    if isinstance(max_rep_raw, bool) or not isinstance(max_rep_raw, (int, float)):
        raise ValueError("phrase_rules.max_replacements must be an integer")
    if isinstance(max_rep_raw, float) and (not math.isfinite(max_rep_raw) or not max_rep_raw.is_integer()):
        raise ValueError("phrase_rules.max_replacements must be a finite integer")
    max_rep = int(max_rep_raw)
    if not (1 <= max_rep <= 64):
        raise ValueError("phrase_rules.max_replacements must be between 1 and 64")

    return {
        "enabled": enabled and (bool(ban_clean) or bool(rep_clean)),
        "ban": ban_clean,
        "replace": rep_clean,
        "fields": fields_clean,
        "apply_to_plain_text": apply_plain,
        "max_replacements": max_rep,
    }


def _ban_complement_expr(ban_phrases: List[str], json_string: bool = False) -> str:
    if json_string:
        alts = "|".join(_escape_lark_regex(json.dumps(p, ensure_ascii=False)[1:-1]) for p in ban_phrases if p)
    else:
        alts = "|".join(_escape_lark_regex(p) for p in ban_phrases if p)
    return f"~(/[\\s\\S]*({alts})[\\s\\S]*/)"


def _field_path_matches(path_parts: List[str], fields_spec: Set[str]) -> bool:
    """Match a field path (e.g. ['segments', '[]', 'reply'], ['replies', '[]'], or ['reply']) against fields_spec."""
    if not fields_spec:
        return True
    if not path_parts:
        return False
    non_arr = [p for p in path_parts if p != "[]"]
    leaf = non_arr[-1] if non_arr else ""
    bracket_parts: List[str] = []
    for p in path_parts:
        if p == "[]":
            if bracket_parts:
                bracket_parts[-1] = bracket_parts[-1] + "[]"
            else:
                bracket_parts.append("[]")
        else:
            bracket_parts.append(p)
    bracket_path = ".".join(bracket_parts)
    dot_path = ".".join(non_arr)
    for spec in fields_spec:
        if spec == "*":
            return True
        if "." in spec or "[" in spec:
            if spec.endswith(".*"):
                pfx = spec[:-2]
                if bracket_path.startswith(pfx + ".") or dot_path.startswith(pfx + "."):
                    return True
            elif spec.endswith("[]"):
                if bracket_path == spec or bracket_path.startswith(spec + ".") or bracket_path.startswith(spec + "[]"):
                    return True
            elif spec == bracket_path or spec == dot_path:
                return True
        else:
            if leaf == spec:
                return True
    return False


def _resolve_json_ref(schema: Dict[str, Any], root_defs: Dict[str, Any]) -> Dict[str, Any]:
    cur = schema
    seen: Set[str] = set()
    for _ in range(8):
        ref = cur.get("$ref")
        if not (isinstance(ref, str) and ref.startswith("#/")) or ref in seen:
            break
        seen.add(ref)
        parts = ref[2:].split("/")
        if len(parts) == 2 and parts[0] in root_defs and isinstance(root_defs[parts[0]], dict):
            target = root_defs[parts[0]].get(parts[1])
            if isinstance(target, dict):
                merged = dict(target)
                for k, v in cur.items():
                    if k != "$ref":
                        merged[k] = v
                cur = merged
                continue
        break
    return cur


def _schema_types(schema: Dict[str, Any]) -> Tuple[List[str], bool]:
    t = schema.get("type")
    if isinstance(t, str):
        return ([t] if t != "null" else []), (t == "null")
    if isinstance(t, list):
        return [x for x in t if isinstance(x, str) and x != "null"], ("null" in t)
    if isinstance(schema.get("properties"), dict):
        return ["object"], False
    if isinstance(schema.get("items"), dict):
        return ["array"], False
    return [], False


def _unwrap_nullable_schema(
    schema: Dict[str, Any], root_defs: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str], bool]:
    """Resolve $ref and unwrap 2-branch nullable anyOf/oneOf wrappers (e.g. Pydantic Optional[T])."""
    s = _resolve_json_ref(schema, root_defs)
    non_null, nullable = _schema_types(s)
    if non_null or nullable:
        return s, non_null, nullable
    for comb_key in ("anyOf", "oneOf"):
        variants = s.get(comb_key)
        if isinstance(variants, list) and len(variants) == 2 and all(isinstance(v, dict) for v in variants):
            resolved = [_resolve_json_ref(v, root_defs) for v in variants]
            null_flags = [(_schema_types(v) == ([], True)) for v in resolved]
            if sum(1 for f in null_flags if f) == 1:
                inner = resolved[1] if null_flags[0] else resolved[0]
                in_non_null, _ = _schema_types(inner)
                return inner, in_non_null, True
    return s, [], False


def _schema_needs_json_ban(
    schema: Dict[str, Any],
    path_parts: List[str],
    ban_fields_set: Set[str],
    root_defs: Dict[str, Any],
    depth: int = 0,
) -> bool:
    if depth >= 12 or not isinstance(schema, dict):
        return False
    s, non_null, _ = _unwrap_nullable_schema(schema, root_defs)
    if "enum" in s or "const" in s:
        return False
    if non_null == ["string"]:
        return _field_path_matches(path_parts, ban_fields_set)
    if non_null == ["array"] and isinstance(s.get("items"), dict):
        return _schema_needs_json_ban(s["items"], path_parts + ["[]"], ban_fields_set, root_defs, depth + 1)
    if non_null == ["object"] and isinstance(s.get("properties"), dict):
        for pk, ps in s["properties"].items():
            if isinstance(ps, dict) and _schema_needs_json_ban(ps, path_parts + [pk], ban_fields_set, root_defs, depth + 1):
                return True
    return False


class _UnsupportedBanSchemaBoundError(ValueError):
    """Raised when a ban-targeted JSON schema string has length bounds exceeding the regex DFA cap."""


def _emit_json_schema_rule_with_ban(
    schema: Dict[str, Any],
    rule_name: str,
    path_parts: List[str],
    ban_phrases: List[str],
    ban_fields_set: Set[str],
    root_defs: Dict[str, Any],
    rules_out: List[str],
    need_jws: List[bool],
    depth: int = 0,
    strict_ban_bounds: bool = True,
) -> None:
    """Emit Lark rules for a JSON schema parameter, enforcing ban complement on matching nested string fields."""
    s, non_null, nullable = _unwrap_nullable_schema(schema, root_defs)
    if depth >= 12 or not _schema_needs_json_ban(schema, path_parts, ban_fields_set, root_defs, depth):
        sub = dict(schema)
        for dk, dv in root_defs.items():
            sub.setdefault(dk, dv)
        xg = dict(sub.get("x-guidance")) if isinstance(sub.get("x-guidance"), dict) else {}
        xg.setdefault("whitespace_pattern", _JSON_WS_GUARD_REGEX)
        sub["x-guidance"] = xg
        rules_out.append(f"{rule_name}: %json {json.dumps(sub, ensure_ascii=False)}")
        return

    if non_null == ["string"]:
        min_l_raw = s.get("minLength")
        max_l_raw = s.get("maxLength")
        if min_l_raw is not None:
            if not _is_int_not_bool(min_l_raw) or min_l_raw < 0:
                raise ValueError(f"Invalid string schema bound: minLength={min_l_raw!r}")
            min_l = int(min_l_raw)
        else:
            min_l = 0
        if max_l_raw is not None:
            if not _is_int_not_bool(max_l_raw) or max_l_raw < 0 or max_l_raw < min_l:
                raise ValueError(f"Invalid string schema bounds: minLength={min_l}, maxLength={max_l_raw!r}")
            max_l: Optional[int] = int(max_l_raw)
        else:
            max_l = None
        if max_l == 0:
            str_expr = '"\\"\\""'
            rules_out.append(f'{rule_name}: {str_expr} | "null"' if nullable else f"{rule_name}: {str_expr}")
            return
        # Bounded repetition > 32 under `& ~(...)` ban complement multiplies with Brzozowski derivative
        # ban states across the 248K vocab trie and triggers llguidance `LexerTooComplex`.
        # When strict_ban_bounds=True (explicit per-request phrase_rules), fail closed with 400;
        # when strict_ban_bounds=False (server default phrase_rules, e.g. reply maxLength=4096),
        # relax only the >32 regex repeat bound while ALWAYS keeping the phrase-ban complement active.
        _BAN_REGEX_MAX_REPEAT = 32
        over_cap = (min_l > _BAN_REGEX_MAX_REPEAT) or (max_l is not None and max_l > _BAN_REGEX_MAX_REPEAT)
        if over_cap and strict_ban_bounds:
            raise _UnsupportedBanSchemaBoundError(
                f"JSON schema string bounds (minLength={min_l}, maxLength={max_l}) exceed phrase-ban regex limit ({_BAN_REGEX_MAX_REPEAT})"
            )
        if max_l is not None and max_l <= _BAN_REGEX_MAX_REPEAT:
            q = f"{{{min_l},{max_l}}}" if min_l != max_l else f"{{{min_l}}}"
        elif min_l > 1 and min_l <= _BAN_REGEX_MAX_REPEAT:
            q = f"{{{min_l},}}"
        elif min_l >= 1:
            q = "+"
        else:
            q = "*"
        body_tok = f"{rule_name.upper()}_BODY"
        json_char_re = r'([^"\\\x00-\x1F]|\\(["\\\/bfnrt]|u[0-9a-fA-F]{4}))'
        str_expr = f'"\\"" {body_tok} "\\""'
        if nullable:
            rules_out.append(f'{rule_name}: {str_expr} | "null"')
        else:
            rules_out.append(f"{rule_name}: {str_expr}")
        rules_out.append(f"{body_tok}: /{json_char_re}{q}/ & {_ban_complement_expr(ban_phrases, json_string=True)}")
        return

    need_jws[0] = True
    if non_null == ["array"]:
        item_r = f"{rule_name}_it"
        _emit_json_schema_rule_with_ban(
            s["items"], item_r, path_parts + ["[]"], ban_phrases, ban_fields_set, root_defs, rules_out, need_jws, depth + 1,
            strict_ban_bounds=strict_ban_bounds,
        )
        min_i_raw = s.get("minItems")
        if min_i_raw is not None:
            if not _is_int_not_bool(min_i_raw) or min_i_raw < 0:
                raise ValueError(f"Invalid array schema bound: minItems={min_i_raw!r}")
            min_i = int(min_i_raw)
        else:
            min_i = 0
        max_i_raw = s.get("maxItems")
        if max_i_raw is not None:
            if not _is_int_not_bool(max_i_raw) or max_i_raw < 0 or max_i_raw < min_i:
                raise ValueError(f"Invalid array schema bounds: minItems={min_i}, maxItems={max_i_raw!r}")
            max_i: Optional[int] = int(max_i_raw)
        else:
            max_i = None
        if max_i == 0:
            arr_expr = '"[" JWS? "]"'
        elif min_i == 0:
            if max_i == 1:
                arr_expr = f'"[" JWS? {item_r}? JWS? "]"'
            elif max_i is not None:
                arr_expr = f'"[" JWS? ({item_r} (JWS? "," JWS? {item_r}){{0,{max_i - 1}}})? JWS? "]"'
            else:
                arr_expr = f'"[" JWS? ({item_r} (JWS? "," JWS? {item_r})*)? JWS? "]"'
        else:
            if max_i == 1:
                arr_expr = f'"[" JWS? {item_r} JWS? "]"'
            elif max_i is not None and max_i == min_i:
                arr_expr = f'"[" JWS? {item_r} (JWS? "," JWS? {item_r}){{{min_i - 1}}} JWS? "]"'
            elif max_i is not None:
                arr_expr = f'"[" JWS? {item_r} (JWS? "," JWS? {item_r}){{{min_i - 1},{max_i - 1}}} JWS? "]"'
            elif min_i > 1:
                arr_expr = f'"[" JWS? {item_r} (JWS? "," JWS? {item_r}){{{min_i - 1},}} JWS? "]"'
            else:
                arr_expr = f'"[" JWS? {item_r} (JWS? "," JWS? {item_r})* JWS? "]"'
        if nullable:
            rules_out.append(f'{rule_name}: {arr_expr} | "null"')
        else:
            rules_out.append(f"{rule_name}: {arr_expr}")
        return

    # Object schema with at least one matching nested banned string property
    props = s.get("properties") if isinstance(s.get("properties"), dict) else {}
    req_set = set(s.get("required") or []) if isinstance(s.get("required"), list) else set()
    prop_items = list(props.items())
    kv_exprs: List[Tuple[str, bool]] = []
    for k_idx, (pk, ps) in enumerate(prop_items):
        val_r = f"{rule_name}_k{k_idx}"
        _emit_json_schema_rule_with_ban(
            ps if isinstance(ps, dict) else {},
            val_r,
            path_parts + [pk],
            ban_phrases,
            ban_fields_set,
            root_defs,
            rules_out,
            need_jws,
            depth + 1,
            strict_ban_bounds=strict_ban_bounds,
        )
        key_lit = json.dumps(json.dumps(pk, ensure_ascii=False))
        kv_exprs.append((f'{key_lit} JWS? ":" JWS? {val_r}', pk in req_set))

    if not kv_exprs:
        obj_expr = '"{" JWS? "}"'
    elif all(is_r for _, is_r in kv_exprs):
        body = ' JWS? "," JWS? '.join(expr for expr, _ in kv_exprs)
        obj_expr = f'"{{" JWS? {body} JWS? "}}"'
    else:
        n_k = len(kv_exprs)
        for k_idx in range(n_k):
            expr, is_r = kv_exprs[k_idx]
            nxt0 = f"{rule_name}_s{k_idx + 1}_0"
            nxt1 = f"{rule_name}_s{k_idx + 1}_1"
            cur0 = f"{rule_name}_s{k_idx}_0"
            cur1 = f"{rule_name}_s{k_idx}_1"
            if k_idx + 1 == n_k:
                if is_r:
                    rules_out.append(f"{cur0}: {expr}")
                    if k_idx > 0:
                        rules_out.append(f'{cur1}: JWS? "," JWS? {expr}')
                else:
                    rules_out.append(f'{cur0}: {expr} | ""')
                    if k_idx > 0:
                        rules_out.append(f'{cur1}: (JWS? "," JWS? {expr})?')
            else:
                if is_r:
                    rules_out.append(f"{cur0}: {expr} {nxt1}")
                    if k_idx > 0:
                        rules_out.append(f'{cur1}: JWS? "," JWS? {expr} {nxt1}')
                else:
                    rules_out.append(f"{cur0}: {expr} {nxt1} | {nxt0}")
                    if k_idx > 0:
                        rules_out.append(f'{cur1}: (JWS? "," JWS? {expr})? {nxt1}')
        obj_expr = f'"{{" JWS? {rule_name}_s0_0 JWS? "}}"'

    if nullable:
        rules_out.append(f'{rule_name}: {obj_expr} | "null"')
    else:
        rules_out.append(f"{rule_name}: {obj_expr}")


def build_plain_ban_lark(
    ban_phrases: List[str],
    enable_thinking: bool = False,
    think_end_id: Optional[int] = None,
) -> str:
    """Build lightweight llguidance Lark grammar forbidding specific phrases in plain-text replies."""
    comp = _ban_complement_expr(ban_phrases)
    if enable_thinking and think_end_id is not None:
        return (
            f'start: (/[\\s\\S]*/ <[{think_end_id}]> "\\n\\n")? SAFE_TEXT\n'
            f"SAFE_TEXT: /[\\s\\S]*/ & {comp}\n"
        )
    return f"start: SAFE_TEXT\nSAFE_TEXT: /[\\s\\S]*/ & {comp}\n"


def build_json_schema_ban_lark(
    schema: Dict[str, Any],
    ban_phrases: List[str],
    ban_fields: Optional[List[str]] = None,
    strict_ban_bounds: bool = True,
) -> Optional[str]:
    """Build Lark grammar enforcing JSON Schema + phrase ban on matching string fields (None if no field matches)."""
    if not ban_phrases or not isinstance(schema, dict):
        return None
    root_defs: Dict[str, Any] = {}
    if isinstance(schema.get("$defs"), dict):
        root_defs["$defs"] = schema["$defs"]
    if isinstance(schema.get("definitions"), dict):
        root_defs["definitions"] = schema["definitions"]
    ban_fields_set: Set[str] = set(ban_fields or [])
    if not _schema_needs_json_ban(schema, [], ban_fields_set, root_defs):
        return None
    rules: List[str] = []
    need_jws: List[bool] = [True]
    _emit_json_schema_rule_with_ban(
        schema, "root_val", [], ban_phrases, ban_fields_set, root_defs, rules, need_jws,
        strict_ban_bounds=strict_ban_bounds,
    )
    lines = ["start: JWS? root_val JWS?", *rules, f"JWS: /{_JSON_WS_GUARD_REGEX}/"]
    return "\n".join(lines) + "\n"


def build_tool_call_lark(
    tools: List[Dict[str, Any]],
    tool_choice_mode: str,
    forced_name: Optional[str] = None,
    parallel_tool_calls: bool = True,
    enable_thinking: bool = False,
    tool_call_start_id: Optional[int] = None,
    tool_call_end_id: Optional[int] = None,
    think_end_id: Optional[int] = None,
    ban_phrases: Optional[List[str]] = None,
    ban_fields: Optional[List[str]] = None,
    apply_to_plain_text: bool = True,
    strict_ban_bounds: bool = True,
    xml_style: str = "qwen35",
    fn_open_id: Optional[int] = None,
    fn_close_id: Optional[int] = None,
    param_open_id: Optional[int] = None,
    param_close_id: Optional[int] = None,
) -> str:
    """Build an llguidance Lark grammar enforcing Qwen3.5 or MiniCPM5 native XML tool schema."""
    selected = (
        [t for t in tools if t["function"]["name"] == forced_name]
        if tool_choice_mode == "function"
        else list(tools)
    )
    if not selected:
        raise ValueError(f"No matching tool found for tool_choice={forced_name!r}")

    is_mcpm = (xml_style == "minicpm5")
    tc_open = f"<[{tool_call_start_id}]>" if tool_call_start_id is not None else '"<tool_call>"'
    tc_close = f"<[{tool_call_end_id}]>" if tool_call_end_id is not None else '"</tool_call>"'
    think_close = f"<[{think_end_id}]>" if think_end_id is not None else '"</think>"'
    fn_open_tok = f"<[{fn_open_id}]>" if fn_open_id is not None else '"<function"'
    fn_close_tok = f"<[{fn_close_id}]>" if fn_close_id is not None else '"</function>"'
    param_open_tok = f"<[{param_open_id}]>" if param_open_id is not None else '"<param"'
    param_close_tok = f"<[{param_close_id}]>" if param_close_id is not None else '"</param>"'

    rules: List[str] = []
    fn_refs: List[str] = []
    need_int = False
    need_num = False
    need_bool = False
    need_free = False
    need_jws: List[bool] = [False]
    ban_fields_set: Set[str] = set(ban_fields or [])

    for i, tool in enumerate(selected):
        fn = tool["function"]
        fn_name = str(fn["name"])
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req_set = set(params.get("required") or []) if isinstance(params.get("required"), list) else set()
        root_defs: Dict[str, Any] = {}
        if isinstance(params.get("$defs"), dict):
            root_defs["$defs"] = params["$defs"]
        if isinstance(params.get("definitions"), dict):
            root_defs["definitions"] = params["definitions"]

        fn_rule = f"fn_{i}"
        fn_refs.append(fn_rule)
        open_hdr = (
            f'{fn_open_tok} {json.dumps(f" name=\"{fn_name}\">")}'
            if is_mcpm
            else json.dumps(f"<function={fn_name}>\n")
        )
        fn_close_expr = fn_close_tok if is_mcpm else '"</function>"'

        if not props:
            if params.get("type") == "object" and "properties" not in params and params.get("additionalProperties", True) is not False:
                need_free = True
                rules.append(f"{fn_rule}: {open_hdr} free_param* {fn_close_expr}")
            else:
                rules.append(f"{fn_rule}: {open_hdr} {fn_close_expr}")
            continue

        p_terms: List[str] = []
        p_close_expr = param_close_tok if is_mcpm else '"\\n</parameter>\\n"'
        for j, (p_name, p_schema) in enumerate(props.items()):
            ps_raw = p_schema if isinstance(p_schema, dict) else {}
            ps, non_null, nullable = _unwrap_nullable_schema(ps_raw, root_defs)
            is_req = p_name in req_set
            pr = f"fn_{i}_p_{j}"
            p_terms.append(pr if is_req else f"{pr}?")
            p_open = (
                f'{param_open_tok} {json.dumps(f" name=\"{p_name}\">")}'
                if is_mcpm
                else json.dumps(f"<parameter={p_name}>\n")
            )

            if "const" in ps:
                lit = json.dumps(_format_xml_param_value(ps["const"]))
                val_expr = f'({lit} | "null")' if nullable and ps["const"] is not None else lit
                rules.append(f"{pr}: {p_open} {val_expr} {p_close_expr}")
                continue

            if isinstance(ps.get("enum"), list) and len(ps["enum"]) > 0:
                alts_list = [json.dumps(_format_xml_param_value(v)) for v in ps["enum"]]
                if nullable and '"null"' not in alts_list:
                    alts_list.append('"null"')
                alts = " | ".join(alts_list)
                rules.append(f"{pr}: {p_open} ({alts}) {p_close_expr}")
                continue

            ptype = non_null[0] if len(non_null) == 1 else ("null" if (nullable and not non_null) else None)

            if ptype == "boolean":
                need_bool = True
                val_expr = '(BOOL_VAL | "null")' if nullable else "BOOL_VAL"
                rules.append(f"{pr}: {p_open} {val_expr} {p_close_expr}")
            elif ptype in ("integer", "number"):
                has_bounds = any(
                    k in ps for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")
                )
                if has_bounds:
                    sub: Dict[str, Any] = {"type": [ptype, "null"] if nullable else ptype}
                    for bk in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
                        if bk in ps:
                            sub[bk] = ps[bk]
                    sub["x-guidance"] = {"whitespace_pattern": ""}
                    vr = f"{pr}_num"
                    rules.append(f"{pr}: {p_open} {vr} {p_close_expr}")
                    rules.append(f"{vr}: %json {json.dumps(sub, ensure_ascii=False)}")
                elif ptype == "integer":
                    need_int = True
                    val_expr = '(INT_VAL | "null")' if nullable else "INT_VAL"
                    rules.append(f"{pr}: {p_open} {val_expr} {p_close_expr}")
                else:
                    need_num = True
                    val_expr = '(NUM_VAL | "null")' if nullable else "NUM_VAL"
                    rules.append(f"{pr}: {p_open} {val_expr} {p_close_expr}")
            elif ptype == "null":
                rules.append(f'{pr}: {p_open} "null" {p_close_expr}')
            elif ptype in ("object", "array"):
                vr = f"{pr}_json"
                if is_mcpm:
                    rules.append(f'{pr}: {p_open} ({vr} | "<![CDATA[" {vr} "]]>") {p_close_expr}')
                else:
                    rules.append(f"{pr}: {p_open} {vr} {p_close_expr}")
                if ban_phrases and _schema_needs_json_ban(ps_raw, [p_name], ban_fields_set, root_defs):
                    _emit_json_schema_rule_with_ban(
                        ps_raw, vr, [p_name], ban_phrases, ban_fields_set, root_defs, rules, need_jws,
                        strict_ban_bounds=strict_ban_bounds,
                    )
                else:
                    sub = dict(ps_raw)
                    for dk, dv in root_defs.items():
                        sub.setdefault(dk, dv)
                    # Guard against infinite JSON whitespace loops (e.g. repeated \n\n\n after premature string close)
                    xg = dict(sub.get("x-guidance")) if isinstance(sub.get("x-guidance"), dict) else {}
                    xg.setdefault("whitespace_pattern", _JSON_WS_GUARD_REGEX)
                    sub["x-guidance"] = xg
                    rules.append(f"{vr}: %json {json.dumps(sub, ensure_ascii=False)}")
            else:
                vr = f"{pr}_str"
                min_l_raw = ps.get("minLength")
                max_l_raw = ps.get("maxLength")
                min_l: Optional[int] = None
                max_l: Optional[int] = None
                if min_l_raw is not None:
                    if not _is_int_not_bool(min_l_raw) or min_l_raw < 0:
                        raise ValueError(f"Invalid string schema bound: minLength={min_l_raw!r}")
                    min_l = int(min_l_raw)
                if max_l_raw is not None:
                    if not _is_int_not_bool(max_l_raw) or max_l_raw < 0 or (min_l is not None and max_l_raw < min_l):
                        raise ValueError(f"Invalid string schema bounds: minLength={min_l}, maxLength={max_l_raw!r}")
                    max_l = int(max_l_raw)
                use_ban = bool(ban_phrases) and _field_path_matches([p_name], ban_fields_set)
                over_cap = (min_l is not None and min_l > 32) or (max_l is not None and max_l > 32)
                if use_ban and over_cap and strict_ban_bounds:
                    raise _UnsupportedBanSchemaBoundError(
                        f"Tool string parameter '{p_name}' bounds (minLength={min_l}, maxLength={max_l}) exceed phrase-ban regex limit (32)"
                    )
                if use_ban and not over_cap and (min_l is not None or max_l is not None):
                    if max_l == 0:
                        pat = r'""'
                        raw_pat = r'""'
                    else:
                        eff_min = min_l if min_l is not None else 0
                        if max_l is not None:
                            q = f"{{{eff_min},{max_l}}}" if eff_min != max_l else f"{{{eff_min}}}"
                            pat = f"/[\\s\\S]{q}/"
                            raw_pat = f"/[^<]{q}/"
                        elif eff_min > 1:
                            pat = f"/[\\s\\S]{{{eff_min},}}/"
                            raw_pat = f"/[^<]{{{eff_min},}}/"
                        elif eff_min == 1:
                            pat = r"/[\s\S]+/"
                            raw_pat = r"/[^<]+/"
                        else:
                            pat = r"/[\s\S]*/"
                            raw_pat = r"/[^<]*/"
                else:
                    require_nonempty = (min_l > 0) if min_l is not None else is_req
                    pat = r"/[\s\S]+/" if require_nonempty else r"/[\s\S]*/"
                    raw_pat = r"/[^<]+/" if require_nonempty else r"/[^<]*/"
                if is_mcpm:
                    cdata_tok = f"FN_{i}_P_{j}_CDATA"
                    raw_tok = f"FN_{i}_P_{j}_RAW"
                    cdata_rule = f"{pr}_cdata"
                    rules.append(f"{pr}: {p_open} {vr} {p_close_expr}")
                    rules.append(f'{vr}: ("<![CDATA[" {cdata_rule}) | {raw_tok}')
                    rules.append(f'{cdata_rule}[suffix="]]>"]: {cdata_tok}')
                    if use_ban and max_l != 0:
                        ban_expr = _ban_complement_expr(ban_phrases or [])
                        rules.append(f"{cdata_tok}: {pat} & {ban_expr}")
                        rules.append(f"{raw_tok}: {raw_pat} & {ban_expr}")
                    else:
                        rules.append(f"{cdata_tok}: {pat}")
                        rules.append(f"{raw_tok}: {raw_pat}")
                else:
                    rules.append(f'{pr}: {p_open} {vr} "\\n"')
                    if use_ban and max_l != 0:
                        btok = f"FN_{i}_P_{j}_BODY"
                        rules.append(f'{vr}[suffix="\\n</parameter>"]: {btok}')
                        rules.append(f"{btok}: {pat} & {_ban_complement_expr(ban_phrases or [])}")
                    else:
                        rules.append(f'{vr}[suffix="\\n</parameter>"]: {pat}')

        rules.append(f'{fn_rule}: {open_hdr} {" ".join(p_terms)} {fn_close_expr}')

    allow_multi = (tool_choice_mode in ("required", "auto")) and bool(parallel_tool_calls)
    if is_mcpm:
        call_seq = 'call ("\\n"? call)*' if allow_multi else "call"
    else:
        call_seq = 'call ("\\n" call)*' if allow_multi else "call"
    extra_rules: List[str] = []
    if tool_choice_mode == "auto":
        think_pfx = f'(/[\\s\\S]*/ {think_close} "\\n\\n")? ' if enable_thinking else ""
        plain_bans: List[str] = list(ban_phrases or []) if apply_to_plain_text else []
        if is_mcpm:
            plain_bans.append("<function ")
        elif tool_call_start_id is None:
            plain_bans.append("<tool_call>")
        if plain_bans:
            extra_rules.append(f"AUTO_PLAIN: /[\\s\\S]*/ & {_ban_complement_expr(plain_bans)}")
        else:
            extra_rules.append("AUTO_PLAIN: /[\\s\\S]*/")
        start_body = f"AUTO_PLAIN ({call_seq})?"
    else:
        think_pfx = f'(/[\\s\\S]*/ {think_close} "\\n\\n") ' if enable_thinking else ""
        start_body = call_seq

    call_rule = (
        f'call: ({" | ".join(fn_refs)})'
        if is_mcpm
        else f'call: {tc_open} "\\n" ({" | ".join(fn_refs)}) "\\n" {tc_close}'
    )
    lines = [
        f"start: {think_pfx}{start_body}",
        call_rule,
        *extra_rules,
        *rules,
    ]
    if need_int:
        lines.append(r"INT_VAL: /-?(0|[1-9][0-9]*)/")
    if need_num:
        lines.append(r"NUM_VAL: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?/")
    if need_bool:
        lines.append('BOOL_VAL: "true" | "false"')
    if need_jws[0]:
        lines.append(f"JWS: /{_JSON_WS_GUARD_REGEX}/")
    if need_free:
        if is_mcpm:
            lines.append(f'free_param: {param_open_tok} " name=\\"" FREE_KEY "\\">" free_val {param_close_tok}')
            lines.append(r"FREE_KEY: /[A-Za-z_][A-Za-z0-9_.-]*/")
            lines.append(r'free_val: ("<![CDATA[" free_cdata) | /[^<]*/')
            lines.append(r'free_cdata[suffix="]]>"]: /[\s\S]*/')
        else:
            lines.append(r'free_param: "<parameter=" FREE_KEY ">\n" free_val "\n"')
            lines.append(r"FREE_KEY: /[A-Za-z_][A-Za-z0-9_.-]*/")
            lines.append(r'free_val[suffix="\n</parameter>"]: /[\s\S]*/')
    return "\n".join(lines) + "\n"


def _clean_dir_entry(raw_val: str) -> str:
    s = str(raw_val).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _discover_rocm_dirs(exe_path: Path, explicit_dirs: Optional[List[str]] = None) -> List[Path]:
    """Discover ROCm runtime DLL directories portably (explicit args/env -> co-located -> ancestor Runtimes -> env roots -> PATH)."""
    candidates: List[Path] = []
    for raw in (explicit_dirs or []):
        for part in str(raw).split(os.pathsep):
            cleaned = _clean_dir_entry(part)
            if cleaned:
                candidates.append(Path(cleaned))
    for part in os.environ.get("RDNA_ROCM_BIN", "").split(os.pathsep):
        cleaned = _clean_dir_entry(part)
        if cleaned:
            candidates.append(Path(cleaned))
    exe_dir = exe_path.resolve().parent
    candidates.append(exe_dir)
    for base in (exe_dir, KIT_DIR):
        for anc in (base, *base.parents[:4]):
            candidates.append(anc / "Runtimes" / "rdna_hip")
            candidates.append(anc / "Runtimes" / "llama.cpp" / "FPX_CHECKPOINT")
    aitable_root = _clean_dir_entry(os.environ.get("AITABLE_ROOT", ""))
    if aitable_root:
        root_p = Path(aitable_root)
        candidates.append(root_p / "Runtimes" / "rdna_hip")
        candidates.append(root_p / "Runtimes" / "llama.cpp" / "FPX_CHECKPOINT")
    for env_var in ("ROCM_PATH", "HIP_PATH"):
        raw_dir = _clean_dir_entry(os.environ.get(env_var, ""))
        if raw_dir:
            rp = Path(raw_dir)
            candidates.append(rp / "bin")
            candidates.append(rp)

    seen: Set[str] = set()
    out: List[Path] = []
    for p in candidates:
        try:
            if not p.is_dir():
                continue
            rp = p.resolve()
        except OSError:
            continue
        norm = os.path.normcase(os.path.normpath(str(rp)))
        if norm not in seen:
            seen.add(norm)
            out.append(rp)
    return out


_CPU_ISA_NAMES = {0: "SCALAR", 1: "AVX2+FMA", 2: "AVX-512-VNNI"}


def _attach_win32_kill_on_close_job(pid: int) -> Optional[int]:
    """Windows-only: bind a child daemon PID to a Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
    Guarantees the OS kernel immediately terminates rdna9070.exe if rdna_server.py crashes or is force-killed.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        HANDLE = wintypes.HANDLE
        DWORD = wintypes.DWORD
        BOOL = wintypes.BOOL
        LPVOID = wintypes.LPVOID
        SIZE_T = ctypes.c_size_t
        ULONG_PTR = ctypes.c_size_t

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", DWORD),
                ("MinimumWorkingSetSize", SIZE_T),
                ("MaximumWorkingSetSize", SIZE_T),
                ("ActiveProcessLimit", DWORD),
                ("Affinity", ULONG_PTR),
                ("PriorityClass", DWORD),
                ("SchedulingClass", DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", SIZE_T),
                ("JobMemoryLimit", SIZE_T),
                ("PeakProcessMemoryUsed", SIZE_T),
                ("PeakJobMemoryUsed", SIZE_T),
            ]

        kernel32.CreateJobObjectW.argtypes = [LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = HANDLE
        kernel32.SetInformationJobObject.argtypes = [HANDLE, ctypes.c_int, LPVOID, DWORD]
        kernel32.SetInformationJobObject.restype = BOOL
        kernel32.OpenProcess.argtypes = [DWORD, BOOL, DWORD]
        kernel32.OpenProcess.restype = HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
        kernel32.AssignProcessToJobObject.restype = BOOL
        kernel32.CloseHandle.argtypes = [HANDLE]
        kernel32.CloseHandle.restype = BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)
        info.BasicLimitInformation.LimitFlags = 0x2000
        # JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return None
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
        hproc = kernel32.OpenProcess(0x0101, False, int(pid))
        if not hproc:
            kernel32.CloseHandle(job)
            return None
        try:
            ok = kernel32.AssignProcessToJobObject(job, hproc)
        finally:
            kernel32.CloseHandle(hproc)
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_win32_handle(handle: Optional[int]) -> None:
    if handle is None or sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        pass


def _normalize_device_arg(device: Union[int, str]) -> str:
    """Validate --device: 'auto' / -1 (auto-select discrete RDNA GPU) or non-negative GPU index 0..64."""
    if isinstance(device, bool):
        raise ValueError("Invalid parameter 'device': bool is not allowed")
    if isinstance(device, int):
        if device == -1:
            return "auto"
        if 0 <= device <= 64:
            return str(device)
        raise ValueError(f"Invalid parameter 'device': must be 'auto' or 0..64, got {device}")
    if isinstance(device, str):
        s = device.strip().lower()
        if s in ("auto", "-1"):
            return "auto"
        if s.isdigit():
            v = int(s)
            if 0 <= v <= 64:
                return str(v)
    raise ValueError(f"Invalid parameter 'device': expected 'auto' or 0..64, got {device!r}")


class RDNADaemonClient:
    """Thread-safe binary stdio RPC client for persistent rdna9070.exe --daemon."""

    def __init__(
        self,
        exe_path: Path,
        model_path: Path,
        mtp_path: Optional[Path] = None,
        kv_mode: str = "rdna2_k4",
        pp_mode: str = "auto",
        max_ctx: int = 16384,
        device: Union[int, str] = "auto",
        strict_device: bool = False,
        use_graph: bool = True,
        mtp_k: int = 3,
        use_fr_spec: bool = True,
        rocm_bin_dirs: Optional[List[str]] = None,
        cpu_embd: bool = False,
        dflash_path: Optional[Path] = None,
        dflash_adaptive: bool = True,
        dflash_auto_k1: bool = True,
        dflash_conf_thresh: float = 0.08,
        dflash_min_k: int = 6,
        dflash_max_k: int = 16,
        dflash_k1_thresh: float = 1.50,
        dflash_k1_burst: int = 32,
        moe_cpu_experts: str = "0",
        moe_cpu_threads: int = 0,
        moe_dynamic_cache: bool = True,
        burst_steps: int = 4,
        max_restarts_per_window: int = 3,
        restart_window_sec: float = 60.0,
        respawn_info_timeout_sec: float = 120.0,
    ) -> None:
        if mtp_path is not None and dflash_path is not None:
            raise ValueError("mtp_path and dflash_path are mutually exclusive; supply only one speculative sidecar")
        self.exe_path = exe_path
        self.model_path = model_path
        self.mtp_path = mtp_path
        self.dflash_path = dflash_path
        self.dflash_adaptive = bool(dflash_adaptive)
        self.dflash_auto_k1 = bool(dflash_auto_k1)
        self.dflash_conf_thresh = float(dflash_conf_thresh)
        self.dflash_min_k = max(2, int(dflash_min_k))
        self.dflash_max_k = max(2, int(dflash_max_k))
        self.dflash_k1_thresh = float(dflash_k1_thresh)
        self.dflash_k1_burst = max(4, int(dflash_k1_burst))
        self.kv_mode = kv_mode
        self.pp_mode = pp_mode
        self.max_ctx = max_ctx
        self.device_spec = _normalize_device_arg(device)
        self.strict_device = bool(strict_device)
        self.mtp_k = 3 if int(mtp_k) >= 3 else 2
        self.use_fr_spec = bool(use_fr_spec)
        self.cpu_embd = bool(cpu_embd)
        self.moe_cpu_experts_spec = str(moe_cpu_experts or "0").strip()
        self.moe_cpu_threads_req = max(0, int(moe_cpu_threads))
        self.moe_dynamic_cache_req = bool(moe_dynamic_cache)
        self.burst_steps = max(0, min(8, int(burst_steps)))
        self.max_restarts_per_window = max(0, int(max_restarts_per_window))
        self.restart_window_sec = max(1.0, float(restart_window_sec))
        self.respawn_info_timeout_sec = max(0.01, float(respawn_info_timeout_sec))
        self._restart_times: collections.deque = collections.deque()
        self.restart_count: int = 0
        self._win32_job_handle: Optional[int] = None
        self.lock = threading.Lock()

        env = os.environ.copy()
        rocm_dirs = _discover_rocm_dirs(exe_path, rocm_bin_dirs)
        if rocm_dirs:
            env["PATH"] = os.pathsep.join(str(p) for p in rocm_dirs) + os.pathsep + env.get("PATH", "")
        if not env.get("ROCBLAS_TENSILE_LIBPATH", "").strip():
            for d_p in rocm_dirs:
                rb = d_p / "rocblas" / "library"
                if rb.is_dir():
                    env["ROCBLAS_TENSILE_LIBPATH"] = str(rb)
                    break
        if not env.get("HIPBLASLT_TENSILE_LIBPATH", "").strip():
            for d_p in rocm_dirs:
                lt_g = d_p / "hipblaslt" / "library" / "gfx1201"
                lt_r = d_p / "hipblaslt" / "library"
                if lt_g.is_dir():
                    env["HIPBLASLT_TENSILE_LIBPATH"] = str(lt_g)
                    break
                if lt_r.is_dir():
                    env["HIPBLASLT_TENSILE_LIBPATH"] = str(lt_r)
                    break

        cmd = [
            str(exe_path),
            "--daemon",
            "--model", str(model_path),
            "--kv", kv_mode,
            "--pp-mode", pp_mode,
            "--max-ctx", str(max_ctx),
            "--device", self.device_spec,
            "--graph", "1" if use_graph else "0",
            "--fr-spec", "1" if self.use_fr_spec else "0",
        ]
        if self.strict_device:
            cmd.append("--strict-device")
        if mtp_path is not None:
            cmd.extend(["--mtp", str(mtp_path)])
        if dflash_path is not None:
            cmd.extend(["--dflash", str(dflash_path)])
        if self.cpu_embd:
            cmd.append("--cpu-embd")
        if self.moe_cpu_experts_spec and self.moe_cpu_experts_spec != "0":
            cmd.extend(["--moe-cpu-experts", self.moe_cpu_experts_spec])
            cmd.extend(["--moe-cache", "1" if self.moe_dynamic_cache_req else "0"])
        if self.moe_cpu_threads_req > 0:
            cmd.extend(["--moe-cpu-threads", str(self.moe_cpu_threads_req)])

        self._spawn_cmd: List[str] = cmd
        self._spawn_env: Dict[str, str] = env

        # Prefix Cache bookkeeping:
        #   slots 0..3 = 4-slot LRU system-prompt cache (multi-locale zh/en/ja/custom!)
        #   slots 4..7 = 4-slot LRU multi-turn history cache (8 independent slots total!)
        self.active_tokens: List[int] = []
        self.checkpoints: Dict[int, Tuple[int, ...]] = {}
        self.checkpoint_focus: Dict[int, Tuple[bytes, int]] = {}
        self._sys_slots: Tuple[int, ...] = (0, 1, 2, 3)
        self._turn_slots: Tuple[int, ...] = (4, 5, 6, 7)
        self._slot_lru: "collections.OrderedDict[int, int]" = collections.OrderedDict()  # slot -> est_bytes
        self._next_turn_slot = 1  # legacy fallback when !has_full_kv_ckpt
        self._last_attn_focus_wire: Optional[bytes] = None
        self.active_focus_wire: bytes = b""
        self.active_focus_enable_pos: int = 1 << 62
        self.active_focus_payload: Optional[Tuple[Sequence[Any], int, int, float, float, float]] = None

        self._spawn_process()
        try:
            info = self.cmd_info()
        except Exception:
            self.shutdown()
            raise
        self._apply_info(info)

    def _close_process_handles(self) -> None:
        for stream in (getattr(self, "_in", None), getattr(self, "_out", None)):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._in = None  # type: ignore[assignment]
        self._out = None  # type: ignore[assignment]
        job_h = getattr(self, "_win32_job_handle", None)
        if job_h is not None:
            self._win32_job_handle = None
            _close_win32_handle(job_h)

    def _spawn_process(self) -> None:
        self.proc = subprocess.Popen(
            self._spawn_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # stream daemon logs directly to server stderr
            bufsize=0,
            env=self._spawn_env,
        )
        self._win32_job_handle = _attach_win32_kill_on_close_job(self.proc.pid)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._in = self.proc.stdin
        self._out = self.proc.stdout

    def _apply_info(self, info: Dict[str, Any]) -> None:
        self.n_vocab = info["n_vocab"]
        self.n_embd = info["n_embd"]
        self.n_layer = info["n_layer"]
        self.eos_id = info["eos_id"]
        self.eot_id = info["eot_id"]
        self.has_mtp = bool(info["has_mtp"])
        self.kv_mode_id = int(info["kv_mode"])
        self.max_ctx_toks = info["max_ctx_toks"]
        self.gdn_snap_bytes = info["gdn_snap_bytes"]
        self.has_full_kv_ckpt = bool(info["has_full_kv_ckpt"])
        self.has_trunk_k3 = bool(info["has_trunk_k3"])
        self.has_ckpt_drop = bool(info["has_ckpt_drop"])
        self.has_cpu_embd = bool(info.get("has_cpu_embd", self.cpu_embd))
        self.has_dflash = bool(info.get("has_dflash", self.dflash_path is not None))
        self.has_cpu_moe = bool(info.get("has_cpu_moe", False))
        self.moe_dynamic_cache = bool(info.get("moe_dynamic_cache", False))
        self.moe_gpu_experts = int(info.get("moe_gpu_experts", 0))
        self.moe_cpu_experts = int(info.get("moe_cpu_experts", 0))
        self.moe_cpu_threads = int(info.get("moe_cpu_threads", 0))
        self.moe_cpu_isa = str(info.get("moe_cpu_isa", ""))
        self.has_attn_focus = bool(info.get("has_attn_focus", False))
        self.has_attn_focus_v2 = bool(info.get("has_attn_focus_v2", False))
        self.has_burst_decode = bool(info.get("has_burst_decode", False))
        self.has_burst_mtp3 = bool(info.get("has_burst_mtp3", False))
        self.n_fa_layers = int(info.get("n_fa_layers", self.n_layer if self.gdn_snap_bytes == 0 else max(1, self.n_layer // 4)))

    def _clear_cached_state(self) -> None:
        self.active_tokens.clear()
        self.checkpoints.clear()
        _get_ckpt_focus_map(self).clear()
        self._slot_lru.clear()
        self._last_attn_focus_wire = None
        self.active_focus_wire = b""
        self.active_focus_enable_pos = 1 << 62
        self.active_focus_payload = None

    def is_alive(self) -> bool:
        proc = getattr(self, "proc", None)
        return proc is not None and proc.poll() is None

    def ensure_alive_or_restart(self) -> bool:
        """[P2-6] Verify daemon subprocess is alive; if crashed, rate-limit & respawn cleanly.
        CALLER MUST HOLD self.lock."""
        if self.is_alive():
            return True
        max_r = int(getattr(self, "max_restarts_per_window", 3))
        win_s = float(getattr(self, "restart_window_sec", 60.0))
        if max_r <= 0 or not getattr(self, "_spawn_cmd", None):
            return False
        now = time.monotonic()
        rtimes = getattr(self, "_restart_times", None)
        if rtimes is None:
            rtimes = collections.deque()
            self._restart_times = rtimes
        while rtimes and (now - rtimes[0]) > win_s:
            rtimes.popleft()
        if len(rtimes) >= max_r:
            print(
                f"[RDNA-SERVER] ERROR: Daemon restart rate limit exceeded ({max_r} restarts within {win_s:.0f}s); staying offline.",
                file=sys.stderr, flush=True,
            )
            return False

        old_rc = self.proc.poll() if getattr(self, "proc", None) is not None else None
        rtimes.append(now)
        self._clear_cached_state()
        self._close_process_handles()
        print(
            f"[RDNA-SERVER] WARNING: Inference daemon exited (rc={old_rc}); attempting automatic respawn "
            f"({len(rtimes)}/{max_r} in {win_s:.0f}s window)...",
            file=sys.stderr, flush=True,
        )
        try:
            self._spawn_process()
            timeout_s = max(0.01, float(getattr(self, "respawn_info_timeout_sec", 120.0)))
            info_box: List[Dict[str, Any]] = []
            err_box: List[BaseException] = []

            def _fetch_info() -> None:
                try:
                    info_box.append(self.cmd_info())
                except BaseException as exc_inner:
                    err_box.append(exc_inner)

            t_info = threading.Thread(target=_fetch_info, daemon=True)
            t_info.start()
            t_info.join(timeout=timeout_s)
            if t_info.is_alive():
                raise TimeoutError(f"Daemon cmd_info handshake timed out after {timeout_s:.2f}s")
            if err_box:
                raise err_box[0]
            if not info_box:
                raise RuntimeError("Daemon cmd_info returned no result")
            info = info_box[0]
            self._apply_info(info)
            self._clear_cached_state()
            self.restart_count = int(getattr(self, "restart_count", 0)) + 1
            print(
                f"[RDNA-SERVER] Daemon respawn succeeded (total_restarts={self.restart_count}, max_ctx={self.max_ctx_toks}).",
                file=sys.stderr, flush=True,
            )
            return True
        except Exception as exc:
            print(
                f"[RDNA-SERVER] ERROR: Daemon respawn failed ({type(exc).__name__}).",
                file=sys.stderr, flush=True,
            )
            try:
                if getattr(self, "proc", None) is not None and self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            except Exception:
                pass
            self._close_process_handles()
            return False

    def _daemon_exit_code_and_hint(self) -> Tuple[Optional[int], str]:
        rc = self.proc.poll()
        if rc is None:
            wait_fn = getattr(self.proc, "wait", None)
            if callable(wait_fn):
                try:
                    rc = wait_fn(timeout=0.5)
                except subprocess.TimeoutExpired:
                    rc = self.proc.poll()
        hint = ""
        if rc in (3221225781, -1073741515):
            hint = (
                " [STATUS_DLL_NOT_FOUND: ensure amdhip64_7.dll, rocblas.dll, and libhipblaslt.dll "
                "are co-located with rdna9070.exe or provided via --rocm-bin / RDNA_ROCM_BIN / AITABLE_ROOT]"
            )
        return rc, hint

    def _read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray()
        while len(buf) < n:
            chunk = self._out.read(n - len(buf))
            if not chunk:
                rc, hint = self._daemon_exit_code_and_hint()
                raise RuntimeError(f"rdna9070 daemon closed stdout unexpectedly (rc={rc}){hint}")
            buf.extend(chunk)
        return bytes(buf)

    def _rpc(self, op: int, payload: bytes = b"") -> bytes:
        try:
            self._in.write(struct.pack("<II", op, len(payload)))
            if payload:
                self._in.write(payload)
            self._in.flush()
            rop, rlen = struct.unpack("<II", self._read_exact(8))
            if rop != op:
                raise RuntimeError(f"RPC opcode mismatch: expected {op}, got {rop}")
            return self._read_exact(rlen)
        except RuntimeError:
            raise
        except (BrokenPipeError, OSError, ValueError) as exc:
            rc, hint = self._daemon_exit_code_and_hint()
            raise RuntimeError(f"rdna9070 daemon pipe I/O failed ({type(exc).__name__}, rc={rc}){hint}") from exc

    def cmd_info(self) -> Dict[str, Any]:
        raw = self._rpc(D_CMD_INFO)
        if len(raw) < 40:
            raise RuntimeError(f"Daemon D_CMD_INFO frame truncated ({len(raw)} bytes < 40)")
        if 40 < len(raw) < 44:
            raise RuntimeError(f"Daemon D_CMD_INFO frame has partial caps field ({len(raw)} bytes; expected 40 or >=44)")
        vals = struct.unpack("<8iQ", raw[:40])
        caps = struct.unpack("<I", raw[40:44])[0] if len(raw) >= 44 else 0
        has_cpu_moe = bool(caps & 32)
        has_attn_focus = bool(caps & 128)
        if has_cpu_moe and len(raw) < 60:
            raise RuntimeError(f"Daemon D_CMD_INFO advertised cpu_moe (caps&32) but truncated ({len(raw)} bytes < 60)")
        if has_attn_focus and len(raw) < 64:
            raise RuntimeError(f"Daemon D_CMD_INFO advertised attn_focus (caps&128) but truncated ({len(raw)} bytes < 64)")
        moe_gpu_exp, moe_cpu_exp, moe_cpu_th, moe_cpu_isa_id = (
            struct.unpack("<4i", raw[44:60]) if len(raw) >= 60 else (0, 0, 0, 0)
        )
        if len(raw) >= 64:
            n_fa_layers = struct.unpack("<i", raw[60:64])[0]
            if has_attn_focus and (n_fa_layers < 1 or n_fa_layers > 64):
                raise RuntimeError(f"Daemon D_CMD_INFO reported invalid n_fa_layers={n_fa_layers} (expected 1..64)")
        else:
            n_fa_layers = vals[2] if vals[8] == 0 else max(1, vals[2] // 4)
        return {
            "n_vocab": vals[0], "n_embd": vals[1], "n_layer": vals[2],
            "eos_id": vals[3], "eot_id": vals[4], "has_mtp": vals[5],
            "kv_mode": vals[6], "max_ctx_toks": vals[7], "gdn_snap_bytes": vals[8],
            "caps": caps,
            "has_full_kv_ckpt": bool(caps & 1),
            "has_trunk_k3": bool(caps & 2),
            "has_ckpt_drop": bool(caps & 4),
            "has_cpu_embd": bool(caps & 8),
            "has_dflash": bool(caps & 16),
            "has_cpu_moe": has_cpu_moe,
            "moe_dynamic_cache": bool(caps & 64),
            "has_attn_focus": has_attn_focus,
            "has_attn_focus_v2": bool(caps & 256),
            "has_burst_decode": bool(caps & 512),
            "has_burst_mtp3": bool(caps & 1024),
            "n_fa_layers": int(n_fa_layers),
            "moe_gpu_experts": int(moe_gpu_exp),
            "moe_cpu_experts": int(moe_cpu_exp),
            "moe_cpu_threads": int(moe_cpu_th),
            "moe_cpu_isa": _CPU_ISA_NAMES.get(int(moe_cpu_isa_id), "SCALAR") if has_cpu_moe else "",
        }

    def _est_ckpt_bytes(self, pos: int) -> int:
        # Conservative estimate of Host-RAM footprint (GDN + FA KV + optional MTP/DFlash KV)
        n_pages = (pos + 15) // 16 if pos > 0 else 0
        if int(self.gdn_snap_bytes) == 0:
            # All-FA models (e.g. MiniCPM5: 28 FA layers, n_head_kv=2, head_dim=128 Q8_0 -> 272 B/ht)
            fa_layers = max(1, self.n_layer) + (1 if self.has_mtp else 0)
            n_kv = max(1, int(getattr(self, "n_head_kv", 2) or 2))
            b_per_ht = 272 if self.kv_mode_id == 0 else (208 if self.kv_mode_id == 2 else 144)
            kv_bytes = fa_layers * n_pages * 16 * n_kv * b_per_ht
        else:
            fa_layers = max(1, self.n_layer // 4) + (1 if self.has_mtp else 0)
            b_per_ht = 544 if self.kv_mode_id == 0 else (208 if self.kv_mode_id == 2 else 144)
            # n_head_kv <= 4 across 0.8B/9B/27B
            kv_bytes = fa_layers * n_pages * 16 * 4 * b_per_ht
        df_bytes = (6 * n_pages * 16 * 8 * 128 * 2 * 2) if getattr(self, "has_dflash", False) else 0
        return int(self.gdn_snap_bytes) + kv_bytes + df_bytes + self.n_embd * 4

    def cmd_reset(self, clear_ckpts: bool = True) -> None:
        raw = self._rpc(D_CMD_RESET)
        if len(raw) < 4:
            raise RuntimeError(f"Daemon D_CMD_RESET response truncated ({len(raw)} bytes < 4)")
        ok = struct.unpack("<i", raw[:4])[0]
        if ok != 0:
            raise RuntimeError(f"Daemon D_CMD_RESET rejected (code={ok})")
        self.active_tokens = []
        self._last_attn_focus_wire = None
        self.active_focus_wire = b""
        self.active_focus_enable_pos = 1 << 62
        self.active_focus_payload = None
        if clear_ckpts or not self.has_full_kv_ckpt:
            if self.has_ckpt_drop:
                for sl in list(self.checkpoints.keys()):
                    self._rpc(D_CMD_CKPT_DROP, struct.pack("<I", sl))
            self.checkpoints.clear()
            _get_ckpt_focus_map(self).clear()
            self._slot_lru.clear()

    def cmd_ckpt_drop(self, slot: int) -> None:
        if self.has_ckpt_drop:
            self._rpc(D_CMD_CKPT_DROP, struct.pack("<I", slot))
        self.checkpoints.pop(slot, None)
        _get_ckpt_focus_map(self).pop(slot, None)
        self._slot_lru.pop(slot, None)

    def _main_sys_slots(self) -> Tuple[int, ...]:
        if len(self._sys_slots) >= 2:
            return self._sys_slots[: len(self._sys_slots) // 2]
        return self._sys_slots

    def _aux_sys_slots(self) -> Tuple[int, ...]:
        if len(self._sys_slots) >= 2:
            return self._sys_slots[len(self._sys_slots) // 2 :]
        return ()

    def _evict_if_over_budget(
        self,
        incoming_bytes: int,
        protect_slot: int = -1,
        allowed_victims: Optional[Tuple[int, ...]] = None,
    ) -> bool:
        """Evict LRU checkpoints until incoming_bytes fits under MAX_HOST_CKPT_BYTES.
        When allowed_victims is provided (e.g. auxiliary jobs), eviction is strictly confined to
        that pool and returns False without displacing chat state if the cap would still be crossed."""
        if not self.has_ckpt_drop:
            if allowed_victims is None:
                return True
            cur_total = sum(self._slot_lru.values()) - self._slot_lru.get(protect_slot, 0)
            return (cur_total + incoming_bytes) <= MAX_HOST_CKPT_BYTES
        if allowed_victims is not None:
            outside_pool = sum(
                b for s, b in self._slot_lru.items() if s != protect_slot and s not in allowed_victims
            )
            if (outside_pool + incoming_bytes) > MAX_HOST_CKPT_BYTES:
                return False
        aux_slots = self._aux_sys_slots()
        while True:
            cur_total = sum(self._slot_lru.values()) - self._slot_lru.get(protect_slot, 0)
            if (cur_total + incoming_bytes) <= MAX_HOST_CKPT_BYTES:
                return True
            if allowed_victims is not None:
                victim = next(
                    (s for s in self._slot_lru.keys() if s != protect_slot and s in allowed_victims),
                    None,
                )
                if victim is None:
                    return False
                self.cmd_ckpt_drop(victim)
            else:
                if len(self._slot_lru) <= 2:
                    return True
                # Evict auxiliary slots first, then turn slots, keeping core system slots (0, 1) last.
                victim = next(
                    (s for s in self._slot_lru.keys() if s != protect_slot and s in aux_slots),
                    None,
                )
                if victim is None:
                    victim = next(
                        (s for s in self._slot_lru.keys() if s != protect_slot and s in self._turn_slots),
                        None,
                    )
                if victim is None:
                    victim = next((s for s in self._slot_lru.keys() if s != protect_slot), None)
                if victim is None:
                    return True
                self.cmd_ckpt_drop(victim)

    def _pick_lru_slot(self, pool: Tuple[int, ...]) -> int:
        for s in pool:
            if s not in self.checkpoints:
                return s
        for s in self._slot_lru.keys():
            if s in pool:
                return s
        return pool[0]

    def cmd_ckpt_save(
        self,
        slot: int,
        tokens: List[int],
        *,
        allowed_victims: Optional[Tuple[int, ...]] = None,
    ) -> bool:
        est_b = self._est_ckpt_bytes(len(tokens))
        if not self._evict_if_over_budget(est_b, protect_slot=slot, allowed_victims=allowed_victims):
            return False
        ok = struct.unpack("<i", self._rpc(D_CMD_CKPT_SAVE, struct.pack("<Ii", slot, len(tokens))))[0]
        if ok != 0:
            raise RuntimeError(f"Daemon D_CMD_CKPT_SAVE rejected (code={ok}, slot={slot}, pos={len(tokens)})")
        self.checkpoints[slot] = tuple(tokens)
        self._slot_lru[slot] = est_b
        self._slot_lru.move_to_end(slot)
        return True

    def cmd_ckpt_restore(self, slot: int, pos: int) -> bool:
        ok = struct.unpack("<i", self._rpc(D_CMD_CKPT_RESTORE, struct.pack("<Ii", slot, pos)))[0]
        if ok == 0 and slot in self._slot_lru:
            self._slot_lru.move_to_end(slot)
        return ok == 0

    def cmd_scratch_ckpt_save(self, slot: int, pos: int) -> bool:
        if not self.has_full_kv_ckpt:
            return False
        ok = struct.unpack("<i", self._rpc(D_CMD_CKPT_SAVE, struct.pack("<Ii", slot, pos)))[0]
        return ok == 0

    def cmd_scratch_ckpt_restore(self, slot: int, pos: int) -> bool:
        if not self.has_full_kv_ckpt:
            return False
        ok = struct.unpack("<i", self._rpc(D_CMD_CKPT_RESTORE, struct.pack("<Ii", slot, pos)))[0]
        return ok == 0

    def cmd_scratch_ckpt_drop(self, slot: int) -> None:
        if self.has_ckpt_drop:
            try:
                self._rpc(D_CMD_CKPT_DROP, struct.pack("<I", slot))
            except Exception:
                pass

    def cmd_prefill(
        self, pos0: int, toks: List[int], compute_last_logits: bool = True,
        warm_mtp: bool = True, has_prev_h: bool = False,
    ) -> float:
        n = len(toks)
        hdr = struct.pack(
            "<iiBBBB", pos0, n,
            1 if compute_last_logits else 0,
            1 if warm_mtp else 0,
            1 if has_prev_h else 0,
            0,
        )
        body = hdr + (struct.pack(f"<{n}i", *toks) if n > 0 else b"")
        ok, ms = struct.unpack("<if", self._rpc(D_CMD_PREFILL, body))
        if ok != 0:
            raise RuntimeError(f"Daemon D_CMD_PREFILL rejected (code={ok}, pos0={pos0}, n={n})")
        return ms

    def cmd_sample_last(self, sp: bytes, mask: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int) -> int:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = sp + struct.pack("<II", nm, nh) + mb + hist_ids + hist_cnts
        tok = struct.unpack("<i", self._rpc(D_CMD_SAMPLE_LAST, body))[0]
        if tok < 0:
            raise RuntimeError(f"Daemon D_CMD_SAMPLE_LAST rejected (code={tok})")
        return tok

    def cmd_step_k1(
        self, in_tok: int, pos: int, save_h: bool, sp: bytes,
        mask: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int,
    ) -> int:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = struct.pack("<iiBBBB", in_tok, pos, 1 if save_h else 0, 0, 0, 0) + sp + struct.pack("<II", nm, nh) + mb + hist_ids + hist_cnts
        tok = struct.unpack("<i", self._rpc(D_CMD_STEP_K1, body))[0]
        if tok < 0:
            raise RuntimeError(f"Daemon D_CMD_STEP_K1 rejected (code={tok}, pos={pos})")
        return tok

    def cmd_mtp_init_draft(
        self, first_tok: int, mtp_pos: int, sp: bytes,
        mask: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int,
    ) -> int:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = struct.pack("<ii", first_tok, mtp_pos) + sp + struct.pack("<II", nm, nh) + mb + hist_ids + hist_cnts
        tok = struct.unpack("<i", self._rpc(D_CMD_MTP_INIT_DRAFT, body))[0]
        if tok < 0:
            raise RuntimeError(f"Daemon D_CMD_MTP_INIT_DRAFT rejected (code={tok}, pos={mtp_pos})")
        return tok

    def cmd_mtp_verify_step(
        self, cur_tok: int, draft_tok: int, trunk_pos: int, auto_cd: bool, sp: bytes,
        mask0: Optional[bytes], mask1: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int,
    ) -> Tuple[int, int, int, int]:
        mw = (self.n_vocab + 31) // 32
        m0b, nm0 = _mask_to_u32_bytes(mask0, mw)
        m1b, nm1 = _mask_to_u32_bytes(mask1, mw)
        body = (
            struct.pack("<iiiBBBB", cur_tok, draft_tok, trunk_pos, 1 if auto_cd else 0, 0, 0, 0)
            + sp
            + struct.pack("<III", nm0, nm1, nh)
            + m0b + m1b + hist_ids + hist_cnts
        )
        res = struct.unpack("<4i", self._rpc(D_CMD_MTP_VERIFY_STEP, body))
        if res[0] < 0:
            raise RuntimeError(f"Daemon D_CMD_MTP_VERIFY_STEP rejected (code={res[0]}, pos={trunk_pos})")
        return res

    def cmd_mtp_commit_draft(
        self, accepted: int, tv: int, tb: int, trunk_pos: int, do_draft: bool, sp: bytes,
        mask: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int,
    ) -> int:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = (
            struct.pack("<iiiiBBBB", accepted, tv, tb, trunk_pos, 1 if do_draft else 0, 0, 0, 0)
            + sp
            + struct.pack("<II", nm, nh)
            + mb + hist_ids + hist_cnts
        )
        res = struct.unpack("<i", self._rpc(D_CMD_MTP_COMMIT_DRAFT, body))[0]
        if res == -2:
            raise RuntimeError(f"Daemon D_CMD_MTP_COMMIT_DRAFT rejected (code={res}, pos={trunk_pos})")
        return res

    def cmd_mtp3_init_draft(
        self, first_tok: int, mtp_pos: int, sp: bytes,
        hist_ids: bytes, hist_cnts: bytes, nh: int,
        forced_d1: int = 0, mode: int = 0, mask: Optional[bytes] = None,
    ) -> Tuple[int, int]:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = (
            struct.pack("<iiiBBBB", first_tok, mtp_pos, forced_d1, mode, 0, 0, 0)
            + sp
            + struct.pack("<II", nm, nh)
            + mb + hist_ids + hist_cnts
        )
        res = struct.unpack("<2i", self._rpc(D_CMD_MTP3_INIT_DRAFT, body))
        if res[0] == -2 or res[1] == -2:
            raise RuntimeError(f"Daemon D_CMD_MTP3_INIT_DRAFT rejected (res={res}, pos={mtp_pos}, mode={mode})")
        return res

    def cmd_mtp3_verify_step(
        self, cur_tok: int, d1: int, d2: int, trunk_pos: int, auto_cd: bool, sp: bytes,
        hist_ids: bytes, hist_cnts: bytes, nh: int,
        mask0: Optional[bytes] = None, mask1: Optional[bytes] = None, mask2: Optional[bytes] = None,
        d1_forced: bool = False, d2_forced: bool = False,
    ) -> Tuple[int, int, int, int, int, int]:
        mw = (self.n_vocab + 31) // 32
        m0b, nm0 = _mask_to_u32_bytes(mask0, mw)
        m1b, nm1 = _mask_to_u32_bytes(mask1, mw)
        m2b, nm2 = _mask_to_u32_bytes(mask2, mw)
        flags = (1 if auto_cd else 0) | (2 if d1_forced else 0) | (4 if d2_forced else 0)
        body = (
            struct.pack("<iiiiBBBB", cur_tok, d1, d2, trunk_pos, flags, 0, 0, 0)
            + sp
            + struct.pack("<IIII", nm0, nm1, nm2, nh)
            + m0b + m1b + m2b + hist_ids + hist_cnts
        )
        res = struct.unpack("<6i", self._rpc(D_CMD_MTP3_VERIFY_STEP, body))
        if res[0] < 0:
            raise RuntimeError(f"Daemon D_CMD_MTP3_VERIFY_STEP rejected (code={res[0]}, pos={trunk_pos})")
        return res

    def cmd_mtp3_commit_draft(
        self, n_acc: int, t0: int, t1: int, t2: int, trunk_pos: int, forced_d1: int, mode: int,
        sp: bytes, mask: Optional[bytes], hist_ids: bytes, hist_cnts: bytes, nh: int,
    ) -> Tuple[int, int]:
        mw = (self.n_vocab + 31) // 32
        mb, nm = _mask_to_u32_bytes(mask, mw)
        body = (
            struct.pack("<iiiiiiBBBB", n_acc, t0, t1, t2, trunk_pos, forced_d1, mode, 0, 0, 0)
            + sp
            + struct.pack("<II", nm, nh)
            + mb + hist_ids + hist_cnts
        )
        res = struct.unpack("<2i", self._rpc(D_CMD_MTP3_COMMIT_DRAFT, body))
        if res[0] == -2 or res[1] == -2:
            raise RuntimeError(f"Daemon D_CMD_MTP3_COMMIT_DRAFT rejected (res={res}, pos={trunk_pos}, mode={mode})")
        return res

    def cmd_set_draft_tiles(self, tiles: List[int]) -> int:
        n = len(tiles)
        body = struct.pack(f"<I{n}i", n, *tiles)
        ok = struct.unpack("<i", self._rpc(D_CMD_SET_DRAFT_TILES, body))[0]
        if ok < 0:
            raise RuntimeError(f"Daemon D_CMD_SET_DRAFT_TILES rejected (code={ok}, n={n})")
        return ok

    def cmd_trunk_verify_k3(
        self, cur_tok: int, d1: int, d2: int, trunk_pos: int, max_accept: int, save_h: bool, sp: bytes,
        hist_ids: bytes, hist_cnts: bytes, nh: int,
        mask0: Optional[bytes] = None, mask1: Optional[bytes] = None, mask2: Optional[bytes] = None,
    ) -> Tuple[int, int, int, int]:
        mw = (self.n_vocab + 31) // 32
        m0b, nm0 = _mask_to_u32_bytes(mask0, mw)
        m1b, nm1 = _mask_to_u32_bytes(mask1, mw)
        m2b, nm2 = _mask_to_u32_bytes(mask2, mw)
        flags = 1 if save_h else 0
        body = (
            struct.pack("<iiiiBBBB", cur_tok, d1, d2, trunk_pos, int(max_accept), flags, 0, 0)
            + sp
            + struct.pack("<IIII", nm0, nm1, nm2, nh)
            + m0b + m1b + m2b + hist_ids + hist_cnts
        )
        res = struct.unpack("<4i", self._rpc(D_CMD_TRUNK_VERIFY_K3, body))
        if res[0] < 0:
            raise RuntimeError(f"Daemon D_CMD_TRUNK_VERIFY_K3 rejected (code={res[0]}, pos={trunk_pos})")
        return res

    def cmd_dflash_draft(
        self, cur_tok: int, pos: int, max_k: int = 16,
        adaptive: bool = True, min_k: int = 6, conf_thresh: float = 0.08,
    ) -> List[int]:
        body = struct.pack(
            "<iiBBBBf",
            int(cur_tok), int(pos),
            max(2, min(255, int(max_k))),
            1 if adaptive else 0,
            max(2, min(255, int(min_k))),
            0,
            float(conf_thresh),
        )
        raw = self._rpc(D_CMD_DFLASH_DRAFT, body)
        k_verify = struct.unpack("<i", raw[:4])[0]
        if k_verify < 1:
            raise RuntimeError(f"Daemon D_CMD_DFLASH_DRAFT rejected (code={k_verify}, pos={pos})")
        n_draft = k_verify - 1
        if n_draft <= 0:
            return []
        return list(struct.unpack(f"<{n_draft}i", raw[4 : 4 + 4 * n_draft]))

    def cmd_dflash_verify(
        self, cur_tok: int, pos: int, draft_toks: List[int], save_h: bool, sp: bytes,
        hist_ids: bytes, hist_cnts: bytes, nh: int,
        masks: Optional[List[bytes]] = None,
    ) -> List[int]:
        k_verify = 1 + len(draft_toks)
        mw = (self.n_vocab + 31) // 32
        n_masks = 0
        mask_w = 0
        mask_blob = b""
        if masks is not None:
            if len(masks) != k_verify:
                raise ValueError(f"Expected {k_verify} grammar bitmasks, got {len(masks)}")
            parts: List[bytes] = []
            for bm in masks:
                mb, nm = _mask_to_u32_bytes(bm, mw)
                if nm < mw:
                    mb = mb + (b"\x00" * ((mw - nm) * 4))
                parts.append(mb)
            n_masks = k_verify
            mask_w = mw
            mask_blob = b"".join(parts)
        hdr = struct.pack(
            "<iiBBBB",
            int(cur_tok), int(pos),
            k_verify, n_masks,
            1 if save_h else 0,
            0,
        )
        draft_blob = struct.pack(f"<{len(draft_toks)}i", *draft_toks) if draft_toks else b""
        body = hdr + sp + struct.pack("<III", mask_w, nh, 0) + draft_blob + mask_blob + hist_ids + hist_cnts
        raw = self._rpc(D_CMD_DFLASH_VERIFY, body)
        produced = struct.unpack("<i", raw[:4])[0]
        if produced < 1:
            raise RuntimeError(f"Daemon D_CMD_DFLASH_VERIFY rejected (code={produced}, pos={pos}, K={k_verify})")
        return list(struct.unpack(f"<{produced}i", raw[4 : 4 + 4 * produced]))

    def cmd_set_attn_focus(
        self,
        spans: Sequence[Union[Tuple[int, int, float], Tuple[int, int, float, int]]] = (),
        layer_mask_lo: int = 0,
        layer_mask_hi: int = 0,
        gamma_ln: float = 0.0,
        ref_len: float = 1024.0,
        max_boost_ln: float = 2.5,
    ) -> bool:
        """Update device-resident AttnFocusTable (HIP-Graph safe, 0 recapture, byte-exact RPC dedup)."""
        if not getattr(self, "has_attn_focus", False):
            return False
        wire = _serialize_attn_focus_wire(
            spans=spans,
            layer_mask_lo=layer_mask_lo,
            layer_mask_hi=layer_mask_hi,
            gamma_ln=gamma_ln,
            ref_len=ref_len,
            max_boost_ln=max_boost_ln,
            include_min_q_pos=(None if getattr(self, "has_attn_focus_v2", True) else False),
        )
        if wire:
            n_fa = int(getattr(self, "n_fa_layers", 0))
            if 0 < n_fa < 64:
                full_mask = layer_mask_lo | (layer_mask_hi << 32)
                valid_mask = (1 << n_fa) - 1
                if (full_mask & ~valid_mask) != 0:
                    raise ValueError(
                        f"Attention focus layer mask 0x{full_mask:x} sets bit >= n_fa_layers ({n_fa})"
                    )
        if getattr(self, "_last_attn_focus_wire", None) == wire:
            return True
        raw = self._rpc(D_CMD_SET_ATTN_FOCUS, wire)
        if len(raw) < 4:
            raise RuntimeError(f"Daemon D_CMD_SET_ATTN_FOCUS response truncated ({len(raw)} bytes < 4)")
        ok = struct.unpack("<i", raw[:4])[0]
        if ok != 0:
            kind = "clear" if not wire else f"n_spans={len(spans)}"
            raise RuntimeError(f"Daemon D_CMD_SET_ATTN_FOCUS({kind}) rejected (code={ok})")
        self._last_attn_focus_wire = wire
        return True

    def cmd_burst_decode(
        self,
        in_tok: int,
        pos0: int,
        max_steps: int,
        save_h: bool,
        sp: bytes,
        stop_ids: Sequence[int] = (),
        hist_ids: bytes = b"",
        hist_cnts: bytes = b"",
        nh: int = 0,
    ) -> List[int]:
        """[Opt #2] Run 1..16 unconstrained graphed K=1 steps in a single RPC round-trip."""
        steps_u = max(1, min(16, int(max_steps)))
        stops_clean = [int(t) for t in stop_ids if 0 <= int(t) < self.n_vocab][:32]
        n_stops = len(stops_clean)
        stop_blob = struct.pack(f"<{n_stops}i", *stops_clean) if n_stops else b""
        hdr = struct.pack("<iiBBBB", int(in_tok), int(pos0), steps_u, 1 if save_h else 0, n_stops, 0)
        body = hdr + sp + struct.pack("<II", int(nh), 0) + stop_blob + hist_ids + hist_cnts
        raw = self._rpc(D_CMD_BURST_DECODE, body)
        if len(raw) < 4:
            raise RuntimeError(f"Daemon D_CMD_BURST_DECODE response truncated ({len(raw)} bytes < 4)")
        n_emit = struct.unpack("<i", raw[:4])[0]
        if n_emit < 1:
            raise RuntimeError(f"Daemon D_CMD_BURST_DECODE rejected (code={n_emit}, pos={pos0})")
        if n_emit > steps_u:
            raise RuntimeError(f"Daemon D_CMD_BURST_DECODE emitted too many tokens ({n_emit} > {steps_u})")
        if len(raw) != 4 + 4 * n_emit:
            raise RuntimeError(f"Daemon D_CMD_BURST_DECODE frame size mismatch ({len(raw)} != {4 + 4 * n_emit})")
        emitted = list(struct.unpack(f"<{n_emit}i", raw[4:]))
        n_voc = int(getattr(self, "n_vocab", 0))
        if n_voc > 0 and any(t < 0 or t >= n_voc for t in emitted):
            raise RuntimeError("Daemon D_CMD_BURST_DECODE returned out-of-range token id")
        return emitted

    def cmd_burst_mtp3(
        self,
        cur_tok: int,
        d1: int,
        d2: int,
        trunk_pos: int,
        max_steps: int,
        max_toks_out: int,
        sp: bytes,
        stop_ids: Sequence[int] = (),
        hist_ids: bytes = b"",
        hist_cnts: bytes = b"",
        nh: int = 0,
    ) -> Tuple[int, int, int, int, int, List[int]]:
        """[Opt #2] Run 1..8 unconstrained graphed MTP3 verify+draft steps in a single RPC round-trip."""
        steps_u = max(1, min(8, int(max_steps)))
        toks_u = max(1, min(24, int(max_toks_out)))
        stops_clean = [int(t) for t in stop_ids if 0 <= int(t) < self.n_vocab][:32]
        n_stops = len(stops_clean)
        stop_blob = struct.pack(f"<{n_stops}i", *stops_clean) if n_stops else b""
        hdr = struct.pack(
            "<iiiiBBBB",
            int(cur_tok), int(d1), int(d2), int(trunk_pos),
            steps_u, toks_u, n_stops, 0,
        )
        body = hdr + sp + struct.pack("<II", int(nh), 0) + stop_blob + hist_ids + hist_cnts
        raw = self._rpc(D_CMD_BURST_MTP3, body)
        if len(raw) < 24:
            raise RuntimeError(f"Daemon D_CMD_BURST_MTP3 response truncated ({len(raw)} bytes < 24)")
        steps_done, acc1_cnt, acc2_cnt, next_d1, next_d2, n_emit = struct.unpack("<6i", raw[:24])
        if steps_done < 0:
            raise RuntimeError(f"Daemon D_CMD_BURST_MTP3 rejected (code={steps_done}, pos={trunk_pos})")
        if steps_done > steps_u or acc1_cnt < 0 or acc2_cnt < 0 or acc2_cnt > acc1_cnt or acc1_cnt > steps_done:
            raise RuntimeError(
                f"Daemon D_CMD_BURST_MTP3 invalid counters (steps={steps_done}/{steps_u}, acc1={acc1_cnt}, acc2={acc2_cnt})"
            )
        if n_emit < 0 or n_emit > toks_u or n_emit != (steps_done + acc1_cnt + acc2_cnt):
            raise RuntimeError(
                f"Daemon D_CMD_BURST_MTP3 emission mismatch (n_emit={n_emit}, expected={steps_done + acc1_cnt + acc2_cnt}, cap={toks_u})"
            )
        if len(raw) != 24 + 4 * n_emit:
            raise RuntimeError(f"Daemon D_CMD_BURST_MTP3 frame size mismatch ({len(raw)} != {24 + 4 * n_emit})")
        emitted = list(struct.unpack(f"<{n_emit}i", raw[24:])) if n_emit > 0 else []
        n_voc = int(getattr(self, "n_vocab", 0))
        if n_voc > 0:
            if any(t < 0 or t >= n_voc for t in emitted):
                raise RuntimeError("Daemon D_CMD_BURST_MTP3 returned out-of-range emitted token id")
            if (next_d1 != -1 and (next_d1 < 0 or next_d1 >= n_voc)) or (
                next_d2 != -1 and (next_d2 < 0 or next_d2 >= n_voc)
            ):
                raise RuntimeError("Daemon D_CMD_BURST_MTP3 returned out-of-range draft token id")
        return steps_done, acc1_cnt, acc2_cnt, next_d1, next_d2, emitted

    def shutdown(self) -> None:
        acquired = self.lock.acquire(timeout=3.0)
        try:
            if acquired and self.proc.poll() is None:
                try:
                    self._rpc(D_CMD_SHUTDOWN)
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=3)
                except Exception:
                    try:
                        self.proc.kill()
                        self.proc.wait(timeout=2)
                    except Exception:
                        pass
        finally:
            for stream in (getattr(self, "_in", None), getattr(self, "_out", None)):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            job_h = getattr(self, "_win32_job_handle", None)
            if job_h is not None:
                self._win32_job_handle = None
                _close_win32_handle(job_h)
            if acquired:
                self.lock.release()


_XML_FUNC_OPEN_RE = re.compile(r"<function=([^\s>]+)>\r?\n")
_XML_PARAM_OPEN_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-]+)>\r?\n")
_XML_MCPM_FUNC_OPEN_RE = re.compile(r'<function\s+name="([^"]+)">')
_XML_MCPM_PARAM_OPEN_RE = re.compile(r'<param\s+name="([A-Za-z0-9_.\-]+)">')


def _build_tool_param_modes(tools: List[Dict[str, Any]]) -> Dict[Tuple[Optional[str], str], str]:
    """Map (fn_name, param_name) -> 'json' | 'raw' from OpenAI tool schemas so string params starting with '[' aren't misparsed as JSON."""
    modes: Dict[Tuple[Optional[str], str], str] = {}
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        fn_name = fn.get("name")
        if not isinstance(fn_name, str) or not fn_name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        root_defs: Dict[str, Any] = {}
        if isinstance(params.get("$defs"), dict):
            root_defs["$defs"] = params["$defs"]
        if isinstance(params.get("definitions"), dict):
            root_defs["definitions"] = params["definitions"]
        for p_name, p_schema in props.items():
            ps_raw = p_schema if isinstance(p_schema, dict) else {}
            _, non_null, _ = _unwrap_nullable_schema(ps_raw, root_defs)
            if non_null == ["object"] or non_null == ["array"]:
                modes[(fn_name, p_name)] = "json"
            elif non_null:
                modes[(fn_name, p_name)] = "raw"
    return modes


class _PhraseRedirector:
    """Decoding-time on-the-fly phrase -> tag redirector with JSON key-path scoping & UTF-8-safe KV rollback."""

    def __init__(
        self,
        replace_map: Dict[str, str],
        fields: List[str],
        tools_active: bool,
        apply_to_plain_text: bool = True,
        enable_thinking: bool = False,
        max_replacements: int = 16,
        param_modes: Optional[Dict[Tuple[Optional[str], str], str]] = None,
        allow_plain_outside_tool_call: bool = False,
        root_json_mode: bool = False,
        xml_style: str = "qwen35",
    ) -> None:
        self.xml_style = xml_style
        self.replace_items: List[Tuple[str, str]] = sorted(
            replace_map.items(), key=lambda kv: (-len(kv[0]), kv[0])
        )
        self.prefixes: Set[str] = set()
        self.lead_utf8_prefixes: Set[bytes] = set()
        self.max_key_len = 0
        for k, _ in self.replace_items:
            if len(k) > self.max_key_len:
                self.max_key_len = len(k)
            for L in range(1, len(k)):
                self.prefixes.add(k[:L])
            enc0 = k[0].encode("utf-8")
            for blen in range(1, len(enc0)):
                self.lead_utf8_prefixes.add(enc0[:blen])
        # Account for multi-token split UTF-8 characters (e.g. 嗚 = 2 tokens -> 嗚嗚嗚 = 6 tokens)
        self.max_hold_tokens = max(12, self.max_key_len * 3 + 4)
        self.fields_set: Set[str] = set(fields)
        self.tools_active = tools_active
        self.root_json_mode = bool(root_json_mode and not tools_active)
        self.apply_to_plain_text = apply_to_plain_text
        self.param_modes: Dict[Tuple[Optional[str], str], str] = dict(param_modes or {})
        self.allow_plain_outside_tool_call = bool(allow_plain_outside_tool_call and apply_to_plain_text)
        self.in_think = bool(enable_thinking)
        self.in_tool_call = False
        self.active_xml_fn: Optional[str] = None
        self.active_xml_param: Optional[str] = None
        self.xml_tail = ""
        self.last_cross_trim = 0
        self.param_mode = "json" if self.root_json_mode else "none"  # "none" | "unknown" | "raw" | "json"
        self.json_stack: List[Tuple[str, Optional[str], bool]] = []
        self.json_in_str = False
        self.json_esc = False
        self.json_str_is_val = False
        self.json_key_buf = ""

        self.max_replacements = max_replacements
        self.total_replacements = 0
        self.suppress_next_toks: Set[int] = set()
        self.suppress_ws_budget = 0

        self.holding = False
        self.hold_text = ""
        self.hold_tokens: List[int] = []
        self.hold_elig_start = 0
        self.hold_elig_end = 0
        self.hold_in_json = False
        self.save_pos = 0
        self.has_gpu_snap = False
        self.saved_dec_state: Any = None
        self.saved_emit = 0
        self.saved_recent: Optional[List[int]] = None
        self.saved_xml_state: Any = None

    def get_xml_state(self) -> Tuple[Any, ...]:
        return (
            self.in_think,
            self.in_tool_call,
            self.active_xml_fn,
            self.active_xml_param,
            self.xml_tail,
            self.param_mode,
            list(self.json_stack),
            self.json_in_str,
            self.json_esc,
            self.json_str_is_val,
            self.json_key_buf,
        )

    def set_xml_state(self, st: Any) -> None:
        if st is not None:
            (
                self.in_think,
                self.in_tool_call,
                self.active_xml_fn,
                self.active_xml_param,
                self.xml_tail,
                self.param_mode,
                j_stack,
                self.json_in_str,
                self.json_esc,
                self.json_str_is_val,
                self.json_key_buf,
            ) = st
            self.json_stack = list(j_stack)

    def clear_hold(self) -> None:
        self.holding = False
        self.hold_text = ""
        self.hold_tokens = []
        self.hold_elig_start = 0
        self.hold_elig_end = 0
        self.hold_in_json = False
        self.save_pos = 0
        self.has_gpu_snap = False
        self.saved_dec_state = None
        self.saved_emit = 0
        self.saved_recent = None
        self.saved_xml_state = None

    def start_hold(
        self,
        tok: int,
        piece: str,
        elig_start: int,
        elig_end: int,
        in_json: bool,
        save_pos: int,
        dec_state: Any,
        saved_emit: int,
        saved_recent: Optional[List[int]],
        saved_xml_state: Any,
    ) -> None:
        self.holding = True
        self.hold_text = piece
        self.hold_tokens = [tok]
        self.hold_elig_start = elig_start
        self.hold_elig_end = elig_end
        self.hold_in_json = in_json
        self.save_pos = save_pos
        self.has_gpu_snap = False
        self.saved_dec_state = dec_state
        self.saved_emit = saved_emit
        self.saved_recent = saved_recent
        self.saved_xml_state = saved_xml_state

    def _current_path_parts(self) -> List[str]:
        if self.root_json_mode:
            parts: List[str] = []
        else:
            if self.active_xml_param is None:
                return []
            if self.param_mode != "json":
                return [self.active_xml_param]
            parts = [self.active_xml_param]
        for kind, key_name, _ in self.json_stack:
            if kind == "arr":
                parts.append("[]")
            elif kind == "obj" and key_name is not None:
                parts.append(key_name)
        return parts

    def in_json_string(self) -> bool:
        return (self.tools_active or self.root_json_mode) and self.param_mode == "json" and self.json_in_str and self.json_str_is_val

    def is_eligible(self) -> bool:
        if self.in_think or self.total_replacements >= self.max_replacements:
            return False
        if self.root_json_mode:
            if not (self.json_in_str and self.json_str_is_val):
                return False
            return _field_path_matches(self._current_path_parts(), self.fields_set)
        if self.tools_active:
            if self.active_xml_param is None:
                return (not self.in_tool_call) and self.allow_plain_outside_tool_call
            if self.param_mode == "json":
                if not (self.json_in_str and self.json_str_is_val):
                    return False
                return _field_path_matches(self._current_path_parts(), self.fields_set)
            if self.param_mode == "raw":
                return _field_path_matches([self.active_xml_param], self.fields_set)
            return False
        return self.apply_to_plain_text

    def _lookup_param_mode(self, param_name: str) -> str:
        if self.active_xml_fn is not None:
            m = self.param_modes.get((self.active_xml_fn, param_name))
            if m is not None:
                return m
        m_any = self.param_modes.get((None, param_name))
        if m_any is not None:
            return m_any
        return "unknown"

    def advance_text(self, text: str) -> List[Tuple[int, int, bool]]:
        """Advance <think>, <tool_call>, <function=NAME>, <parameter=NAME>, and JSON key-path state char-by-char."""
        self.last_cross_trim = 0
        if not text:
            return []
        spans: List[Tuple[int, int, bool]] = []
        cur_start = -1
        cur_json = False

        def _mark(idx: int, elig: bool, is_js: bool) -> None:
            nonlocal cur_start, cur_json
            if elig:
                if cur_start < 0:
                    cur_start = idx
                    cur_json = is_js
                elif cur_json != is_js:
                    spans.append((cur_start, idx, cur_json))
                    cur_start = idx
                    cur_json = is_js
            else:
                if cur_start >= 0:
                    spans.append((cur_start, idx, cur_json))
                    cur_start = -1

        def _trim_tail(idx: int, n_chars: int) -> None:
            nonlocal cur_start
            raw_end = idx - n_chars
            if raw_end < 0 and not spans:
                self.last_cross_trim = max(self.last_cross_trim, -raw_end)
            if cur_start >= 0:
                end = max(cur_start, raw_end)
                if end > cur_start:
                    spans.append((cur_start, end, cur_json))
                cur_start = -1

        for idx, ch in enumerate(text):
            self.xml_tail = (self.xml_tail + ch)[-256:]
            if self.in_think:
                _mark(idx, False, False)
                if self.xml_tail.endswith("</think>"):
                    self.in_think = False
                    self.xml_tail = ""
                continue

            if not self.tools_active and not self.root_json_mode:
                elig = self.apply_to_plain_text and (self.total_replacements < self.max_replacements)
                _mark(idx, elig, False)
                continue

            if self.tools_active and self.active_xml_param is None:
                if ch == ">" and self.xml_tail.endswith("<tool_call>"):
                    _trim_tail(idx, len("<tool_call>") - 1)
                    self.in_tool_call = True
                    self.active_xml_fn = None
                    self.xml_tail = ""
                    continue
                if ch == ">" and self.xml_tail.endswith("</tool_call>"):
                    _trim_tail(idx, len("</tool_call>") - 1)
                    self.in_tool_call = False
                    self.active_xml_fn = None
                    self.xml_tail = ""
                    continue
                if ch == ">" and self.xml_tail.endswith("</function>"):
                    _trim_tail(idx, len("</function>") - 1)
                    if self.xml_style == "minicpm5":
                        self.in_tool_call = False
                    self.active_xml_fn = None
                    self.xml_tail = ""
                    continue
                if self.xml_style == "minicpm5" and ch == ">":
                    m_fn = _XML_MCPM_FUNC_OPEN_RE.search(self.xml_tail)
                    if m_fn is not None and m_fn.end() == len(self.xml_tail):
                        _trim_tail(idx, m_fn.end() - m_fn.start() - 1)
                        self.in_tool_call = True
                        self.active_xml_fn = m_fn.group(1)
                        self.xml_tail = ""
                        continue
                    m_open = _XML_MCPM_PARAM_OPEN_RE.search(self.xml_tail)
                    if m_open is not None and m_open.end() == len(self.xml_tail):
                        _trim_tail(idx, m_open.end() - m_open.start() - 1)
                        self.in_tool_call = True
                        self.active_xml_param = m_open.group(1)
                        self.param_mode = self._lookup_param_mode(self.active_xml_param)
                        self.json_stack = []
                        self.json_in_str = False
                        self.json_esc = False
                        self.json_str_is_val = False
                        self.json_key_buf = ""
                        self.xml_tail = ""
                        continue
                if ch == "\n":
                    m_fn = _XML_FUNC_OPEN_RE.search(self.xml_tail)
                    if m_fn is not None and m_fn.end() == len(self.xml_tail):
                        _trim_tail(idx, m_fn.end() - m_fn.start() - 1)
                        self.in_tool_call = True
                        self.active_xml_fn = m_fn.group(1)
                        self.xml_tail = ""
                        continue
                    m_open = _XML_PARAM_OPEN_RE.search(self.xml_tail)
                    if m_open is not None and m_open.end() == len(self.xml_tail):
                        _trim_tail(idx, m_open.end() - m_open.start() - 1)
                        self.in_tool_call = True
                        self.active_xml_param = m_open.group(1)
                        self.param_mode = self._lookup_param_mode(self.active_xml_param)
                        self.json_stack = []
                        self.json_in_str = False
                        self.json_esc = False
                        self.json_str_is_val = False
                        self.json_key_buf = ""
                        self.xml_tail = ""
                        continue
                elig = (
                    (not self.in_tool_call)
                    and self.allow_plain_outside_tool_call
                    and (self.total_replacements < self.max_replacements)
                )
                _mark(idx, elig, False)
                continue

            if self.xml_style == "minicpm5" and self.param_mode in ("unknown", "raw", "json"):
                if not self.json_stack and not self.json_in_str and "<![CDATA[".startswith(self.xml_tail):
                    _mark(idx, False, False)
                    if self.xml_tail == "<![CDATA[":
                        self.xml_tail = ""
                    continue

            if self.param_mode == "unknown":
                if ch in " \t\r\n":
                    _mark(idx, False, False)
                    continue
                if ch in "{[":
                    self.param_mode = "json"
                else:
                    self.param_mode = "raw"

            if self.param_mode == "raw":
                close_tag = "</param>" if self.xml_style == "minicpm5" else "</parameter>"
                if ch == ">" and self.xml_tail.endswith(close_tag):
                    _trim_tail(idx, len(close_tag) - 1)
                    self.active_xml_param = None
                    self.param_mode = "none"
                    self.xml_tail = ""
                elif self.xml_style == "minicpm5" and ch == ">" and self.xml_tail.endswith("]]>"):
                    _trim_tail(idx, 2)
                    self.xml_tail = ""
                else:
                    elig = (
                        self.total_replacements < self.max_replacements
                        and _field_path_matches([self.active_xml_param], self.fields_set)
                    )
                    _mark(idx, elig, False)
                continue

            # param_mode == "json"
            if self.json_in_str:
                if self.json_esc:
                    self.json_esc = False
                    if self.json_str_is_val:
                        elig = (
                            self.total_replacements < self.max_replacements
                            and _field_path_matches(self._current_path_parts(), self.fields_set)
                        )
                        _mark(idx, elig, True)
                    else:
                        self.json_key_buf += ch
                        _mark(idx, False, False)
                elif ch == "\\":
                    self.json_esc = True
                    if self.json_str_is_val:
                        elig = (
                            self.total_replacements < self.max_replacements
                            and _field_path_matches(self._current_path_parts(), self.fields_set)
                        )
                        _mark(idx, elig, True)
                    else:
                        _mark(idx, False, False)
                elif ch == '"':
                    self.json_in_str = False
                    if (not self.json_str_is_val) and self.json_stack and self.json_stack[-1][0] == "obj":
                        self.json_stack[-1] = ("obj", self.json_key_buf, False)
                    self.json_str_is_val = False
                    self.json_key_buf = ""
                    _mark(idx, False, False)
                else:
                    if self.json_str_is_val:
                        elig = (
                            self.total_replacements < self.max_replacements
                            and _field_path_matches(self._current_path_parts(), self.fields_set)
                        )
                        _mark(idx, elig, True)
                    else:
                        self.json_key_buf += ch
                        _mark(idx, False, False)
            else:
                _mark(idx, False, False)
                if ch == "{":
                    self.json_stack.append(("obj", None, True))
                elif ch == "[":
                    self.json_stack.append(("arr", None, False))
                elif ch in "}]":
                    if self.json_stack:
                        self.json_stack.pop()
                elif ch == ":":
                    if self.json_stack and self.json_stack[-1][0] == "obj":
                        self.json_stack[-1] = ("obj", self.json_stack[-1][1], False)
                elif ch == ",":
                    if self.json_stack and self.json_stack[-1][0] == "obj":
                        self.json_stack[-1] = ("obj", None, True)
                elif ch == '"':
                    self.json_in_str = True
                    self.json_esc = False
                    self.json_key_buf = ""
                    if self.json_stack and self.json_stack[-1][0] == "obj" and self.json_stack[-1][2]:
                        self.json_str_is_val = False
                    else:
                        self.json_str_is_val = True
                elif self.tools_active and ch == ">" and (
                    self.xml_tail.endswith("</parameter>")
                    or (self.xml_style == "minicpm5" and self.xml_tail.endswith("</param>"))
                ):
                    self.active_xml_param = None
                    self.param_mode = "none"
                    self.json_stack = []
                    self.xml_tail = ""

        if cur_start >= 0:
            spans.append((cur_start, len(text), cur_json))
        return spans

    def observe_text(self, text: str) -> None:
        """Advance state tracker without collecting spans."""
        self.advance_text(text)

    def inspect_text(self, text: str, allow_longer_hold: bool) -> Tuple[str, int, str, str]:
        """Returns ('MATCH', idx, src, target) | ('HOLD', 0, '', '') | ('NONE', 0, '', '')."""
        if not text:
            return "NONE", 0, "", ""
        n = len(text)
        pos = 0
        first_match: Optional[Tuple[int, str, str]] = None
        while pos < n:
            best_idx = -1
            best_src = ""
            best_tgt = ""
            for src, tgt in self.replace_items:
                idx = text.find(src, pos)
                if idx >= 0:
                    if best_idx < 0 or idx < best_idx or (idx == best_idx and len(src) > len(best_src)):
                        best_idx = idx
                        best_src = src
                        best_tgt = tgt
            if best_idx < 0:
                break
            if allow_longer_hold:
                tail = text[best_idx:]
                if tail in self.prefixes:
                    return "HOLD", 0, "", ""
            if first_match is None:
                first_match = (best_idx, best_src, best_tgt)
            pos = best_idx + len(best_src)

        if allow_longer_hold and self.prefixes and pos < n:
            rem = text[pos:]
            lim = min(len(rem), self.max_key_len - 1)
            for L in range(lim, 0, -1):
                if rem[-L:] in self.prefixes:
                    return "HOLD", 0, "", ""

        if first_match is not None:
            return "MATCH", first_match[0], first_match[1], first_match[2]
        return "NONE", 0, "", ""

    def replace_all_in_span(
        self, text: str, in_json: bool, max_count: int
    ) -> Tuple[str, int, str, str, str]:
        """Replace all non-overlapping matches left-to-right (longest at earliest pos) up to max_count."""
        if not text or max_count <= 0:
            return text, 0, "", "", text
        out_parts: List[str] = []
        pos = 0
        count = 0
        last_src = ""
        last_tgt = ""
        n = len(text)
        while pos < n and count < max_count:
            best_idx = -1
            best_src = ""
            best_tgt = ""
            for src, tgt in self.replace_items:
                idx = text.find(src, pos)
                if idx >= 0:
                    if best_idx < 0 or idx < best_idx or (idx == best_idx and len(src) > len(best_src)):
                        best_idx = idx
                        best_src = src
                        best_tgt = tgt
            if best_idx < 0:
                break
            out_parts.append(text[pos:best_idx])
            tgt_eff = json.dumps(best_tgt, ensure_ascii=False)[1:-1] if in_json else best_tgt
            out_parts.append(tgt_eff)
            pos = best_idx + len(best_src)
            count += 1
            last_src = best_src
            last_tgt = best_tgt
        after_last = text[pos:]
        out_parts.append(after_last)
        return "".join(out_parts), count, last_src, last_tgt, after_last


class RDNAInferenceEngine:
    """High-level tokenizer + llguidance grammar + prefix cache + streaming generator."""

    is_minicpm5: bool = False
    xml_style: str = "qwen35"
    mcpm_fn_open_id: Optional[int] = None
    mcpm_fn_close_id: Optional[int] = None
    mcpm_param_open_id: Optional[int] = None
    mcpm_param_close_id: Optional[int] = None

    def __init__(
        self,
        daemon: RDNADaemonClient,
        model_path: Path,
        model_id: str,
        vocab_fallback: Optional[Path] = None,
        phrase_rules_path: Optional[Path] = None,
        attn_focus_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.daemon = daemon
        self.model_id = model_id
        self.tok = Qwen35GGUFTokenizer(model_path, fallback_gguf=vocab_fallback)
        self.is_minicpm5: bool = bool(getattr(self.tok, "is_minicpm5", False))
        self.xml_style: str = "minicpm5" if self.is_minicpm5 else "qwen35"
        if getattr(self.tok, "n_head_kv", 0) > 0:
            self.daemon.n_head_kv = self.tok.n_head_kv

        # Build fast byte table + llguidance LLTokenizer directly from GGUF metadata (0 HF downloads!)
        special_set = set(self.tok.special.values())
        self.special_set = special_set
        self.tool_call_start_id: Optional[int] = self.tok.special.get("<tool_call>")
        self.tool_call_end_id: Optional[int] = self.tok.special.get("</tool_call>")
        self.mcpm_fn_open_id: Optional[int] = self.tok.special.get("<function")
        self.mcpm_fn_close_id: Optional[int] = self.tok.special.get("</function>")
        self.mcpm_param_open_id: Optional[int] = self.tok.special.get("<param")
        self.mcpm_param_close_id: Optional[int] = self.tok.special.get("</param>")
        self.think_start_id: Optional[int] = self.tok.special.get("<think>")
        self.think_end_id: Optional[int] = self.tok.special.get("</think>")
        self.id_to_bytes: List[bytes] = []
        for i, s in enumerate(self.tok.id2tok):
            if i in special_set:
                self.id_to_bytes.append(s.encode("utf-8"))
            else:
                self.id_to_bytes.append(bytes(self.tok.u2b[ch] for ch in s if ch in self.tok.u2b))

        class _GTok:
            def __init__(self, outer: RDNAInferenceEngine) -> None:
                self.eos_token_id = getattr(outer.tok, "chat_eos_id", outer.tok.eos_id)
                self.bos_token_id = None
                self.tokens = outer.id_to_bytes
                self.special_token_ids = sorted(outer.special_set)
                self._outer = outer
            def __call__(self, s: Any) -> List[int]:
                if isinstance(s, bytes):
                    s = s.decode("utf-8", errors="replace")
                # Pure ordinary BPE (never split into special token IDs during byte-sequence encoding)
                ids: List[int] = []
                tok = self._outer.tok
                for ch in tok.pretokenize(s):
                    u = "".join(tok.b2u[b] for b in ch.encode("utf-8"))
                    for piece in tok._bpe(u):
                        if piece in tok.tok2id:
                            ids.append(tok.tok2id[piece])
                return ids

        self._gtok = _GTok(self)
        self.ltok = llguidance.LLTokenizer(llguidance.TokenizerWrapper(self._gtok))
        self._grammar_cache_lock = threading.Lock()
        self._grammar_cache: "collections.OrderedDict[Tuple[str, str], llguidance.LLMatcher]" = collections.OrderedDict()
        self._sys_tok_cache_lock = threading.Lock()
        self._sys_tok_cache: "collections.OrderedDict[str, Tuple[int, ...]]" = collections.OrderedDict()
        # Safe split invariant: encode(A + B, add_bos=True) == encode(A, add_bos=True) + encode(B, add_bos=False)
        # whenever A ends with '\n', B starts with '<|im_start|>', and no special token spans '\n<' or extends '<|im_start|>'.
        self._im_start_boundary_safe: bool = (
            ("<|im_start|>" in self.tok.special)
            and (getattr(self.tok, "_sp_re", None) is not None)
            and not any(
                ("\n<" in sp) or (sp != "<|im_start|>" and ("<|im_start|>" in sp))
                for sp in self.tok.special
            )
        )
        self._phrase_rules_lock = threading.Lock()
        self._phrase_rules_path: Optional[Path] = phrase_rules_path
        self._phrase_rules_sig: Optional[Tuple[int, int]] = None
        self._phrase_rules_fail_sig: Optional[Tuple[int, int]] = None
        self._phrase_rules_last_error: Optional[str] = None
        self._phrase_rules: Dict[str, Any] = normalize_phrase_rules(None)
        self._phrase_anti_echo_cache: "collections.OrderedDict[Tuple[str, str], Set[int]]" = collections.OrderedDict()
        # Build O(1) startup lead-char -> token IDs index for CJK/Kana/Hangul + tag brackets (0 latency on hot-reload!)
        self._lead_char_to_tids: Dict[str, List[int]] = {}
        for tid, b in enumerate(self.id_to_bytes):
            if tid in special_set or not b:
                continue
            try:
                s = b.decode("utf-8")
            except Exception:
                continue
            s_strip = s.lstrip(" \t")
            if not s_strip:
                continue
            ch0 = s_strip[0]
            if ord(ch0) >= 0x2E80 or ch0 in "[({<":
                lst = self._lead_char_to_tids.get(ch0)
                if lst is None:
                    self._lead_char_to_tids[ch0] = [tid]
                else:
                    lst.append(tid)
        if phrase_rules_path is not None:
            self._reload_phrase_rules_if_changed(force=True)
        self._attn_focus_lock = threading.Lock()
        self._attn_focus: Dict[str, Any] = normalize_attn_focus_config(
            attn_focus_config, n_fa_layers=max(1, int(getattr(daemon, "n_fa_layers", 8)))
        )
        self.default_stop_ids = {x for x in (self.tok.eos_id, self.tok.eot_id, daemon.eos_id, daemon.eot_id) if x >= 0}
        self._ngram_index = IncrementalNgramIndex()
        self._fr_profiles: Dict[str, List[int]] = {}
        self._active_draft_tiles_sig: Optional[Tuple[int, ...]] = None
        if daemon.has_mtp and daemon.use_fr_spec and (daemon.n_vocab // 32) > DRAFT_SUB_TILES:
            self._build_fr_spec_profiles()
        # One-shot 64-token prefill warmup at startup: pre-loads WMMA/GDN-WY kernels and locks WDDM
        # weight-slab residency before /health returns 200, eliminating the first-request cold spike!
        try:
            warm_n = min(64, max(8, daemon.max_ctx_toks - 16))
            daemon.cmd_prefill(0, [1] * warm_n, compute_last_logits=True, warm_mtp=daemon.has_mtp, has_prev_h=False)
            daemon.cmd_reset(clear_ckpts=True)
        except Exception:
            pass

    def _get_anti_echo_token_ids(self, src: str, tgt: str = "") -> Set[int]:
        """O(1) thread-safe LRU cached set of token IDs blocking immediate [tag]+src / [tag]+[tag] echo after swap."""
        if not src and not tgt:
            return set()
        key = (src, tgt)
        with self._phrase_rules_lock:
            cached = self._phrase_anti_echo_cache.get(key)
            if cached is not None:
                self._phrase_anti_echo_cache.move_to_end(key)
                return cached
        out: Set[int] = set()
        if src:
            src_ids = self._gtok(src)
            if src_ids:
                out.update(src_ids)
            for k in range(1, min(len(src), 3)):
                sub_ids = self._gtok(src[k:])
                if sub_ids:
                    out.add(sub_ids[0])
            # Block space-prefixed / merged CJK & Kana tokens starting with first 1-2 chars of src (e.g. ' あ', ' は', 'はは')
            seen_ch: Set[str] = set()
            for ch in src[: min(2, len(src))]:
                if ord(ch) >= 0x2E80 and ch not in seen_ch:
                    seen_ch.add(ch)
                    out.update(self._lead_char_to_tids.get(ch, ()))
            # For ASCII/Latin source phrases (>= 3 chars), also add leading-space token variant
            if ord(src[0]) < 0x2E80 and len(src) >= 3:
                sp_ids = self._gtok(" " + src)
                if sp_ids:
                    out.add(sp_ids[0])
        if tgt:
            t_ids = self._gtok(tgt)
            if t_ids:
                out.add(t_ids[0])
            t_sp_ids = self._gtok(" " + tgt)
            if t_sp_ids:
                out.add(t_sp_ids[0])
            if tgt[0] in "[({<":
                out.update(self._lead_char_to_tids.get(tgt[0], ()))
        with self._phrase_rules_lock:
            self._phrase_anti_echo_cache[key] = out
            self._phrase_anti_echo_cache.move_to_end(key)
            while len(self._phrase_anti_echo_cache) > 512:
                self._phrase_anti_echo_cache.popitem(last=False)
        return out

    @staticmethod
    def _copy_phrase_rules(pr: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "enabled": pr["enabled"],
            "ban": list(pr["ban"]),
            "replace": dict(pr["replace"]),
            "fields": list(pr["fields"]),
            "apply_to_plain_text": pr["apply_to_plain_text"],
            "max_replacements": pr["max_replacements"],
        }

    def _reload_phrase_rules_if_changed(self, force: bool = False) -> None:
        if self._phrase_rules_path is None:
            return
        with self._phrase_rules_lock:
            p = self._phrase_rules_path
            try:
                st = p.stat()
            except FileNotFoundError:
                if self._phrase_rules_sig is not None:
                    self._phrase_rules = normalize_phrase_rules(None)
                    self._phrase_rules_sig = None
                    self._phrase_rules_fail_sig = None
                    self._phrase_rules_last_error = None
                    print("[RDNA-SERVER] Phrase rules file removed; reset to disabled.", file=sys.stderr, flush=True)
                return
            except OSError as exc:
                err_code = f"{type(exc).__name__}:errno={getattr(exc, 'errno', None)}"
                if self._phrase_rules_last_error != err_code:
                    self._phrase_rules_last_error = err_code
                    print(f"[RDNA-SERVER] WARNING: Failed to stat phrase rules ({err_code})", file=sys.stderr, flush=True)
                return

            sig = (st.st_mtime_ns, st.st_size)
            if not force and (sig == self._phrase_rules_sig or sig == self._phrase_rules_fail_sig):
                return
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                self._phrase_rules = normalize_phrase_rules(raw)
                self._phrase_rules_sig = sig
                self._phrase_rules_fail_sig = None
                self._phrase_rules_last_error = None
                print(
                    f"[RDNA-SERVER] Loaded phrase rules ({p.name}): "
                    f"enabled={self._phrase_rules['enabled']} ban={len(self._phrase_rules['ban'])} "
                    f"replace={len(self._phrase_rules['replace'])} fields={self._phrase_rules['fields']}",
                    file=sys.stderr, flush=True,
                )
            except json.JSONDecodeError as exc:
                self._phrase_rules_fail_sig = sig
                self._phrase_rules_last_error = f"JSONDecodeError:line={exc.lineno},col={exc.colno}"
                print(
                    f"[RDNA-SERVER] WARNING: Failed to parse phrase rules ({self._phrase_rules_last_error}); keeping previous rules",
                    file=sys.stderr, flush=True,
                )
            except (ValueError, OSError) as exc:
                self._phrase_rules_fail_sig = sig
                err_tag = f"{type(exc).__name__}" + (f":errno={exc.errno}" if isinstance(exc, OSError) else ":validation_error")
                self._phrase_rules_last_error = err_tag
                print(
                    f"[RDNA-SERVER] WARNING: Failed to load phrase rules ({err_tag}); keeping previous rules",
                    file=sys.stderr, flush=True,
                )

    def get_phrase_rules(self) -> Dict[str, Any]:
        self._reload_phrase_rules_if_changed(force=False)
        with self._phrase_rules_lock:
            return self._copy_phrase_rules(self._phrase_rules)

    def set_phrase_rules(self, raw: Optional[Dict[str, Any]], save: bool = False) -> Dict[str, Any]:
        norm = normalize_phrase_rules(raw)
        with self._phrase_rules_lock:
            if save:
                if self._phrase_rules_path is None:
                    raise ValueError("Cannot save phrase rules: server was started without --phrase-rules")
                p = self._phrase_rules_path
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
                payload = json.dumps(norm, ensure_ascii=False, indent=2) + "\n"
                try:
                    tmp_path.write_text(payload, encoding="utf-8")
                    os.replace(tmp_path, p)
                except Exception:
                    try:
                        if tmp_path.exists():
                            tmp_path.unlink()
                    except Exception:
                        pass
                    raise
                st = p.stat()
                self._phrase_rules_sig = (st.st_mtime_ns, st.st_size)
                self._phrase_rules_fail_sig = None
            elif self._phrase_rules_path is not None:
                try:
                    st = self._phrase_rules_path.stat()
                    self._phrase_rules_sig = (st.st_mtime_ns, st.st_size)
                    self._phrase_rules_fail_sig = None
                except OSError:
                    pass
            self._phrase_rules = norm
            self._phrase_rules_last_error = None
            return self._copy_phrase_rules(self._phrase_rules)

    def _ensure_attn_focus_state(self) -> None:
        if getattr(self, "_attn_focus_lock", None) is not None and getattr(self, "_attn_focus", None) is not None:
            return
        with _ATTN_FOCUS_INIT_LOCK:
            if getattr(self, "_attn_focus_lock", None) is None:
                self._attn_focus_lock = threading.Lock()
            if getattr(self, "_attn_focus", None) is None:
                n_fa = max(1, int(getattr(getattr(self, "daemon", None), "n_fa_layers", 8)))
                self._attn_focus = normalize_attn_focus_config(None, n_fa_layers=n_fa)

    def get_attn_focus(self) -> Dict[str, Any]:
        self._ensure_attn_focus_state()
        with self._attn_focus_lock:
            cfg = dict(self._attn_focus)
        cfg["supported"] = bool(getattr(getattr(self, "daemon", None), "has_attn_focus", False))
        cfg["n_fa_layers"] = int(getattr(getattr(self, "daemon", None), "n_fa_layers", 8))
        return cfg

    def set_attn_focus(self, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        self._ensure_attn_focus_state()
        n_fa = max(1, int(getattr(getattr(self, "daemon", None), "n_fa_layers", 8)))
        norm = normalize_attn_focus_config(raw, n_fa_layers=n_fa)
        with self._attn_focus_lock:
            self._attn_focus = norm
            cfg = dict(self._attn_focus)
        cfg["supported"] = bool(getattr(getattr(self, "daemon", None), "has_attn_focus", False))
        cfg["n_fa_layers"] = int(getattr(getattr(self, "daemon", None), "n_fa_layers", 8))
        return cfg

    def _resolve_attn_focus(
        self,
        prompt_text: str,
        prompt_ids: Sequence[int],
        sys_end_char: int,
        sys_prefix_len: int,
        cfg: Optional[Dict[str, Any]] = None,
        extra_spans: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[Optional[Tuple[List[Tuple[int, int, float]], int, int, float, float, float]], int]:
        """Resolve server/request Attention Focus config into (payload, focus_enable_pos) outside daemon.lock."""
        if not getattr(self.daemon, "has_attn_focus", False):
            return None, 1 << 62
        eff_cfg = cfg if cfg is not None else self.get_attn_focus()
        sys_boost_on = bool(eff_cfg.get("enabled")) and float(eff_cfg.get("system_prompt_boost", 0.0)) > 0.0
        if not sys_boost_on and not extra_spans:
            return None, 1 << 62

        spans: List[Tuple[int, int, float]] = []
        p_list = list(prompt_ids)
        n_toks = len(p_list)
        max_boost = float(eff_cfg.get("max_boost", 2.5))
        focus_enable_pos = 1 << 62

        if sys_boost_on:
            sys_boost = float(eff_cfg["system_prompt_boost"])
            if sys_boost > max_boost:
                raise ValueError(
                    f"Invalid attention focus config: system_prompt_boost ({sys_boost}) exceeds max_boost ({max_boost})"
                )
            sys_span = compute_system_prompt_focus_span(
                prompt_text=prompt_text,
                prompt_ids=p_list,
                sys_end_char=sys_end_char,
                sys_prefix_len=sys_prefix_len,
                encode_fn=self.tok.encode,
                skip_sink_tokens=int(eff_cfg.get("skip_sink_tokens", 4)),
            )
            if sys_span is not None:
                mq_sys = max(int(sys_span[1]), int(sys_prefix_len))
                if mq_sys > sys_span[1]:
                    spans.append((sys_span[0], sys_span[1], sys_boost, mq_sys))  # type: ignore[arg-type]
                else:
                    spans.append((sys_span[0], sys_span[1], sys_boost))
                focus_enable_pos = min(focus_enable_pos, mq_sys)

        if extra_spans:
            enc_fn = self._tok_encode if hasattr(self, "_tok_encode") else (lambda s, add_bos=True: self.tok.encode(s))
            has_bos_prefix = (
                getattr(self, "add_bos", False)
                and getattr(self, "bos_id", None) is not None
                and bool(p_list)
                and p_list[0] == self.bos_id
            )
            for idx, item in enumerate(extra_spans):
                b_val = float(item.get("boost", 0.0))
                if b_val <= 0.0:
                    continue
                if b_val > max_boost:
                    raise ValueError(
                        f"Invalid 'attention_focus[{idx}]': boost ({b_val}) exceeds max_boost ({max_boost})"
                    )
                if "text" in item:
                    sub = item["text"]
                    c_pos = prompt_text.find(sub)
                    if c_pos < 0:
                        continue
                    p_before = (
                        enc_fn(prompt_text[:c_pos], add_bos=True)
                        if c_pos > 0
                        else ([int(self.bos_id)] if has_bos_prefix else [])
                    )
                    p_until = enc_fn(prompt_text[: c_pos + len(sub)], add_bos=True)
                    s_i = len(p_before)
                    e_i = len(p_until)
                    if (
                        0 <= s_i < e_i <= n_toks
                        and p_list[:s_i] == p_before
                        and p_list[:e_i] == p_until
                    ):
                        if len(spans) >= ATTN_FOCUS_MAX_SPANS:
                            raise ValueError(
                                f"Invalid 'attention_focus': combined active spans exceed maximum {ATTN_FOCUS_MAX_SPANS}"
                            )
                        spans.append((s_i, e_i, b_val))
                        focus_enable_pos = min(focus_enable_pos, e_i)
                    else:
                        # BPE boundary merge shifted start or end -> O(N+M) KMP exact sub-token match fallback
                        sub_ids = self._gtok(sub) if hasattr(self, "_gtok") else self.tok.encode(sub)
                        hit = _find_subsequence_kmp(p_list, sub_ids)
                        if hit >= 0:
                            if len(spans) >= ATTN_FOCUS_MAX_SPANS:
                                raise ValueError(
                                    f"Invalid 'attention_focus': combined active spans exceed maximum {ATTN_FOCUS_MAX_SPANS}"
                                )
                            spans.append((hit, hit + len(sub_ids), b_val))
                            focus_enable_pos = min(focus_enable_pos, hit + len(sub_ids))
                else:
                    s_i = int(item["start"])
                    e_i = int(item["end"])
                    if s_i < 0 or e_i <= s_i or e_i > n_toks:
                        raise ValueError(
                            f"Invalid 'attention_focus[{idx}]': span [{s_i}, {e_i}) out of prompt bounds [0, {n_toks}]"
                        )
                    if len(spans) >= ATTN_FOCUS_MAX_SPANS:
                        raise ValueError(
                            f"Invalid 'attention_focus': combined active spans exceed maximum {ATTN_FOCUS_MAX_SPANS}"
                        )
                    spans.append((s_i, e_i, b_val))
                    focus_enable_pos = min(focus_enable_pos, e_i)

        if not spans:
            return None, 1 << 62
        m_lo = int(eff_cfg.get("layer_mask_lo", 0))
        m_hi = int(eff_cfg.get("layer_mask_hi", 0))
        if m_lo == 0 and m_hi == 0:
            return None, 1 << 62
        payload = (
            spans,
            m_lo,
            m_hi,
            float(eff_cfg.get("gamma", 0.0)),
            float(eff_cfg.get("ref_len", 1024.0)),
            max_boost,
        )
        return payload, focus_enable_pos

    def _resolve_attn_focus_payload(
        self,
        prompt_text: str,
        prompt_ids: Sequence[int],
        sys_end_char: int,
        sys_prefix_len: int,
        cfg: Optional[Dict[str, Any]] = None,
        extra_spans: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Tuple[List[Tuple[int, int, float]], int, int, float, float, float]]:
        payload, _ = self._resolve_attn_focus(
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            sys_end_char=sys_end_char,
            sys_prefix_len=sys_prefix_len,
            cfg=cfg,
            extra_spans=extra_spans,
        )
        return payload

    def _build_fr_spec_profiles(self) -> None:
        """Precompute 2048-tile (65,536-token) script-aware FR-Spec profiles once at startup (<80 ms)."""
        n_tiles = self.daemon.n_vocab // 32
        sp_tiles = sorted({tid // 32 for tid in self.special_set if 0 <= (tid // 32) < n_tiles})
        cjk_scores: List[Tuple[int, int]] = []
        ja_scores: List[Tuple[int, int]] = []
        ko_scores: List[Tuple[int, int]] = []
        for t in range(n_tiles):
            base = t * 32
            cjk_c = ja_c = ko_c = 0
            for j in range(32):
                tid = base + j
                if tid in self.special_set or tid >= len(self.id_to_bytes):
                    continue
                b = self.id_to_bytes[tid]
                if not b or b[0] < 0x80:
                    continue
                try:
                    s = b.decode("utf-8")
                except Exception:
                    continue
                for ch in s:
                    o = ord(ch)
                    if 0x4E00 <= o <= 0x9FFF:
                        cjk_c += 1
                        break
                    if 0x3040 <= o <= 0x30FF:
                        ja_c += 1
                        break
                    if 0xAC00 <= o <= 0xD7AF:
                        ko_c += 1
                        break
            if cjk_c >= 4:
                cjk_scores.append((t, cjk_c))
            if ja_c >= 2 or cjk_c >= 4:
                ja_scores.append((-(ja_c * 4 + cjk_c), t))
            if ko_c >= 2:
                ko_scores.append((-(ko_c * 4 + cjk_c), t))

        def _pack_profile(base_en_tiles: int, extra_tiles: List[int]) -> List[int]:
            out: List[int] = []
            seen: Set[int] = set()
            for t in sp_tiles:
                if t not in seen and len(out) < DRAFT_SUB_TILES:
                    seen.add(t); out.append(t)
            for t in range(min(base_en_tiles, n_tiles)):
                if t not in seen and len(out) < DRAFT_SUB_TILES:
                    seen.add(t); out.append(t)
            for t in extra_tiles:
                if 0 <= t < n_tiles and t not in seen and len(out) < DRAFT_SUB_TILES:
                    seen.add(t); out.append(t)
            for t in range(n_tiles):
                if len(out) >= DRAFT_SUB_TILES:
                    break
                if t not in seen:
                    seen.add(t); out.append(t)
            return out

        ja_scores.sort()
        ko_scores.sort()
        self._fr_profiles["en"] = _pack_profile(DRAFT_SUB_TILES, [])
        self._fr_profiles["zh"] = _pack_profile(768, [t for t, _ in cjk_scores])
        self._fr_profiles["ja"] = _pack_profile(512, [t for _, t in ja_scores])
        self._fr_profiles["ko"] = _pack_profile(512, [t for _, t in ko_scores])

    def _sync_draft_tiles_for_request(
        self, prompt_text: str, prompt_ids: List[int], grammar_spec: Optional[str] = None
    ) -> None:
        if not self._fr_profiles:
            return
        has_ja = has_ko = has_cjk = False
        for ch in prompt_text:
            o = ord(ch)
            if o < 0x3000:
                continue
            if 0x3040 <= o <= 0x30FF:
                has_ja = True
                break
            if 0xAC00 <= o <= 0xD7AF:
                has_ko = True
                break
            if 0x4E00 <= o <= 0x9FFF:
                has_cjk = True
        prof_key = "ja" if has_ja else ("ko" if has_ko else ("zh" if has_cjk else "en"))
        base_tiles = self._fr_profiles[prof_key]
        base_set = set(base_tiles)
        n_tiles_full = self.daemon.n_vocab // 32
        prompt_extra: List[int] = []
        extra_seen: Set[int] = set()

        def _add_tid(tid: int) -> bool:
            t = tid >> 5
            if 0 <= t < n_tiles_full and t not in base_set and t not in extra_seen:
                extra_seen.add(t)
                prompt_extra.append(t)
                return len(prompt_extra) >= 256
            return False

        # Priority 1: Grammar/schema quoted literals (enum values, JSON keys, XML tool/param names)
        # Prevents empty-mask full-vocab fallbacks on mixed-language structured/tool requests!
        if grammar_spec:
            lit_seen: Set[str] = set()
            for raw_lit in re.findall(r'"((?:[^"\\]|\\["\\nrt]){1,48})"', grammar_spec):
                lit = raw_lit.replace(r"\n", "\n").replace(r"\t", "\t").replace(r'\"', '"')
                if not lit or lit in lit_seen:
                    continue
                lit_seen.add(lit)
                if len(lit_seen) > 96:
                    break
                variants = (lit, "\n" + lit, " " + lit, '"' + lit) if len(lit) <= 24 else (lit,)
                stop_extra = False
                for v in variants:
                    for tid in self._tok_encode(v, add_bos=False):
                        if _add_tid(tid):
                            stop_extra = True
                            break
                    if stop_extra:
                        break
                if stop_extra:
                    break

        # Priority 2: Prompt-seen tiles (domain terms, identifiers, user entities)
        if len(prompt_extra) < 256:
            for tid in prompt_ids:
                if _add_tid(tid):
                    break

        if prompt_extra:
            tiles = base_tiles[: DRAFT_SUB_TILES - len(prompt_extra)] + prompt_extra
        else:
            tiles = base_tiles
        sig = tuple(tiles)
        if sig != self._active_draft_tiles_sig:
            self.daemon.cmd_set_draft_tiles(tiles)
            self._active_draft_tiles_sig = sig

    def compile_grammar(self, kind: str, spec: str) -> llguidance.LLMatcher:
        key = (kind, spec)
        m: Optional[llguidance.LLMatcher] = None
        with self._grammar_cache_lock:
            base_m = self._grammar_cache.get(key)
            if base_m is not None:
                self._grammar_cache.move_to_end(key)
                m = base_m.deep_copy()
        if m is None:
            try:
                if kind == "json_schema":
                    spec_eff = spec
                    try:
                        schema_obj = json.loads(spec)
                        if isinstance(schema_obj, dict):
                            xg = dict(schema_obj.get("x-guidance")) if isinstance(schema_obj.get("x-guidance"), dict) else {}
                            xg.setdefault("whitespace_pattern", _JSON_WS_GUARD_REGEX)
                            schema_obj["x-guidance"] = xg
                            spec_eff = json.dumps(schema_obj, ensure_ascii=False)
                    except Exception:
                        spec_eff = spec
                    ir = llguidance.LLMatcher.grammar_from_json_schema(spec_eff)
                elif kind == "gbnf":
                    ir = llguidance.grammar_from("gbnf", spec)
                elif kind == "lark":
                    ir = llguidance.LLMatcher.grammar_from_lark(spec)
                elif kind == "regex":
                    ir = llguidance.LLMatcher.grammar_from_regex(spec)
                else:
                    raise ValueError(f"Unsupported grammar kind: {kind}")
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"Invalid {kind} grammar: {type(exc).__name__}") from exc
            tmpl = llguidance.LLMatcher(self.ltok, ir)
            if tmpl.is_error():
                raise ValueError(f"Invalid {kind} grammar: {tmpl.get_error()}")
            with self._grammar_cache_lock:
                existing = self._grammar_cache.get(key)
                if existing is not None:
                    self._grammar_cache.move_to_end(key)
                    m = existing.deep_copy()
                else:
                    self._grammar_cache[key] = tmpl
                    self._grammar_cache.move_to_end(key)
                    while len(self._grammar_cache) > 64:
                        self._grammar_cache.popitem(last=False)
                    m = tmpl.deep_copy()
        if m.is_error():
            raise ValueError(f"Invalid {kind} grammar: {m.get_error()}")
        return _CachedLLMatcher(m)

    def _tok_encode(self, text: str, *, add_bos: bool = True) -> List[int]:
        if not add_bos and getattr(self.tok, "add_bos_token", False):
            return self.tok.encode(text, add_bos=False)
        return self.tok.encode(text)

    @staticmethod
    def format_chat_messages_with_cuts(
        messages: List[Dict[str, Any]],
        enable_thinking: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice_mode: str = "auto",
        xml_style: str = "qwen35",
    ) -> Tuple[str, int, int]:
        """Format OpenAI messages + tools into official Qwen3.5/3.8 or MiniCPM5 ChatML.
        Returns (full_prompt, system_prefix_char_end, history_prefix_char_end).

        history_prefix_char_end marks the exact boundary right before the active turn's
        trailing user / tool-call exchange (so multi-turn history up to the last completed
        plain assistant turn stays byte-identical across turns and multi-hop tool calls)."""
        is_mcpm = (xml_style == "minicpm5")
        parts: List[str] = []
        char_len = 0

        def _append(chunk: str) -> None:
            nonlocal char_len
            parts.append(chunk)
            char_len += len(chunk)

        if is_mcpm:
            _append("<s>")
        sys_end_char = 0
        hist_end_char = 0
        use_tools = bool(tools) and (tool_choice_mode != "none")
        has_first_sys = bool(messages) and (messages[0].get("role") == "system")

        if use_tools:
            if is_mcpm:
                tdef_parts = [
                    "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
                ]
                for tool in (tools or []):
                    tdef_parts.append("\n" + json.dumps(tool, ensure_ascii=False))
                tdef_parts.append(_MINICPM5_TOOL_INSTRUCTIONS)
                tool_defs = "".join(tdef_parts)
                if has_first_sys:
                    first_sys_txt = _render_msg_content(messages[0].get("content"))
                    if "<tool_def_sep>" in first_sys_txt:
                        sys_inner = first_sys_txt.replace("<tool_def_sep>", tool_defs)
                    else:
                        first_strip = first_sys_txt.strip()
                        sys_inner = f"{first_strip}\n\n{tool_defs}" if first_strip else tool_defs
                else:
                    sys_inner = tool_defs
                _append(f"<|im_start|>system\n{sys_inner}<|im_end|>\n")
            else:
                sys_parts = [
                    "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
                ]
                for tool in (tools or []):
                    sys_parts.append("\n" + json.dumps(tool, ensure_ascii=False))
                sys_parts.append("\n</tools>")
                sys_parts.append(_QWEN_TOOL_INSTRUCTIONS)
                if has_first_sys:
                    first_sys_txt = _render_msg_content(messages[0].get("content")).strip()
                    if first_sys_txt:
                        sys_parts.append("\n\n" + first_sys_txt)
                sys_parts.append("<|im_end|>\n")
                _append("".join(sys_parts))
            sys_end_char = char_len
        elif has_first_sys:
            first_sys_txt = _render_msg_content(messages[0].get("content")).strip()
            _append(f"<|im_start|>system\n{first_sys_txt}<|im_end|>\n")
            sys_end_char = char_len

        n_msg = len(messages)
        # Walk back past the active turn's trailing user / tool / assistant(tool_calls) messages
        # so every hop of a turn shares the exact same immutable history checkpoint boundary.
        hist_cut_idx = n_msg
        while hist_cut_idx > 0:
            prev_m = messages[hist_cut_idx - 1]
            prev_r = prev_m.get("role", "user")
            if prev_r in ("user", "tool"):
                hist_cut_idx -= 1
            elif prev_r == "assistant" and isinstance(prev_m.get("tool_calls"), list) and prev_m["tool_calls"]:
                hist_cut_idx -= 1
            else:
                break

        for idx, msg in enumerate(messages):
            if idx == hist_cut_idx and hist_cut_idx < n_msg and char_len > sys_end_char:
                hist_end_char = char_len
            role = msg.get("role", "user")
            if idx == 0 and role == "system":
                continue
            content = _render_msg_content(msg.get("content")).strip()

            if role == "system":
                _append(f"<|im_start|>system\n{content}<|im_end|>\n")
            elif role == "user":
                _append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                rc = ""
                if isinstance(msg.get("reasoning_content"), str):
                    rc = msg["reasoning_content"].strip()
                elif "</think>" in content:
                    rc = content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].strip()
                    content = content.split("</think>", 1)[1].lstrip("\n")

                if rc:
                    asst = f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}"
                elif (not enable_thinking) or is_mcpm:
                    # Keep <think>\n\n</think>\n\n uniform across history & generation prompt for 100% prefix-cache hit!
                    asst = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}"
                else:
                    asst = f"<|im_start|>assistant\n{content}"

                tcs = msg.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    tc_blocks: List[str] = []
                    for tc_i, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fn_name = str(fn_obj.get("name", ""))
                        if not fn_name:
                            continue
                        raw_args = fn_obj.get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                            except Exception:
                                parsed_args = {}
                        elif isinstance(raw_args, dict):
                            parsed_args = raw_args
                        else:
                            parsed_args = {}

                        if is_mcpm:
                            lines = [f'<function name="{fn_name}">']
                            if isinstance(parsed_args, dict):
                                for k, v in parsed_args.items():
                                    lines.append(f'<param name="{k}">{_format_minicpm5_param_value(v)}</param>')
                            lines.append("</function>")
                            prefix_sep = ("\n" if content else "") if tc_i == 0 else "\n"
                        else:
                            lines = [f"<tool_call>\n<function={fn_name}>\n"]
                            if isinstance(parsed_args, dict):
                                for k, v in parsed_args.items():
                                    lines.append(f"<parameter={k}>\n{_format_xml_param_value(v)}\n</parameter>\n")
                            lines.append("</function>\n</tool_call>")
                            prefix_sep = ("\n\n" if content else "") if tc_i == 0 else "\n"
                        tc_blocks.append(prefix_sep + "".join(lines))
                    asst += "".join(tc_blocks)
                asst += "<|im_end|>\n"
                _append(asst)
            elif role == "tool":
                prev_is_tool = (idx > 0 and messages[idx - 1].get("role") == "tool")
                next_is_tool = (idx + 1 < n_msg and messages[idx + 1].get("role") == "tool")
                blk = ""
                if not prev_is_tool:
                    blk += "<|im_start|>user"
                blk += f"\n<tool_response>\n{content}\n</tool_response>"
                if not next_is_tool:
                    blk += "<|im_end|>\n"
                _append(blk)
            else:
                _append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if enable_thinking:
            _append("<|im_start|>assistant\n<think>\n")
        else:
            _append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts), sys_end_char, hist_end_char

    @staticmethod
    def format_chat_messages(
        messages: List[Dict[str, Any]],
        enable_thinking: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice_mode: str = "auto",
        xml_style: str = "qwen35",
    ) -> Tuple[str, int]:
        """Format OpenAI messages + tools into official Qwen3.5/3.8 or MiniCPM5 ChatML.
        Returns (full_prompt, system_prefix_char_end)."""
        full_prompt, sys_end_char, _ = RDNAInferenceEngine.format_chat_messages_with_cuts(
            messages,
            enable_thinking=enable_thinking,
            tools=tools,
            tool_choice_mode=tool_choice_mode,
            xml_style=xml_style,
        )
        return full_prompt, sys_end_char

    def _encode_prompt_with_cuts(
        self, prompt_text: str, sys_end_char: int = 0, hist_end_char: int = 0
    ) -> Tuple[List[int], int, int]:
        """Single-pass exact tokenization returning (prompt_ids, sys_prefix_len, hist_prefix_len).
        When char cuts sit directly before a <|im_start|> special-token boundary (Qwen3.5/MiniCPM5 ChatML),
        encoding disjoint segments avoids redundant re-tokenization, caches the immutable system prefix
        in a 16-slot LRU, and guarantees identical IDs."""
        n_txt = len(prompt_text)
        s_cut = sys_end_char if 0 < sys_end_char < n_txt else 0
        h_cut = hist_end_char if (0 < hist_end_char < n_txt and hist_end_char > s_cut) else 0
        boundary_safe = getattr(self, "_im_start_boundary_safe", True)

        def _is_special_boundary(pos: int) -> bool:
            if pos == 0:
                return True
            return (
                boundary_safe
                and prompt_text[pos - 1] == "\n"
                and prompt_text.startswith("<|im_start|>", pos)
            )

        if (s_cut or h_cut) and _is_special_boundary(s_cut) and _is_special_boundary(h_cut):
            p_ids: List[int] = []
            s_len = 0
            h_len = 0
            prev = 0
            if s_cut:
                sys_text = prompt_text[prev:s_cut]
                sys_cache = getattr(self, "_sys_tok_cache", None)
                sys_lock = getattr(self, "_sys_tok_cache_lock", None)
                sys_ids: Optional[Tuple[int, ...]] = None
                if sys_cache is not None and sys_lock is not None:
                    with sys_lock:
                        sys_ids = sys_cache.get(sys_text)
                        if sys_ids is not None:
                            sys_cache.move_to_end(sys_text)
                if sys_ids is None:
                    enc_sys = self._tok_encode(sys_text, add_bos=True)
                    if sys_cache is not None and sys_lock is not None:
                        sys_ids = tuple(enc_sys)
                        with sys_lock:
                            sys_cache[sys_text] = sys_ids
                            sys_cache.move_to_end(sys_text)
                            while len(sys_cache) > 16:
                                sys_cache.popitem(last=False)
                        p_ids.extend(sys_ids)
                    else:
                        p_ids.extend(enc_sys)
                else:
                    p_ids.extend(sys_ids)
                s_len = len(p_ids)
                prev = s_cut
            if h_cut:
                p_ids.extend(self._tok_encode(prompt_text[prev:h_cut], add_bos=(prev == 0)))
                h_len = len(p_ids)
                prev = h_cut
            if prev < n_txt:
                p_ids.extend(self._tok_encode(prompt_text[prev:], add_bos=(prev == 0)))
            return p_ids, s_len, h_len

        p_ids = self._tok_encode(prompt_text, add_bos=True)
        s_len = 0
        h_len = 0
        if s_cut:
            s_ids = self._tok_encode(prompt_text[:s_cut], add_bos=True)
            if p_ids[: len(s_ids)] == s_ids:
                s_len = len(s_ids)
        if h_cut:
            h_ids = self._tok_encode(prompt_text[:h_cut], add_bos=True)
            if len(h_ids) > s_len and p_ids[: len(h_ids)] == h_ids:
                h_len = len(h_ids)
        return p_ids, s_len, h_len

    def encode_prompt_with_sys_prefix(self, prompt_text: str, sys_end: int) -> Tuple[List[int], int]:
        p_ids, s_len, _ = self._encode_prompt_with_cuts(prompt_text, sys_end, 0)
        return p_ids, s_len

    def _prepare_prefix_and_prefill(
        self,
        prompt_ids: List[int],
        sys_prefix_len: int = 0,
        hist_prefix_len: int = 0,
        *,
        auxiliary: bool = False,
        attn_focus_payload: Optional[Tuple[List[Tuple[int, int, float]], int, int, float, float, float]] = None,
        focus_enable_pos: Optional[int] = None,
    ) -> Tuple[int, float]:
        """Reuse longest valid Host-RAM checkpoint (8-slot LRU with full FA+MTP KV!), prefill ONLY delta tokens!"""
        d = self.daemon
        ckpt_focus = _get_ckpt_focus_map(d)
        req_focus_wire = (
            _serialize_attn_focus_wire(*attn_focus_payload)
            if attn_focus_payload is not None
            else b""
        )
        if not req_focus_wire:
            attn_focus_payload = None
            eff_enable_pos = 1 << 62
        elif focus_enable_pos is not None:
            eff_enable_pos = max(0, int(focus_enable_pos))
        else:
            min_end = min(_span_min_q_pos(sp) for sp in attn_focus_payload[0])
            if 0 < sys_prefix_len < len(prompt_ids) and min_end >= max(0, sys_prefix_len - 4):
                eff_enable_pos = sys_prefix_len
            else:
                eff_enable_pos = min_end

        def _needed_focus_tag(pos: int) -> Tuple[bytes, int]:
            return _causal_focus_tag_for_prefix(attn_focus_payload, eff_enable_pos, pos)

        best_slot = -1
        best_pos = 0
        if d.has_full_kv_ckpt:
            # Self-contained Host-RAM checkpoints (GDN + FA KV + MTP KV): match across ALL 8 slots
            # ONLY when token prefix AND causally active focus tag for [0..pos) match!
            for slot, ck_toks in d.checkpoints.items():
                pos = len(ck_toks)
                if 0 < pos < len(prompt_ids) and pos > best_pos:
                    if ckpt_focus.get(slot, _CKPT_FOCUS_UNBOOSTED) == _needed_focus_tag(pos) and tuple(prompt_ids[:pos]) == ck_toks:
                        best_slot = slot
                        best_pos = pos
        else:
            # Legacy v2.11 fallback: checkpoints share live GPU FA KV -> require pos <= LCP(active_tokens)
            # AND causally identical live KV focus tag at [0..pos).
            lcp = 0
            max_cmp = min(len(prompt_ids), len(d.active_tokens))
            while lcp < max_cmp and prompt_ids[lcp] == d.active_tokens[lcp]:
                lcp += 1
            act_wire = getattr(d, "active_focus_wire", b"")
            act_en = int(getattr(d, "active_focus_enable_pos", 1 << 62))
            act_payload = getattr(d, "active_focus_payload", None)
            for slot, ck_toks in d.checkpoints.items():
                pos = len(ck_toks)
                if 0 < pos <= lcp and pos < len(prompt_ids) and pos > best_pos:
                    need_tag = _needed_focus_tag(pos)
                    if act_payload is not None:
                        live_tag = _causal_focus_tag_for_prefix(act_payload, act_en, pos)
                    else:
                        live_tag = _CKPT_FOCUS_UNBOOSTED if (not act_wire or pos <= act_en) else (act_wire, act_en)
                    if live_tag == need_tag and ckpt_focus.get(slot, _CKPT_FOCUS_UNBOOSTED) == need_tag and tuple(prompt_ids[:pos]) == ck_toks:
                        best_slot = slot
                        best_pos = pos

        total_pp_ms = 0.0
        cached_toks = 0
        restored = False
        if best_slot >= 0:
            restored = d.cmd_ckpt_restore(best_slot, best_pos)
            if not restored:
                d.cmd_ckpt_drop(best_slot)
        if restored:
            cached_toks = best_pos
            if not d.has_full_kv_ckpt:
                for s_id in [k for k, v in d.checkpoints.items() if len(v) > best_pos]:
                    del d.checkpoints[s_id]
                    ckpt_focus.pop(s_id, None)
        else:
            d.cmd_reset(clear_ckpts=not d.has_full_kv_ckpt)

        cur_pos = best_pos if restored else 0
        has_prev_h = restored
        # Each cut entry: (cut_pos, slot_pool, allowed_victims, save_ckpt)
        cuts: List[Tuple[int, Tuple[int, ...], Optional[Tuple[int, ...]], bool]] = []
        existing_ckpt_keys = (
            {(ck_toks, ckpt_focus.get(sl, _CKPT_FOCUS_UNBOOSTED)) for sl, ck_toks in d.checkpoints.items()}
            if d.has_full_kv_ckpt
            else set()
        )

        if d.has_full_kv_ckpt:
            if 64 <= sys_prefix_len < len(prompt_ids) and sys_prefix_len > cur_pos:
                sys_key = (tuple(prompt_ids[:sys_prefix_len]), _needed_focus_tag(sys_prefix_len))
                if sys_key not in existing_ckpt_keys:
                    # Strictly disjoint pools: main chat owns _main_sys_slots() (0, 1) and
                    # _turn_slots (4..7); explicit auxiliary jobs own _aux_sys_slots() (2, 3)
                    # with budget eviction confined strictly to that pool.
                    if auxiliary:
                        aux_pool = d._aux_sys_slots()
                        if aux_pool:
                            cuts.append((sys_prefix_len, aux_pool, aux_pool, True))
                    else:
                        cuts.append((sys_prefix_len, d._main_sys_slots(), None, True))
            if (
                not auxiliary
                and hist_prefix_len >= max(sys_prefix_len + 32, 64)
                and hist_prefix_len < len(prompt_ids)
                and hist_prefix_len > cur_pos
            ):
                hist_key = (tuple(prompt_ids[:hist_prefix_len]), _needed_focus_tag(hist_prefix_len))
                if hist_key not in existing_ckpt_keys:
                    cuts.append((hist_prefix_len, d._turn_slots, None, True))
        elif not restored and not auxiliary and 64 <= sys_prefix_len < len(prompt_ids):
            cuts.append((sys_prefix_len, (0,), None, True))

        has_v2 = bool(getattr(d, "has_attn_focus_v2", True))
        # Prefix invariance guarantee (independent of >=64-token checkpoint eligibility):
        # Always split prefill at eff_enable_pos (e.g. short System Prompts <64 tokens) so
        # [0..eff_enable_pos) ALWAYS prefills with Attention Focus OFF and [eff_enable_pos..N) with ON.
        # [Slice A P1 #1] On legacy daemons (!has_attn_focus_v2), the GPU checks q_pos >= span.end
        # instead of q_pos >= span.min_q_pos, so we MUST also split at every delayed activation
        # boundary (max(span.min_q_pos, eff_enable_pos) > span.end) and install ONLY spans active
        # for each segment so footer tokens in [span.end .. span.min_q_pos) are never boosted!
        if req_focus_wire:
            split_positions: List[int] = [eff_enable_pos]
            if not has_v2 and attn_focus_payload is not None:
                for sp in attn_focus_payload[0]:
                    sp_act = max(_span_min_q_pos(sp), eff_enable_pos)
                    if sp_act > int(sp[1]):
                        split_positions.append(sp_act)
            added_split = False
            for sp_pos in sorted(set(split_positions)):
                if cur_pos < sp_pos < len(prompt_ids) and not any(c[0] == sp_pos for c in cuts):
                    cuts.append((sp_pos, (), None, False))
                    added_split = True
            if added_split:
                cuts.sort(key=lambda c: c[0])

        can_set_focus = bool(getattr(d, "has_attn_focus", False)) and callable(getattr(d, "cmd_set_attn_focus", None))
        focus_applied = False
        last_legacy_spans: Optional[Tuple[Any, ...]] = None
        if not req_focus_wire:
            if can_set_focus:
                d.cmd_set_attn_focus()
            focus_applied = True
            last_legacy_spans = ()

        def _apply_focus_for_seg(seg_end: int) -> None:
            nonlocal focus_applied, last_legacy_spans
            if not (req_focus_wire and can_set_focus):
                return
            assert attn_focus_payload is not None
            if has_v2:
                if seg_end <= eff_enable_pos:
                    d.cmd_set_attn_focus()
                elif not focus_applied:
                    d.cmd_set_attn_focus(*attn_focus_payload)
                    focus_applied = True
                return
            spans_all, m_lo, m_hi, g_ln, r_len, mx_b = attn_focus_payload
            seg_spans = [sp for sp in spans_all if max(_span_min_q_pos(sp), eff_enable_pos) < seg_end]
            seg_key = tuple(seg_spans)
            if seg_key == last_legacy_spans:
                return
            if not seg_spans:
                d.cmd_set_attn_focus()
            else:
                d.cmd_set_attn_focus(seg_spans, m_lo, m_hi, g_ln, r_len, mx_b)
            last_legacy_spans = seg_key

        for cut_pos, pool, allowed_victims, save_ckpt in cuts:
            _apply_focus_for_seg(cut_pos)
            total_pp_ms += d.cmd_prefill(
                cur_pos,
                prompt_ids[cur_pos:cut_pos],
                compute_last_logits=False,
                warm_mtp=d.has_mtp,
                has_prev_h=has_prev_h,
            )
            if save_ckpt:
                slot = d._pick_lru_slot(pool) if d.has_full_kv_ckpt else 0
                saved = d.cmd_ckpt_save(slot, prompt_ids[:cut_pos], allowed_victims=allowed_victims)
                if saved is not False:
                    ckpt_focus[slot] = _needed_focus_tag(cut_pos)
            cur_pos = cut_pos
            has_prev_h = True

        _apply_focus_for_seg(len(prompt_ids))
        total_pp_ms += d.cmd_prefill(
            cur_pos,
            prompt_ids[cur_pos:],
            compute_last_logits=True,
            warm_mtp=d.has_mtp,
            has_prev_h=has_prev_h,
        )
        if req_focus_wire and can_set_focus:
            assert attn_focus_payload is not None
            if has_v2:
                if not focus_applied:
                    d.cmd_set_attn_focus(*attn_focus_payload)
                    focus_applied = True
            else:
                spans_all, m_lo, m_hi, g_ln, r_len, mx_b = attn_focus_payload
                dec_spans = [sp for sp in spans_all if max(_span_min_q_pos(sp), eff_enable_pos) <= len(prompt_ids)]
                dec_key = tuple(dec_spans)
                if dec_key != last_legacy_spans:
                    if not dec_spans:
                        d.cmd_set_attn_focus()
                    else:
                        d.cmd_set_attn_focus(dec_spans, m_lo, m_hi, g_ln, r_len, mx_b)
                    last_legacy_spans = dec_key
        d.active_tokens = list(prompt_ids)
        d.active_focus_wire = req_focus_wire
        d.active_focus_enable_pos = eff_enable_pos
        d.active_focus_payload = attn_focus_payload
        return cached_toks, total_pp_ms

    def _save_turn_checkpoint(
        self,
        tokens: List[int],
        *,
        focus_wire: bytes = b"",
        focus_enable_pos: int = 1 << 62,
        attn_focus_payload: Optional[Tuple[Sequence[Any], int, int, float, float, float]] = None,
    ) -> None:
        d = self.daemon
        if len(tokens) < 16:
            return
        ckpt_focus = _get_ckpt_focus_map(d)
        if attn_focus_payload is not None:
            turn_tag = _causal_focus_tag_for_prefix(attn_focus_payload, int(focus_enable_pos), len(tokens))
        else:
            turn_tag = (
                _CKPT_FOCUS_UNBOOSTED
                if (not focus_wire or len(tokens) <= focus_enable_pos)
                else (focus_wire, int(focus_enable_pos))
            )
        tok_tup = tuple(tokens)
        for existing_slot, existing_toks in d.checkpoints.items():
            if existing_toks == tok_tup and ckpt_focus.get(existing_slot, _CKPT_FOCUS_UNBOOSTED) == turn_tag:
                if existing_slot in d._slot_lru:
                    d._slot_lru.move_to_end(existing_slot)
                return
        if d.has_full_kv_ckpt:
            slot = d._pick_lru_slot(d._turn_slots)
        else:
            slot = d._next_turn_slot
            d._next_turn_slot = 1 + (slot % 5)  # legacy slots 1..5
        saved = d.cmd_ckpt_save(slot, tokens)
        if saved is not False:
            ckpt_focus[slot] = turn_tag

    def generate_stream(
        self,
        prompt_text: str,
        sys_end_char: int = 0,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        top_k: int = 0,
        rep_penalty: float = 1.0,
        freq_penalty: float = 0.0,
        pres_penalty: float = 0.0,
        seed: Optional[int] = None,
        stop_strings: Optional[List[str]] = None,
        grammar_kind: Optional[str] = None,
        grammar_spec: Optional[str] = None,
        use_mtp: bool = True,
        visible_special_ids: Optional[Set[int]] = None,
        defer_stop_until_think_end: bool = False,
        cancel_ev: Optional[threading.Event] = None,
        phrase_rules: Optional[Dict[str, Any]] = None,
        tools_active: bool = False,
        enable_thinking: bool = False,
        prompt_ids: Optional[List[int]] = None,
        sys_prefix_len: Optional[int] = None,
        hist_end_char: int = 0,
        hist_prefix_len: Optional[int] = None,
        precompiled_matcher: Optional[llguidance.LLMatcher] = None,
        tool_param_modes: Optional[Dict[Tuple[Optional[str], str], str]] = None,
        allow_plain_outside_tool_call: bool = False,
        root_json_mode: bool = False,
        auxiliary_cache: bool = False,
        attn_focus_config: Optional[Dict[str, Any]] = None,
        attn_focus_spans: Optional[List[Dict[str, Any]]] = None,
        resolved_attn_focus: Optional[
            Tuple[Optional[Tuple[List[Tuple[int, int, float]], int, int, float, float, float]], int]
        ] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yields incremental dicts: {'type':'delta','text':...} and final {'type':'done', ...}."""
        if cancel_ev is not None and cancel_ev.is_set():
            return
        if prompt_ids is None:
            enc_ids, enc_sys_len, enc_hist_len = self._encode_prompt_with_cuts(
                prompt_text, sys_end_char, hist_end_char
            )
            prompt_ids = enc_ids
            if sys_prefix_len is None:
                sys_prefix_len = enc_sys_len
            if hist_prefix_len is None:
                hist_prefix_len = enc_hist_len
        else:
            prompt_ids = list(prompt_ids)
            if sys_prefix_len is None:
                if 0 < sys_end_char < len(prompt_text):
                    s_ids = self.tok.encode(prompt_text[:sys_end_char])
                    sys_prefix_len = len(s_ids) if prompt_ids[: len(s_ids)] == s_ids else 0
                else:
                    sys_prefix_len = 0
            if hist_prefix_len is None:
                if 0 < hist_end_char < len(prompt_text) and hist_end_char > sys_end_char:
                    h_ids = self.tok.encode(prompt_text[:hist_end_char])
                    hist_prefix_len = (
                        len(h_ids) if (len(h_ids) > sys_prefix_len and prompt_ids[: len(h_ids)] == h_ids) else 0
                    )
                else:
                    hist_prefix_len = 0
        if not prompt_ids:
            prompt_ids = [1]

        if len(prompt_ids) + 16 > self.daemon.max_ctx_toks:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)} tokens) exceeds server max_ctx ({self.daemon.max_ctx_toks} - 16 headroom)"
            )
        if len(prompt_ids) + max_tokens + 16 > self.daemon.max_ctx_toks:
            max_tokens = max(1, self.daemon.max_ctx_toks - len(prompt_ids) - 16)

        matcher: Optional[llguidance.LLMatcher] = precompiled_matcher
        if matcher is None and grammar_kind and grammar_spec:
            matcher = self.compile_grammar(grammar_kind, grammar_spec)

        # Resolve Attention Focus spans BEFORE acquiring self.daemon.lock so tokenization/matching
        # never starves concurrent GPU inference!
        if resolved_attn_focus is not None:
            focus_payload, focus_enable_pos = resolved_attn_focus
        else:
            focus_payload, focus_enable_pos = self._resolve_attn_focus(
                prompt_text=prompt_text,
                prompt_ids=prompt_ids,
                sys_end_char=sys_end_char,
                sys_prefix_len=sys_prefix_len,
                cfg=attn_focus_config,
                extra_spans=attn_focus_spans,
            )
        focus_wire = _serialize_attn_focus_wire(*focus_payload) if focus_payload is not None else b""

        use_seed = int(seed) if seed is not None else int(time.time_ns() & 0x7FFFFFFF)
        sp = _pack_sampler(temperature, top_p, min_p, top_k, rep_penalty, freq_penalty, pres_penalty, use_seed)
        need_hist = (rep_penalty != 1.0 or freq_penalty != 0.0 or pres_penalty != 0.0)
        stops = [s for s in (stop_strings or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)
        close_think_tag = "</think>"
        in_thinking_phase = bool(defer_stop_until_think_end and stops)
        post_think_leading_nl = False

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        vis_specials = visible_special_ids or set()
        pending_text = ""
        emitted_count = 0
        ff_skipped = 0
        mtp_steps = 0
        mtp_accepts = 0
        mtp_d2_accepts = 0
        mtp_k_used = 1
        ngram_k3_steps = 0
        ngram_accepts = 0
        ngram_d2_accepts = 0
        dflash_steps = 0
        dflash_accepted = 0
        dflash_k1_cb_toks = 0
        dflash_truncated_stop = False
        phrase_replacements = 0
        finish_reason = "length"
        recent: collections.deque = collections.deque(maxlen=256)
        if need_hist:
            recent.extend(prompt_ids[-256:])

        redir: Optional[_PhraseRedirector] = None
        if phrase_rules and phrase_rules.get("enabled") and phrase_rules.get("replace"):
            redir = _PhraseRedirector(
                replace_map=phrase_rules["replace"],
                fields=phrase_rules.get("fields") or [],
                tools_active=tools_active,
                apply_to_plain_text=bool(phrase_rules.get("apply_to_plain_text", True)),
                enable_thinking=enable_thinking,
                max_replacements=int(phrase_rules.get("max_replacements", 16)),
                param_modes=tool_param_modes,
                allow_plain_outside_tool_call=allow_plain_outside_tool_call,
                root_json_mode=root_json_mode,
                xml_style=self.xml_style,
            )

        def decode_token_text(tid: int) -> str:
            if tid in self.special_set:
                if tid in vis_specials and 0 <= tid < len(self.tok.id2tok):
                    return self.tok.id2tok[tid]
                return ""
            b = self.id_to_bytes[tid] if 0 <= tid < len(self.id_to_bytes) else b""
            return decoder.decode(b, final=False)

        def push_text(piece: str) -> Tuple[Optional[str], bool]:
            nonlocal pending_text, in_thinking_phase, post_think_leading_nl
            pending_text += piece
            if stops:
                emitted_prefix = ""
                if in_thinking_phase:
                    tpos = pending_text.find(close_think_tag)
                    if tpos < 0:
                        hold = 0
                        max_k = min(len(pending_text), len(close_think_tag) - 1)
                        for k in range(max_k, 0, -1):
                            if pending_text.endswith(close_think_tag[:k]):
                                hold = k
                                break
                        emit_len = len(pending_text) - hold
                        if emit_len > 0:
                            out = pending_text[:emit_len]
                            pending_text = pending_text[emit_len:]
                            return out, False
                        return None, False
                    end_idx = tpos + len(close_think_tag)
                    emitted_prefix = pending_text[:end_idx]
                    pending_text = pending_text[end_idx:]
                    in_thinking_phase = False
                    post_think_leading_nl = True

                if post_think_leading_nl:
                    nl_k = 0
                    while nl_k < len(pending_text) and pending_text[nl_k] in "\r\n":
                        nl_k += 1
                    if nl_k > 0:
                        emitted_prefix += pending_text[:nl_k]
                        pending_text = pending_text[nl_k:]
                    if not pending_text:
                        return (emitted_prefix if emitted_prefix else None), False
                    post_think_leading_nl = False

                earliest = -1
                for st_s in stops:
                    pos = pending_text.find(st_s)
                    if pos >= 0 and (earliest < 0 or pos < earliest):
                        earliest = pos
                if earliest >= 0:
                    out = emitted_prefix + pending_text[:earliest]
                    pending_text = ""
                    return (out if out else None), True
                if len(pending_text) > max_stop_len:
                    cut = len(pending_text) - max_stop_len
                    out = emitted_prefix + pending_text[:cut]
                    pending_text = pending_text[cut:]
                    return out, False
                return (emitted_prefix if emitted_prefix else None), False
            out = pending_text
            pending_text = ""
            return (out if out else None), False

        with self.daemon.lock:
            def is_cancelled() -> bool:
                return cancel_ev is not None and cancel_ev.is_set()

            if is_cancelled():
                return

            d = self.daemon
            ensure_fn = getattr(d, "ensure_alive_or_restart", None)
            if callable(ensure_fn):
                prev_rc_cnt = int(getattr(d, "restart_count", 0))
                if not ensure_fn():
                    raise RuntimeError("Inference daemon exited and could not restart")
                if int(getattr(d, "restart_count", 0)) != prev_rc_cnt:
                    self._active_draft_tiles_sig = None
            if d.has_mtp and use_mtp and self._fr_profiles:
                self._sync_draft_tiles_for_request(prompt_text, prompt_ids, grammar_spec)
            cached_toks, pp_ms = self._prepare_prefix_and_prefill(
                prompt_ids,
                sys_prefix_len,
                hist_prefix_len,
                auxiliary=auxiliary_cache,
                attn_focus_payload=focus_payload,
                focus_enable_pos=focus_enable_pos,
            )
            trunk_pos = len(prompt_ids)
            committed_tokens = list(prompt_ids)
            active_mtp = d.has_mtp and use_mtp and (redir is None)
            cancelled = is_cancelled()

            t_gen0 = time.perf_counter()
            daemon_failed = False
            try:
                def flush_held_redirect() -> Tuple[List[str], bool]:
                    nonlocal finish_reason
                    if redir is None or not redir.holding:
                        return [], False
                    if redir.has_gpu_snap:
                        d.cmd_scratch_ckpt_drop(PHRASE_ROLLBACK_SLOT)
                    txt = redir.hold_text
                    redir.clear_hold()
                    out_s, st_hit = push_text(txt)
                    ds_out = [out_s] if out_s else []
                    if st_hit:
                        finish_reason = "stop"
                    return ds_out, st_hit

                def commit_phrase_redirect(
                    held_tokens: List[int],
                    rep_text: str,
                    save_pos: int,
                    need_gpu_restore: bool,
                    dec_state_before: Any,
                    saved_emit: int,
                    saved_recent: Optional[List[int]],
                    saved_xml_state: Any = None,
                    force_commit_all: bool = False,
                    matched_src: str = "",
                    matched_tgt: str = "",
                    after_src_empty: bool = False,
                    n_replacements: int = 1,
                    trailing_special_tok: Optional[int] = None,
                ) -> Optional[Tuple[Optional[int], List[str], bool]]:
                    """Atomically swap held_tokens -> encode(rep_text) in matcher + GPU KV/GDN + stream."""
                    nonlocal trunk_pos, committed_tokens, emitted_count, phrase_replacements, finish_reason
                    rep_ids = self._gtok(rep_text) if rep_text else []
                    if trailing_special_tok is not None:
                        rep_ids.append(trailing_special_tok)
                    if not rep_ids:
                        return None
                    if save_pos + len(rep_ids) + 4 >= d.max_ctx_toks:
                        return None
                    # INVARIANT: Never rewind trunk_pos past GPU state without a valid scratch snapshot!
                    if trunk_pos != save_pos and not need_gpu_restore:
                        return None
                    if matcher is not None:
                        try:
                            matcher.rollback(len(held_tokens))
                        except Exception:
                            return None
                        ok_m = True
                        consumed = 0
                        for rid in rep_ids:
                            # CRITICAL llguidance invariant: pre-check bitmask BEFORE consume_token()
                            # so a disallowed token NEVER permanently poisons matcher into is_stopped()!
                            if matcher.is_stopped() or not _mask_allows(matcher.compute_bitmask(), rid):
                                ok_m = False
                                break
                            if not matcher.consume_token(rid):
                                ok_m = False
                                break
                            consumed += 1
                        if not ok_m:
                            if consumed > 0:
                                matcher.rollback(consumed)
                            for ot in held_tokens:
                                if not matcher.is_stopped():
                                    matcher.consume_token(ot)
                            return None

                    if need_gpu_restore:
                        if not d.cmd_scratch_ckpt_restore(PHRASE_ROLLBACK_SLOT, save_pos):
                            if matcher is not None:
                                matcher.rollback(len(rep_ids))
                                for ot in held_tokens:
                                    if not matcher.is_stopped():
                                        matcher.consume_token(ot)
                            return None
                        d.cmd_scratch_ckpt_drop(PHRASE_ROLLBACK_SLOT)

                    trunk_pos = save_pos
                    del committed_tokens[save_pos:]
                    emitted_count = saved_emit
                    if need_hist and saved_recent is not None:
                        recent.clear()
                        recent.extend(saved_recent)
                    decoder.setstate(dec_state_before)
                    if redir is not None:
                        redir.set_xml_state(saved_xml_state)

                    # Advance decoder cleanly over replacement tokens
                    emitted_str_parts: List[str] = []
                    for rid in rep_ids:
                        emitted_str_parts.append(decode_token_text(rid))
                        emitted_count += 1
                        if need_hist:
                            recent.append(rid)
                    emitted_rep = "".join(emitted_str_parts)
                    if redir is not None:
                        redir.observe_text(emitted_rep)
                        redir.total_replacements += max(1, n_replacements)
                        if after_src_empty and trailing_special_tok is None and (matched_src or matched_tgt):
                            redir.suppress_next_toks = set(self._get_anti_echo_token_ids(matched_src, matched_tgt))
                            redir.suppress_ws_budget = 1
                        else:
                            redir.suppress_next_toks.clear()
                            redir.suppress_ws_budget = 0
                    phrase_replacements += max(1, n_replacements)

                    # Feed all replacement tokens except the last into GPU KV+GDN; return last as cur_tok!
                    if len(rep_ids) > 1:
                        d.cmd_prefill(
                            trunk_pos, rep_ids[:-1], compute_last_logits=False,
                            warm_mtp=False, has_prev_h=(trunk_pos > 0),
                        )
                        trunk_pos += len(rep_ids) - 1
                        committed_tokens.extend(rep_ids[:-1])

                    out_s, st_hit = push_text(emitted_rep)
                    ds_out = [out_s] if out_s else []
                    done_now = force_commit_all or st_hit or (matcher is not None and matcher.is_stopped()) or (emitted_count >= max_tokens)
                    if done_now:
                        d.cmd_prefill(
                            trunk_pos, [rep_ids[-1]], compute_last_logits=False,
                            warm_mtp=False, has_prev_h=(trunk_pos > 0),
                        )
                        trunk_pos += 1
                        committed_tokens.append(rep_ids[-1])
                        if not force_commit_all:
                            finish_reason = "stop" if (st_hit or (matcher is not None and matcher.is_stopped())) else "length"
                        return None, ds_out, True
                    return rep_ids[-1], ds_out, False

                def finalize_held_on_stop() -> List[str]:
                    """Resolve any held prefix at EOS/end-of-stream (applying shorter match if present)."""
                    if redir is None or not redir.holding:
                        return []
                    if not decoder.getstate()[0] and redir.hold_elig_end > redir.hold_elig_start:
                        elig_sub = redir.hold_text[redir.hold_elig_start : redir.hold_elig_end]
                        rem_budget = max(0, redir.max_replacements - redir.total_replacements)
                        new_elig, n_rep, _, _, _ = redir.replace_all_in_span(elig_sub, redir.hold_in_json, rem_budget)
                        if n_rep > 0:
                            rep_text = redir.hold_text[: redir.hold_elig_start] + new_elig + redir.hold_text[redir.hold_elig_end :]
                            res_sw = commit_phrase_redirect(
                                held_tokens=list(redir.hold_tokens),
                                rep_text=rep_text,
                                save_pos=redir.save_pos,
                                need_gpu_restore=redir.has_gpu_snap,
                                dec_state_before=redir.saved_dec_state,
                                saved_emit=redir.saved_emit,
                                saved_recent=redir.saved_recent,
                                saved_xml_state=redir.saved_xml_state,
                                force_commit_all=True,
                                n_replacements=n_rep,
                            )
                            if res_sw is not None:
                                redir.clear_hold()
                                return res_sw[1]
                    ds_h, _ = flush_held_redirect()
                    return ds_h

                def handle_sampled_token(tok: int, dec_before: Any, piece: str) -> Tuple[Optional[int], List[str], bool]:
                    """Process a freshly sampled token (already consumed by matcher, not yet fed to GPU)."""
                    nonlocal emitted_count, finish_reason
                    if redir is None:
                        emitted_count += 1
                        if need_hist:
                            recent.append(tok)
                        out_s, st_hit = push_text(piece)
                        ds_out = [out_s] if out_s else []
                        if st_hit or (matcher is not None and matcher.is_stopped()):
                            _assert_matcher_ok(matcher)
                            finish_reason = "stop"
                            return tok, ds_out, True
                        if emitted_count >= max_tokens:
                            finish_reason = "length"
                            return tok, ds_out, True
                        return tok, ds_out, False

                    pending_bytes = decoder.getstate()[0]
                    dec_after_pending = bool(pending_bytes)
                    matcher_stopped = bool(matcher is not None and matcher.is_stopped())

                    if not redir.holding:
                        xml_before = redir.get_xml_state()
                        spans = redir.advance_text(piece)
                        dec_before_clean = not bool(dec_before[0])
                        can_start_hold = (
                            dec_before_clean
                            and (tok not in self.special_set)
                            and (emitted_count + 1 < max_tokens)
                            and d.has_full_kv_ckpt
                            and not matcher_stopped
                        )
                        if dec_before_clean and (tok not in self.special_set) and spans:
                            es, ee, in_js = spans[-1]
                            elig_sub = piece[es:ee]
                            trailing_open = (ee == len(piece)) and redir.is_eligible()
                            if dec_after_pending and trailing_open and can_start_hold:
                                # Only hold across trailing partial UTF-8 if existing text could match/hold
                                # OR pending bytes are a valid UTF-8 lead prefix of a replacement rule!
                                need_utf8_hold = (pending_bytes in redir.lead_utf8_prefixes) or (
                                    redir.inspect_text(elig_sub, allow_longer_hold=True)[0] in ("MATCH", "HOLD")
                                )
                                if need_utf8_hold:
                                    redir.start_hold(
                                        tok=tok,
                                        piece=piece,
                                        elig_start=es,
                                        elig_end=ee,
                                        in_json=in_js,
                                        save_pos=trunk_pos,
                                        dec_state=dec_before,
                                        saved_emit=emitted_count,
                                        saved_recent=(list(recent) if need_hist else None),
                                        saved_xml_state=xml_before,
                                    )
                                    emitted_count += 1
                                    if need_hist:
                                        recent.append(tok)
                                    return tok, [], False
                            if not dec_after_pending:
                                earlier_has_match = any(
                                    redir.inspect_text(piece[s0:e0], allow_longer_hold=False)[0] == "MATCH"
                                    for s0, e0, _ in spans[:-1]
                                )
                                kind_m, _, _, _ = redir.inspect_text(
                                    elig_sub, allow_longer_hold=(can_start_hold and trailing_open and not earlier_has_match)
                                )
                                if earlier_has_match or kind_m == "MATCH":
                                    rem_budget = max(0, redir.max_replacements - redir.total_replacements)
                                    rebuilt: List[str] = []
                                    cursor = 0
                                    total_n_rep = 0
                                    last_src_m = ""
                                    last_tgt_m = ""
                                    last_after_elig = ""
                                    for s0, e0, js0 in spans:
                                        rebuilt.append(piece[cursor:s0])
                                        if rem_budget > 0:
                                            new_sub, n_rep_i, src_i, tgt_i, after_i = redir.replace_all_in_span(
                                                piece[s0:e0], js0, rem_budget
                                            )
                                            rebuilt.append(new_sub)
                                            if n_rep_i > 0:
                                                total_n_rep += n_rep_i
                                                rem_budget -= n_rep_i
                                                last_src_m = src_i
                                                last_tgt_m = tgt_i
                                                last_after_elig = after_i
                                        else:
                                            rebuilt.append(piece[s0:e0])
                                        cursor = e0
                                    rebuilt.append(piece[cursor:])
                                    if total_n_rep > 0:
                                        rep_text = "".join(rebuilt)
                                        res_sw = commit_phrase_redirect(
                                            held_tokens=[tok],
                                            rep_text=rep_text,
                                            save_pos=trunk_pos,
                                            need_gpu_restore=False,
                                            dec_state_before=dec_before,
                                            saved_emit=emitted_count,
                                            saved_recent=(list(recent) if need_hist else None),
                                            saved_xml_state=xml_before,
                                            matched_src=last_src_m,
                                            matched_tgt=last_tgt_m,
                                            after_src_empty=(not last_after_elig.strip()) and trailing_open and (kind_m == "MATCH"),
                                            n_replacements=total_n_rep,
                                        )
                                        if res_sw is not None:
                                            return res_sw
                                elif kind_m == "HOLD" and can_start_hold and trailing_open:
                                    redir.start_hold(
                                        tok=tok,
                                        piece=piece,
                                        elig_start=es,
                                        elig_end=ee,
                                        in_json=in_js,
                                        save_pos=trunk_pos,
                                        dec_state=dec_before,
                                        saved_emit=emitted_count,
                                        saved_recent=(list(recent) if need_hist else None),
                                        saved_xml_state=xml_before,
                                    )
                                    emitted_count += 1
                                    if need_hist:
                                        recent.append(tok)
                                    return tok, [], False
                        elif (
                            dec_before_clean
                            and dec_after_pending
                            and can_start_hold
                            and redir.is_eligible()
                            and (pending_bytes in redir.lead_utf8_prefixes)
                        ):
                            # Split multi-token UTF-8 character matching a rule's lead byte prefix (e.g. 嗚 = [97371, 248]):
                            # start hold BEFORE the first partial-UTF-8 token so rollback lands on a clean UTF-8 boundary,
                            # while skipping unrelated split-UTF-8 CJK chars (0 wasted KV snapshots!).
                            redir.start_hold(
                                tok=tok,
                                piece=piece,
                                elig_start=len(piece),
                                elig_end=len(piece),
                                in_json=redir.in_json_string(),
                                save_pos=trunk_pos,
                                dec_state=dec_before,
                                saved_emit=emitted_count,
                                saved_recent=(list(recent) if need_hist else None),
                                saved_xml_state=xml_before,
                            )
                            emitted_count += 1
                            if need_hist:
                                recent.append(tok)
                            return tok, [], False

                        emitted_count += 1
                        if need_hist:
                            recent.append(tok)
                        out_s, st_hit = push_text(piece)
                        ds_out = [out_s] if out_s else []
                        if st_hit or matcher_stopped:
                            finish_reason = "stop"
                            return tok, ds_out, True
                        if emitted_count >= max_tokens:
                            finish_reason = "length"
                            return tok, ds_out, True
                        return tok, ds_out, False

                    # Currently holding prefix tokens
                    # Special-token boundary safety: never pass special tokens (<tool_call>, </tool_call>, </think>) through ordinary BPE _gtok!
                    if tok in self.special_set:
                        redir.observe_text(piece)
                        emitted_count += 1
                        if need_hist:
                            recent.append(tok)
                        elig_sub = redir.hold_text[redir.hold_elig_start : redir.hold_elig_end]
                        if not dec_after_pending and elig_sub:
                            rem_budget = max(0, redir.max_replacements - redir.total_replacements)
                            new_elig, n_rep, src_m, tgt_m, _ = redir.replace_all_in_span(
                                elig_sub, redir.hold_in_json, rem_budget
                            )
                            if n_rep > 0:
                                rep_text = redir.hold_text[: redir.hold_elig_start] + new_elig + redir.hold_text[redir.hold_elig_end :]
                                res_sw = commit_phrase_redirect(
                                    held_tokens=list(redir.hold_tokens) + [tok],
                                    rep_text=rep_text,
                                    save_pos=redir.save_pos,
                                    need_gpu_restore=redir.has_gpu_snap,
                                    dec_state_before=redir.saved_dec_state,
                                    saved_emit=redir.saved_emit,
                                    saved_recent=redir.saved_recent,
                                    saved_xml_state=redir.saved_xml_state,
                                    matched_src=src_m,
                                    matched_tgt=tgt_m,
                                    after_src_empty=False,
                                    n_replacements=n_rep,
                                    trailing_special_tok=tok,
                                )
                                if res_sw is not None:
                                    redir.clear_hold()
                                    return res_sw
                        redir.hold_text += piece
                        ds_fl, st_fl = flush_held_redirect()
                        done_fl = st_fl or (matcher is not None and matcher.is_stopped()) or (emitted_count >= max_tokens)
                        if done_fl and not st_fl:
                            finish_reason = "stop" if (matcher is not None and matcher.is_stopped()) else "length"
                        return tok, ds_fl, done_fl

                    prev_len = len(redir.hold_text)
                    redir.hold_tokens.append(tok)
                    redir.hold_text += piece
                    spans = redir.advance_text(piece)
                    if redir.last_cross_trim > 0 and redir.hold_elig_end == prev_len:
                        redir.hold_elig_end = max(redir.hold_elig_start, prev_len - redir.last_cross_trim)
                    elif spans and spans[0][0] == 0 and redir.hold_elig_end == prev_len:
                        redir.hold_elig_end = prev_len + spans[0][1]
                    emitted_count += 1
                    if need_hist:
                        recent.append(tok)

                    still_in_field = redir.is_eligible() and (redir.hold_elig_end == len(redir.hold_text))
                    if (
                        dec_after_pending
                        and still_in_field
                        and len(redir.hold_tokens) < redir.max_hold_tokens + 4
                        and emitted_count < max_tokens
                        and not matcher_stopped
                    ):
                        return tok, [], False

                    can_hold_more = (
                        still_in_field
                        and len(redir.hold_tokens) < redir.max_hold_tokens
                        and emitted_count < max_tokens
                        and not matcher_stopped
                    )
                    elig_sub = redir.hold_text[redir.hold_elig_start : redir.hold_elig_end]
                    if not dec_after_pending and elig_sub:
                        kind_m, _, _, _ = redir.inspect_text(elig_sub, allow_longer_hold=can_hold_more)
                        if kind_m == "MATCH":
                            rem_budget = max(0, redir.max_replacements - redir.total_replacements)
                            new_elig, n_rep, src_m, tgt_m, after_elig = redir.replace_all_in_span(
                                elig_sub, redir.hold_in_json, rem_budget
                            )
                            if n_rep > 0:
                                rep_text = redir.hold_text[: redir.hold_elig_start] + new_elig + redir.hold_text[redir.hold_elig_end :]
                                res_sw = commit_phrase_redirect(
                                    held_tokens=list(redir.hold_tokens),
                                    rep_text=rep_text,
                                    save_pos=redir.save_pos,
                                    need_gpu_restore=redir.has_gpu_snap,
                                    dec_state_before=redir.saved_dec_state,
                                    saved_emit=redir.saved_emit,
                                    saved_recent=redir.saved_recent,
                                    saved_xml_state=redir.saved_xml_state,
                                    matched_src=src_m,
                                    matched_tgt=tgt_m,
                                    after_src_empty=(not after_elig.strip()) and still_in_field,
                                    n_replacements=n_rep,
                                )
                                if res_sw is not None:
                                    redir.clear_hold()
                                    return res_sw
                            # Fallback if grammar rejected replacement (matcher stays unpoisoned!)
                            ds_fl, st_fl = flush_held_redirect()
                            done_fb = st_fl or (matcher is not None and matcher.is_stopped()) or (emitted_count >= max_tokens)
                            if done_fb and not st_fl:
                                finish_reason = "stop" if (matcher is not None and matcher.is_stopped()) else "length"
                            return tok, ds_fl, done_fb
                        if kind_m == "HOLD" and can_hold_more:
                            return tok, [], False

                    ds_fl, st_fl = flush_held_redirect()
                    done_fl = st_fl or (matcher is not None and matcher.is_stopped()) or (emitted_count >= max_tokens)
                    if done_fl and not st_fl:
                        finish_reason = "stop" if (matcher is not None and matcher.is_stopped()) else "length"
                    return tok, ds_fl, done_fl

                ff_rng_counter = 0

                # Helper: fast-forward forced grammar tokens (compute_ff_tokens optimization!)
                def apply_ff_tokens(cur_pending_tok: Optional[int]) -> Tuple[Optional[int], List[str], bool]:
                    nonlocal trunk_pos, emitted_count, ff_skipped, finish_reason, ff_rng_counter
                    if matcher is None or matcher.is_stopped():
                        return cur_pending_tok, [], False
                    ff = matcher.compute_ff_tokens()
                    if not ff:
                        return cur_pending_tok, [], False
                    # Flush any pending phrase holdback before committing forced tokens
                    deltas: List[str] = []
                    if redir is not None and redir.holding:
                        ds_h, st_h = flush_held_redirect()
                        deltas.extend(ds_h)
                        if st_h:
                            return cur_pending_tok, deltas, True
                    # Clamp ff to remaining max_tokens budget
                    budget = max_tokens - emitted_count
                    if budget <= 0:
                        return cur_pending_tok, deltas, True
                    if len(ff) > budget:
                        ff = ff[:budget]

                    accepted_ff: List[int] = []
                    hit_stop = False
                    for ft in ff:
                        if not matcher.consume_token(ft):
                            break
                        accepted_ff.append(ft)
                        if ft in self.default_stop_ids:
                            finish_reason = "stop"
                            hit_stop = True
                            break
                        emitted_count += 1
                        ff_skipped += 1
                        if need_hist:
                            recent.append(ft)
                        ft_s = decode_token_text(ft)
                        if redir is not None:
                            redir.observe_text(ft_s)
                        out_s, st_hit = push_text(ft_s)
                        if out_s:
                            deltas.append(out_s)
                        if st_hit or matcher.is_stopped():
                            finish_reason = "stop"
                            hit_stop = True
                            break

                    if not accepted_ff:
                        return cur_pending_tok, deltas, hit_stop
                    if redir is not None and redir.suppress_next_toks:
                        redir.suppress_next_toks.clear()
                        redir.suppress_ws_budget = 0

                    batch = ([cur_pending_tok] if cur_pending_tok is not None else []) + accepted_ff
                    if hit_stop or emitted_count >= max_tokens:
                        commit_b = batch[:-1] if (accepted_ff[-1] in self.default_stop_ids) else batch
                        if commit_b:
                            d.cmd_prefill(trunk_pos, commit_b, compute_last_logits=False, warm_mtp=active_mtp, has_prev_h=True)
                            trunk_pos += len(commit_b)
                            committed_tokens.extend(commit_b)
                        return None, deltas, True

                    # Feed [cur_pending_tok] + accepted_ff in ONE batched prefill -> sample next token!
                    d.cmd_prefill(trunk_pos, batch, compute_last_logits=True, warm_mtp=active_mtp, has_prev_h=True)
                    trunk_pos += len(batch)
                    committed_tokens.extend(batch)
                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                    bm = matcher.compute_bitmask()
                    _assert_matcher_ok(matcher)
                    if temperature > 0.0:
                        ff_rng_counter += 1
                        ff_seed = (use_seed ^ ((ff_rng_counter * 0x9E3779B1) & 0x7FFFFFFF)) & 0x7FFFFFFF
                        sp_ff = _pack_sampler(temperature, top_p, min_p, top_k, rep_penalty, freq_penalty, pres_penalty, ff_seed)
                    else:
                        sp_ff = sp
                    nxt = d.cmd_sample_last(sp_ff, bm, h_ids, h_cnts, nh)
                    if not matcher.consume_token(nxt):
                        finish_reason = "stop"
                        return None, deltas, True
                    if nxt in self.default_stop_ids:
                        finish_reason = "stop"
                        return None, deltas, True
                    dec_b = decoder.getstate()
                    nxt_piece = decode_token_text(nxt)
                    nxt_tok, ds_n, done_n = handle_sampled_token(nxt, dec_b, nxt_piece)
                    deltas.extend(ds_n)
                    return nxt_tok, deltas, done_n

                # Step 0: Optional initial forced tokens (before even sampling token 0!)
                stopped = cancelled
                cur_tok: Optional[int] = None
                if not stopped and matcher is not None:
                    cur_tok, ds, stopped = apply_ff_tokens(None)
                    for s_out in ds:
                        yield {"type": "delta", "text": s_out}

                if not stopped and cur_tok is None:
                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                    bm0 = matcher.compute_bitmask() if matcher is not None else None
                    _assert_matcher_ok(matcher)
                    first_tok = d.cmd_sample_last(sp, bm0, h_ids, h_cnts, nh)
                    if matcher is not None and not matcher.consume_token(first_tok):
                        _assert_matcher_ok(matcher)
                        finish_reason = "stop"
                        stopped = True
                    elif first_tok in self.default_stop_ids:
                        finish_reason = "stop"
                        stopped = True
                    else:
                        dec_b = decoder.getstate()
                        f_piece = decode_token_text(first_tok)
                        cur_tok, ds0, stopped = handle_sampled_token(first_tok, dec_b, f_piece)
                        for s_out in ds0:
                            yield {"type": "delta", "text": s_out}
                        if not stopped and cur_tok is not None and matcher is not None and not ((active_mtp and d.mtp_k >= 3) or (d.has_trunk_k3 and use_mtp and redir is None)) and not (redir is not None and redir.holding):
                            cur_tok, ds, stopped = apply_ff_tokens(cur_tok)
                            for s_out in ds:
                                yield {"type": "delta", "text": s_out}

                # Main Decode Loop
                if not stopped and cur_tok is not None and active_mtp and d.mtp_k >= 3:
                    # ---- Lossless MTP3 (K=3, Greedy OR Leviathan Stochastic, Unconstrained OR Grammar/Tool!) ----
                    mtp_k_used = 3
                    if matcher is None:
                        # ULTRA-FAST PATH: Graphed MTP3 (+ Opt #2 Multi-Step Burst RPC when no stop strings/history eviction!)
                        h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                        d1, d2 = d.cmd_mtp3_init_draft(cur_tok, trunk_pos - 1, sp, h_ids, h_cnts, nh)
                        burst_steps_cfg = int(getattr(d, "burst_steps", 0))
                        can_burst_mtp3 = (
                            bool(getattr(d, "has_burst_mtp3", False))
                            and callable(getattr(d, "cmd_burst_mtp3", None))
                            and burst_steps_cfg > 1
                            and not stops
                            and not need_hist
                        )
                        stop_id_list = sorted(self.default_stop_ids)

                        while not stopped and emitted_count < max_tokens:
                            if is_cancelled():
                                cancelled = True
                                break
                            rem = max_tokens - emitted_count
                            if can_burst_mtp3 and rem >= 2 and (trunk_pos + 3 < d.max_ctx_toks):
                                step_cap = min(burst_steps_cfg, 8)
                                tok_cap = min(24, rem)
                                b_steps, b_acc1, b_acc2, next_d1, next_d2, b_emitted = d.cmd_burst_mtp3(
                                    cur_tok, d1, d2, trunk_pos, step_cap, tok_cap, sp,
                                    stop_ids=stop_id_list,
                                )
                                mtp_steps += b_steps
                                mtp_accepts += b_acc1
                                mtp_d2_accepts += b_acc2
                                if b_emitted:
                                    committed_tokens.append(cur_tok)
                                    if len(b_emitted) > 1:
                                        committed_tokens.extend(b_emitted[:-1])
                                    trunk_pos += len(b_emitted)
                                    for tok in b_emitted:
                                        if tok in self.default_stop_ids:
                                            finish_reason = "stop"
                                            stopped = True
                                            break
                                        emitted_count += 1
                                        out_s, st_hit = push_text(decode_token_text(tok))
                                        if out_s:
                                            yield {"type": "delta", "text": out_s}
                                        if st_hit:
                                            finish_reason = "stop"
                                            stopped = True
                                            break
                                        if emitted_count >= max_tokens:
                                            finish_reason = "length"
                                            stopped = True
                                            break
                                    if stopped:
                                        break
                                    cur_tok = b_emitted[-1]
                                    if next_d1 < 0 or next_d2 < 0:
                                        if trunk_pos + 3 < d.max_ctx_toks:
                                            d1, d2 = d.cmd_mtp3_init_draft(cur_tok, trunk_pos - 1, sp, b"", b"", 0)
                                        else:
                                            finish_reason = "length"
                                            stopped = True
                                            break
                                    else:
                                        d1, d2 = next_d1, next_d2
                                    continue

                            h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                            n_acc, t0, t1, t2, next_d1, next_d2 = d.cmd_mtp3_verify_step(
                                cur_tok, d1, d2, trunk_pos, True, sp, h_ids, h_cnts, nh
                            )
                            mtp_steps += 1
                            if n_acc >= 1:
                                mtp_accepts += 1
                            if n_acc == 2:
                                mtp_d2_accepts += 1

                            if n_acc == 0:
                                committed_tokens.append(cur_tok)
                                trunk_pos += 1
                                emitted_bundle: Tuple[int, ...] = (t0,)
                            elif n_acc == 1:
                                committed_tokens.extend((cur_tok, d1))
                                trunk_pos += 2
                                emitted_bundle = (t0, t1) if t1 >= 0 else (t0,)
                            else:
                                committed_tokens.extend((cur_tok, d1, d2))
                                trunk_pos += 3
                                emitted_bundle = (t0, t1, t2)

                            for tok in emitted_bundle:
                                if tok in self.default_stop_ids:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tok)
                                out_s, st_hit = push_text(decode_token_text(tok))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                            if stopped:
                                break
                            cur_tok = emitted_bundle[-1]
                            d1, d2 = next_d1, next_d2
                    else:
                        # GRAMMAR-AWARE LOSSLESS MTP3 + DIRECT FF INJECTION!
                        def propose_d2_after_d1(cand_d1: int, n_acc_ctx: int, trunk_pos_ctx: int) -> Tuple[int, bool]:
                            if cand_d1 in self.default_stop_ids:
                                return cand_d1, False
                            if not _mask_allows(matcher.compute_bitmask(), cand_d1):
                                return cand_d1, False
                            if not matcher.consume_token(cand_d1):
                                return cand_d1, False
                            try:
                                if matcher.is_stopped():
                                    return cand_d1, False
                                ff2 = matcher.compute_ff_tokens()
                                if ff2 and (ff2[0] not in self.default_stop_ids):
                                    return ff2[0], True
                                mask_d2 = matcher.compute_bitmask()
                            finally:
                                matcher.rollback(1)
                            h2_ids, h2_cnts, nh2 = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                            _, cand_d2 = d.cmd_mtp3_commit_draft(
                                n_acc_ctx, 0, 0, 0, trunk_pos_ctx, cand_d1, 2, sp, mask_d2, h2_ids, h2_cnts, nh2
                            )
                            return cand_d2, False

                        def propose_initial_mtp3(pending_tok: int) -> Tuple[Optional[int], int, int, bool, bool, List[str]]:
                            nonlocal stopped
                            out_deltas: List[str] = []
                            cur_p: Optional[int] = pending_tok
                            while cur_p is not None and not stopped and emitted_count < max_tokens:
                                ff = matcher.compute_ff_tokens()
                                rem = max_tokens - emitted_count
                                need_prefill_ff = (
                                    len(ff) >= 4
                                    or (len(ff) >= 1 and (rem <= len(ff) or any(ft in self.default_stop_ids for ft in ff)))
                                )
                                if not need_prefill_ff and len(ff) == 1:
                                    if matcher.consume_token(ff[0]):
                                        stopped_f0 = matcher.is_stopped()
                                        mask_f0_d2 = None if stopped_f0 else matcher.compute_bitmask()
                                        matcher.rollback(1)
                                    else:
                                        stopped_f0 = True
                                        mask_f0_d2 = None
                                    if stopped_f0:
                                        need_prefill_ff = True
                                    else:
                                        h_ids0, h_cnts0, nh0 = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                        _, init_d2 = d.cmd_mtp3_init_draft(
                                            cur_p, trunk_pos - 1, sp, h_ids0, h_cnts0, nh0,
                                            forced_d1=ff[0], mode=3, mask=mask_f0_d2,
                                        )
                                        return cur_p, ff[0], init_d2, True, False, out_deltas
                                if need_prefill_ff:
                                    cur_p, ds_ff, stopped = apply_ff_tokens(cur_p)
                                    out_deltas.extend(ds_ff)
                                    if stopped or cur_p is None or emitted_count >= max_tokens:
                                        return None, -1, -1, False, False, out_deltas
                                    continue
                                if len(ff) in (2, 3):
                                    d.cmd_mtp3_init_draft(cur_p, trunk_pos - 1, sp, b"", b"", 0, forced_d1=0, mode=4, mask=None)
                                    return cur_p, ff[0], ff[1], True, True, out_deltas
                                h_ids0, h_cnts0, nh0 = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                mask_d1 = matcher.compute_bitmask()
                                init_d1, _ = d.cmd_mtp3_init_draft(
                                    cur_p, trunk_pos - 1, sp, h_ids0, h_cnts0, nh0,
                                    forced_d1=0, mode=1, mask=mask_d1,
                                )
                                init_d2, init_d2_forced = propose_d2_after_d1(init_d1, 0, trunk_pos - 1)
                                return cur_p, init_d1, init_d2, False, init_d2_forced, out_deltas
                            return None, -1, -1, False, False, out_deltas

                        cur_tok, d1, d2, d1_forced, d2_forced, ds_init = propose_initial_mtp3(cur_tok)
                        for s_out in ds_init:
                            yield {"type": "delta", "text": s_out}

                        while not stopped and cur_tok is not None and emitted_count < max_tokens:
                            if is_cancelled():
                                cancelled = True
                                break
                            # Speculative 3-slot grammar lookahead (zero GPU sync, < 5 us CPU!)
                            bm0 = matcher.compute_bitmask()
                            _assert_matcher_ok(matcher)
                            bm1 = None
                            bm2 = None
                            if (d1 not in self.default_stop_ids) and _mask_allows(bm0, d1) and matcher.consume_token(d1):
                                if not matcher.is_stopped():
                                    bm1 = matcher.compute_bitmask()
                                    if (d2 not in self.default_stop_ids) and _mask_allows(bm1, d2) and matcher.consume_token(d2):
                                        if not matcher.is_stopped():
                                            bm2 = matcher.compute_bitmask()
                                        matcher.rollback(1)
                                matcher.rollback(1)

                            h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                            n_acc, t0, t1, t2, _, _ = d.cmd_mtp3_verify_step(
                                cur_tok, d1, d2, trunk_pos, False, sp, h_ids, h_cnts, nh,
                                mask0=bm0, mask1=bm1, mask2=bm2,
                                d1_forced=d1_forced, d2_forced=d2_forced,
                            )
                            mtp_steps += 1
                            if n_acc >= 1:
                                mtp_accepts += 1
                            if n_acc == 2:
                                mtp_d2_accepts += 1

                            cand_toks = (t0,) if n_acc == 0 else ((t0, t1) if n_acc == 1 else (t0, t1, t2))
                            last_valid_idx = -1
                            hit_stop = False
                            for idx, tok in enumerate(cand_toks):
                                if tok < 0 or not matcher.consume_token(tok):
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break
                                last_valid_idx = idx
                                if idx == 0 and n_acc >= 1 and d1_forced:
                                    ff_skipped += 1
                                elif idx == 1 and n_acc == 2 and d2_forced:
                                    ff_skipped += 1
                                if tok in self.default_stop_ids:
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tok)
                                out_s, st_hit = push_text(decode_token_text(tok))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit or matcher.is_stopped():
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    hit_stop = True
                                    break

                            n_acc_commit = max(0, last_valid_idx)
                            new_committed = (
                                (cur_tok,) if n_acc_commit == 0
                                else ((cur_tok, d1) if n_acc_commit == 1 else (cur_tok, d1, d2))
                            )

                            if hit_stop or emitted_count >= max_tokens:
                                d.cmd_mtp3_commit_draft(
                                    n_acc_commit, t0, t1, t2, trunk_pos, 0, 0, sp, None, b"", b"", 0
                                )
                                committed_tokens.extend(new_committed)
                                trunk_pos += (n_acc_commit + 1)
                                stopped = True
                                break

                            last_tok = cand_toks[n_acc_commit]
                            ff = matcher.compute_ff_tokens()
                            rem = max_tokens - emitted_count
                            need_prefill_ff = (
                                len(ff) >= 4
                                or (len(ff) >= 1 and (rem <= len(ff) or any(ft in self.default_stop_ids for ft in ff)))
                            )
                            mask_f0_d2 = None
                            if not need_prefill_ff and len(ff) == 1:
                                if matcher.consume_token(ff[0]):
                                    if matcher.is_stopped():
                                        need_prefill_ff = True
                                    else:
                                        mask_f0_d2 = matcher.compute_bitmask()
                                    matcher.rollback(1)
                                else:
                                    need_prefill_ff = True

                            if need_prefill_ff:
                                d.cmd_mtp3_commit_draft(
                                    n_acc_commit, t0, t1, t2, trunk_pos, 0, 0, sp, None, b"", b"", 0
                                )
                                committed_tokens.extend(new_committed)
                                trunk_pos += (n_acc_commit + 1)
                                cur_tok, ds_ff, stopped = apply_ff_tokens(last_tok)
                                for s_out in ds_ff:
                                    yield {"type": "delta", "text": s_out}
                                if stopped or cur_tok is None or emitted_count >= max_tokens:
                                    break
                                cur_tok, d1, d2, d1_forced, d2_forced, ds_re = propose_initial_mtp3(cur_tok)
                                for s_out in ds_re:
                                    yield {"type": "delta", "text": s_out}
                            elif len(ff) in (2, 3):
                                # Direct 2-token FF Injection: warm MTP KV only (~0.12 ms), zero MTP draft LM head!
                                d.cmd_mtp3_commit_draft(
                                    n_acc_commit, t0, t1, t2, trunk_pos, 0, 4, sp, None, b"", b"", 0
                                )
                                committed_tokens.extend(new_committed)
                                trunk_pos += (n_acc_commit + 1)
                                cur_tok = last_tok
                                d1, d2 = ff[0], ff[1]
                                d1_forced, d2_forced = True, True
                            elif len(ff) == 1:
                                # Direct 1-token FF Injection: skip Step-1 LM head, graphed Step-2 drafts d2!
                                h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                _, next_d2 = d.cmd_mtp3_commit_draft(
                                    n_acc_commit, t0, t1, t2, trunk_pos, ff[0], 3, sp, mask_f0_d2, h_ids, h_cnts, nh
                                )
                                committed_tokens.extend(new_committed)
                                trunk_pos += (n_acc_commit + 1)
                                cur_tok = last_tok
                                d1, d2 = ff[0], next_d2
                                d1_forced, d2_forced = True, False
                            else:
                                # Normal Grammar MTP3: graphed Step-1 drafts d1, then 0-ms ff2 OR graphed Step-2!
                                h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                mask_d1 = matcher.compute_bitmask()
                                next_d1, _ = d.cmd_mtp3_commit_draft(
                                    n_acc_commit, t0, t1, t2, trunk_pos, 0, 1, sp, mask_d1, h_ids, h_cnts, nh
                                )
                                next_d2, next_d2_forced = propose_d2_after_d1(next_d1, n_acc_commit, trunk_pos)
                                committed_tokens.extend(new_committed)
                                trunk_pos += (n_acc_commit + 1)
                                cur_tok = last_tok
                                d1, d2 = next_d1, next_d2
                                d1_forced, d2_forced = False, next_d2_forced
                elif not stopped and cur_tok is not None and active_mtp:
                    # ---- Lossless MTP2 (Greedy OR Leviathan Stochastic, with OR without Grammar!) ----
                    mtp_k_used = 2
                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                    bm_init = matcher.compute_bitmask() if matcher is not None else None
                    draft_tok = d.cmd_mtp_init_draft(cur_tok, trunk_pos - 1, sp, bm_init, h_ids, h_cnts, nh)

                    while not stopped and emitted_count < max_tokens:
                        if is_cancelled():
                            cancelled = True
                            break
                        h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                        if matcher is None:
                            # ULTRA-FAST PATH: 1 RPC round-trip per 2 tokens, 100% graphed!
                            acc, tv, tb, next_draft = d.cmd_mtp_verify_step(
                                cur_tok, draft_tok, trunk_pos, True, sp, None, None, h_ids, h_cnts, nh
                            )
                            mtp_steps += 1
                            if acc:
                                mtp_accepts += 1
                                committed_tokens.append(cur_tok)
                                committed_tokens.append(draft_tok)
                                trunk_pos += 2
                                # Process tv (= draft_tok)
                                if tv in self.default_stop_ids:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tv)
                                out_s, st_hit = push_text(decode_token_text(tv))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                                # Process tb (bonus token)
                                if tb in self.default_stop_ids:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tb)
                                out_s, st_hit = push_text(decode_token_text(tb))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                                cur_tok = tb
                                draft_tok = next_draft
                            else:
                                committed_tokens.append(cur_tok)
                                trunk_pos += 1
                                if tv in self.default_stop_ids:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tv)
                                out_s, st_hit = push_text(decode_token_text(tv))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                                cur_tok = tv
                                draft_tok = next_draft
                        else:
                            # GRAMMAR-CONSTRAINED MTP2 + compute_ff_tokens() FAST-FORWARD!
                            bm0 = matcher.compute_bitmask()
                            _assert_matcher_ok(matcher)
                            bm1 = None
                            if (draft_tok not in self.default_stop_ids) and _mask_allows(bm0, draft_tok) and matcher.consume_token(draft_tok):
                                if not matcher.is_stopped():
                                    bm1 = matcher.compute_bitmask()
                                matcher.rollback(1)
                            acc, tv, tb, _ = d.cmd_mtp_verify_step(
                                cur_tok, draft_tok, trunk_pos, False, sp, bm0, bm1, h_ids, h_cnts, nh
                            )
                            mtp_steps += 1
                            if acc:
                                mtp_accepts += 1
                                if tv < 0 or not matcher.consume_token(tv):
                                    d.cmd_mtp_commit_draft(0, tv, -1, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.append(cur_tok)
                                    trunk_pos += 1
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                tv_stop = (tv in self.default_stop_ids)
                                if not tv_stop:
                                    emitted_count += 1
                                    if need_hist:
                                        recent.append(tv)
                                    out_s, st_hit = push_text(decode_token_text(tv))
                                    if out_s:
                                        yield {"type": "delta", "text": out_s}
                                    if st_hit or matcher.is_stopped():
                                        finish_reason = "stop"
                                        tv_stop = True
                                else:
                                    finish_reason = "stop"

                                if tv_stop or emitted_count >= max_tokens:
                                    d.cmd_mtp_commit_draft(0, tv, -1, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.append(cur_tok)
                                    trunk_pos += 1
                                    stopped = True
                                    break

                                tb_valid = (tb >= 0) and matcher.consume_token(tb)
                                if not tb_valid:
                                    d.cmd_mtp_commit_draft(1, tv, tb, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.extend([cur_tok, draft_tok])
                                    trunk_pos += 2
                                    finish_reason = "stop"
                                    stopped = True
                                    break

                                tb_stop = (tb in self.default_stop_ids)
                                if not tb_stop:
                                    emitted_count += 1
                                    if need_hist:
                                        recent.append(tb)
                                    out_s, st_hit = push_text(decode_token_text(tb))
                                    if out_s:
                                        yield {"type": "delta", "text": out_s}
                                    if st_hit or matcher.is_stopped():
                                        finish_reason = "stop"
                                        tb_stop = True
                                else:
                                    finish_reason = "stop"

                                want_ff = (not tb_stop) and (emitted_count < max_tokens) and bool(matcher.compute_ff_tokens())
                                if tb_stop or emitted_count >= max_tokens or want_ff:
                                    d.cmd_mtp_commit_draft(1, tv, tb, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.extend([cur_tok, draft_tok])
                                    trunk_pos += 2
                                    if tb_stop or emitted_count >= max_tokens:
                                        stopped = True
                                        break
                                    cur_tok, ds, stopped = apply_ff_tokens(tb)
                                    for s_out in ds:
                                        yield {"type": "delta", "text": s_out}
                                    if stopped or cur_tok is None or emitted_count >= max_tokens:
                                        break
                                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                    draft_tok = d.cmd_mtp_init_draft(cur_tok, trunk_pos - 1, sp, matcher.compute_bitmask(), h_ids, h_cnts, nh)
                                else:
                                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                    next_draft = d.cmd_mtp_commit_draft(1, tv, tb, trunk_pos, True, sp, matcher.compute_bitmask(), h_ids, h_cnts, nh)
                                    committed_tokens.extend([cur_tok, tv])
                                    trunk_pos += 2
                                    cur_tok = tb
                                    draft_tok = next_draft
                            else:
                                if tv < 0 or not matcher.consume_token(tv):
                                    d.cmd_mtp_commit_draft(0, tv, -1, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.append(cur_tok)
                                    trunk_pos += 1
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                tv_stop = (tv in self.default_stop_ids)
                                if not tv_stop:
                                    emitted_count += 1
                                    if need_hist:
                                        recent.append(tv)
                                    out_s, st_hit = push_text(decode_token_text(tv))
                                    if out_s:
                                        yield {"type": "delta", "text": out_s}
                                    if st_hit or matcher.is_stopped():
                                        finish_reason = "stop"
                                        tv_stop = True
                                else:
                                    finish_reason = "stop"

                                want_ff = (not tv_stop) and (emitted_count < max_tokens) and bool(matcher.compute_ff_tokens())
                                if tv_stop or emitted_count >= max_tokens or want_ff:
                                    d.cmd_mtp_commit_draft(0, tv, -1, trunk_pos, False, sp, None, b"", b"", 0)
                                    committed_tokens.append(cur_tok)
                                    trunk_pos += 1
                                    if tv_stop or emitted_count >= max_tokens:
                                        stopped = True
                                        break
                                    cur_tok, ds, stopped = apply_ff_tokens(tv)
                                    for s_out in ds:
                                        yield {"type": "delta", "text": s_out}
                                    if stopped or cur_tok is None or emitted_count >= max_tokens:
                                        break
                                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                    draft_tok = d.cmd_mtp_init_draft(cur_tok, trunk_pos - 1, sp, matcher.compute_bitmask(), h_ids, h_cnts, nh)
                                else:
                                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                    draft_tok = d.cmd_mtp_commit_draft(0, tv, -1, trunk_pos, True, sp, matcher.compute_bitmask(), h_ids, h_cnts, nh)
                                    committed_tokens.append(cur_tok)
                                    trunk_pos += 1
                                    cur_tok = tv
                elif not stopped and cur_tok is not None:
                    # ---- No-MTP Decode Loop: Native DFlash (if loaded) OR Zero-VRAM K=3 N-gram Spec OR Graphed K=1 ----
                    use_dflash = bool(getattr(d, "has_dflash", False) and use_mtp and (redir is None))
                    use_ngram_k3 = bool((not use_dflash) and d.has_trunk_k3 and use_mtp and (redir is None))
                    df_ema_tau = 2.5
                    df_streak = 0
                    df_k1_burst_rem = 0
                    df_auto_k1 = bool(getattr(d, "dflash_auto_k1", True))
                    df_k1_thresh = float(getattr(d, "dflash_k1_thresh", 1.50))
                    df_k1_burst = int(getattr(d, "dflash_k1_burst", 32))
                    df_adaptive = bool(getattr(d, "dflash_adaptive", True))
                    df_conf = float(getattr(d, "dflash_conf_thresh", 0.08))
                    df_min_k = int(getattr(d, "dflash_min_k", 6))
                    df_max_k = int(getattr(d, "dflash_max_k", 16))
                    ng_idx = getattr(self, "_ngram_index", None)
                    if ng_idx is None:
                        ng_idx = IncrementalNgramIndex()
                        self._ngram_index = ng_idx

                    def ng_sync(target_cur: int) -> None:
                        ng_idx.sync(committed_tokens, target_cur)

                    def ng_propose(extra_tok: Optional[int] = None) -> Tuple[Optional[int], Optional[int]]:
                        return ng_idx.propose(extra_tok)

                    while not stopped and cur_tok is not None and emitted_count < max_tokens:
                        if is_cancelled():
                            cancelled = True
                            break
                        rem = max_tokens - emitted_count

                        # Grammar fast-forward decision (4+ forced tokens or terminal FF -> batched WMMA prefill)
                        # Skip while redir.holding so K=1 lets _PhraseRedirector resolve any held match cleanly!
                        ff_cur: List[int] = []
                        if matcher is not None and not (redir is not None and redir.holding):
                            ff_cur = matcher.compute_ff_tokens()
                            need_pp_ff = (
                                len(ff_cur) >= 4
                                or (len(ff_cur) >= 1 and (
                                    use_dflash
                                    or not use_ngram_k3
                                    or rem <= len(ff_cur)
                                    or (trunk_pos + 3 >= d.max_ctx_toks)
                                    or any(ft in self.default_stop_ids for ft in ff_cur)
                                ))
                            )
                            if need_pp_ff:
                                cur_tok, ds, stopped = apply_ff_tokens(cur_tok)
                                for s_out in ds:
                                    yield {"type": "delta", "text": s_out}
                                continue

                        # Native RDNA 4 DFlash Block-Diffusion Speculative Decode (+ Auto-K1 Circuit Breaker)
                        if use_dflash and rem >= 2 and (trunk_pos + 2 < d.max_ctx_toks):
                            if df_k1_burst_rem > 0:
                                df_k1_burst_rem -= 1
                                dflash_k1_cb_toks += 1
                                if df_k1_burst_rem == 0:
                                    df_streak = 0
                                    df_ema_tau = 1.75
                            else:
                                k_cap = min(df_max_k, rem, d.max_ctx_toks - trunk_pos)
                                raw_drafts = d.cmd_dflash_draft(
                                    cur_tok, trunk_pos, max_k=k_cap,
                                    adaptive=df_adaptive, min_k=df_min_k, conf_thresh=df_conf,
                                )
                                df_valid: List[int] = []
                                df_masks: Optional[List[bytes]] = None
                                if matcher is not None:
                                    bm_df0 = matcher.compute_bitmask()
                                    _assert_matcher_ok(matcher)
                                    df_masks = [bm_df0]
                                    rolled = 0
                                    for dtok in raw_drafts:
                                        if dtok in self.default_stop_ids or not _mask_allows(df_masks[-1], dtok):
                                            break
                                        if not matcher.consume_token(dtok):
                                            break
                                        rolled += 1
                                        if matcher.is_stopped():
                                            break
                                        bm_next = matcher.compute_bitmask()
                                        _assert_matcher_ok(matcher)
                                        df_valid.append(dtok)
                                        df_masks.append(bm_next)
                                    if rolled > 0:
                                        matcher.rollback(rolled)
                                else:
                                    for dtok in raw_drafts:
                                        if dtok in self.default_stop_ids:
                                            break
                                        df_valid.append(dtok)

                                if df_valid:
                                    h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                                    emitted_df = d.cmd_dflash_verify(
                                        cur_tok, trunk_pos, df_valid, True, sp,
                                        h_ids, h_cnts, nh, masks=df_masks,
                                    )
                                    n_prod = len(emitted_df)
                                    dflash_steps += 1
                                    dflash_accepted += max(0, n_prod - 1)
                                    df_ema_tau = 0.75 * df_ema_tau + 0.25 * float(n_prod)
                                    df_streak += 1
                                    if df_auto_k1 and df_streak >= 6 and df_ema_tau < df_k1_thresh:
                                        df_k1_burst_rem = df_k1_burst

                                    committed_tokens.append(cur_tok)
                                    if n_prod > 1:
                                        committed_tokens.extend(emitted_df[:-1])
                                    trunk_pos += n_prod

                                    for idx_c, tok in enumerate(emitted_df):
                                        if matcher is not None:
                                            if tok < 0 or not matcher.consume_token(tok):
                                                finish_reason = "stop"
                                                stopped = True
                                                if idx_c + 1 < n_prod:
                                                    dflash_truncated_stop = True
                                                break
                                        if tok in self.default_stop_ids:
                                            finish_reason = "stop"
                                            stopped = True
                                            if idx_c + 1 < n_prod:
                                                dflash_truncated_stop = True
                                            break
                                        emitted_count += 1
                                        if need_hist:
                                            recent.append(tok)
                                        out_s, st_hit = push_text(decode_token_text(tok))
                                        if out_s:
                                            yield {"type": "delta", "text": out_s}
                                        if st_hit or (matcher is not None and matcher.is_stopped()):
                                            finish_reason = "stop"
                                            stopped = True
                                            if idx_c + 1 < n_prod:
                                                dflash_truncated_stop = True
                                            break
                                        if emitted_count >= max_tokens:
                                            finish_reason = "length"
                                            stopped = True
                                            if idx_c + 1 < n_prod:
                                                dflash_truncated_stop = True
                                            break
                                    if stopped:
                                        break
                                    cur_tok = emitted_df[-1]
                                    continue

                        # Zero-VRAM Lossless K=3 N-gram + Direct-FF Bundling (falls back to K=1 with 0 overhead on miss!)
                        spec_d1: Optional[int] = None
                        spec_d2: Optional[int] = None
                        spec_max_acc = 0
                        spec_d1_forced = False
                        spec_d2_forced = False
                        bm0: Optional[bytes] = None
                        bm1: Optional[bytes] = None
                        bm2: Optional[bytes] = None

                        if use_ngram_k3 and rem >= 2 and (trunk_pos + 3 < d.max_ctx_toks):
                            ng_sync(cur_tok)
                            if matcher is None:
                                c1, c2 = ng_propose()
                                if c1 is not None and 0 <= c1 < d.n_vocab and (c1 not in self.default_stop_ids):
                                    spec_d1 = c1
                                    if c2 is not None and rem >= 3 and 0 <= c2 < d.n_vocab and (c2 not in self.default_stop_ids):
                                        spec_d2 = c2
                                        spec_max_acc = 2
                                    else:
                                        spec_d2 = c1
                                        spec_max_acc = 1
                            else:
                                bm0 = matcher.compute_bitmask()
                                _assert_matcher_ok(matcher)
                                if len(ff_cur) in (2, 3) and rem >= 3:
                                    # Direct 2-token FF bundling inside ONE K=3 verify!
                                    f0, f1 = ff_cur[0], ff_cur[1]
                                    if _mask_allows(bm0, f0) and matcher.consume_token(f0):
                                        if not matcher.is_stopped():
                                            bm1 = matcher.compute_bitmask()
                                            if _mask_allows(bm1, f1) and matcher.consume_token(f1):
                                                if not matcher.is_stopped():
                                                    bm2 = matcher.compute_bitmask()
                                                    spec_d1, spec_d2, spec_max_acc = f0, f1, 2
                                                    spec_d1_forced, spec_d2_forced = True, True
                                                matcher.rollback(1)
                                        matcher.rollback(1)
                                    if spec_max_acc == 0:
                                        cur_tok, ds, stopped = apply_ff_tokens(cur_tok)
                                        for s_out in ds:
                                            yield {"type": "delta", "text": s_out}
                                        continue
                                elif len(ff_cur) == 1:
                                    f0 = ff_cur[0]
                                    if _mask_allows(bm0, f0) and matcher.consume_token(f0):
                                        if not matcher.is_stopped():
                                            bm1 = matcher.compute_bitmask()
                                            spec_d1 = f0
                                            spec_d1_forced = True
                                            spec_d2 = f0
                                            spec_max_acc = 1
                                            if rem >= 3:
                                                c2, _ = ng_propose(extra_tok=f0)
                                                if c2 is not None and 0 <= c2 < d.n_vocab and (c2 not in self.default_stop_ids) and _mask_allows(bm1, c2):
                                                    if matcher.consume_token(c2):
                                                        if not matcher.is_stopped():
                                                            bm2 = matcher.compute_bitmask()
                                                            spec_d2 = c2
                                                            spec_max_acc = 2
                                                        matcher.rollback(1)
                                        matcher.rollback(1)
                                    if spec_max_acc == 0:
                                        cur_tok, ds, stopped = apply_ff_tokens(cur_tok)
                                        for s_out in ds:
                                            yield {"type": "delta", "text": s_out}
                                        continue
                                else:
                                    c1, c2 = ng_propose()
                                    if c1 is not None and 0 <= c1 < d.n_vocab and (c1 not in self.default_stop_ids) and _mask_allows(bm0, c1):
                                        if matcher.consume_token(c1):
                                            if not matcher.is_stopped():
                                                bm1 = matcher.compute_bitmask()
                                                spec_d1 = c1
                                                spec_d2 = c1
                                                spec_max_acc = 1
                                                if rem >= 3:
                                                    ff_after = matcher.compute_ff_tokens()
                                                    cand2 = ff_after[0] if (ff_after and ff_after[0] not in self.default_stop_ids) else c2
                                                    cand2_forced = bool(ff_after and cand2 == ff_after[0])
                                                    if cand2 is not None and 0 <= cand2 < d.n_vocab and (cand2 not in self.default_stop_ids) and _mask_allows(bm1, cand2):
                                                        if matcher.consume_token(cand2):
                                                            if not matcher.is_stopped():
                                                                bm2 = matcher.compute_bitmask()
                                                                spec_d2 = cand2
                                                                spec_d2_forced = cand2_forced
                                                                spec_max_acc = 2
                                                            matcher.rollback(1)
                                            matcher.rollback(1)

                        if spec_max_acc > 0 and spec_d1 is not None and spec_d2 is not None:
                            h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                            n_acc, t0, t1, t2 = d.cmd_trunk_verify_k3(
                                cur_tok, spec_d1, spec_d2, trunk_pos, spec_max_acc, True, sp,
                                h_ids, h_cnts, nh, mask0=bm0, mask1=bm1, mask2=bm2,
                            )
                            ngram_k3_steps += 1
                            if n_acc >= 1:
                                ngram_accepts += 1
                            if n_acc == 2:
                                ngram_d2_accepts += 1

                            if n_acc == 0:
                                committed_tokens.append(cur_tok)
                                trunk_pos += 1
                                cand_toks: Tuple[int, ...] = (t0,)
                            elif n_acc == 1:
                                committed_tokens.extend((cur_tok, spec_d1))
                                trunk_pos += 2
                                cand_toks = (t0, t1) if t1 >= 0 else (t0,)
                            else:
                                committed_tokens.extend((cur_tok, spec_d1, spec_d2))
                                trunk_pos += 3
                                cand_toks = (t0, t1, t2)

                            for idx_c, tok in enumerate(cand_toks):
                                if matcher is not None:
                                    if tok < 0 or not matcher.consume_token(tok):
                                        finish_reason = "stop"
                                        stopped = True
                                        break
                                if idx_c == 0 and n_acc >= 1 and spec_d1_forced:
                                    ff_skipped += 1
                                elif idx_c == 1 and n_acc == 2 and spec_d2_forced:
                                    ff_skipped += 1
                                if tok in self.default_stop_ids:
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                emitted_count += 1
                                if need_hist:
                                    recent.append(tok)
                                out_s, st_hit = push_text(decode_token_text(tok))
                                if out_s:
                                    yield {"type": "delta", "text": out_s}
                                if st_hit or (matcher is not None and matcher.is_stopped()):
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if emitted_count >= max_tokens:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                            if stopped:
                                break
                            cur_tok = cand_toks[-1]
                            continue

                        # Opt #2: Unconstrained Graphed K=1 Multi-Step Burst RPC (when no matcher/redir/stops/spec)
                        burst_k1_cfg = int(getattr(d, "burst_steps", 0))
                        if (
                            matcher is None
                            and redir is None
                            and not stops
                            and not need_hist
                            and not use_dflash
                            and not bool(getattr(d, "has_dflash", False))
                            and not use_ngram_k3
                            and bool(getattr(d, "has_burst_decode", False))
                            and callable(getattr(d, "cmd_burst_decode", None))
                            and burst_k1_cfg > 1
                            and rem >= 2
                        ):
                            b_steps = min(burst_k1_cfg, 16, rem, max(1, d.max_ctx_toks - trunk_pos))
                            b_emitted = d.cmd_burst_decode(
                                cur_tok, trunk_pos, b_steps, True, sp,
                                stop_ids=sorted(self.default_stop_ids),
                            )
                            if b_emitted:
                                committed_tokens.append(cur_tok)
                                if len(b_emitted) > 1:
                                    committed_tokens.extend(b_emitted[:-1])
                                trunk_pos += len(b_emitted)
                                for tok in b_emitted:
                                    if tok in self.default_stop_ids:
                                        finish_reason = "stop"
                                        stopped = True
                                        break
                                    emitted_count += 1
                                    out_s, st_hit = push_text(decode_token_text(tok))
                                    if out_s:
                                        yield {"type": "delta", "text": out_s}
                                    if st_hit:
                                        finish_reason = "stop"
                                        stopped = True
                                        break
                                    if emitted_count >= max_tokens:
                                        finish_reason = "length"
                                        stopped = True
                                        break
                                if stopped:
                                    break
                                cur_tok = b_emitted[-1]
                                continue

                        # Normal Graphed K=1 fallback (0 overhead when no N-gram match!)
                        if redir is not None and redir.holding and not redir.has_gpu_snap:
                            redir.has_gpu_snap = d.cmd_scratch_ckpt_save(PHRASE_ROLLBACK_SLOT, trunk_pos)
                            if not redir.has_gpu_snap:
                                ds_fl, st_fl = flush_held_redirect()
                                for s_out in ds_fl:
                                    yield {"type": "delta", "text": s_out}
                                if st_fl:
                                    stopped = True
                                    break
                        h_ids, h_cnts, nh = _hist_arrays(recent) if need_hist else (b"", b"", 0)
                        bm = bm0 if bm0 is not None else (matcher.compute_bitmask() if matcher is not None else None)
                        _assert_matcher_ok(matcher)
                        if redir is not None and redir.suppress_next_toks and not redir.holding:
                            bm = _mask_ban_tokens(bm, d.n_vocab, redir.suppress_next_toks)
                        nxt = d.cmd_step_k1(cur_tok, trunk_pos, True, sp, bm, h_ids, h_cnts, nh)
                        committed_tokens.append(cur_tok)
                        trunk_pos += 1
                        if nxt in self.default_stop_ids:
                            if redir is not None and redir.holding:
                                for s_out in finalize_held_on_stop():
                                    yield {"type": "delta", "text": s_out}
                            finish_reason = "stop"
                            stopped = True
                            break
                        if matcher is not None and not matcher.consume_token(nxt):
                            if redir is not None and redir.holding:
                                for s_out in finalize_held_on_stop():
                                    yield {"type": "delta", "text": s_out}
                            finish_reason = "stop"
                            stopped = True
                            break
                        dec_b = decoder.getstate()
                        nxt_piece = decode_token_text(nxt)
                        if redir is not None and redir.suppress_next_toks:
                            if nxt_piece and not nxt_piece.strip() and redir.suppress_ws_budget > 0:
                                redir.suppress_ws_budget -= 1
                            else:
                                redir.suppress_next_toks.clear()
                                redir.suppress_ws_budget = 0
                        cur_tok, ds_k1, stopped = handle_sampled_token(nxt, dec_b, nxt_piece)
                        for s_out in ds_k1:
                            yield {"type": "delta", "text": s_out}
                        if stopped:
                            break
                        if matcher is not None and not use_ngram_k3 and not (redir is not None and redir.holding):
                            cur_tok, ds, stopped = apply_ff_tokens(cur_tok)
                            for s_out in ds:
                                yield {"type": "delta", "text": s_out}

                # Flush any held phrase prefix + trailing stop-buffer text cleanly
                if not cancelled:
                    _assert_matcher_ok(matcher)
                    if redir is not None and redir.holding:
                        for s_out in finalize_held_on_stop():
                            yield {"type": "delta", "text": s_out}
                    tail = pending_text
                    if tail:
                        yield {"type": "delta", "text": tail}
            except GrammarMatcherError:
                # Pure llguidance error: GPU daemon & committed_tokens remain healthy (keep prefix cache intact!).
                raise
            except Exception:
                daemon_failed = True
                raise
            finally:
                if redir is not None and redir.has_gpu_snap and not daemon_failed:
                    d.cmd_scratch_ckpt_drop(PHRASE_ROLLBACK_SLOT)
                # INVARIANT: On daemon failure, drop cached GPU assumptions so next turn resets cleanly.
                # On normal finish or clean SSE disconnect/GeneratorExit, synchronize active_tokens to
                # committed_tokens so valid checkpoints <= committed_tokens stay reusable without corruption.
                if daemon_failed:
                    d.active_tokens.clear()
                    d.checkpoints.clear()
                    _get_ckpt_focus_map(d).clear()
                    d._slot_lru.clear()
                    d._last_attn_focus_wire = None
                    d.active_focus_wire = b""
                    d.active_focus_enable_pos = 1 << 62
                    d.active_focus_payload = None
                else:
                    d.active_tokens = list(committed_tokens)
                    if not d.has_full_kv_ckpt:
                        ckpt_fmap = _get_ckpt_focus_map(d)
                        for s_id in [k for k, v in list(d.checkpoints.items()) if len(v) > len(committed_tokens) or tuple(committed_tokens[:len(v)]) != v]:
                            del d.checkpoints[s_id]
                            ckpt_fmap.pop(s_id, None)

            gen_ms = (time.perf_counter() - t_gen0) * 1000.0
            if not cancelled:
                if ((not d.has_mtp) or active_mtp) and (not auxiliary_cache) and (not dflash_truncated_stop):
                    self._save_turn_checkpoint(
                        committed_tokens,
                        focus_wire=focus_wire,
                        focus_enable_pos=focus_enable_pos,
                        attn_focus_payload=focus_payload,
                    )
            else:
                return

        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "cached_tokens": int(cached_toks),
                "prompt_tokens_details": {
                    "cached_tokens": int(cached_toks),
                },
                "completion_tokens": emitted_count,
                "total_tokens": len(prompt_ids) + emitted_count,
            },
            "timings": {
                "prompt_n": len(prompt_ids) - cached_toks,
                "prompt_cached_n": cached_toks,
                "prompt_ms": round(pp_ms, 2),
                "prompt_per_second": round(((len(prompt_ids) - cached_toks) / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0, 2),
                "predicted_n": emitted_count,
                "predicted_ms": round(gen_ms, 2),
                "predicted_per_second": round((emitted_count / (gen_ms / 1000.0)) if gen_ms > 0 else 0.0, 2),
                "mtp_k": mtp_k_used,
                "mtp_steps": mtp_steps,
                "mtp_accept_rate": round(100.0 * mtp_accepts / mtp_steps, 1) if mtp_steps > 0 else None,
                "mtp_d2_accept_rate": round(100.0 * mtp_d2_accepts / mtp_steps, 1) if (mtp_steps > 0 and mtp_k_used == 3) else None,
                "mtp_avg_draft_acc": round(50.0 * (mtp_accepts + mtp_d2_accepts) / mtp_steps, 1) if (mtp_steps > 0 and mtp_k_used == 3) else None,
                "ngram_k3_steps": ngram_k3_steps,
                "ngram_accepts": ngram_accepts,
                "ngram_d2_accepts": ngram_d2_accepts,
                "dflash_steps": dflash_steps,
                "dflash_accepted": dflash_accepted,
                "dflash_mean_tau": round((dflash_steps + dflash_accepted) / dflash_steps, 3) if dflash_steps > 0 else None,
                "dflash_k1_cb_toks": dflash_k1_cb_toks,
                "ff_tokens_skipped": ff_skipped,
                "phrase_replacements": phrase_replacements,
            },
        }


def _extract_grammar(body: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    for key, kind in (("grammar", "gbnf"), ("lark_grammar", "lark"), ("regex", "regex")):
        val = body.get(key)
        if val is not None:
            if not isinstance(val, str):
                raise ValueError(f"Invalid parameter '{key}': expected string or null")
            if val:
                return kind, val
    rf = body.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict):
            raise ValueError("Invalid parameter 'response_format': expected object or null")
        rtype = rf.get("type", "")
        if rtype == "text":
            return None, None
        if rtype == "json_object":
            if "schema" in rf and rf["schema"] is not None:
                schema = rf["schema"]
                if isinstance(schema, str):
                    try:
                        parsed = json.loads(schema)
                    except Exception as exc:
                        raise ValueError(f"Invalid JSON in response_format.schema: {type(exc).__name__}") from exc
                    if not isinstance(parsed, dict):
                        raise ValueError("Invalid parameter 'response_format.schema': expected JSON object")
                    return "json_schema", schema
                if not isinstance(schema, dict):
                    raise ValueError("Invalid parameter 'response_format.schema': expected JSON object")
                return "json_schema", json.dumps(schema, ensure_ascii=False)
            return "json_schema", json.dumps({"type": "object"})
        if rtype == "json_schema":
            if "json_schema" in rf:
                js = rf["json_schema"]
                if not isinstance(js, dict):
                    raise ValueError("Invalid parameter 'response_format.json_schema': expected object")
                schema = js.get("schema", js)
            else:
                schema = rf
            if isinstance(schema, str):
                try:
                    parsed = json.loads(schema)
                except Exception as exc:
                    raise ValueError(f"Invalid JSON in response_format.json_schema.schema: {type(exc).__name__}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError("Invalid parameter 'response_format.json_schema.schema': expected JSON object")
                return "json_schema", schema
            if not isinstance(schema, dict):
                raise ValueError("Invalid parameter 'response_format.json_schema.schema': expected JSON object")
            return "json_schema", json.dumps(schema, ensure_ascii=False)
        raise ValueError(f"Unsupported response_format.type: {rtype!r}")
    return None, None


def split_thinking_text(raw_text: str) -> Tuple[str, str]:
    """Split Qwen3.5/3.8 thinking output (prompt ends with '<think>\\n') into (reasoning_content, content)."""
    s = raw_text
    if s.startswith("<think>"):
        s = s[len("<think>") :]
    if "</think>" in s:
        r_part, a_part = s.split("</think>", 1)
        return r_part.strip(), a_part.lstrip("\r\n")
    # Truncated inside <think> before </think> was emitted
    return s.strip(), ""


class ThinkStreamSplitter:
    """Real-time SSE splitter for enable_thinking=True: separates reasoning_content from content."""

    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = True
        self._strip_post_nl = False
        self._leading_strip = True

    def feed(self, piece: str) -> List[Tuple[str, str]]:
        if not piece:
            return []
        self._buf += piece
        events: List[Tuple[str, str]] = []
        while self._buf:
            if self._in_think:
                if self._leading_strip:
                    if self._buf.startswith("<think>"):
                        self._buf = self._buf[len("<think>") :]
                        continue
                    self._buf = self._buf.lstrip("\r\n")
                    if not self._buf:
                        break
                    self._leading_strip = False
                pos = self._buf.find(self.CLOSE_TAG)
                if pos >= 0:
                    before = self._buf[:pos]
                    if before:
                        events.append(("reasoning", before))
                    self._buf = self._buf[pos + len(self.CLOSE_TAG) :]
                    self._in_think = False
                    self._strip_post_nl = True
                    continue
                hold = 0
                max_k = min(len(self._buf), len(self.CLOSE_TAG) - 1)
                for k in range(max_k, 0, -1):
                    if self._buf.endswith(self.CLOSE_TAG[:k]):
                        hold = k
                        break
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(("reasoning", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
            else:
                if self._strip_post_nl:
                    self._buf = self._buf.lstrip("\r\n")
                    if not self._buf:
                        break
                    self._strip_post_nl = False
                events.append(("content", self._buf))
                self._buf = ""
                break
        return events

    def finish(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        if self._in_think:
            return [("reasoning", rem)]
        if self._strip_post_nl:
            rem = rem.lstrip("\r\n")
        return [("content", rem)] if rem else []


def _parse_opt_float(
    body: Dict[str, Any], key: str, default: float, alt_key: Optional[str] = None
) -> float:
    val = body.get(key)
    if val is None and alt_key is not None:
        val = body.get(alt_key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': expected number, got bool")
    try:
        out = float(val)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': {val!r}")
    if not math.isfinite(out):
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': must be finite")
    return out


def _parse_opt_int(
    body: Dict[str, Any], key: str, default: Optional[int], alt_key: Optional[str] = None
) -> Optional[int]:
    val = body.get(key)
    if val is None and alt_key is not None:
        val = body.get(alt_key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': expected integer, got bool")
    if isinstance(val, float) and not val.is_integer():
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': expected integer, got {val!r}")
    try:
        return int(val)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': {val!r}")


def _parse_opt_bool(body: Dict[str, Any], key: str, default: bool) -> bool:
    val = body.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"Invalid parameter '{key}': expected boolean")
    return val


SERVER_VERSION = "2.20.0"


def create_app(
    engine: RDNAInferenceEngine,
    embed_engine: Optional[Any] = None,
    embed_model_id: str = "",
    max_queued_requests: int = 16,
    queue_timeout_sec: float = 30.0,
) -> FastAPI:
    import hashlib
    import hmac

    app = FastAPI(title="RDNA-QuantKit OpenAI Server", version=SERVER_VERSION)
    max_queued = max(1, int(max_queued_requests))
    queue_timeout = float(queue_timeout_sec)
    # Per-event-loop bounded request semaphore keyed weakly by loop object (never drops active loops!)
    _sem_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()

    def _get_req_sem() -> Tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        sem = _sem_by_loop.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(max_queued)
            _sem_by_loop[loop] = sem
        return loop, sem

    class _PermitGuard:
        """Single-release owner for an asyncio.Semaphore permit across event-loop and worker threads."""

        __slots__ = ("_sem", "_loop", "_lock", "_released")

        def __init__(self, sem: asyncio.Semaphore, loop: asyncio.AbstractEventLoop) -> None:
            self._sem = sem
            self._loop = loop
            self._lock = threading.Lock()
            self._released = False

        def release_once(self) -> None:
            with self._lock:
                if self._released:
                    return
                self._released = True
            try:
                cur = asyncio.get_running_loop()
            except RuntimeError:
                cur = None
            if cur is self._loop:
                self._sem.release()
            else:
                try:
                    self._loop.call_soon_threadsafe(self._sem.release)
                except RuntimeError:
                    pass

    class _PermitStreamingResponse(StreamingResponse):
        """StreamingResponse that guarantees cancel + permit release even if ASGI fails before iteration."""

        def __init__(
            self,
            content: Any,
            permit: _PermitGuard,
            cancel_ev: threading.Event,
            worker_started: List[bool],
            **kwargs: Any,
        ) -> None:
            super().__init__(content, **kwargs)
            self._permit = permit
            self._cancel_ev = cancel_ev
            self._worker_started = worker_started

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                self._cancel_ev.set()
                if not self._worker_started[0]:
                    self._permit.release_once()
    api_key = os.environ.get("RDNA_API_KEY", "").strip()
    instance_id = os.environ.get("RDNA_INSTANCE_ID", "").strip()
    if not api_key:
        app.add_middleware(
            CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
        )
    if api_key or instance_id:
        expected_auth = f"Bearer {api_key}" if api_key else ""

        @app.middleware("http")
        async def _rdna_mutual_auth(request: Request, call_next):
            if api_key and instance_id and request.method == "GET" and request.url.path == "/v1/rdna-proof":
                nonce = request.headers.get("x-rdna-nonce", "").strip()
                if not (16 <= len(nonce) <= 128) or not nonce.isascii():
                    return JSONResponse(status_code=400, content={"error": {"type": "invalid_request_error", "message": "Invalid nonce"}})
                proof = hmac.new(
                    api_key.encode("utf-8"),
                    f"{instance_id}:{nonce}".encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                return JSONResponse(
                    status_code=200,
                    content={"ok": True},
                    headers={"X-RDNA-Instance": instance_id, "X-RDNA-Proof": proof},
                )
            if expected_auth:
                provided = request.headers.get("authorization", "")
                if not hmac.compare_digest(provided, expected_auth):
                    return JSONResponse(
                        status_code=401,
                        content={"error": {"type": "authentication_error", "message": "Unauthorized"}},
                    )
            response = await call_next(request)
            if instance_id:
                response.headers["X-RDNA-Instance"] = instance_id
            return response

    resolved_embed_id = embed_model_id or (
        Path(getattr(embed_engine, "remb_path", "cpu-embedding")).stem if embed_engine is not None else ""
    )

    @app.get("/health")
    async def health() -> Any:
        rc = engine.daemon.proc.poll()
        if rc is not None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "version": SERVER_VERSION,
                    "detail": "daemon_exited",
                    "returncode": int(rc),
                },
            )
        pr = engine.get_phrase_rules()
        pr_info: Dict[str, Any] = {
            "enabled": pr["enabled"],
            "ban_count": len(pr["ban"]),
            "replace_count": len(pr["replace"]),
            "fields": pr["fields"],
        }
        if engine._phrase_rules_last_error is not None:
            pr_info["last_error"] = engine._phrase_rules_last_error
        embed_info: Dict[str, Any] = {"enabled": False}
        if embed_engine is not None:
            try:
                ei = await asyncio.to_thread(embed_engine.info)
                embed_info = {
                    "enabled": True,
                    "model": resolved_embed_id,
                    "d_model": ei.get("d_model"),
                    "isa": ei.get("isa"),
                    "threads": ei.get("threads"),
                    "prefix_slots": ei.get("prefix_slots"),
                    "device": "cpu",
                }
            except Exception as e:
                embed_info = {"enabled": True, "model": resolved_embed_id, "status": "error", "error": type(e).__name__}
        return {
            "status": "ok",
            "version": SERVER_VERSION,
            "model": engine.model_id,
            "cpu_embd": bool(getattr(engine.daemon, "has_cpu_embd", False)),
            "moe_cpu": {
                "enabled": bool(getattr(engine.daemon, "has_cpu_moe", False)),
                "dynamic_cache": bool(getattr(engine.daemon, "moe_dynamic_cache", False)),
                "gpu_experts": int(getattr(engine.daemon, "moe_gpu_experts", 0)),
                "cpu_experts": int(getattr(engine.daemon, "moe_cpu_experts", 0)),
                "threads": int(getattr(engine.daemon, "moe_cpu_threads", 0)),
                "isa": str(getattr(engine.daemon, "moe_cpu_isa", "")),
            },
            "mtp": engine.daemon.has_mtp,
            "mtp_k": engine.daemon.mtp_k if engine.daemon.has_mtp else 1,
            "fr_spec": bool(engine.daemon.use_fr_spec and engine.daemon.has_mtp),
            "dflash": bool(getattr(engine.daemon, "has_dflash", False)),
            "dflash_adaptive": bool(getattr(engine.daemon, "dflash_adaptive", True)) if getattr(engine.daemon, "has_dflash", False) else False,
            "dflash_auto_k1": bool(getattr(engine.daemon, "dflash_auto_k1", True)) if getattr(engine.daemon, "has_dflash", False) else False,
            "trunk_k3": bool(engine.daemon.has_trunk_k3 and not engine.daemon.has_mtp and not getattr(engine.daemon, "has_dflash", False)),
            "full_kv_ckpt": bool(engine.daemon.has_full_kv_ckpt),
            "prefix_cache_slots": 8 if engine.daemon.has_full_kv_ckpt else 2,
            "kv_mode": engine.daemon.kv_mode,
            "pp_mode": engine.daemon.pp_mode,
            "max_ctx": engine.daemon.max_ctx_toks,
            "vocab_size": engine.daemon.n_vocab,
            "restarts": int(getattr(engine.daemon, "restart_count", 0)),
            "attn_focus_v2": bool(getattr(engine.daemon, "has_attn_focus_v2", False)),
            "burst_decode": bool(getattr(engine.daemon, "has_burst_decode", False)),
            "burst_mtp3": bool(getattr(engine.daemon, "has_burst_mtp3", False)),
            "max_queued_requests": max_queued,
            "phrase_rules": pr_info,
            "attention_focus": engine.get_attn_focus(),
            "embedding": embed_info,
        }

    @app.get("/v1/attention-focus")
    async def get_attention_focus_ep() -> Dict[str, Any]:
        return engine.get_attn_focus()

    @app.put("/v1/attention-focus")
    async def put_attention_focus_ep(req: Request) -> Dict[str, Any]:
        body = await _parse_json_body(req)
        try:
            return engine.set_attn_focus(body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/v1/phrase-rules")
    async def get_phrase_rules_ep() -> Dict[str, Any]:
        return engine.get_phrase_rules()

    @app.put("/v1/phrase-rules")
    async def put_phrase_rules_ep(req: Request) -> Dict[str, Any]:
        body = await _parse_json_body(req)
        save_raw = body.get("save", False)
        if not isinstance(save_raw, bool):
            raise HTTPException(status_code=400, detail="Invalid parameter 'save': expected boolean")
        try:
            return engine.set_phrase_rules(body, save=save_raw)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Failed to persist phrase rules ({type(e).__name__})")

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        now_ts = int(time.time())
        models = [{
            "id": engine.model_id,
            "object": "model",
            "created": now_ts,
            "owned_by": "rdna-quant-kit",
        }]
        if embed_engine is not None and resolved_embed_id:
            models.append({
                "id": resolved_embed_id,
                "object": "model",
                "created": now_ts,
                "owned_by": "rdna-quant-kit-cpu-embed",
            })
        return {"object": "list", "data": models}

    async def _handle_generation(body: Dict[str, Any], is_chat: bool) -> Any:
        # Strict validation for unsupported OpenAI parameters (never silently ignore!)
        n_val = _parse_opt_int(body, "n", 1)
        if n_val != 1:
            raise HTTPException(status_code=400, detail=f"Unsupported parameter: n={n_val} (only n=1 is supported)")
        lp_req = body.get("logprobs")
        if lp_req not in (None, False, 0) or body.get("top_logprobs") is not None:
            raise HTTPException(status_code=400, detail="Unsupported parameter: logprobs / top_logprobs are not supported")
        lb_req = body.get("logit_bias")
        if lb_req is not None:
            if not isinstance(lb_req, dict):
                raise HTTPException(status_code=400, detail="Invalid parameter 'logit_bias': expected object or null")
            if len(lb_req) > 0:
                raise HTTPException(status_code=400, detail="Unsupported parameter: logit_bias is not supported")

        tools: List[Dict[str, Any]] = []
        tc_mode = "none"
        forced_tool_name: Optional[str] = None
        enable_thinking = False
        tools_active = False

        if is_chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise HTTPException(status_code=400, detail="messages must be a non-empty list of objects")
            for idx_m, m in enumerate(messages):
                role_v = m.get("role", "user")
                if not isinstance(role_v, str) or not role_v.strip() or "\n" in role_v or "\r" in role_v:
                    raise HTTPException(status_code=400, detail=f"Invalid messages[{idx_m}].role: expected single-line non-empty string")
            ctk_raw = body.get("chat_template_kwargs")
            if ctk_raw is not None and not isinstance(ctk_raw, dict):
                raise HTTPException(status_code=400, detail="Invalid parameter 'chat_template_kwargs': expected object or null")
            ctk = ctk_raw or {}
            if "enable_thinking" in body and body["enable_thinking"] is not None:
                enable_thinking = _parse_opt_bool(body, "enable_thinking", False)
            else:
                enable_thinking = _parse_opt_bool(ctk, "enable_thinking", False)
            try:
                tools = _normalize_tools(body.get("tools"))
                tc_mode, forced_tool_name = _resolve_tool_choice(tools, body.get("tool_choice"))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            tools_active = bool(tools) and (tc_mode != "none")
            engine_xml_style = getattr(engine, "xml_style", "qwen35")
            prompt_text, sys_end, hist_end = engine.format_chat_messages_with_cuts(
                messages,
                enable_thinking=enable_thinking,
                tools=tools if tools_active else None,
                tool_choice_mode=tc_mode,
                xml_style=engine_xml_style,
            )
        else:
            prompt_raw = body.get("prompt")
            if not isinstance(prompt_raw, str):
                raise HTTPException(status_code=400, detail="Invalid parameter 'prompt': expected string")
            prompt_text = prompt_raw
            sys_end = 0
            hist_end = 0
            engine_xml_style = getattr(engine, "xml_style", "qwen35")

        # Resolve customizable phrase ban / tag-replacement rules (per-request overrides server rules)
        explicit_phrase_rules = "phrase_rules" in body
        if explicit_phrase_rules:
            try:
                eff_phrase_rules = normalize_phrase_rules(body.get("phrase_rules"))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        else:
            eff_phrase_rules = engine.get_phrase_rules()

        # Resolve universal System Prompt Attention Focus (per-request overrides server defaults)
        eff_attn_focus = engine.get_attn_focus()
        eff_attn_spans: Optional[List[Dict[str, Any]]] = None
        has_af_override = any(
            k in body
            for k in (
                "system_prompt_boost",
                "system_prompt_boost_gamma",
                "system_prompt_boost_max",
                "system_prompt_boost_ref_len",
                "system_prompt_boost_layers",
                "attention_focus",
            )
        )
        if has_af_override:
            try:
                af_n_fa = max(1, int(getattr(engine.daemon, "n_fa_layers", 8)))
                merged_af: Dict[str, Any] = {
                    "enabled": eff_attn_focus["enabled"],
                    "system_prompt_boost": eff_attn_focus["system_prompt_boost"],
                    "gamma": eff_attn_focus["gamma"],
                    "ref_len": eff_attn_focus["ref_len"],
                    "max_boost": eff_attn_focus["max_boost"],
                    "layers": eff_attn_focus["layers"],
                    "skip_sink_tokens": eff_attn_focus["skip_sink_tokens"],
                }
                explicit_enabled = False
                if "attention_focus" in body and body["attention_focus"] is not None:
                    af_raw = body["attention_focus"]
                    if isinstance(af_raw, dict):
                        explicit_enabled = ("enabled" in af_raw) and (af_raw["enabled"] is not None)
                        for k_af, v_af in af_raw.items():
                            if k_af == "spans":
                                continue
                            if v_af is None and k_af in ("gamma", "ref_len", "max_boost", "layers", "skip_sink_tokens"):
                                continue
                            merged_af[k_af] = v_af
                        if "system_prompt_boost" in af_raw:
                            if af_raw["system_prompt_boost"] is None:
                                merged_af["system_prompt_boost"] = 0.0
                                if not explicit_enabled:
                                    merged_af["enabled"] = False
                            elif not explicit_enabled:
                                merged_af["enabled"] = None
                        if "spans" in af_raw and af_raw["spans"] is not None:
                            eff_attn_spans = normalize_request_attn_focus_spans(
                                af_raw["spans"], engine.daemon.max_ctx_toks
                            )
                    else:
                        eff_attn_spans = normalize_request_attn_focus_spans(af_raw, engine.daemon.max_ctx_toks)
                if "system_prompt_boost" in body:
                    b_raw = body["system_prompt_boost"]
                    if b_raw is None:
                        merged_af["system_prompt_boost"] = 0.0
                        merged_af["enabled"] = False
                    else:
                        merged_af["system_prompt_boost"] = b_raw
                        if not explicit_enabled:
                            merged_af["enabled"] = None
                if "system_prompt_boost_gamma" in body and body["system_prompt_boost_gamma"] is not None:
                    merged_af["gamma"] = body["system_prompt_boost_gamma"]
                if "system_prompt_boost_max" in body and body["system_prompt_boost_max"] is not None:
                    merged_af["max_boost"] = body["system_prompt_boost_max"]
                if "system_prompt_boost_ref_len" in body and body["system_prompt_boost_ref_len"] is not None:
                    merged_af["ref_len"] = body["system_prompt_boost_ref_len"]
                if "system_prompt_boost_layers" in body and body["system_prompt_boost_layers"] is not None:
                    merged_af["layers"] = body["system_prompt_boost_layers"]
                eff_attn_focus = normalize_attn_focus_config(merged_af, n_fa_layers=af_n_fa)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

        eff_ban = eff_phrase_rules["ban"] if eff_phrase_rules["enabled"] else []
        eff_fields = eff_phrase_rules["fields"] if eff_phrase_rules["enabled"] else []

        try:
            g_kind, g_spec = _extract_grammar(body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        is_json_rf = (g_kind == "json_schema")
        parallel_tc = _parse_opt_bool(body, "parallel_tool_calls", True)
        if tools_active and tc_mode in ("required", "function") and not (g_kind and g_spec):
            try:
                g_kind = "lark"
                g_spec = build_tool_call_lark(
                    tools=tools,
                    tool_choice_mode=tc_mode,
                    forced_name=forced_tool_name,
                    parallel_tool_calls=parallel_tc,
                    enable_thinking=enable_thinking,
                    tool_call_start_id=engine.tool_call_start_id,
                    tool_call_end_id=engine.tool_call_end_id,
                    think_end_id=engine.think_end_id,
                    ban_phrases=eff_ban,
                    ban_fields=eff_fields,
                    strict_ban_bounds=explicit_phrase_rules,
                    xml_style=engine_xml_style,
                    fn_open_id=getattr(engine, "mcpm_fn_open_id", None),
                    fn_close_id=getattr(engine, "mcpm_fn_close_id", None),
                    param_open_id=getattr(engine, "mcpm_param_open_id", None),
                    param_close_id=getattr(engine, "mcpm_param_close_id", None),
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        elif tools_active and tc_mode == "auto" and not (g_kind and g_spec) and eff_ban:
            try:
                g_kind = "lark"
                g_spec = build_tool_call_lark(
                    tools=tools,
                    tool_choice_mode="auto",
                    parallel_tool_calls=parallel_tc,
                    enable_thinking=enable_thinking,
                    tool_call_start_id=engine.tool_call_start_id,
                    tool_call_end_id=engine.tool_call_end_id,
                    think_end_id=engine.think_end_id,
                    ban_phrases=eff_ban,
                    ban_fields=eff_fields,
                    apply_to_plain_text=eff_phrase_rules["apply_to_plain_text"],
                    strict_ban_bounds=explicit_phrase_rules,
                    xml_style=engine_xml_style,
                    fn_open_id=getattr(engine, "mcpm_fn_open_id", None),
                    fn_close_id=getattr(engine, "mcpm_fn_close_id", None),
                    param_open_id=getattr(engine, "mcpm_param_open_id", None),
                    param_close_id=getattr(engine, "mcpm_param_close_id", None),
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        elif g_kind == "json_schema" and g_spec and eff_ban:
            try:
                schema_obj = json.loads(g_spec)
                js_ban_lark = build_json_schema_ban_lark(
                    schema_obj, eff_ban, eff_fields, strict_ban_bounds=explicit_phrase_rules
                )
                if js_ban_lark is not None:
                    g_kind = "lark"
                    g_spec = js_ban_lark
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        elif not tools_active and not (g_kind and g_spec) and eff_ban and eff_phrase_rules["apply_to_plain_text"]:
            g_kind = "lark"
            g_spec = build_plain_ban_lark(
                eff_ban,
                enable_thinking=enable_thinking,
                think_end_id=engine.think_end_id,
            )

        vis_specials: Set[int] = set()
        if tools_active:
            if getattr(engine, "is_minicpm5", False):
                for sid in (
                    getattr(engine, "mcpm_fn_open_id", None),
                    getattr(engine, "mcpm_fn_close_id", None),
                    getattr(engine, "mcpm_param_open_id", None),
                    getattr(engine, "mcpm_param_close_id", None),
                ):
                    if sid is not None:
                        vis_specials.add(sid)
            else:
                if engine.tool_call_start_id is not None:
                    vis_specials.add(engine.tool_call_start_id)
                if engine.tool_call_end_id is not None:
                    vis_specials.add(engine.tool_call_end_id)
        if enable_thinking:
            if engine.think_start_id is not None:
                vis_specials.add(engine.think_start_id)
            if engine.think_end_id is not None:
                vis_specials.add(engine.think_end_id)

        stop_raw = body.get("stop")
        if stop_raw is None:
            stop_list: List[str] = []
        elif isinstance(stop_raw, str):
            stop_list = [stop_raw]
        elif isinstance(stop_raw, list) and all(isinstance(x, str) for x in stop_raw):
            stop_list = list(stop_raw)
        else:
            raise HTTPException(status_code=400, detail="Invalid parameter 'stop': expected string, array of strings, or null")

        # [P2-6] Bounded concurrency backpressure BEFORE spawning worker threads or copying LLMatcher!
        req_loop, req_sem = _get_req_sem()
        if queue_timeout <= 0.0:
            if req_sem.locked():
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "1"},
                    content={"error": {"type": "overloaded_error", "message": "Server request queue full; retry shortly"}},
                )
            await req_sem.acquire()
        else:
            try:
                await asyncio.wait_for(req_sem.acquire(), timeout=queue_timeout)
            except asyncio.TimeoutError:
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "1"},
                    content={"error": {"type": "overloaded_error", "message": "Server request queue full; retry shortly"}},
                )

        permit = _PermitGuard(req_sem, req_loop)
        sem_handed_off = False

        async def _await_with_permit_ownership(
            executor_fn: Callable[[], Any],
            cancel_ev: Optional[threading.Event] = None,
            *,
            release_on_normal: bool = False,
        ) -> Any:
            """Run executor_fn in the thread pool with race-free permit ownership:
            - Cancelled while still queued (before entering executor_fn) => skip execution & release immediately (0 leak!).
            - Cancelled while actively running => signal cancel_ev & hold permit until worker actually exits (0 premature release!).
            - Normal return => release immediately iff release_on_normal=True.
            """
            nonlocal sem_handed_off
            state_lock = threading.Lock()
            worker_started = False
            skip_worker = False

            def _guarded_worker() -> Any:
                nonlocal worker_started
                with state_lock:
                    if skip_worker:
                        return None
                    worker_started = True
                try:
                    return executor_fn()
                finally:
                    with state_lock:
                        still_deferred = sem_handed_off
                    if still_deferred:
                        permit.release_once()

            raw_fut = req_loop.run_in_executor(None, _guarded_worker)
            try:
                res = await asyncio.shield(raw_fut)
            except BaseException:
                if cancel_ev is not None:
                    cancel_ev.set()
                with state_lock:
                    if not worker_started:
                        skip_worker = True
                        must_release_now = True
                    else:
                        must_release_now = raw_fut.done()
                        if not must_release_now:
                            sem_handed_off = True
                if must_release_now:
                    raw_fut.cancel()
                    try:
                        if raw_fut.done() and not raw_fut.cancelled():
                            _ = raw_fut.exception()
                    except BaseException:
                        pass
                    permit.release_once()
                else:
                    def _on_worker_done(f: asyncio.Future) -> None:
                        try:
                            if not f.cancelled():
                                _ = f.exception()
                        except BaseException:
                            pass
                        permit.release_once()

                    raw_fut.add_done_callback(_on_worker_done)
                raise
            if release_on_normal:
                permit.release_once()
            return res

        try:
            # Tokenize prompt ONCE off the event loop, resolve Attention Focus spans (outside daemon.lock),
            # and validate token budget (matches 16-token KV/MTP headroom)
            def _prep_prompt_and_grammar() -> Tuple[
                List[int],
                int,
                int,
                Optional[llguidance.LLMatcher],
                Tuple[Optional[Tuple[List[Tuple[int, int, float]], int, int, float, float, float]], int],
            ]:
                p_ids, s_len, h_len = engine._encode_prompt_with_cuts(prompt_text, sys_end, hist_end)
                m_obj = engine.compile_grammar(g_kind, g_spec) if (g_kind and g_spec) else None
                res_af = engine._resolve_attn_focus(
                    prompt_text=prompt_text,
                    prompt_ids=p_ids,
                    sys_end_char=sys_end,
                    sys_prefix_len=s_len,
                    cfg=eff_attn_focus,
                    extra_spans=eff_attn_spans,
                )
                return p_ids, s_len, h_len, m_obj, res_af

            try:
                prompt_ids, sys_prefix_len, hist_prefix_len, precompiled_matcher, resolved_af = (
                    await _await_with_permit_ownership(_prep_prompt_and_grammar, release_on_normal=False)
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

            prompt_tok_len = len(prompt_ids)
            if prompt_tok_len + 16 > engine.daemon.max_ctx_toks:
                raise HTTPException(
                    status_code=400,
                    detail=f"Prompt length ({prompt_tok_len} tokens) exceeds server max_ctx ({engine.daemon.max_ctx_toks} - 16 headroom)",
                )

            max_toks_val = _parse_opt_int(body, "max_completion_tokens", None, alt_key="max_tokens")
            if max_toks_val is None or max_toks_val <= 0:
                if max_toks_val is not None and max_toks_val <= 0:
                    raise HTTPException(status_code=400, detail=f"Invalid parameter 'max_tokens': must be > 0, got {max_toks_val}")
                max_toks_val = 512
            use_mtp_val = _parse_opt_bool(body, "use_mtp", True)
            stream = _parse_opt_bool(body, "stream", False)

            temp_val = _parse_opt_float(body, "temperature", 0.0)
            top_p_val = _parse_opt_float(body, "top_p", 1.0)
            min_p_val = _parse_opt_float(body, "min_p", 0.0)
            top_k_val = _parse_opt_int(body, "top_k", 0) or 0
            rep_pen_val = _parse_opt_float(body, "repeat_penalty", 1.0, alt_key="repetition_penalty")
            freq_pen_val = _parse_opt_float(body, "frequency_penalty", 0.0)
            pres_pen_val = _parse_opt_float(body, "presence_penalty", 0.0)
            _max_f32 = 3.4e38
            _max_i32 = 0x7FFFFFFF
            if temp_val < 0.0 or temp_val > _max_f32:
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'temperature': must be in [0, {_max_f32}], got {temp_val}")
            if not (0.0 < top_p_val <= 1.0):
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'top_p': must be in (0, 1], got {top_p_val}")
            if not (0.0 <= min_p_val <= 1.0):
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'min_p': must be in [0, 1], got {min_p_val}")
            if top_k_val < 0 or top_k_val > _max_i32:
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'top_k': must be in [0, {_max_i32}], got {top_k_val}")
            if rep_pen_val <= 0.0 or rep_pen_val > _max_f32:
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'repeat_penalty': must be in (0, {_max_f32}], got {rep_pen_val}")
            if abs(freq_pen_val) > _max_f32:
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'frequency_penalty': magnitude exceeds float32 range, got {freq_pen_val}")
            if abs(pres_pen_val) > _max_f32:
                raise HTTPException(status_code=400, detail=f"Invalid parameter 'presence_penalty': magnitude exceeds float32 range, got {pres_pen_val}")

            # [P2-6] If rdna9070.exe exited, attempt rate-limited automatic respawn under daemon.lock
            # before failing with HTTP 503!
            if engine.daemon.proc.poll() is not None:
                def _try_recover_daemon() -> bool:
                    ensure_fn = getattr(engine.daemon, "ensure_alive_or_restart", None)
                    if not callable(ensure_fn):
                        return False
                    d_lock = getattr(engine.daemon, "lock", None)
                    if d_lock is not None:
                        with d_lock:
                            ok_r = bool(ensure_fn())
                            if ok_r:
                                engine._active_draft_tiles_sig = None
                            return ok_r
                    ok_r = bool(ensure_fn())
                    if ok_r:
                        engine._active_draft_tiles_sig = None
                    return ok_r

                recovered = await _await_with_permit_ownership(_try_recover_daemon, release_on_normal=False)
                if not recovered:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "daemon_error", "message": "Inference daemon exited"}},
                    )

            cache_class_raw = body.get("cache_class")
            if cache_class_raw is None:
                auxiliary_cache = False
            elif isinstance(cache_class_raw, str) and cache_class_raw in ("chat", "auxiliary"):
                auxiliary_cache = (cache_class_raw == "auxiliary")
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid parameter 'cache_class': expected 'chat', 'auxiliary', or null",
                )

            tool_param_modes = _build_tool_param_modes(tools) if tools_active else None
            allow_plain_outside_tc = bool(
                tools_active and tc_mode == "auto" and eff_phrase_rules["apply_to_plain_text"]
            )

            gen_kwargs = dict(
                prompt_text=prompt_text,
                sys_end_char=sys_end,
                max_tokens=max_toks_val,
                temperature=temp_val,
                top_p=top_p_val,
                min_p=min_p_val,
                top_k=top_k_val,
                rep_penalty=rep_pen_val,
                freq_penalty=freq_pen_val,
                pres_penalty=pres_pen_val,
                seed=_parse_opt_int(body, "seed", None),
                stop_strings=stop_list,
                grammar_kind=g_kind,
                grammar_spec=g_spec,
                use_mtp=use_mtp_val,
                visible_special_ids=vis_specials,
                defer_stop_until_think_end=(is_chat and enable_thinking),
                phrase_rules=eff_phrase_rules if eff_phrase_rules["enabled"] else None,
                tools_active=tools_active,
                enable_thinking=enable_thinking,
                prompt_ids=prompt_ids,
                sys_prefix_len=sys_prefix_len,
                hist_end_char=hist_end,
                hist_prefix_len=hist_prefix_len,
                precompiled_matcher=precompiled_matcher,
                tool_param_modes=tool_param_modes,
                allow_plain_outside_tool_call=allow_plain_outside_tc,
                root_json_mode=(not tools_active and is_json_rf),
                auxiliary_cache=auxiliary_cache,
                attn_focus_config=eff_attn_focus,
                attn_focus_spans=eff_attn_spans,
                resolved_attn_focus=resolved_af,
            )

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}" if is_chat else f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                sync_cancel_ev = threading.Event()

                def run_sync() -> Dict[str, Any]:
                    chunks: List[str] = []
                    done_ev: Dict[str, Any] = {}
                    for ev in engine.generate_stream(**gen_kwargs, cancel_ev=sync_cancel_ev):
                        if ev["type"] == "delta":
                            chunks.append(ev["text"])
                        else:
                            done_ev = ev
                    full_text = "".join(chunks)
                    finish_reason = done_ev.get("finish_reason", "stop")
                    if is_chat:
                        msg_obj: Dict[str, Any] = {"role": "assistant", "content": full_text}
                        answer_text = full_text
                        if enable_thinking:
                            reasoning_text, answer_text = split_thinking_text(full_text)
                            msg_obj["reasoning_content"] = reasoning_text
                            msg_obj["content"] = answer_text
                        if tools_active:
                            clean_content, parsed_calls = parse_tool_calls(answer_text, tools, xml_style=engine_xml_style)
                            if parsed_calls:
                                msg_obj["content"] = clean_content if clean_content else None
                                msg_obj["tool_calls"] = parsed_calls
                                finish_reason = "tool_calls"
                        return {
                            "id": req_id, "object": "chat.completion", "created": created, "model": engine.model_id,
                            "choices": [{
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": finish_reason,
                            }],
                            "usage": done_ev.get("usage", {}),
                            "timings": done_ev.get("timings", {}),
                        }
                    return {
                        "id": req_id, "object": "text_completion", "created": created, "model": engine.model_id,
                        "choices": [{"index": 0, "text": full_text, "finish_reason": finish_reason}],
                        "usage": done_ev.get("usage", {}),
                        "timings": done_ev.get("timings", {}),
                    }

                try:
                    res = await _await_with_permit_ownership(
                        run_sync, cancel_ev=sync_cancel_ev, release_on_normal=True
                    )
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=str(e))
                except GrammarMatcherError as e:
                    print(f"[RDNA-SERVER] ERROR: Grammar matcher failed ({type(e).__name__})", file=sys.stderr, flush=True)
                    return JSONResponse(
                        status_code=500,
                        content={"error": {"type": "grammar_error", "message": str(e)}},
                    )
                except (RuntimeError, OSError) as e:
                    print(f"[RDNA-SERVER] ERROR: Generation failed ({type(e).__name__})", file=sys.stderr, flush=True)
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "daemon_error", "message": "Inference daemon error"}},
                    )
                return JSONResponse(res)

            # Real-time Async SSE Streaming (producer thread pushes each token immediately into asyncio.Queue!)
            # Start the worker thread inside event_stream() AFTER ASGI response start succeeds, and transfer
            # permit release ownership to producer()'s finally: so disconnect before iteration never leaks
            # a permit and cancellation while blocked on daemon.lock holds the permit until worker exit!
            q: asyncio.Queue = asyncio.Queue()
            cancel_ev = threading.Event()
            worker_started = [False]

            def _safe_put(item: Any) -> None:
                try:
                    req_loop.call_soon_threadsafe(q.put_nowait, item)
                except RuntimeError:
                    pass

            def producer() -> None:
                try:
                    for ev in engine.generate_stream(**gen_kwargs, cancel_ev=cancel_ev):
                        _safe_put(ev)
                        if cancel_ev.is_set():
                            break
                except ValueError as exc:
                    _safe_put({"type": "error", "error": str(exc)})
                except GrammarMatcherError as exc:
                    print(f"[RDNA-SERVER] ERROR: Stream grammar matcher failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                    _safe_put({"type": "error", "error": str(exc)})
                except Exception as exc:
                    print(f"[RDNA-SERVER] ERROR: Stream producer failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                    _safe_put({"type": "error", "error": f"Inference daemon error ({type(exc).__name__})"})
                finally:
                    # Release BEFORE enqueueing sentinel None so FIFO call_soon_threadsafe guarantees
                    # permit is freed before client observes [DONE].
                    permit.release_once()
                    _safe_put(None)

            async def event_stream():
                think_splitter = ThinkStreamSplitter() if (is_chat and enable_thinking) else None
                router = ToolCallStreamRouter(tools, xml_style=engine_xml_style) if (is_chat and tools_active) else None

                def _make_chat_chunk(delta_obj: Dict[str, Any]) -> str:
                    obj = {
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": engine.model_id,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

                def _route_content(txt: str) -> List[str]:
                    out_frames: List[str] = []
                    if router is not None:
                        for kind, payload in router.feed(txt):
                            delta_obj = {"content": payload} if kind == "content" else {"tool_calls": [payload]}
                            out_frames.append(_make_chat_chunk(delta_obj))
                    elif txt:
                        out_frames.append(_make_chat_chunk({"content": txt}))
                    return out_frames

                try:
                    if is_chat:
                        yield _make_chat_chunk({"role": "assistant", "content": ""})
                    if cancel_ev.is_set():
                        return
                    worker_started[0] = True
                    try:
                        threading.Thread(target=producer, daemon=True).start()
                    except BaseException:
                        worker_started[0] = False
                        permit.release_once()
                        raise
                    while True:
                        ev = await q.get()
                        if ev is None:
                            break
                        if ev["type"] == "error":
                            yield f"data: {json.dumps({'error': {'message': ev['error']}}, ensure_ascii=False)}\n\n"
                            break
                        if ev["type"] == "delta":
                            if is_chat:
                                if think_splitter is not None:
                                    for tk, tv in think_splitter.feed(ev["text"]):
                                        if tk == "reasoning":
                                            yield _make_chat_chunk({"reasoning_content": tv})
                                        else:
                                            for frame in _route_content(tv):
                                                yield frame
                                else:
                                    for frame in _route_content(ev["text"]):
                                        yield frame
                            else:
                                obj = {
                                    "id": req_id, "object": "text_completion", "created": created, "model": engine.model_id,
                                    "choices": [{"index": 0, "text": ev["text"], "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
                        elif ev["type"] == "done":
                            finish_reason = ev.get("finish_reason", "stop")
                            if is_chat:
                                if think_splitter is not None:
                                    for tk, tv in think_splitter.finish():
                                        if tk == "reasoning":
                                            yield _make_chat_chunk({"reasoning_content": tv})
                                        else:
                                            for frame in _route_content(tv):
                                                yield frame
                                if router is not None:
                                    for kind, payload in router.finish():
                                        delta_obj = {"content": payload} if kind == "content" else {"tool_calls": [payload]}
                                        yield _make_chat_chunk(delta_obj)
                                    if router.has_tool_calls:
                                        finish_reason = "tool_calls"
                                obj = {
                                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": engine.model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                    "usage": ev.get("usage", {}),
                                    "timings": ev.get("timings", {}),
                                }
                            else:
                                obj = {
                                    "id": req_id, "object": "text_completion", "created": created, "model": engine.model_id,
                                    "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                                    "usage": ev.get("usage", {}),
                                    "timings": ev.get("timings", {}),
                                }
                            yield f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    cancel_ev.set()
                    if not worker_started[0]:
                        permit.release_once()

            sem_handed_off = True
            return _PermitStreamingResponse(
                event_stream(),
                permit=permit,
                cancel_ev=cancel_ev,
                worker_started=worker_started,
                media_type="text/event-stream",
            )
        finally:
            if not sem_handed_off:
                permit.release_once()

    async def _parse_json_body(req: Request) -> Dict[str, Any]:
        try:
            body = await req.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        return body

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request) -> Any:
        body = await _parse_json_body(req)
        return await _handle_generation(body, is_chat=True)

    @app.post("/v1/completions")
    async def completions(req: Request) -> Any:
        body = await _parse_json_body(req)
        return await _handle_generation(body, is_chat=False)

    @app.post("/v1/embeddings")
    async def create_embeddings(req: Request) -> Dict[str, Any]:
        if embed_engine is None:
            raise HTTPException(
                status_code=503,
                detail="CPU embedding engine is not enabled (start server with --embed-model <model.remb>)",
            )
        body = await _parse_json_body(req)
        req_model = body.get("model")
        if req_model is not None:
            if not isinstance(req_model, str) or not req_model.strip():
                raise HTTPException(status_code=400, detail="Invalid parameter 'model': expected non-empty string or null")
            if resolved_embed_id and req_model != resolved_embed_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown embedding model '{req_model}' (loaded: '{resolved_embed_id}')",
                )
        enc_fmt = body.get("encoding_format", "float")
        if enc_fmt not in (None, "float"):
            raise HTTPException(status_code=400, detail="Unsupported encoding_format: only 'float' is supported")
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and len(raw_input) > 0 and all(isinstance(x, str) for x in raw_input):
            texts = raw_input
        else:
            raise HTTPException(status_code=400, detail="Invalid parameter 'input': expected non-empty string or list of strings")
        if any(len(t) == 0 for t in texts):
            raise HTTPException(status_code=400, detail="Invalid parameter 'input': empty strings are not allowed")
        if len(texts) > 1024:
            raise HTTPException(status_code=400, detail="Invalid parameter 'input': maximum batch size is 1024")

        def _run_embed() -> Tuple[Optional[List[List[float]]], int]:
            out_vecs = embed_engine.embed_batch(texts)
            toks = 0
            try:
                toks = sum(len(embed_engine._encode_one(t)) for t in texts)
            except Exception:
                toks = 0
            return out_vecs, toks

        try:
            # Independent pure-CPU daemon: runs completely concurrently with GPU LLM generation!
            vecs, tok_count = await asyncio.to_thread(_run_embed)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"CPU embedding engine error ({type(e).__name__})")
        if vecs is None or len(vecs) != len(texts):
            raise HTTPException(status_code=503, detail="CPU embedding engine returned incomplete result")
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": vec}
                for i, vec in enumerate(vecs)
            ],
            "model": resolved_embed_id,
            "usage": {"prompt_tokens": tok_count, "total_tokens": tok_count},
        }

    @app.post("/v1/embeddings/prefixes")
    async def register_embedding_prefixes(req: Request) -> Dict[str, Any]:
        if embed_engine is None:
            raise HTTPException(status_code=503, detail="CPU embedding engine is not enabled")
        body = await _parse_json_body(req)
        prefixes = body.get("prefixes")
        if not isinstance(prefixes, list) or not all(isinstance(p, str) and p for p in prefixes):
            raise HTTPException(status_code=400, detail="Invalid parameter 'prefixes': expected list of non-empty strings")
        try:
            slots = await asyncio.to_thread(lambda: [embed_engine.register_prefix(p) for p in prefixes])
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"CPU embedding engine error ({type(e).__name__})")
        return {"registered": len(slots), "slots": slots}

    return app


def main() -> int:
    default_embed_exe = KIT_DIR.parents[1] / "Runtimes" / "rdna_hip" / "rdna_embed_cpu.exe"
    if not default_embed_exe.is_file():
        default_embed_exe = KIT_DIR / "cpu_embed_engine" / "rdna_embed_cpu.exe"

    ap = argparse.ArgumentParser(description="RDNA-QuantKit Resident OpenAI-Compatible Server")
    ap.add_argument("--model", required=True, help="Path to RDNA-quantized GGUF")
    ap.add_argument("--mtp", default="", help="Optional MTP sidecar GGUF (e.g., MTP-Q4I.gguf)")
    ap.add_argument("--dflash", default="", help="Optional native RDNA-DFLASH block-diffusion sidecar GGUF (mutually exclusive with --mtp)")
    ap.add_argument("--dflash-adaptive", type=int, default=1, choices=[0, 1], help="Enable confidence-gated adaptive verify K_eff for DFlash (default: 1)")
    ap.add_argument("--dflash-auto-k1", type=int, default=1, choices=[0, 1], help="Enable automatic Graphed K=1 circuit breaker when rolling tau < threshold (default: 1)")
    ap.add_argument("--dflash-conf", type=float, default=0.08, help="DFlash adaptive-K cumulative top-1 confidence threshold (default: 0.08)")
    ap.add_argument("--dflash-min-k", type=int, default=6, help="DFlash minimum adaptive verify length (default: 6)")
    ap.add_argument("--dflash-max-k", type=int, default=16, help="DFlash maximum verify length (default: 16)")
    ap.add_argument("--dflash-k1-thresh", type=float, default=1.50, help="Auto-K1 EMA tau threshold (default: 1.50)")
    ap.add_argument("--dflash-k1-burst", type=int, default=32, help="Auto-K1 Graphed K=1 burst length before re-probing DFlash (default: 32)")
    ap.add_argument("--exe", default=str(KIT_DIR / "rdna9070_engine" / "rdna9070.exe"))
    ap.add_argument("--kv", default="q8_0", choices=["q8_0", "rdna2_k4", "rdna2"])
    ap.add_argument(
        "--pp-mode",
        default="auto",
        choices=["auto", "i8-fused", "i8", "fp8-fused", "fp8", "fused", "fp8-lt", "hipblaslt", "fp16", "native"],
    )
    ap.add_argument("--mtp-k", type=int, default=3, choices=[2, 3], help="MTP speculative batch K (default: 3)")
    ap.add_argument("--fr-spec", type=int, default=1, choices=[0, 1], help="Enable 65K FR-Spec subset draft lm_head (default: 1)")
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--device", default="auto", help="GPU device index (0..N) or 'auto' (prefers discrete RDNA GPU over iGPU)")
    ap.add_argument("--strict-device", action="store_true", help="Disable automatic promotion from --device 0 iGPU to discrete GPU")
    ap.add_argument("--cpu-embd", action="store_true", help="Keep LLM input token_embd.weight in zero-copy pinned Host RAM (saves 546-985 MiB GPU VRAM, 0 bit diff)")
    ap.add_argument("--moe-cpu-experts", default="0", help="MoE routed experts offloaded to Host RAM & computed concurrently on CPU (0..N, 0%%..100%%, or auto)")
    ap.add_argument("--moe-cpu-threads", type=int, default=0, help="CPU worker threads for hybrid concurrent MoE execution (default: 0 = auto physical cores)")
    ap.add_argument("--moe-cache", type=int, default=1, choices=[0, 1], help="Enable dynamic GPU hot-expert 2-Hit LFU-LRU cache + Prefill warmup when splitting MoE experts (default: 1)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model-id", default="", help="Model ID exposed in /v1/models (default: filename stem)")
    ap.add_argument("--vocab-gguf", default="", help="Optional fallback GGUF for tokenizer metadata (not needed for RDNA-GGUF v3 models)")
    ap.add_argument("--phrase-rules", default="", help="Optional hot-reloaded JSON file for custom decoding-time phrase ban & TTS tag replacement rules")
    ap.add_argument("--system-prompt-boost", type=float, default=0.0, help="Universal System Prompt PASTA read-time attention logit boost in natural-log units (default: 0.0 = OFF; try 0.5-1.2)")
    ap.add_argument("--system-prompt-boost-gamma", type=float, default=0.0, help="Optional length-dilution compensation slope gamma*ln(L/L0) for System Prompt boost (default: 0.0)")
    ap.add_argument("--system-prompt-boost-ref-len", type=float, default=1024.0, help="Reference sequence length L0 for length-dilution compensation (default: 1024)")
    ap.add_argument("--system-prompt-boost-max", type=float, default=2.5, help="Hard upper clamp for effective System Prompt logit boost (default: 2.5)")
    ap.add_argument("--system-prompt-boost-layers", default="mid-late", help="FA layers for System Prompt boost: mid-late (default), all, late, mid, none, or comma-separated indices")
    ap.add_argument("--rocm-bin", action="append", default=[], help="Optional ROCm DLL directory (repeatable or PATH-separated; also reads RDNA_ROCM_BIN)")
    ap.add_argument("--embed-model", default="", help="Optional pure-CPU .remb embedding model for independent /v1/embeddings (0 MiB GPU VRAM)")
    ap.add_argument("--embed-exe", default=str(default_embed_exe), help="Path to rdna_embed_cpu.exe")
    ap.add_argument("--embed-tokenizer", default="", help="Optional tokenizer.data / tokenizer.json path for --embed-model")
    ap.add_argument("--embed-threads", type=int, default=6, help="CPU threads for independent embedding daemon (default: 6; reserves 2 cores for GPU HIP polling)")
    ap.add_argument("--embed-model-id", default="", help="Embedding model ID exposed in /v1/models (default: .remb stem)")
    ap.add_argument("--max-queued-requests", type=int, default=16, help="Bounded concurrent/queued generation request limit before returning HTTP 503 + Retry-After (default: 16)")
    ap.add_argument("--queue-timeout", type=float, default=30.0, help="Seconds to wait for a request queue slot before returning HTTP 503 (default: 30.0)")
    ap.add_argument("--burst-steps", type=int, default=4, help="Max unconstrained decode/MTP3 steps batched per RPC round-trip (default: 4; 0 disables)")
    args = ap.parse_args()

    model_path = Path(args.model)
    mtp_path = Path(args.mtp) if args.mtp else None
    dflash_path = Path(args.dflash) if args.dflash else None
    if mtp_path is not None and dflash_path is not None:
        print("[RDNA-SERVER] ERROR: --mtp and --dflash are mutually exclusive; specify only one.", file=sys.stderr, flush=True)
        return 2
    exe_path = Path(args.exe)
    model_id = args.model_id or model_path.stem
    vocab_fb = Path(args.vocab_gguf) if args.vocab_gguf and os.path.exists(args.vocab_gguf) else None
    phrase_rules_path = Path(args.phrase_rules) if args.phrase_rules else None

    print(
        f"[RDNA-SERVER] Starting daemon: {exe_path.name} | model={model_path.name} | device={args.device} | cpu_embd={args.cpu_embd} | "
        f"moe_cpu={args.moe_cpu_experts}(th={args.moe_cpu_threads}, cache={args.moe_cache}) | "
        f"mtp={mtp_path.name if mtp_path else 'auto/OFF'} (K={args.mtp_k}, fr_spec={args.fr_spec}) | "
        f"dflash={dflash_path.name if dflash_path else 'OFF'} (adp={args.dflash_adaptive}, auto_k1={args.dflash_auto_k1}) | "
        f"kv={args.kv} | pp={args.pp_mode} | phrase_rules={phrase_rules_path.name if phrase_rules_path else 'OFF'} | "
        f"cpu_embed={Path(args.embed_model).name if args.embed_model else 'OFF'}",
        file=sys.stderr, flush=True,
    )
    try:
        device_spec = _normalize_device_arg(args.device)
        startup_attn_focus_raw = {
            "enabled": float(args.system_prompt_boost) > 0.0,
            "system_prompt_boost": float(args.system_prompt_boost),
            "gamma": float(args.system_prompt_boost_gamma),
            "ref_len": float(args.system_prompt_boost_ref_len),
            "max_boost": float(args.system_prompt_boost_max),
            "layers": str(args.system_prompt_boost_layers),
        }
        # Pre-validate scalar bounds/cap conflicts before spawning GPU daemon (re-validated against actual n_fa_layers below).
        normalize_attn_focus_config({**startup_attn_focus_raw, "layers": "mid-late"}, n_fa_layers=64)
    except ValueError as exc:
        print(f"[RDNA-SERVER] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    daemon = RDNADaemonClient(
        exe_path=exe_path, model_path=model_path, mtp_path=mtp_path,
        kv_mode=args.kv, pp_mode=args.pp_mode, max_ctx=args.max_ctx, device=device_spec,
        strict_device=bool(args.strict_device), mtp_k=args.mtp_k,
        use_fr_spec=bool(args.fr_spec), rocm_bin_dirs=args.rocm_bin, cpu_embd=bool(args.cpu_embd),
        dflash_path=dflash_path,
        dflash_adaptive=bool(args.dflash_adaptive),
        dflash_auto_k1=bool(args.dflash_auto_k1),
        dflash_conf_thresh=float(args.dflash_conf),
        dflash_min_k=int(args.dflash_min_k),
        dflash_max_k=int(args.dflash_max_k),
        dflash_k1_thresh=float(args.dflash_k1_thresh),
        dflash_k1_burst=int(args.dflash_k1_burst),
        moe_cpu_experts=str(args.moe_cpu_experts),
        moe_cpu_threads=int(args.moe_cpu_threads),
        moe_dynamic_cache=bool(args.moe_cache),
        burst_steps=int(args.burst_steps),
    )
    embed_engine = None
    try:
        if args.embed_model:
            for cand_dir in (KIT_DIR, KIT_DIR / "cpu_embed_engine"):
                if (cand_dir / "cpu_embed_engine.py").is_file() and str(cand_dir) not in sys.path:
                    sys.path.insert(0, str(cand_dir))
                    break
            import cpu_embed_engine as _ce_mod
            CpuEmbeddingEngine = _ce_mod.CpuEmbeddingEngine
            embed_remb = Path(args.embed_model)
            _read_manifest = getattr(_ce_mod, "read_manifest", None)
            _ce_kwargs: Dict[str, Any] = {
                "remb_path": embed_remb,
                "tokenizer_path": args.embed_tokenizer,
                "exe_path": Path(args.embed_exe),
                "threads": args.embed_threads,
            }
            if callable(_read_manifest):
                _ce_kwargs["manifest"] = _read_manifest(embed_remb)
            embed_engine = CpuEmbeddingEngine(**_ce_kwargs)
            einfo = embed_engine.info()
            print(
                f"[RDNA-SERVER] Independent CPU Embedding ready: {Path(args.embed_model).name} | "
                f"d={einfo['d_model']} isa={einfo['isa']} threads={einfo['threads']} prefixes={einfo['prefix_slots']}",
                file=sys.stderr, flush=True,
            )
        try:
            startup_attn_focus = normalize_attn_focus_config(
                startup_attn_focus_raw,
                n_fa_layers=max(1, int(getattr(daemon, "n_fa_layers", 8))),
            )
        except ValueError as exc:
            print(f"[RDNA-SERVER] ERROR: {exc}", file=sys.stderr, flush=True)
            return 2
        engine = RDNAInferenceEngine(
            daemon, model_path, model_id=model_id, vocab_fallback=vocab_fb,
            phrase_rules_path=phrase_rules_path, attn_focus_config=startup_attn_focus,
        )
        app = create_app(
            engine,
            embed_engine=embed_engine,
            embed_model_id=args.embed_model_id,
            max_queued_requests=int(args.max_queued_requests),
            queue_timeout_sec=float(args.queue_timeout),
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if embed_engine is not None:
            embed_engine.close()
        daemon.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
