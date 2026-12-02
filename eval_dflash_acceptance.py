#!/usr/bin/env python3
"""
Standalone Zero-Transformers DFlash Block-Diffusion Acceptance Evaluator
========================================================================
Bit-exact standalone PyTorch evaluator matching official `z-lab/dflash` forward math
and `Qwen3.5` hybrid GDN + Full-Attention target architecture (e.g. Ornith-1.5-9B),
with ZERO HuggingFace `transformers` or `tokenizers` dependencies.

Capabilities:
  1. Loads HF BF16 DFlash draft (`--draft-dir`) OR packed RDNA-DFLASH GGUF v3 sidecar
     (`--draft-gguf`), plus optional on-the-fly RDNA quantization simulation (`--quant-draft`).
  2. Exact `z-lab/dflash` draft math:
       - `fc` + `hidden_norm` context projection
       - Per-layer `q_norm`/`k_norm`, full NeoX RoPE, KV context injection
       - Exact per-layer attention mask (`sliding_attention` = causal + sliding_window;
         `full_attention` = bidirectional across full draft block + context)
       - Incremental draft KV cache with post-block `crop(start)`
  3. Exact `Qwen3.5` hybrid GDN + Full-Attention target with:
       - `norm_plus1` (`1 + w`) for RMSNorms & `q_norm`/`k_norm`, plain `w` for GDN `ssm_norm`
       - Grouped GDN heads (`gdn_v_h // gdn_k_h` repeat_interleave), partial NeoX RoPE,
         gated Full-Attention (`attn_output_gate=true`)
       - 0-ULP bit-exact GDN + FA rollback on partial block acceptance (`1 <= produced <= block_size`)
       - Three memory modes (`--target-dtype bf16|int8|stream-bf16|fp32`) so 9B models fit
         cleanly on 16 GB GPUs (`int8` ~10.5 GB total VRAM; `stream-bf16` <6 GB VRAM exact BF16).
  4. Built-in pure-CPU `--self-test` verifying KV-crop parity, bidirectional vs causal mask,
     RDNA-DFLASH GGUF round-trip dequant parity, and 100% lossless greedy speculative equivalence.

Usage:
  # Pure-CPU verification (zero GPU, <3s):
  python eval_dflash_acceptance.py --self-test

  # Real acceptance-length benchmark (BF16 or RDNA-Q4A GGUF draft):
  python eval_dflash_acceptance.py \
      --target-dir <hf_qwen35_dir> \
      --draft-dir <hf_dflash_dir> \
      --tokenizer-gguf <qwen35_tokenizer.gguf> \
      --device cuda --target-dtype int8 --max-new-tokens 128 --verify-lossless
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import pack_rdna_gguf as prg
import rdna_fast_quant as rfq
from smoke_chat_27b import Qwen35GGUFTokenizer

# Default benchmark prompts covering chat (zh-TW), structured JSON tool-calling, and Python code
DEFAULT_PROMPTS: List[Tuple[str, str]] = [
    (
        "zh_tw_chat",
        "<|im_start|>system\n你是親切且精簡的繁體中文助手。<|im_end|>\n"
        "<|im_start|>user\n請用條列方式說明為什麼投機解碼（Speculative Decoding）能加速大型語言模型，而且不改變輸出分佈？<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n",
    ),
    (
        "json_tool",
        "<|im_start|>system\nYou are a precise assistant. Reply ONLY with a valid JSON object matching "
        '{"action": string, "city": string, "days": integer, "units": "celsius"|"fahrenheit", "notes": string}.<|im_end|>\n'
        "<|im_start|>user\nCheck the 5-day weather forecast for Taipei in metric units and note whether to bring an umbrella.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n",
    ),
    (
        "python_code",
        "<|im_start|>system\nYou are an expert Python systems engineer. Output clean, idiomatic Python.<|im_end|>\n"
        "<|im_start|>user\nWrite a thread-safe LRU cache class in Python using collections.OrderedDict with O(1) get, put, and stats() methods.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n",
    ),
]


# =============================================================================
# Core Math Utilities (Exact Qwen3 / Qwen3.5 / DFlash)
# =============================================================================

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * weight.float()).to(orig_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_rope_cos_sin(
    position_ids: torch.Tensor,
    rope_dim: int,
    rope_theta: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NeoX half-split RoPE cos/sin for position_ids [B, L] -> [B, L, rope_dim]."""
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rope_dim, 2, device=position_ids.device, dtype=torch.float32) / float(rope_dim))
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq[None, None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_full_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Matches `z-lab/dflash` `apply_rotary_pos_emb`: q [B, Hq, q_len, D], k [B, Hk, k_len, D]."""
    c = cos.unsqueeze(1)  # [B, 1, k_len, D]
    s = sin.unsqueeze(1)
    q_len = q.shape[-2]
    q_embed = (q * c[..., -q_len:, :]) + (rotate_half(q) * s[..., -q_len:, :])
    k_embed = (k * c) + (rotate_half(k) * s)
    return q_embed, k_embed


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    """Apply NeoX RoPE to first `rope_dim` channels of x [B, H, L, D]."""
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    y_rot = (x_rot * c) + (rotate_half(x_rot) * s)
    return torch.cat((y_rot, x_pass), dim=-1)


def dflash_attention_mask(
    q_len: int,
    k_len: int,
    *,
    is_causal: bool,
    sliding_window: Optional[int],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Exact match to `z-lab/dflash/dflash/model.py:_attention_mask`."""
    if not is_causal and (sliding_window is None or sliding_window <= 0):
        return None
    q_pos = (k_len - q_len) + torch.arange(q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    visible = torch.ones((q_len, k_len), dtype=torch.bool, device=device)
    if is_causal:
        visible &= k_pos <= q_pos
    if sliding_window is not None and sliding_window > 0:
        visible &= (q_pos - k_pos) < sliding_window
        if not is_causal:
            visible &= (k_pos - q_pos) < sliding_window
    return visible[None, None]  # [1, 1, q_len, k_len]


# =============================================================================
# Optional Per-Row INT8 & Packed RDNA-DFLASH GGUF Dequantization Helpers
# =============================================================================

class LinearWeight:
    """Lightweight linear projection supporting fp32/bf16, per-row INT8, or CPU-streamed BF16."""

    def __init__(
        self,
        weight: torch.Tensor,
        mode: str = "bf16",
        compute_device: torch.device = torch.device("cpu"),
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.mode = mode
        self.compute_device = compute_device
        self.compute_dtype = compute_dtype
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])

        if mode == "int8":
            wf = weight.float()
            scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
            self.q_weight: Optional[torch.Tensor] = q.to(device=compute_device, non_blocking=False)
            self.scale: Optional[torch.Tensor] = scale.squeeze(-1).to(device=compute_device, dtype=compute_dtype)
            self.dense: Optional[torch.Tensor] = None
        elif mode == "stream-bf16":
            self.q_weight = None
            self.scale = None
            t_cpu = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if compute_device.type == "cuda":
                try:
                    t_cpu = t_cpu.pin_memory()
                except Exception:
                    pass
            self.dense = t_cpu
        else:
            self.q_weight = None
            self.scale = None
            self.dense = weight.detach().to(device=compute_device, dtype=compute_dtype).contiguous()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "int8":
            assert self.q_weight is not None and self.scale is not None
            w = self.q_weight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype).unsqueeze(-1)
            return F.linear(x, w)
        assert self.dense is not None
        if self.mode == "stream-bf16":
            w = self.dense.to(device=x.device, dtype=x.dtype, non_blocking=True)
            return F.linear(x, w)
        return F.linear(x, self.dense.to(dtype=x.dtype))


def _unpack_u8_pair_words(words: np.ndarray) -> np.ndarray:
    """Inverse of `pack_rdna_gguf._pack_u8_pair_words`: (M, n256, 2) u32 -> (M*n256*8,) u8."""
    w = words.astype(np.uint32)
    b = np.stack([w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, (w >> 24) & 0xFF], axis=-1)
    return b.astype(np.uint8).reshape(-1)


def _unpack_rdna_gguf_tensor_f32(
    ttype: int,
    raw_bytes: bytes,
    shape_mk: Tuple[int, int],
    t_scale: float,
    hadamard_block: int,
    signs_map: Dict[int, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Exact bit-level unpacker matching `pack_rdna_gguf.py` for RDNA-DFLASH GGUF v3 tensors."""
    M, K = shape_mk
    if ttype == prg.GGML_TYPE_F32:
        arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
        return torch.from_numpy(arr).reshape(M, K).to(device=device, dtype=torch.float32)

    n256 = K // 256
    lut = torch.from_numpy(prg.E4M4_LUT_F32).to(device=device, dtype=torch.float32)
    u32 = np.frombuffer(raw_bytes, dtype=np.uint32)

    if ttype == prg.RDNA_TYPE_Q4A:
        blk = u32.reshape(M, n256, 36)
        p = blk[..., :32].reshape(M, n256, 4, 8)
        q = np.zeros((M, n256, 4, 8, 2, 4), dtype=np.uint8)
        for qidx in range(2):
            for l4 in range(4):
                q[..., qidx, l4] = (p >> (l4 * 8 + qidx * 4)) & 0xF
        qi = torch.from_numpy(q.reshape(M, K)).to(device=device, dtype=torch.float32)
        sc_u8 = _unpack_u8_pair_words(blk[..., 32:34])
        zp_u8 = _unpack_u8_pair_words(blk[..., 34:36])
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        zp = torch.from_numpy(zp_u8).to(device=device, dtype=torch.float32) / 8.0
        w_rot = ((qi.reshape(-1, 32) - zp[:, None]) * dq[:, None]).reshape(M, K)

    elif ttype == prg.RDNA_TYPE_Q6I:
        blk = u32.reshape(M, n256, 50)
        cw = blk[..., :48].reshape(M, n256, 8, 6)
        lo = cw[..., :4]
        hi = cw[..., 4:6]
        lo4 = np.zeros((M, n256, 8, 4, 2, 4), dtype=np.uint8)
        for qidx in range(2):
            for l4 in range(4):
                lo4[..., qidx, l4] = (lo >> (l4 * 8 + qidx * 4)) & 0xF
        hi2 = np.zeros((M, n256, 8, 2, 4, 4), dtype=np.uint8)
        for qidx in range(4):
            for l4 in range(4):
                hi2[..., qidx, l4] = (hi >> (l4 * 8 + qidx * 2)) & 0x3
        u = lo4.reshape(M, n256, 8, 8, 4) | (hi2.reshape(M, n256, 8, 8, 4) << 4)
        qi = torch.from_numpy(u.reshape(M, K)).to(device=device, dtype=torch.float32) - 32.0
        sc_u8 = _unpack_u8_pair_words(blk[..., 48:50])
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        w_rot = (qi.reshape(-1, 32) * dq[:, None]).reshape(M, K)

    elif ttype == prg.RDNA_TYPE_Q4I:
        blk = u32.reshape(M, n256, 33)
        p = blk[..., :32].reshape(M, n256, 4, 8)
        q = np.zeros((M, n256, 4, 8, 2, 4), dtype=np.uint8)
        for qidx in range(2):
            for l4 in range(4):
                q[..., qidx, l4] = (p >> (l4 * 8 + qidx * 4)) & 0xF
        qi = torch.from_numpy(q.reshape(M, K)).to(device=device, dtype=torch.float32) - 8.0
        sc_w = blk[..., 32]
        sc_u8 = np.stack([sc_w & 0xFF, (sc_w >> 8) & 0xFF, (sc_w >> 16) & 0xFF, (sc_w >> 24) & 0xFF], axis=-1).astype(np.uint8).reshape(-1)
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        w_rot = (qi.reshape(-1, 64) * dq[:, None]).reshape(M, K)

    elif ttype == prg.RDNA_TYPE_Q5A:
        blk = u32.reshape(M, n256, 44)
        cw = blk[..., :40].reshape(M, n256, 8, 5)
        lo = cw[..., :4]
        hi = cw[..., 4]
        lo4 = np.zeros((M, n256, 8, 4, 2, 4), dtype=np.uint8)
        for qidx in range(2):
            for l4 in range(4):
                lo4[..., qidx, l4] = (lo >> (l4 * 8 + qidx * 4)) & 0xF
        hi1 = np.zeros((M, n256, 8, 8, 4), dtype=np.uint8)
        for q8 in range(8):
            for l4 in range(4):
                hi1[..., q8, l4] = (hi >> (l4 * 8 + q8)) & 0x1
        u = lo4.reshape(M, n256, 8, 8, 4) | (hi1 << 4)
        qi = torch.from_numpy(u.reshape(M, K)).to(device=device, dtype=torch.float32)
        sc_u8 = _unpack_u8_pair_words(blk[..., 40:42])
        zp_u8 = _unpack_u8_pair_words(blk[..., 42:44])
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        zp = torch.from_numpy(zp_u8).to(device=device, dtype=torch.float32) / 4.0
        w_rot = ((qi.reshape(-1, 32) - zp[:, None]) * dq[:, None]).reshape(M, K)

    elif ttype == prg.RDNA_TYPE_Q8I:
        blk = u32.reshape(M, n256, 65)
        qi = torch.from_numpy(np.ascontiguousarray(blk[..., :64]).view(np.int8).copy()).to(device=device, dtype=torch.float32)
        sc_w = blk[..., 64]
        sc_u8 = np.stack([sc_w & 0xFF, (sc_w >> 8) & 0xFF, (sc_w >> 16) & 0xFF, (sc_w >> 24) & 0xFF], axis=-1).astype(np.uint8).reshape(-1)
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        w_rot = (qi.reshape(-1, 64) * dq[:, None]).reshape(M, K)

    elif ttype == prg.RDNA_TYPE_Q3A:
        blk = u32.reshape(M, n256, 28)
        abc = torch.from_numpy(blk[..., :24].reshape(M, K // 32, 3).astype(np.int64)).to(device=device)
        A, B, C = abc[..., 0], abc[..., 1], abc[..., 2]
        s_all = torch.stack(
            [
                A & 0x07070707,
                (A >> 3) & 0x07070707,
                B & 0x07070707,
                (B >> 3) & 0x07070707,
                C & 0x07070707,
                (C >> 3) & 0x07070707,
                ((A >> 6) & 0x03030303) | (((B >> 6) & 0x01010101) << 2),
                ((B >> 7) & 0x01010101) | (((C >> 6) & 0x03030303) << 1),
            ],
            dim=-1,
        )
        q_bytes = torch.stack(
            [(s_all >> 0) & 0x7, (s_all >> 8) & 0x7, (s_all >> 16) & 0x7, (s_all >> 24) & 0x7],
            dim=-1,
        )
        qi = q_bytes.reshape(M, K).float()
        sc_u8 = _unpack_u8_pair_words(blk[..., 24:26])
        zp_u8 = _unpack_u8_pair_words(blk[..., 26:28])
        dq = lut[torch.from_numpy(sc_u8).to(device=device, dtype=torch.long)] * float(t_scale)
        zp = torch.from_numpy(zp_u8).to(device=device, dtype=torch.float32) / 16.0
        w_rot = ((qi.reshape(-1, 32) - zp[:, None]) * dq[:, None]).reshape(M, K)

    else:
        raise ValueError(f"Unsupported GGUF tensor type {ttype} in RDNA-DFLASH sidecar")

    if hadamard_block > 0:
        return rfq.fwht_block(w_rot, hadamard_block) * signs_map[K][None, :]
    return w_rot


# =============================================================================
# Standalone DFlash Draft Model (Exact z-lab/dflash)
# =============================================================================

@dataclass
class DFlashLayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    is_causal: bool
    sliding_window: Optional[int]


class DraftKVCache:
    """Minimal incremental KV cache supporting exact `crop(length)` matching `z-lab/dflash`."""

    def __init__(self, n_layers: int) -> None:
        self.k: List[Optional[torch.Tensor]] = [None] * n_layers
        self.v: List[Optional[torch.Tensor]] = [None] * n_layers

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k_new
            self.v[layer_idx] = v_new
        else:
            self.k[layer_idx] = torch.cat((self.k[layer_idx], k_new), dim=-2)
            self.v[layer_idx] = torch.cat((self.v[layer_idx], v_new), dim=-2)
        return self.k[layer_idx], self.v[layer_idx]  # type: ignore[return-value]

    def seq_len(self) -> int:
        if not self.k or self.k[0] is None:
            return 0
        return int(self.k[0].shape[-2])

    def crop(self, length: int) -> None:
        for i in range(len(self.k)):
            if self.k[i] is not None:
                self.k[i] = self.k[i][..., :length, :]
                self.v[i] = self.v[i][..., :length, :]


class StandaloneDFlashDraft:
    def __init__(
        self,
        cfg: Dict[str, Any],
        fc: torch.Tensor,
        hidden_norm: torch.Tensor,
        norm: torch.Tensor,
        layers: List[DFlashLayerWeights],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.n_layer = int(cfg["n_layer"])
        self.hidden_size = int(cfg["hidden_size"])
        self.n_head = int(cfg["n_head"])
        self.n_kv = int(cfg["n_kv"])
        self.head_dim = int(cfg["head_dim"])
        self.n_rep = self.n_head // self.n_kv
        self.block_size = int(cfg["block_size"])
        self.mask_token_id = int(cfg["mask_token_id"])
        self.target_layer_ids = [int(x) for x in cfg["target_layer_ids"]]
        self.rope_theta = float(cfg["rope_theta"])
        self.rms_eps = float(cfg["rms_eps"])
        self.input_embedding_scale = float(cfg.get("input_embedding_scale", 1.0))
        self.output_multiplier = float(cfg.get("output_multiplier", 1.0))
        self.final_logit_softcapping = cfg.get("final_logit_softcapping")
        self.device = device
        self.dtype = dtype

        self.fc = fc.to(device=device, dtype=dtype)
        self.hidden_norm = hidden_norm.to(device=device, dtype=torch.float32)
        self.norm = norm.to(device=device, dtype=torch.float32)
        self.layers = layers

    @classmethod
    def from_hf_dir(
        cls,
        draft_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        quant_fmt: str = "none",
        fc_fmt: Optional[str] = None,
    ) -> "StandaloneDFlashDraft":
        from pack_dflash_rdna import _parse_dflash_config

        raw_cfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
        meta = _parse_dflash_config(raw_cfg)
        dc = raw_cfg.get("dflash_config") or {}
        meta["input_embedding_scale"] = float(dc.get("input_embedding_scale", raw_cfg.get("input_embedding_scale", 1.0)))
        meta["output_multiplier"] = float(dc.get("output_multiplier", raw_cfg.get("output_multiplier", 1.0)))
        meta["final_logit_softcapping"] = dc.get("final_logit_softcapping", raw_cfg.get("final_logit_softcapping"))
        explicit_is_causal = raw_cfg.get("is_causal", None)

        reader = rfq.SafetensorsDirReader(draft_dir)
        try:
            use_quant = quant_fmt.lower() not in ("", "none", "bf16", "fp32", "fp16")
            fc_fmt_eff = fc_fmt or quant_fmt
            signs_t: Dict[int, torch.Tensor] = {}
            codebooks: Dict[str, torch.Tensor] = {}
            if use_quant:
                from bench_quant_ablation import dequantize_codes_f32
                fc_in_dim = len(meta["target_layer_ids"]) * meta["hidden_size"]
                widths = sorted({meta["hidden_size"], meta["intermediate_size"], fc_in_dim})
                signs_np = rfq.make_signs(widths, seed=20261128)
                signs_t = {w: torch.from_numpy(v).to(device=device, dtype=torch.float32) for w, v in signs_np.items()}
                codebooks = rfq.fit_gaussian_codebooks(seed=20261128, device=device)

            def load_lin(name: str) -> torch.Tensor:
                t = reader.load_tensor(name).to(device=device, dtype=torch.float32)
                if use_quant and t.ndim == 2 and t.shape[1] % 512 == 0 and t.shape[0] >= 256:
                    M, K = int(t.shape[0]), int(t.shape[1])
                    qfmt = fc_fmt_eff if name == "fc.weight" else quant_fmt
                    t_in = rfq.fwht_block(t * signs_t[K][None, :], 512)
                    codes, sc_u8, zp_u8, t_sc, _rmse = rfq.quantize_group64_df(t_in, qfmt, codebooks, n_iters=2, joint_search=True)
                    w_rot = dequantize_codes_f32(qfmt, codes, sc_u8, zp_u8, t_sc, codebooks, (M, K), device)
                    t = rfq.fwht_block(w_rot, 512) * signs_t[K][None, :]
                return t.to(dtype=dtype).contiguous()

            def load_norm(name: str) -> torch.Tensor:
                return reader.load_tensor(name).to(device=device, dtype=torch.float32).contiguous()

            fc = load_lin("fc.weight")
            hidden_norm = load_norm("hidden_norm.weight")
            norm = load_norm("norm.weight")

            layers: List[DFlashLayerWeights] = []
            for i in range(meta["n_layer"]):
                ltype = meta["layer_types"][i]
                is_causal = (ltype == "sliding_attention") if explicit_is_causal is None else bool(explicit_is_causal)
                sw = meta["sliding_window"] if (ltype == "sliding_attention" and meta["sliding_window"] > 0) else None
                p = f"layers.{i}."
                layers.append(
                    DFlashLayerWeights(
                        input_layernorm=load_norm(p + "input_layernorm.weight"),
                        post_attention_layernorm=load_norm(p + "post_attention_layernorm.weight"),
                        q_norm=load_norm(p + "self_attn.q_norm.weight"),
                        k_norm=load_norm(p + "self_attn.k_norm.weight"),
                        q_proj=load_lin(p + "self_attn.q_proj.weight"),
                        k_proj=load_lin(p + "self_attn.k_proj.weight"),
                        v_proj=load_lin(p + "self_attn.v_proj.weight"),
                        o_proj=load_lin(p + "self_attn.o_proj.weight"),
                        gate_proj=load_lin(p + "mlp.gate_proj.weight"),
                        up_proj=load_lin(p + "mlp.up_proj.weight"),
                        down_proj=load_lin(p + "mlp.down_proj.weight"),
                        is_causal=is_causal,
                        sliding_window=sw,
                    )
                )
        finally:
            reader.close()

        return cls(meta, fc, hidden_norm, norm, layers, device=device, dtype=dtype)

    @classmethod
    def from_rdna_gguf(
        cls,
        gguf_path: Path,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "StandaloneDFlashDraft":
        """Load and dequantize an actual packed `RDNA-DFLASH` GGUF v3 sidecar produced by `pack_dflash_rdna.py`."""
        sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmt_map = {4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q"}
        kvs: Dict[str, Any] = {}
        t_infos: Dict[str, Tuple[Tuple[int, ...], int, int]] = {}

        with gguf_path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Bad GGUF magic in {gguf_path}")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if ver != 3:
                raise ValueError(f"Expected GGUF v3, got {ver}")
            for _ in range(n_kv):
                kl = struct.unpack("<Q", f.read(8))[0]
                k = f.read(kl).decode("utf-8")
                vt = struct.unpack("<I", f.read(4))[0]
                if vt == 8:
                    sl = struct.unpack("<Q", f.read(8))[0]
                    kvs[k] = f.read(sl).decode("utf-8")
                elif vt == 9:
                    at, al = struct.unpack("<IQ", f.read(12))
                    if at == 8:
                        arr = []
                        for _ in range(al):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            arr.append(f.read(sl).decode("utf-8"))
                        kvs[k] = arr
                    elif at in fmt_map:
                        kvs[k] = list(struct.unpack(f"<{al}{fmt_map[at][1]}", f.read(sz_map[at] * al)))
                    else:
                        f.seek(sz_map[at] * al, 1)
                elif vt in fmt_map:
                    kvs[k] = struct.unpack(fmt_map[vt], f.read(sz_map[vt]))[0]
                else:
                    f.seek(sz_map[vt], 1)

            ordered_names: List[str] = []
            for _ in range(n_tensors):
                nl = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nl).decode("utf-8")
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                ttype, off = struct.unpack("<IQ", f.read(12))
                t_infos[name] = (tuple(int(d) for d in dims), int(ttype), int(off))
                ordered_names.append(name)

            align = int(kvs.get("general.alignment", 32))
            pos = f.tell()
            data_start = ((pos + align - 1) // align) * align
            file_end = gguf_path.stat().st_size

            # Reconstruct per-width FWHT signs and per-tensor scales
            hblk = int(kvs.get("rdnaq.hadamard_block", 0))
            signs_map: Dict[int, torch.Tensor] = {}
            if hblk > 0:
                widths = [int(w) for w in kvs["rdnaq.sign_widths"]]
                svals = np.asarray(kvs["rdnaq.sign_values"], dtype=np.float32)
                cur = 0
                for w in widths:
                    signs_map[w] = torch.from_numpy(svals[cur : cur + w].copy()).to(device=device, dtype=torch.float32)
                    cur += w
            tscale_map = {
                str(n): float(v)
                for n, v in zip(kvs.get("rdnaq.tscale_names", []), kvs.get("rdnaq.tscale_values", []))
            }

            # Compute exact byte sizes per tensor from type & dims
            b256_map = {
                prg.RDNA_TYPE_Q4A: 144,
                prg.RDNA_TYPE_Q6I: 200,
                prg.RDNA_TYPE_Q4I: 132,
                prg.RDNA_TYPE_Q5A: 176,
                prg.RDNA_TYPE_Q8I: 260,
                prg.RDNA_TYPE_Q3A: 112,
            }

            def load_tensor(name: str, is_norm: bool = False) -> torch.Tensor:
                dims, ttype, off = t_infos[name]
                if ttype == prg.GGML_TYPE_F32:
                    numel = 1
                    for d in dims:
                        numel *= d
                    nbytes = numel * 4
                elif ttype in b256_map:
                    K, M = dims[0], dims[1]
                    nbytes = M * (K // 256) * b256_map[ttype]
                else:
                    raise ValueError(f"Unsupported tensor type {ttype} for {name}")
                if data_start + off + nbytes > file_end:
                    raise ValueError(f"Truncated GGUF tensor {name}")
                f.seek(data_start + off)
                raw = f.read(nbytes)
                if len(dims) == 1:
                    arr = np.frombuffer(raw, dtype=np.float32).copy()
                    return torch.from_numpy(arr).to(device=device, dtype=torch.float32 if is_norm else dtype).contiguous()
                K, M = dims[0], dims[1]
                wf = _unpack_rdna_gguf_tensor_f32(
                    ttype, raw, (M, K), tscale_map.get(name, 1.0), hblk, signs_map, device
                )
                return wf.to(dtype=torch.float32 if is_norm else dtype).contiguous()

            meta = {
                "n_layer": int(kvs["dflash.num_hidden_layers"]),
                "n_target_layers": int(kvs.get("dflash.num_target_layers", 32)),
                "hidden_size": int(kvs["dflash.hidden_size"]),
                "intermediate_size": int(kvs["dflash.intermediate_size"]),
                "n_head": int(kvs["dflash.num_attention_heads"]),
                "n_kv": int(kvs["dflash.num_key_value_heads"]),
                "head_dim": int(kvs["dflash.head_dim"]),
                "block_size": int(kvs["dflash.block_size"]),
                "mask_token_id": int(kvs["dflash.mask_token_id"]),
                "sliding_window": int(kvs.get("dflash.sliding_window", 0)),
                "vocab_size": int(kvs.get("dflash.vocab_size", 248320)),
                "rope_theta": float(kvs.get("dflash.rope_theta", 10000000.0)),
                "rms_eps": float(kvs.get("dflash.rms_norm_eps", 1e-6)),
                "target_layer_ids": [int(x) for x in kvs["dflash.target_layer_ids"]],
                "layer_types": list(kvs["dflash.layer_types"]),
            }

            fc = load_tensor("fc.weight")
            hidden_norm = load_tensor("hidden_norm.weight", is_norm=True)
            norm = load_tensor("norm.weight", is_norm=True)

            layers: List[DFlashLayerWeights] = []
            for i in range(meta["n_layer"]):
                ltype = meta["layer_types"][i]
                is_causal = ltype == "sliding_attention"
                sw = meta["sliding_window"] if (ltype == "sliding_attention" and meta["sliding_window"] > 0) else None
                p = f"layers.{i}."
                layers.append(
                    DFlashLayerWeights(
                        input_layernorm=load_tensor(p + "input_layernorm.weight", is_norm=True),
                        post_attention_layernorm=load_tensor(p + "post_attention_layernorm.weight", is_norm=True),
                        q_norm=load_tensor(p + "self_attn.q_norm.weight", is_norm=True),
                        k_norm=load_tensor(p + "self_attn.k_norm.weight", is_norm=True),
                        q_proj=load_tensor(p + "self_attn.q_proj.weight"),
                        k_proj=load_tensor(p + "self_attn.k_proj.weight"),
                        v_proj=load_tensor(p + "self_attn.v_proj.weight"),
                        o_proj=load_tensor(p + "self_attn.o_proj.weight"),
                        gate_proj=load_tensor(p + "mlp.gate_proj.weight"),
                        up_proj=load_tensor(p + "mlp.up_proj.weight"),
                        down_proj=load_tensor(p + "mlp.down_proj.weight"),
                        is_causal=is_causal,
                        sliding_window=sw,
                    )
                )

        return cls(meta, fc, hidden_norm, norm, layers, device=device, dtype=dtype)

    @torch.inference_mode()
    def forward(
        self,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Optional[DraftKVCache] = None,
    ) -> torch.Tensor:
        """
        Exact `z-lab/dflash` forward:
          target_hidden:   [B, ctx_len, len(target_layer_ids) * hidden_size]
          noise_embedding: [B, q_len, hidden_size]
          position_ids:    [B, ctx_len + q_len]
        Returns: [B, q_len, hidden_size]
        """
        h = noise_embedding.to(device=self.device, dtype=self.dtype)
        ctx = rms_norm(
            F.linear(target_hidden.to(device=self.device, dtype=self.dtype), self.fc),
            self.hidden_norm,
            self.rms_eps,
        )
        bsz, q_len, _ = h.shape
        ctx_len = ctx.shape[1]
        cos, sin = build_rope_cos_sin(position_ids.to(self.device), self.head_dim, self.rope_theta, self.dtype)

        for idx, lw in enumerate(self.layers):
            residual = h
            hn = rms_norm(h, lw.input_layernorm, self.rms_eps)

            q = F.linear(hn, lw.q_proj).view(bsz, q_len, self.n_head, self.head_dim)
            q = rms_norm(q, lw.q_norm, self.rms_eps).transpose(1, 2)

            k_ctx = F.linear(ctx, lw.k_proj)
            k_noise = F.linear(hn, lw.k_proj)
            v_ctx = F.linear(ctx, lw.v_proj)
            v_noise = F.linear(hn, lw.v_proj)

            k = torch.cat((k_ctx, k_noise), dim=1).view(bsz, ctx_len + q_len, self.n_kv, self.head_dim)
            v = torch.cat((v_ctx, v_noise), dim=1).view(bsz, ctx_len + q_len, self.n_kv, self.head_dim)
            k = rms_norm(k, lw.k_norm, self.rms_eps).transpose(1, 2)
            v = v.transpose(1, 2)

            q, k = apply_full_rope_qk(q, k, cos, sin)
            if kv_cache is not None:
                k, v = kv_cache.update(idx, k, v)

            k_len = int(k.shape[-2])
            attn_mask = dflash_attention_mask(
                q_len, k_len, is_causal=lw.is_causal, sliding_window=lw.sliding_window, device=self.device
            )
            k_rep = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_rep = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.head_dim ** -0.5
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_head * self.head_dim)
            h = residual + F.linear(attn_out, lw.o_proj)

            residual = h
            hn2 = rms_norm(h, lw.post_attention_layernorm, self.rms_eps)
            mlp_mid = F.silu(F.linear(hn2, lw.gate_proj)) * F.linear(hn2, lw.up_proj)
            h = residual + F.linear(mlp_mid, lw.down_proj)

        return rms_norm(h, self.norm, self.rms_eps)

    def compute_logits(self, hidden: torch.Tensor, lm_head_fn) -> torch.Tensor:
        logits = lm_head_fn(hidden)
        if self.output_multiplier != 1.0:
            logits = logits * self.output_multiplier
        if self.final_logit_softcapping is not None and float(self.final_logit_softcapping) > 0:
            cap = float(self.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return logits


# =============================================================================
# Standalone Qwen3.5 Hybrid GDN + Full-Attention Target (Bit-Exact Rollback)
# =============================================================================

@dataclass
class Qwen35LayerWeights:
    is_full_attn: bool
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    gate_proj: LinearWeight
    up_proj: LinearWeight
    down_proj: LinearWeight
    # Full attention
    q_proj: Optional[LinearWeight] = None
    k_proj: Optional[LinearWeight] = None
    v_proj: Optional[LinearWeight] = None
    o_proj: Optional[LinearWeight] = None
    q_norm: Optional[torch.Tensor] = None
    k_norm: Optional[torch.Tensor] = None
    # GDN linear attention
    in_proj_qkv: Optional[LinearWeight] = None
    in_proj_z: Optional[LinearWeight] = None
    in_proj_a: Optional[LinearWeight] = None
    in_proj_b: Optional[LinearWeight] = None
    out_proj: Optional[LinearWeight] = None
    conv1d_weight: Optional[torch.Tensor] = None  # [conv_ch, kernel]
    neg_exp_a: Optional[torch.Tensor] = None      # -exp(A_log) [gdn_v_h]
    dt_bias: Optional[torch.Tensor] = None        # [gdn_v_h]
    ssm_norm: Optional[torch.Tensor] = None       # plain w (NOT +1) [gdn_hd]


class Qwen35TargetState:
    """Target recurrent + KV state supporting 0-ULP rollback after speculative block verify."""

    def __init__(
        self,
        n_gdn: int,
        n_fa: int,
        conv_ch: int,
        conv_k: int,
        gdn_v_h: int,
        gdn_hd: int,
        device: torch.device,
    ) -> None:
        self.conv_states: List[torch.Tensor] = [
            torch.zeros((conv_ch, conv_k - 1), device=device, dtype=torch.float32) for _ in range(n_gdn)
        ]
        self.ssm_states: List[torch.Tensor] = [
            torch.zeros((gdn_v_h, gdn_hd, gdn_hd), device=device, dtype=torch.float32) for _ in range(n_gdn)
        ]
        self.k_cache: List[Optional[torch.Tensor]] = [None] * n_fa
        self.v_cache: List[Optional[torch.Tensor]] = [None] * n_fa
        self.seq_len: int = 0

        # Pre-block snapshot & tiny cached GDN inputs for exact rollback on partial block acceptance
        self._block_len: int = 0
        self._snap_conv: Optional[List[torch.Tensor]] = None
        self._snap_ssm: Optional[List[torch.Tensor]] = None
        self._block_gdn_inputs: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            None
        ] * n_gdn

    def begin_verify_block(self, block_len: int) -> None:
        self._block_len = block_len
        if block_len > 1:
            self._snap_conv = [c.clone() for c in self.conv_states]
            self._snap_ssm = [s.clone() for s in self.ssm_states]
        else:
            self._snap_conv = None
            self._snap_ssm = None

    def commit_block(self, produced: int, target: "StandaloneQwen35Target") -> None:
        """Exact rollback to `prev_seq_len + produced` across ALL FA and GDN layers."""
        target_len = self.seq_len - self._block_len + produced
        for fi in range(len(self.k_cache)):
            if self.k_cache[fi] is not None:
                self.k_cache[fi] = self.k_cache[fi][..., :target_len, :]
                self.v_cache[fi] = self.v_cache[fi][..., :target_len, :]

        if self._block_len > 1 and produced < self._block_len:
            assert self._snap_conv is not None and self._snap_ssm is not None
            gi = 0
            for lw in target.layers:
                if not lw.is_full_attn:
                    assert lw.conv1d_weight is not None
                    cs = self._snap_conv[gi].clone()
                    S = self._snap_ssm[gi].clone()
                    rec = self._block_gdn_inputs[gi]
                    assert rec is not None
                    qkv_raw, g_seq, beta_seq, _ = rec
                    for t in range(produced):
                        _, cs, S = target._gdn_single_token(
                            qkv_raw[t], g_seq[t], beta_seq[t], lw.conv1d_weight, cs, S
                        )
                    self.conv_states[gi] = cs
                    self.ssm_states[gi] = S
                    gi += 1

        self.seq_len = target_len
        self._block_len = 0
        self._snap_conv = None
        self._snap_ssm = None
        self._block_gdn_inputs = [None] * len(self._block_gdn_inputs)


class StandaloneQwen35Target:
    def __init__(
        self,
        tc: Dict[str, Any],
        embed_tokens: torch.Tensor,
        norm_weight: torch.Tensor,
        lm_head: LinearWeight,
        layers: List[Qwen35LayerWeights],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.tc = tc
        self.n_layer = int(tc["num_hidden_layers"])
        self.hidden_size = int(tc["hidden_size"])
        self.n_head = int(tc["num_attention_heads"])
        self.n_kv = int(tc["num_key_value_heads"])
        self.head_dim = int(tc.get("head_dim", 256))
        self.fa_rep = self.n_head // self.n_kv
        rp = tc.get("rope_parameters") or {}
        self.rope_theta = float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0)))
        self.partial_rotary_factor = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        self.rope_dim = int(round(self.head_dim * self.partial_rotary_factor))
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-6))

        self.gdn_k_h = int(tc["linear_num_key_heads"])
        self.gdn_v_h = int(tc["linear_num_value_heads"])
        self.gdn_hd = int(tc["linear_value_head_dim"])
        self.gdn_conv_k = int(tc.get("linear_conv_kernel_dim", 4))
        self.gdn_key_dim = self.gdn_k_h * self.gdn_hd
        self.gdn_val_dim = self.gdn_v_h * self.gdn_hd
        self.gdn_conv_ch = 2 * self.gdn_key_dim + self.gdn_val_dim
        self.gdn_rep = self.gdn_v_h // self.gdn_k_h
        self.vocab_size = int(tc["vocab_size"])

        self.device = device
        self.dtype = dtype
        self.embed_tokens = embed_tokens
        self.norm_weight = norm_weight.to(device=device, dtype=torch.float32)
        self.lm_head = lm_head
        self.layers = layers
        self.n_fa = sum(1 for lw in layers if lw.is_full_attn)
        self.n_gdn = self.n_layer - self.n_fa

    @classmethod
    def from_hf_dir(
        cls,
        target_dir: Path,
        device: torch.device,
        target_dtype: str = "int8",
    ) -> "StandaloneQwen35Target":
        cfg_raw = json.loads((target_dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg_raw.get("text_config", cfg_raw)
        n_layer = int(tc["num_hidden_layers"])
        layer_types = tc.get("layer_types")
        fa_int = int(tc.get("full_attention_interval", 4))
        if not layer_types:
            layer_types = ["full_attention" if ((i + 1) % fa_int == 0) else "linear_attention" for i in range(n_layer)]

        compute_dtype = torch.float32 if (target_dtype == "fp32" or device.type == "cpu") else torch.bfloat16
        lin_mode = target_dtype if target_dtype in ("int8", "stream-bf16") else "dense"

        reader = rfq.SafetensorsDirReader(target_dir)
        try:
            keys = set(reader.keys())
            lm_pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in keys else "model."
            embed_dev = torch.device("cpu") if lin_mode in ("int8", "stream-bf16") else device
            embed_w = reader.load_tensor(lm_pfx + "embed_tokens.weight").to(device=embed_dev, dtype=compute_dtype).contiguous()
            norm_w = (reader.load_tensor(lm_pfx + "norm.weight").float() + 1.0).to(device=device)
            if "lm_head.weight" in keys:
                lm_head = LinearWeight(reader.load_tensor("lm_head.weight"), lin_mode, device, compute_dtype)
            else:
                lm_head = LinearWeight(embed_w, "dense", device, compute_dtype)

            layers: List[Qwen35LayerWeights] = []
            for i in range(n_layer):
                hp = f"{lm_pfx}layers.{i}."
                is_fa = layer_types[i] == "full_attention"
                in_norm = (reader.load_tensor(hp + "input_layernorm.weight").float() + 1.0).to(device=device)
                post_norm = (reader.load_tensor(hp + "post_attention_layernorm.weight").float() + 1.0).to(device=device)
                gate = LinearWeight(reader.load_tensor(hp + "mlp.gate_proj.weight"), lin_mode, device, compute_dtype)
                up = LinearWeight(reader.load_tensor(hp + "mlp.up_proj.weight"), lin_mode, device, compute_dtype)
                down = LinearWeight(reader.load_tensor(hp + "mlp.down_proj.weight"), lin_mode, device, compute_dtype)
                if is_fa:
                    lw = Qwen35LayerWeights(
                        is_full_attn=True,
                        input_layernorm=in_norm,
                        post_attention_layernorm=post_norm,
                        gate_proj=gate,
                        up_proj=up,
                        down_proj=down,
                        q_proj=LinearWeight(reader.load_tensor(hp + "self_attn.q_proj.weight"), lin_mode, device, compute_dtype),
                        k_proj=LinearWeight(reader.load_tensor(hp + "self_attn.k_proj.weight"), lin_mode, device, compute_dtype),
                        v_proj=LinearWeight(reader.load_tensor(hp + "self_attn.v_proj.weight"), lin_mode, device, compute_dtype),
                        o_proj=LinearWeight(reader.load_tensor(hp + "self_attn.o_proj.weight"), lin_mode, device, compute_dtype),
                        q_norm=(reader.load_tensor(hp + "self_attn.q_norm.weight").float() + 1.0).to(device=device),
                        k_norm=(reader.load_tensor(hp + "self_attn.k_norm.weight").float() + 1.0).to(device=device),
                    )
                else:
                    cw = reader.load_tensor(hp + "linear_attn.conv1d.weight").float().squeeze(1).to(device=device).contiguous()
                    neg_exp_a = (-torch.exp(reader.load_tensor(hp + "linear_attn.A_log").float())).to(device=device)
                    dt_b = reader.load_tensor(hp + "linear_attn.dt_bias").float().to(device=device)
                    ssm_n = reader.load_tensor(hp + "linear_attn.norm.weight").float().to(device=device)
                    lw = Qwen35LayerWeights(
                        is_full_attn=False,
                        input_layernorm=in_norm,
                        post_attention_layernorm=post_norm,
                        gate_proj=gate,
                        up_proj=up,
                        down_proj=down,
                        in_proj_qkv=LinearWeight(reader.load_tensor(hp + "linear_attn.in_proj_qkv.weight"), lin_mode, device, compute_dtype),
                        in_proj_z=LinearWeight(reader.load_tensor(hp + "linear_attn.in_proj_z.weight"), lin_mode, device, compute_dtype),
                        in_proj_a=LinearWeight(reader.load_tensor(hp + "linear_attn.in_proj_a.weight"), "dense", device, compute_dtype),
                        in_proj_b=LinearWeight(reader.load_tensor(hp + "linear_attn.in_proj_b.weight"), "dense", device, compute_dtype),
                        out_proj=LinearWeight(reader.load_tensor(hp + "linear_attn.out_proj.weight"), lin_mode, device, compute_dtype),
                        conv1d_weight=cw,
                        neg_exp_a=neg_exp_a,
                        dt_bias=dt_b,
                        ssm_norm=ssm_n,
                    )
                layers.append(lw)
        finally:
            reader.close()

        return cls(tc, embed_w, norm_w, lm_head, layers, device=device, dtype=compute_dtype)

    def make_state(self) -> Qwen35TargetState:
        return Qwen35TargetState(
            n_gdn=self.n_gdn,
            n_fa=self.n_fa,
            conv_ch=self.gdn_conv_ch,
            conv_k=self.gdn_conv_k,
            gdn_v_h=self.gdn_v_h,
            gdn_hd=self.gdn_hd,
            device=self.device,
        )

    def get_embeddings(self, token_ids: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        emb = F.embedding(token_ids.to(self.embed_tokens.device), self.embed_tokens).to(device=self.device, dtype=self.dtype)
        return emb * scale if scale != 1.0 else emb

    def _gdn_single_token(
        self,
        qkv_t: torch.Tensor,
        g_t: torch.Tensor,
        beta_t: torch.Tensor,
        conv_w: torch.Tensor,
        cs: torch.Tensor,
        S: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact single-step GDN recurrence matching `verify_engine_parity.py` & Qwen3.5 HF."""
        # Conv1d k=4 + SiLU
        y = (cs * conv_w[:, :-1]).sum(dim=-1) + qkv_t * conv_w[:, -1]
        new_cs = torch.empty_like(cs)
        if cs.shape[1] > 1:
            new_cs[:, :-1] = cs[:, 1:]
        new_cs[:, -1] = qkv_t
        y = F.silu(y)

        q_g = y[: self.gdn_key_dim].view(self.gdn_k_h, self.gdn_hd)
        k_g = y[self.gdn_key_dim : 2 * self.gdn_key_dim].view(self.gdn_k_h, self.gdn_hd)
        v_g = y[2 * self.gdn_key_dim :].view(self.gdn_v_h, self.gdn_hd)

        q_g = q_g * torch.rsqrt(q_g.pow(2).sum(dim=-1, keepdim=True) + self.rms_eps)
        k_g = k_g * torch.rsqrt(k_g.pow(2).sum(dim=-1, keepdim=True) + self.rms_eps)
        if self.gdn_rep > 1:
            q_g = q_g.repeat_interleave(self.gdn_rep, dim=0)
            k_g = k_g.repeat_interleave(self.gdn_rep, dim=0)

        ge = torch.exp(g_t)[:, None, None]
        S = S * ge
        kv = torch.einsum("hkv,hk->hv", S, k_g)
        delta = (v_g - kv) * beta_t[:, None]
        S = S + torch.einsum("hk,hv->hkv", k_g, delta)
        out = torch.einsum("hkv,hk->hv", S, q_g) * (1.0 / math.sqrt(self.gdn_hd))
        return out, new_cs, S

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        state: Qwen35TargetState,
        capture_layer_ids: Optional[Sequence[int]] = None,
        logits_to_keep: Optional[int] = None,
        record_for_rollback: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for batch size 1, length T (prefill or block verify).
        Returns: (logits [1, T or logits_to_keep, vocab], cat_target_hidden [1, T, len(capture)*D] or None)
        """
        bsz, seq_len = input_ids.shape
        assert bsz == 1, "StandaloneQwen35Target expects batch size 1"
        if record_for_rollback:
            state.begin_verify_block(seq_len)

        h = self.get_embeddings(input_ids)  # [1, T, D]
        cos, sin = build_rope_cos_sin(position_ids.to(self.device), self.rope_dim, self.rope_theta, self.dtype)
        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        captured: Dict[int, torch.Tensor] = {}

        gi = 0
        fi = 0
        for il, lw in enumerate(self.layers):
            residual = h
            xn = rms_norm(h, lw.input_layernorm, self.rms_eps)
            if not lw.is_full_attn:
                assert (
                    lw.in_proj_qkv is not None
                    and lw.in_proj_z is not None
                    and lw.in_proj_a is not None
                    and lw.in_proj_b is not None
                    and lw.out_proj is not None
                    and lw.conv1d_weight is not None
                    and lw.neg_exp_a is not None
                    and lw.dt_bias is not None
                    and lw.ssm_norm is not None
                )
                qkv_seq = lw.in_proj_qkv(xn)[0].float()           # [T, conv_ch]
                z_seq = lw.in_proj_z(xn)[0].float()               # [T, gdn_val_dim]
                beta_seq = torch.sigmoid(lw.in_proj_b(xn)[0].float())  # [T, gdn_v_h]
                alpha_raw = lw.in_proj_a(xn)[0].float() + lw.dt_bias[None, :]
                g_seq = F.softplus(alpha_raw) * lw.neg_exp_a[None, :]  # [T, gdn_v_h]

                if record_for_rollback and seq_len > 1:
                    state._block_gdn_inputs[gi] = (qkv_seq, g_seq, beta_seq, z_seq)

                cs = state.conv_states[gi]
                S = state.ssm_states[gi]
                outs = torch.empty((seq_len, self.gdn_v_h, self.gdn_hd), device=self.device, dtype=torch.float32)
                for t in range(seq_len):
                    o_t, cs, S = self._gdn_single_token(qkv_seq[t], g_seq[t], beta_seq[t], lw.conv1d_weight, cs, S)
                    outs[t] = o_t
                state.conv_states[gi] = cs
                state.ssm_states[gi] = S

                outs = rms_norm(outs, lw.ssm_norm, self.rms_eps) * F.silu(z_seq.view(seq_len, self.gdn_v_h, self.gdn_hd))
                attn_out = lw.out_proj(outs.reshape(1, seq_len, self.gdn_val_dim).to(self.dtype))
                h = residual + attn_out
                gi += 1
            else:
                assert (
                    lw.q_proj is not None
                    and lw.k_proj is not None
                    and lw.v_proj is not None
                    and lw.o_proj is not None
                    and lw.q_norm is not None
                    and lw.k_norm is not None
                )
                q_full = lw.q_proj(xn).view(1, seq_len, self.n_head, 2, self.head_dim)
                q = q_full[:, :, :, 0, :]
                g_out = q_full[:, :, :, 1, :]
                k = lw.k_proj(xn).view(1, seq_len, self.n_kv, self.head_dim)
                v = lw.v_proj(xn).view(1, seq_len, self.n_kv, self.head_dim)

                q = apply_partial_rope(rms_norm(q, lw.q_norm, self.rms_eps).transpose(1, 2), cos, sin, self.rope_dim)
                k = apply_partial_rope(rms_norm(k, lw.k_norm, self.rms_eps).transpose(1, 2), cos, sin, self.rope_dim)
                v = v.transpose(1, 2)

                if state.k_cache[fi] is None:
                    state.k_cache[fi] = k
                    state.v_cache[fi] = v
                else:
                    state.k_cache[fi] = torch.cat((state.k_cache[fi], k), dim=-2)
                    state.v_cache[fi] = torch.cat((state.v_cache[fi], v), dim=-2)

                K_all = state.k_cache[fi]
                V_all = state.v_cache[fi]
                assert K_all is not None and V_all is not None
                k_len = int(K_all.shape[-2])
                K_rep = K_all.repeat_interleave(self.fa_rep, dim=1) if self.fa_rep > 1 else K_all
                V_rep = V_all.repeat_interleave(self.fa_rep, dim=1) if self.fa_rep > 1 else V_all

                mask = dflash_attention_mask(seq_len, k_len, is_causal=True, sliding_window=None, device=self.device)
                ao = F.scaled_dot_product_attention(
                    q, K_rep, V_rep, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=self.head_dim ** -0.5
                )
                ao = ao.transpose(1, 2) * torch.sigmoid(g_out)
                h = residual + lw.o_proj(ao.reshape(1, seq_len, self.n_head * self.head_dim))
                fi += 1

            residual = h
            xn2 = rms_norm(h, lw.post_attention_layernorm, self.rms_eps)
            mlp_mid = F.silu(lw.gate_proj(xn2)) * lw.up_proj(xn2)
            h = residual + lw.down_proj(mlp_mid)

            if il in capture_set:
                captured[il] = h.clone()

        state.seq_len += seq_len
        h_last = h[:, -logits_to_keep:, :] if (logits_to_keep is not None and logits_to_keep < seq_len) else h
        logits = self.lm_head(rms_norm(h_last, self.norm_weight, self.rms_eps))
        if capture_layer_ids:
            cat_hidden = torch.cat([captured[lid] for lid in capture_layer_ids], dim=-1)
        else:
            cat_hidden = None
        return logits, cat_hidden


# =============================================================================
# Exact Lossless Speculative Decoding Loop (Greedy + Stochastic Rejection)
# =============================================================================

def _sampling_probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
    scores = logits.float() / temperature
    vocab_size = scores.shape[-1]
    if 0 < top_k < vocab_size:
        scores, indices = torch.topk(scores, top_k, dim=-1)
    else:
        indices = None
    probs = torch.softmax(scores, dim=-1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        keep = sorted_probs.cumsum(dim=-1) - sorted_probs < top_p
        sorted_probs = sorted_probs * keep
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if indices is not None:
        probs = torch.zeros_like(logits, dtype=probs.dtype).scatter(-1, indices, probs)
    return probs


def _sample_probs(probs: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    shape = probs.shape[:-1]
    return torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=gen).view(shape)


def _rejection_sample(
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    gen: Optional[torch.Generator] = None,
) -> Tuple[int, torch.Tensor]:
    gamma = draft_tokens.shape[1]
    p = target_probs[:, :gamma].gather(-1, draft_tokens[..., None])[..., 0]
    q = draft_probs.gather(-1, draft_tokens[..., None])[..., 0]
    u = torch.rand(q.shape, device=q.device, dtype=q.dtype, generator=gen)
    accepted = int((u * q < p).to(torch.int32).cumprod(-1).sum(-1)[0].item())
    if accepted == gamma:
        return accepted, _sample_probs(target_probs[:, -1], gen=gen)[0]
    residual = (target_probs[0, accepted] - draft_probs[0, accepted]).clamp_min_(0.0)
    total = residual.sum()
    if float(total.item()) > 0.0:
        residual = residual / total
    else:
        residual = target_probs[0, accepted]
    return accepted, _sample_probs(residual[None], gen=gen)[0]


@torch.inference_mode()
def dflash_spec_generate(
    draft: StandaloneDFlashDraft,
    target: StandaloneQwen35Target,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_token_ids: Optional[Sequence[int]] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    block_size: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact `z-lab/dflash` speculative decoding loop with timing & acceptance stats."""
    num_input_tokens = int(input_ids.shape[1])
    max_length = num_input_tokens + max_new_tokens
    bs = draft.block_size if block_size is None else int(block_size)
    dev = target.device

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    output_ids = torch.full((1, max_length + 1), draft.mask_token_id, dtype=torch.long, device=dev)
    position_ids = torch.arange(output_ids.shape[1], device=dev).unsqueeze(0)
    t_state = target.make_state()
    d_cache = DraftKVCache(draft.n_layer)

    t0 = time.perf_counter()
    logits, target_hidden = target.forward(
        input_ids.to(dev),
        position_ids=position_ids[:, :num_input_tokens],
        state=t_state,
        capture_layer_ids=draft.target_layer_ids if bs > 1 else None,
        logits_to_keep=1,
        record_for_rollback=False,
    )
    output_ids[:, :num_input_tokens] = input_ids.to(dev)
    if temperature <= 0.0:
        first_tok = torch.argmax(logits[:, -1, :], dim=-1)
    else:
        first_tok = _sample_probs(_sampling_probs(logits[:, -1, :], temperature, top_p, top_k), gen=gen)
    output_ids[:, num_input_tokens] = first_tok
    prefill_sec = time.perf_counter() - t0

    stop_set = set(int(x) for x in stop_token_ids) if stop_token_ids else set()
    start = num_input_tokens
    stopped = int(output_ids[0, start].item()) in stop_set

    acceptance_lengths: List[int] = []
    draft_time = 0.0
    verify_time = 0.0

    t_dec0 = time.perf_counter()
    while start + 1 < max_length and not stopped:
        verify_size = min(bs, max_length - start)
        block_output_ids = output_ids[:, start : start + verify_size].clone()
        block_position_ids = position_ids[:, start : start + verify_size]

        draft_probs: Optional[torch.Tensor] = None
        if verify_size > 1:
            assert target_hidden is not None
            td0 = time.perf_counter()
            noise_emb = target.get_embeddings(block_output_ids, scale=draft.input_embedding_scale)
            ctx_len = int(target_hidden.shape[1])
            draft_pos = position_ids[:, start - ctx_len : start + verify_size]
            draft_hidden = draft.forward(
                target_hidden=target_hidden,
                noise_embedding=noise_emb,
                position_ids=draft_pos,
                kv_cache=d_cache,
            )[:, 1 - verify_size :, :]
            d_cache.crop(start)
            draft_logits = draft.compute_logits(draft_hidden, target.lm_head)
            if temperature > 0.0:
                draft_probs = _sampling_probs(draft_logits, temperature, top_p, top_k)
                block_output_ids[:, 1:] = _sample_probs(draft_probs, gen=gen)
            else:
                block_output_ids[:, 1:] = torch.argmax(draft_logits, dim=-1)
            draft_time += time.perf_counter() - td0

        tv0 = time.perf_counter()
        v_logits, v_hidden = target.forward(
            block_output_ids,
            position_ids=block_position_ids,
            state=t_state,
            capture_layer_ids=draft.target_layer_ids if verify_size > 1 else None,
            logits_to_keep=None,
            record_for_rollback=(verify_size > 1),
        )
        if temperature > 0.0:
            target_probs = _sampling_probs(v_logits, temperature, top_p, top_k)
            if verify_size > 1:
                assert draft_probs is not None
                acc_len, bonus = _rejection_sample(block_output_ids[:, 1:], target_probs, draft_probs, gen=gen)
            else:
                acc_len = 0
                bonus = _sample_probs(target_probs[:, -1], gen=gen)[0]
        else:
            posterior = torch.argmax(v_logits, dim=-1)
            acc_len = int((block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item())
            bonus = posterior[0, acc_len]

        output_ids[:, start : start + acc_len + 1] = block_output_ids[:, : acc_len + 1]
        output_ids[:, start + acc_len + 1] = bonus

        produced = min(acc_len + 1, max_length - start - 1)
        if stop_set:
            for k_i in range(produced):
                if int(output_ids[0, start + 1 + k_i].item()) in stop_set:
                    produced = k_i + 1
                    stopped = True
                    break

        t_state.commit_block(produced, target)
        verify_time += time.perf_counter() - tv0

        start += produced
        acceptance_lengths.append(produced)
        if verify_size > 1 and v_hidden is not None:
            target_hidden = v_hidden[:, :produced, :]

    decode_sec = time.perf_counter() - t_dec0
    final_ids = output_ids[0, : min(start + 1, max_length)].detach().cpu().tolist()
    gen_ids = final_ids[num_input_tokens:]
    mean_tau = float(np.mean(acceptance_lengths)) if acceptance_lengths else 1.0
    hist = {k: int(sum(1 for x in acceptance_lengths if x == k)) for k in range(1, bs + 1)}
    return {
        "output_ids": final_ids,
        "generated_ids": gen_ids,
        "num_input_tokens": num_input_tokens,
        "num_output_tokens": len(gen_ids),
        "steps": len(acceptance_lengths),
        "acceptance_lengths": acceptance_lengths,
        "mean_acceptance_length": mean_tau,
        "histogram": hist,
        "prefill_sec": prefill_sec,
        "decode_sec": decode_sec,
        "draft_sec": draft_time,
        "verify_sec": verify_time,
    }


def project_rx9070_tok_per_s(
    mean_tau: float,
    target_k1_tok_s: float = 88.0,
    target_k16_ratio: float = 1.45,
    draft_step_ms: float = 1.35,
) -> float:
    """
    Conservative analytical projection for RX 9070 (640 GB/s VRAM, native RDNA4 WMMA):
      - Target K=1 step: ~11.36 ms (88 tok/s on 9B Q4_M)
      - Target K=16 batched WMMA verify step: ~target_k16_ratio * K1_ms (~16.5 ms)
      - DFlash 6L Q4A draft step (~721 MiB @ 640 GB/s): ~1.35 ms (incl. RoPE/SDPA overhead)
    """
    t_verify_ms = (1000.0 / target_k1_tok_s) * target_k16_ratio
    t_step_ms = draft_step_ms + t_verify_ms
    return (mean_tau * 1000.0) / t_step_ms


# =============================================================================
# Built-In Pure-CPU Self-Test Suite (Zero GPU, Zero External Model Files)
# =============================================================================

def _make_synthetic_models(
    seed: int = 1234,
    *,
    d_model: int = 64,
    d_ff: int = 128,
    vocab_size: int = 64,
    n_target_layers: int = 4,
    n_draft_layers: int = 2,
    block_size: int = 8,
    target_dtype: str = "fp32",
) -> Tuple[StandaloneQwen35Target, StandaloneDFlashDraft]:
    g = torch.Generator().manual_seed(seed)

    def randw(*shape: int, std: float = 0.08) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * std

    dev = torch.device("cpu")
    tc = {
        "num_hidden_layers": n_target_layers,
        "hidden_size": d_model,
        "intermediate_size": d_ff,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "vocab_size": vocab_size,
    }
    lin_mode = target_dtype if target_dtype in ("int8", "stream-bf16") else "dense"
    cdtype = torch.bfloat16 if target_dtype == "stream-bf16" else torch.float32

    embed = randw(vocab_size, d_model, std=0.25)
    out_norm = torch.ones(d_model) + randw(d_model, std=0.05)
    lm_head = LinearWeight(randw(vocab_size, d_model, std=0.2), lin_mode, dev, cdtype)

    t_layers: List[Qwen35LayerWeights] = []
    conv_ch = 2 * (2 * 16) + (4 * 16)
    for i in range(n_target_layers):
        is_fa = (i == n_target_layers - 1)
        in_n = torch.ones(d_model) + randw(d_model, std=0.05)
        post_n = torch.ones(d_model) + randw(d_model, std=0.05)
        gate = LinearWeight(randw(d_ff, d_model), lin_mode, dev, cdtype)
        up = LinearWeight(randw(d_ff, d_model), lin_mode, dev, cdtype)
        down = LinearWeight(randw(d_model, d_ff), lin_mode, dev, cdtype)
        if is_fa:
            t_layers.append(
                Qwen35LayerWeights(
                    is_full_attn=True,
                    input_layernorm=in_n,
                    post_attention_layernorm=post_n,
                    gate_proj=gate,
                    up_proj=up,
                    down_proj=down,
                    q_proj=LinearWeight(randw(4 * 2 * 16, d_model), lin_mode, dev, cdtype),
                    k_proj=LinearWeight(randw(2 * 16, d_model), lin_mode, dev, cdtype),
                    v_proj=LinearWeight(randw(2 * 16, d_model), lin_mode, dev, cdtype),
                    o_proj=LinearWeight(randw(d_model, 4 * 16), lin_mode, dev, cdtype),
                    q_norm=torch.ones(16) + randw(16, std=0.05),
                    k_norm=torch.ones(16) + randw(16, std=0.05),
                )
            )
        else:
            t_layers.append(
                Qwen35LayerWeights(
                    is_full_attn=False,
                    input_layernorm=in_n,
                    post_attention_layernorm=post_n,
                    gate_proj=gate,
                    up_proj=up,
                    down_proj=down,
                    in_proj_qkv=LinearWeight(randw(conv_ch, d_model), lin_mode, dev, cdtype),
                    in_proj_z=LinearWeight(randw(4 * 16, d_model), lin_mode, dev, cdtype),
                    in_proj_a=LinearWeight(randw(4, d_model), "dense", dev, cdtype),
                    in_proj_b=LinearWeight(randw(4, d_model), "dense", dev, cdtype),
                    out_proj=LinearWeight(randw(d_model, 4 * 16), lin_mode, dev, cdtype),
                    conv1d_weight=randw(conv_ch, 4, std=0.15),
                    neg_exp_a=-torch.exp(torch.full((4,), -2.5)),
                    dt_bias=torch.full((4,), 0.5),
                    ssm_norm=torch.ones(16),
                )
            )

    target = StandaloneQwen35Target(tc, embed, out_norm, lm_head, t_layers, device=dev, dtype=cdtype)

    target_layer_ids = [0, 2]
    d_cfg = {
        "n_layer": n_draft_layers,
        "n_target_layers": n_target_layers,
        "hidden_size": d_model,
        "intermediate_size": d_ff,
        "n_head": 4,
        "n_kv": 2,
        "head_dim": 16,
        "block_size": block_size,
        "mask_token_id": vocab_size - 1,
        "target_layer_ids": target_layer_ids,
        "layer_types": ["sliding_attention"] * (n_draft_layers - 1) + ["full_attention"],
        "sliding_window": 32,
        "rope_theta": 10000.0,
        "rms_eps": 1e-6,
    }
    d_layers: List[DFlashLayerWeights] = []
    for i in range(n_draft_layers):
        ltype = d_cfg["layer_types"][i]
        d_layers.append(
            DFlashLayerWeights(
                input_layernorm=torch.ones(d_model),
                post_attention_layernorm=torch.ones(d_model),
                q_norm=torch.ones(16),
                k_norm=torch.ones(16),
                q_proj=randw(d_model, d_model),
                k_proj=randw(2 * 16, d_model),
                v_proj=randw(2 * 16, d_model),
                o_proj=randw(d_model, d_model),
                gate_proj=randw(d_ff, d_model),
                up_proj=randw(d_ff, d_model),
                down_proj=randw(d_model, d_ff),
                is_causal=(ltype == "sliding_attention"),
                sliding_window=32 if ltype == "sliding_attention" else None,
            )
        )
    draft = StandaloneDFlashDraft(
        d_cfg,
        fc=randw(d_model, len(target_layer_ids) * d_model),
        hidden_norm=torch.ones(d_model),
        norm=torch.ones(d_model),
        layers=d_layers,
        device=dev,
        dtype=torch.float32,
    )
    return target, draft


def run_self_test() -> int:
    print("[EVAL-DFLASH SELF-TEST] Running pure-CPU mathematical & round-trip verification...", flush=True)
    dev = torch.device("cpu")

    # 1. Incremental KV-cache + crop(start) exact parity vs full recompute across 3 steps
    target, draft = _make_synthetic_models(seed=2026)
    g = torch.Generator().manual_seed(77)
    d_ctx = len(draft.target_layer_ids) * draft.hidden_size
    cache = DraftKVCache(draft.n_layer)

    all_ctx: List[torch.Tensor] = []
    start = 0
    max_crop_diff = 0.0
    for step_idx, ctx_step_len in enumerate((5, 3, 4)):
        ctx_new = torch.randn((1, ctx_step_len, d_ctx), generator=g)
        all_ctx.append(ctx_new)
        ctx_full = torch.cat(all_ctx, dim=1)
        start += ctx_step_len
        q_len = 8
        noise = torch.randn((1, q_len, draft.hidden_size), generator=g)

        pos_inc = torch.arange(start - ctx_step_len, start + q_len).unsqueeze(0)
        out_inc = draft.forward(ctx_new, noise, pos_inc, kv_cache=cache)
        cache.crop(start)
        assert cache.seq_len() == start, f"Expected cache len {start}, got {cache.seq_len()}"

        pos_full = torch.arange(0, start + q_len).unsqueeze(0)
        out_full = draft.forward(ctx_full, noise, pos_full, kv_cache=None)
        diff = float((out_inc - out_full).abs().max().item())
        max_crop_diff = max(max_crop_diff, diff)
    assert max_crop_diff < 1e-5, f"KV cache crop parity failed: max_diff={max_crop_diff}"
    print(f"  [1/5] Draft incremental KV-cache + crop(start) parity: max_diff={max_crop_diff:.2e}  PASS")

    # 2. Per-layer attention mask check: Layer 0 causal (future masked) vs Layer 1 full bidirectional
    ctx0 = torch.randn((1, 4, d_ctx), generator=g)
    noise_a = torch.randn((1, 8, draft.hidden_size), generator=g)
    noise_b = noise_a.clone()
    noise_b[:, 6, :] += 5.0  # perturb future token 6
    pos = torch.arange(0, 12).unsqueeze(0)
    # Check layer 0 only (sliding_attention -> causal)
    draft_l0 = StandaloneDFlashDraft(
        {**draft.cfg, "n_layer": 1, "layer_types": ["sliding_attention"]},
        draft.fc, draft.hidden_norm, draft.norm, [draft.layers[0]], dev, torch.float32
    )
    o0_a = draft_l0.forward(ctx0, noise_a, pos)
    o0_b = draft_l0.forward(ctx0, noise_b, pos)
    causal_leak = float((o0_a[:, :6, :] - o0_b[:, :6, :]).abs().max().item())
    assert causal_leak < 1e-6, f"Causal layer leaked future token: {causal_leak}"
    # Full 2-layer model has Layer 1 = full_attention (bidirectional) -> token 2 MUST see token 6!
    o2_a = draft.forward(ctx0, noise_a, pos)
    o2_b = draft.forward(ctx0, noise_b, pos)
    bidir_delta = float((o2_a[:, 2, :] - o2_b[:, 2, :]).abs().max().item())
    assert bidir_delta > 1e-3, f"Full-attention layer failed bidirectional propagation: {bidir_delta}"
    print(f"  [2/5] Causal(sliding) vs Bidirectional(full) mask: causal_leak={causal_leak:.2e} bidir_delta={bidir_delta:.4f}  PASS")

    # 3. End-to-end GGUF sidecar pack -> reload -> dequant cosine parity (matches pack_dflash_rdna.py)
    from pack_dflash_rdna import _write_minimal_safetensors, pack_dflash_to_rdna_gguf

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "src"
        src_p.mkdir()
        d_g, ff_g = 512, 1024
        cfg_g = {
            "architectures": ["DFlashDraftModel"],
            "dflash_config": {"block_size": 16, "mask_token_id": 248077, "target_layer_ids": [1, 5, 9, 13]},
            "head_dim": 64,
            "hidden_size": d_g,
            "intermediate_size": ff_g,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 8,
            "num_hidden_layers": 2,
            "num_key_value_heads": 4,
            "num_target_layers": 16,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000.0},
            "sliding_window": 4096,
            "vocab_size": 32000,
        }
        (src_p / "config.json").write_text(json.dumps(cfg_g), encoding="utf-8")
        rg = torch.Generator().manual_seed(99)
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": (torch.randn(d_g, 4 * d_g, generator=rg) * 0.05).to(torch.bfloat16),
            "hidden_norm.weight": torch.ones(d_g, dtype=torch.bfloat16),
            "norm.weight": torch.ones(d_g, dtype=torch.bfloat16),
        }
        for li in range(2):
            p = f"layers.{li}."
            sd[p + "input_layernorm.weight"] = torch.ones(d_g, dtype=torch.bfloat16)
            sd[p + "post_attention_layernorm.weight"] = torch.ones(d_g, dtype=torch.bfloat16)
            sd[p + "self_attn.q_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
            sd[p + "self_attn.k_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
            sd[p + "self_attn.q_proj.weight"] = (torch.randn(d_g, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "self_attn.k_proj.weight"] = (torch.randn(256, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "self_attn.v_proj.weight"] = (torch.randn(256, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "self_attn.o_proj.weight"] = (torch.randn(d_g, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "mlp.gate_proj.weight"] = (torch.randn(ff_g, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "mlp.up_proj.weight"] = (torch.randn(ff_g, d_g, generator=rg) * 0.05).to(torch.bfloat16)
            sd[p + "mlp.down_proj.weight"] = (torch.randn(d_g, ff_g, generator=rg) * 0.05).to(torch.bfloat16)
        _write_minimal_safetensors(src_p / "model.safetensors", sd)

        gguf_out = td_p / "dflash_q4a.gguf"
        pack_dflash_to_rdna_gguf(src_p, gguf_out, fmt="rdna_q4a", fc_fmt="rdna_q6i", device_str="cpu")
        loaded_q = StandaloneDFlashDraft.from_rdna_gguf(gguf_out, device=dev, dtype=torch.float32)
        loaded_fp = StandaloneDFlashDraft.from_hf_dir(src_p, device=dev, dtype=torch.float32, quant_fmt="none")
        fc_cos = float(F.cosine_similarity(loaded_q.fc.flatten(), loaded_fp.fc.flatten(), dim=0).item())
        q0_cos = float(
            F.cosine_similarity(loaded_q.layers[0].q_proj.flatten(), loaded_fp.layers[0].q_proj.flatten(), dim=0).item()
        )
        assert fc_cos > 0.999, f"fc Q6I dequant cosine too low: {fc_cos}"
        assert q0_cos > 0.996, f"q_proj Q4A dequant cosine too low: {q0_cos}"
        c_test = torch.randn((1, 4, 4 * d_g), generator=rg)
        n_test = torch.randn((1, 16, d_g), generator=rg)
        p_test = torch.arange(0, 20).unsqueeze(0)
        y_q = loaded_q.forward(c_test, n_test, p_test)
        y_fp = loaded_fp.forward(c_test, n_test, p_test)
        out_cos = float(F.cosine_similarity(y_q.flatten(), y_fp.flatten(), dim=0).item())
        assert torch.isfinite(y_q).all() and out_cos > 0.98, f"GGUF forward cosine too low: {out_cos}"
        print(f"  [3/5] RDNA-DFLASH GGUF unpack & forward parity: fc_cos={fc_cos:.5f} q4a_cos={q0_cos:.5f} out_cos={out_cos:.5f}  PASS")

    # 4. End-to-end 100% lossless greedy speculative equivalence (including GDN rollback!)
    prompt = torch.tensor([[1, 5, 9, 13, 2, 7]], dtype=torch.long)
    res_base = dflash_spec_generate(draft, target, prompt, max_new_tokens=24, temperature=0.0, block_size=1)
    res_spec = dflash_spec_generate(draft, target, prompt, max_new_tokens=24, temperature=0.0, block_size=8)
    assert res_base["generated_ids"] == res_spec["generated_ids"], (
        f"Greedy mismatch!\n  base={res_base['generated_ids']}\n  spec={res_spec['generated_ids']}"
    )
    # Also verify stochastic rejection sampling runs cleanly and respects output length
    res_stoch = dflash_spec_generate(draft, target, prompt, max_new_tokens=20, temperature=0.8, top_p=0.95, block_size=8, seed=7)
    assert res_stoch["num_output_tokens"] == 20 and all(1 <= x <= 8 for x in res_stoch["acceptance_lengths"])
    print(
        f"  [4/5] Lossless greedy K=8 vs K=1 (incl. GDN rollback): 24/24 exact match "
        f"(steps={res_spec['steps']}, stoch_tau={res_stoch['mean_acceptance_length']:.2f})  PASS"
    )

    # 5. INT8 and stream-bf16 target modes sanity parity vs FP32 target
    t_int8, _ = _make_synthetic_models(seed=2026, target_dtype="int8")
    t_sbf16, _ = _make_synthetic_models(seed=2026, target_dtype="stream-bf16")
    l_fp, _ = target.forward(prompt, torch.arange(prompt.shape[1]).unsqueeze(0), target.make_state(), logits_to_keep=1)
    l_i8, _ = t_int8.forward(prompt, torch.arange(prompt.shape[1]).unsqueeze(0), t_int8.make_state(), logits_to_keep=1)
    l_bf, _ = t_sbf16.forward(prompt, torch.arange(prompt.shape[1]).unsqueeze(0), t_sbf16.make_state(), logits_to_keep=1)
    cos_i8 = float(F.cosine_similarity(l_fp.flatten().float(), l_i8.flatten().float(), dim=0).item())
    cos_bf = float(F.cosine_similarity(l_fp.flatten().float(), l_bf.flatten().float(), dim=0).item())
    assert cos_i8 > 0.995 and cos_bf > 0.995, f"Target dtype parity failed: cos_i8={cos_i8}, cos_bf={cos_bf}"
    print(f"  [5/5] Target memory modes parity: int8_cos={cos_i8:.5f} stream_bf16_cos={cos_bf:.5f}  PASS")

    print("[EVAL-DFLASH SELF-TEST] ALL 5/5 PASS!")
    return 0


# =============================================================================
# CLI Entry Point
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone DFlash Block-Diffusion Acceptance Evaluator (Zero-Transformers)")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU verification suite (no external models or GPU)")
    ap.add_argument("--target-dir", type=Path, default=None, help="HF Qwen3.5 target safetensors directory")
    ap.add_argument("--draft-dir", type=Path, default=None, help="HF DFlash draft safetensors directory")
    ap.add_argument("--draft-gguf", type=Path, default=None, help="Packed RDNA-DFLASH GGUF v3 sidecar path")
    ap.add_argument("--tokenizer-gguf", type=Path, default=None, help="Any Qwen3.5 GGUF containing tokenizer.ggml.* KVs")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--target-dtype", default="int8", choices=["bf16", "int8", "stream-bf16", "fp32"])
    ap.add_argument("--quant-draft", default="none", help="Optional on-the-fly draft quant (none | rdna_q4a | rdna_q4i | rdna_q6i)")
    ap.add_argument("--fc-fmt", default="rdna_q6i", help="Format for fc.weight when --quant-draft is active")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--verify-lossless", action="store_true", help="Compare K=1 baseline vs DFlash on first prompt")
    ap.add_argument("--prompt-tokens", default="", help="Optional comma-separated token IDs (skips --tokenizer-gguf)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.target_dir is None or (args.draft_dir is None and args.draft_gguf is None):
        ap.error("Provide --target-dir and either --draft-dir or --draft-gguf (or run --self-test).")

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    draft_dtype = torch.float32 if dev.type == "cpu" else torch.bfloat16

    t0 = time.perf_counter()
    print(f"[LOAD] Target: {args.target_dir.name} (device={dev}, target_dtype={args.target_dtype})", flush=True)
    target = StandaloneQwen35Target.from_hf_dir(args.target_dir, device=dev, target_dtype=args.target_dtype)
    print(f"  Target ready in {time.perf_counter() - t0:.2f}s ({target.n_layer}L: {target.n_gdn} GDN + {target.n_fa} FA)", flush=True)

    t1 = time.perf_counter()
    if args.draft_gguf is not None:
        print(f"[LOAD] Draft GGUF: {args.draft_gguf.name}", flush=True)
        draft = StandaloneDFlashDraft.from_rdna_gguf(args.draft_gguf, device=dev, dtype=draft_dtype)
        draft_label = args.draft_gguf.name
    else:
        assert args.draft_dir is not None
        print(f"[LOAD] Draft HF: {args.draft_dir.name} (quant={args.quant_draft})", flush=True)
        draft = StandaloneDFlashDraft.from_hf_dir(
            args.draft_dir, device=dev, dtype=draft_dtype, quant_fmt=args.quant_draft, fc_fmt=args.fc_fmt
        )
        draft_label = f"{args.draft_dir.name} ({args.quant_draft})"
    print(
        f"  Draft ready in {time.perf_counter() - t1:.2f}s "
        f"({draft.n_layer}L, block={draft.block_size}, mask={draft.mask_token_id}, target_layers={draft.target_layer_ids})",
        flush=True,
    )

    tok: Optional[Qwen35GGUFTokenizer] = None
    prompts: List[Tuple[str, List[int]]] = []
    stop_ids: List[int] = [248044, 248046]
    if args.prompt_tokens.strip():
        ids = [int(x) for x in args.prompt_tokens.split(",") if x.strip()]
        prompts.append(("custom_tokens", ids))
    else:
        if args.tokenizer_gguf is None:
            ap.error("Provide --tokenizer-gguf or --prompt-tokens.")
        tok = Qwen35GGUFTokenizer(args.tokenizer_gguf)
        stop_ids = sorted({x for x in (tok.eos_id, tok.eot_id, 248044, 248046) if x is not None and x >= 0})
        for name, text in DEFAULT_PROMPTS:
            prompts.append((name, tok.encode(text)))

    results: List[Dict[str, Any]] = []
    for idx, (pname, pids) in enumerate(prompts):
        inp = torch.tensor([pids], dtype=torch.long)
        res = dflash_spec_generate(
            draft,
            target,
            inp,
            max_new_tokens=args.max_new_tokens,
            stop_token_ids=stop_ids,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            block_size=args.block_size,
        )
        lossless_match: Optional[bool] = None
        if args.verify_lossless and idx == 0 and args.temperature == 0.0:
            n_chk = min(args.max_new_tokens, 32)
            base = dflash_spec_generate(
                draft, target, inp, max_new_tokens=n_chk, stop_token_ids=stop_ids, temperature=0.0, block_size=1
            )
            lossless_match = (base["generated_ids"][:n_chk] == res["generated_ids"][:n_chk])

        proj_tps = project_rx9070_tok_per_s(res["mean_acceptance_length"])
        preview = tok.decode(res["generated_ids"][:40]) if tok is not None else str(res["generated_ids"][:16])
        print(
            f"\n[{pname}] in={res['num_input_tokens']} out={res['num_output_tokens']} steps={res['steps']} | "
            f"mean_tau={res['mean_acceptance_length']:.2f} | RX9070_proj={proj_tps:.1f} tok/s | "
            f"lossless_chk={lossless_match}"
        )
        print(f"  hist: {res['histogram']}")
        print(f"  preview: {preview!r}")
        results.append(
            {
                "prompt": pname,
                "num_input_tokens": res["num_input_tokens"],
                "num_output_tokens": res["num_output_tokens"],
                "steps": res["steps"],
                "mean_acceptance_length": res["mean_acceptance_length"],
                "rx9070_projected_tok_s": proj_tps,
                "lossless_exact_match": lossless_match,
                "histogram": res["histogram"],
                "prefill_sec": res["prefill_sec"],
                "decode_sec": res["decode_sec"],
                "draft_sec": res["draft_sec"],
                "verify_sec": res["verify_sec"],
            }
        )

    overall_tau = float(np.mean([r["mean_acceptance_length"] for r in results]))
    overall_proj = project_rx9070_tok_per_s(overall_tau)
    print(f"\n=== SUMMARY ({draft_label}) ===")
    print(f"  Overall Mean Acceptance Length (tau): {overall_tau:.2f} tokens/step")
    print(f"  Projected RX 9070 Speed (9B Q4_M + DFlash Q4A): ~{overall_proj:.1f} tok/s")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "target_dir": str(args.target_dir),
                    "draft": draft_label,
                    "target_dtype": args.target_dtype,
                    "overall_mean_tau": overall_tau,
                    "rx9070_projected_tok_s": overall_proj,
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"  Wrote report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
