#!/usr/bin/env python3
"""
Unified RDNA-GGUF v3 Packer (RDNA-QuantKit)
===========================================
Converts quantized outputs from either:
  - 0.8B Colab runner (`<fmt>_08b.rdnaq`)  + base GGUF metadata/tokenizer, OR
  - 27B Colab runner (`<fmt_dir>/layer_00..63.pt` + `token_embd.pt` + `lm_head.pt` + `manifest_meta.pt`)
into a SINGLE hardware-ready RDNA-GGUF v3 file consumable directly by `rdna9070.exe`!

Private GGML tensor type IDs (all 256-weight blocks, 100% 4-byte aligned):
  150 = RDNA_V4_64    : 52 B / 256w (13 u32) = 1.625 bpw
  151 = RDNA_Q2U      : 68 B / 256w (17 u32) = 2.125 bpw
  152 = RDNA_S4_8B    : 68 B / 256w (17 u32) = 2.125 bpw
  153 = RDNA_Q4I      : 132 B / 256w (33 u32) = 4.125 bpw
  154 = RDNA_Q3G_PERM : 100 B / 256w (25 u32) = 3.125 bpw (8-level Gaussian v_perm_b32 + g=64 E4M4)
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

RDNA_TYPE_V4_64    = 150
RDNA_TYPE_Q2U      = 151
RDNA_TYPE_S4_8B    = 152
RDNA_TYPE_Q4I      = 153
RDNA_TYPE_Q3G_PERM = 154
RDNA_TYPE_Q8I      = 155
RDNA_TYPE_Q4A      = 156
RDNA_TYPE_Q6I      = 157
RDNA_TYPE_Q5A      = 158
RDNA_TYPE_Q3A      = 159
GGML_TYPE_F32      = 0

E4M4_BIAS = 8

# Exact 256-code E4M4 relative-scale lookup table matching rdna9070.hip (`decode_e4m4_rel`):
# code 0 -> 0.0, code c (1..255) -> 2^((c>>4) - 8) * (1 + (c&15)/16)
_e4m4_codes = np.arange(256, dtype=np.uint32)
_e4m4_bits = np.where(_e4m4_codes == 0, np.uint32(0), (_e4m4_codes << np.uint32(19)) + np.uint32(119 << 23))
E4M4_LUT_F32 = _e4m4_bits.view(np.float32).copy()
E4M4_MIDS_F32 = (0.5 * (E4M4_LUT_F32[:-1].astype(np.float64) + E4M4_LUT_F32[1:].astype(np.float64))).astype(np.float32)


def encode_e4m4_np(rel_scales: np.ndarray) -> np.ndarray:
    """Encode non-negative relative scales to exact nearest-value E4M4 uint8 code [0..255]."""
    r = np.nan_to_num(np.asarray(rel_scales, dtype=np.float32), nan=0.0, posinf=float(E4M4_LUT_F32[-1]), neginf=0.0)
    r = np.maximum(r, np.float32(0.0))
    return np.searchsorted(E4M4_MIDS_F32, r, side="left").astype(np.uint8)


def _kv_u32(k: str, v: int) -> bytes:
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, int(v))


def _kv_f32(k: str, v: float) -> bytes:
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, float(v))


def _kv_str(k: str, v: str) -> bytes:
    kb = k.encode("utf-8")
    vb = v.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _kv_bool(k: str, v: bool) -> bytes:
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IB", 7, 1 if v else 0)


def _kv_arr_i32(k: str, arr) -> bytes:
    kb = k.encode("utf-8")
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 5, len(a)) + a.tobytes()


def _kv_arr_u32(k: str, arr) -> bytes:
    kb = k.encode("utf-8")
    a = np.ascontiguousarray(arr, dtype=np.uint32)
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 4, len(a)) + a.tobytes()


def _kv_arr_f32(k: str, arr) -> bytes:
    kb = k.encode("utf-8")
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 6, len(a)) + a.tobytes()


def _kv_arr_str(k: str, arr: List[str]) -> bytes:
    kb = k.encode("utf-8")
    parts = [struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 8, len(arr))]
    for s in arr:
        sb = s.encode("utf-8")
        parts.append(struct.pack("<Q", len(sb)) + sb)
    return b"".join(parts)


def pack_v4_64_blocks(code6_u8: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack code6_u8 (M, K//4) [low 5b=idx, bit5=sgn] + sc_u8 (M*K//64,) -> [M, K//256, 13] uint32."""
    M, K4 = code6_u8.shape
    K = K4 * 4
    n256 = K // 256
    c = code6_u8.reshape(M, n256, 4, 16).astype(np.uint32)
    idx = c & 31
    sgn = (c >> 5) & 1

    w0 = (idx[..., 0] | (idx[..., 1] << 5) | (idx[..., 2] << 10) |
          (idx[..., 3] << 15) | (idx[..., 4] << 20) | (idx[..., 5] << 25) |
          (sgn[..., 12] << 30) | (sgn[..., 13] << 31))
    w1 = (idx[..., 6] | (idx[..., 7] << 5) | (idx[..., 8] << 10) |
          (idx[..., 9] << 15) | (idx[..., 10] << 20) | (idx[..., 11] << 25) |
          (sgn[..., 14] << 30) | (sgn[..., 15] << 31))
    w2 = (idx[..., 12] | (idx[..., 13] << 5) | (idx[..., 14] << 10) | (idx[..., 15] << 15))
    for j in range(12):
        w2 = w2 | (sgn[..., j] << (20 + j))

    # Interleave [M, n256, 4, 3] -> [M, n256, 12]
    code_words = np.stack([w0, w1, w2], axis=-1).reshape(M, n256, 12)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q2u_blocks(codes_2b: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_2b (M, K//4) [4x2b linear] + sc_u8 -> [M, K//256, 17] uint32 (4x4 byte-interleaved!)."""
    M, K4 = codes_2b.shape
    K = K4 * 4
    n256 = K // 256
    # Unpack linear 2-bit codes (M, K)
    b = codes_2b.astype(np.uint32)
    q = np.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], axis=-1).reshape(M, n256, 4, 4, 4, 4)
    # shape: (M, n256, grp64=4, word=4, qidx=4 [shifts 0,2,4,6], lane4=4 [bytes 0,1,2,3])
    p = np.zeros((M, n256, 4, 4), dtype=np.uint32)
    for qidx in range(4):
        for l4 in range(4):
            p |= (q[..., qidx, l4] << (l4 * 8 + qidx * 2))
    code_words = p.reshape(M, n256, 16)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_s4_8b_blocks(codes_8b: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_8b (M, K//4) [u8 per 4w] + sc_u8 -> [M, K//256, 17] uint32."""
    M, K4 = codes_8b.shape
    K = K4 * 4
    n256 = K // 256
    code_words = np.ascontiguousarray(codes_8b, dtype=np.uint8).view(np.uint32).reshape(M, n256, 16)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q4i_blocks(codes_4b: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_4b (M, K//2) [2x4b u4 linear] + sc_u8 -> [M, K//256, 33] uint32 (4x2 byte-interleaved!)."""
    M, K2 = codes_4b.shape
    K = K2 * 2
    n256 = K // 256
    b = codes_4b.astype(np.uint32)
    q = np.stack([b & 0xF, (b >> 4) & 0xF], axis=-1).reshape(M, n256, 4, 8, 2, 4)
    # shape: (M, n256, grp64=4, word=8, qidx=2 [shifts 0,4], lane4=4 [bytes 0,1,2,3])
    p = np.zeros((M, n256, 4, 8), dtype=np.uint32)
    for qidx in range(2):
        for l4 in range(4):
            p |= (q[..., qidx, l4] << (l4 * 8 + qidx * 4))
    code_words = p.reshape(M, n256, 32)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q3g_perm_blocks(codes_abc_u32: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_abc_u32 (M, K//32, 3) uint32 [A, B, C per 32w] + sc_u8 -> [M, K//256, 25] uint32."""
    M, n32, three = codes_abc_u32.shape
    assert three == 3 and n32 % 8 == 0
    n256 = n32 // 8
    code_words = np.ascontiguousarray(codes_abc_u32, dtype=np.uint32).reshape(M, n256, 24)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q8i_blocks(codes_i8: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_i8 (M, K) int8 [-127..127] + sc_u8 (M*K//64,) -> [M, K//256, 65] uint32 (260 B / 256w)."""
    M, K = codes_i8.shape
    assert K % 256 == 0
    n256 = K // 256
    code_words = np.ascontiguousarray(codes_i8, dtype=np.int8).view(np.uint32).reshape(M, n256, 64)
    sc4 = sc_u8.reshape(M, n256, 4).astype(np.uint32)
    sc_word = (sc4[..., 0] | (sc4[..., 1] << 8) | (sc4[..., 2] << 16) | (sc4[..., 3] << 24))[..., None]
    out = np.concatenate([code_words, sc_word], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def _pack_u8_pair_words(u8_flat: np.ndarray, M: int, n256: int) -> np.ndarray:
    """Pack 8 uint8 values per 256w block -> (M, n256, 2) uint32."""
    b = u8_flat.reshape(M, n256, 2, 4).astype(np.uint32)
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)


def pack_q4a_blocks(codes_4b: np.ndarray, sc_u8: np.ndarray, zp_u8: np.ndarray) -> bytes:
    """Pack codes_4b (M, K//2) + sc_u8 (M*K//32,) + zp_u8 (M*K//32,) -> [M, K//256, 36] uint32 (144 B / 256w)."""
    M, K2 = codes_4b.shape
    K = K2 * 2
    n256 = K // 256
    b = codes_4b.astype(np.uint32)
    q = np.stack([b & 0xF, (b >> 4) & 0xF], axis=-1).reshape(M, n256, 4, 8, 2, 4)
    p = np.zeros((M, n256, 4, 8), dtype=np.uint32)
    for qidx in range(2):
        for l4 in range(4):
            p |= (q[..., qidx, l4] << (l4 * 8 + qidx * 4))
    code_words = p.reshape(M, n256, 32)
    sc_words = _pack_u8_pair_words(sc_u8, M, n256)
    zp_words = _pack_u8_pair_words(zp_u8, M, n256)
    out = np.concatenate([code_words, sc_words, zp_words], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q6i_blocks(codes_u6: np.ndarray, sc_u8: np.ndarray) -> bytes:
    """Pack codes_u6 (M, K) uint8 [0..63] (u=q+32) + sc_u8 (M*K//32,) -> [M, K//256, 50] uint32 (200 B / 256w)."""
    M, K = codes_u6.shape
    assert K % 256 == 0
    n256 = K // 256
    u = codes_u6.astype(np.uint32).reshape(M, n256, 8, 8, 4)  # (M, n256, h8, q8, l4)
    lo4 = (u & 0xF).reshape(M, n256, 8, 4, 2, 4)
    lo = np.zeros((M, n256, 8, 4), dtype=np.uint32)
    for qidx in range(2):
        for l4 in range(4):
            lo |= (lo4[..., qidx, l4] << (l4 * 8 + qidx * 4))
    hi2 = ((u >> 4) & 0x3).reshape(M, n256, 8, 2, 4, 4)
    hi = np.zeros((M, n256, 8, 2), dtype=np.uint32)
    for qidx in range(4):
        for l4 in range(4):
            hi |= (hi2[..., qidx, l4] << (l4 * 8 + qidx * 2))
    code_words = np.concatenate([lo, hi], axis=-1).reshape(M, n256, 48)
    sc_words = _pack_u8_pair_words(sc_u8, M, n256)
    out = np.concatenate([code_words, sc_words], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q5a_blocks(codes_u5: np.ndarray, sc_u8: np.ndarray, zp_u8: np.ndarray) -> bytes:
    """Pack codes_u5 (M, K) uint8 [0..31] + sc_u8 (M*K//32,) + zp_u8 (M*K//32,) -> [M, K//256, 44] uint32 (176 B / 256w)."""
    M, K = codes_u5.shape
    assert K % 256 == 0
    n256 = K // 256
    u = codes_u5.astype(np.uint32).reshape(M, n256, 8, 8, 4)  # (M, n256, h8, q8, l4)
    lo4 = (u & 0xF).reshape(M, n256, 8, 4, 2, 4)
    lo = np.zeros((M, n256, 8, 4), dtype=np.uint32)
    for qidx in range(2):
        for l4 in range(4):
            lo |= (lo4[..., qidx, l4] << (l4 * 8 + qidx * 4))
    hi1 = (u >> 4) & 0x1
    hi = np.zeros((M, n256, 8, 1), dtype=np.uint32)
    for q8 in range(8):
        for l4 in range(4):
            hi[..., 0] |= (hi1[..., q8, l4] << (l4 * 8 + q8))
    code_words = np.concatenate([lo, hi], axis=-1).reshape(M, n256, 40)
    sc_words = _pack_u8_pair_words(sc_u8, M, n256)
    zp_words = _pack_u8_pair_words(zp_u8, M, n256)
    out = np.concatenate([code_words, sc_words, zp_words], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def pack_q3a_blocks(codes_abc_u32: np.ndarray, sc_u8: np.ndarray, zp_u8: np.ndarray) -> bytes:
    """Pack codes_abc_u32 (M, K//32, 3) uint32 + sc_u8 (M*K//32,) + zp_u8 (M*K//32,) -> [M, K//256, 28] uint32 (112 B / 256w)."""
    M, n32, three = codes_abc_u32.shape
    assert three == 3 and n32 % 8 == 0
    n256 = n32 // 8
    code_words = np.ascontiguousarray(codes_abc_u32, dtype=np.uint32).reshape(M, n256, 24)
    sc_words = _pack_u8_pair_words(sc_u8, M, n256)
    zp_words = _pack_u8_pair_words(zp_u8, M, n256)
    out = np.concatenate([code_words, sc_words, zp_words], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(out).tobytes()


def renormalize_chunked_scales(sc_u8: np.ndarray, t_scale_chunks: List[float], M: int, K: int, row_chunk: int) -> Tuple[np.ndarray, float]:
    """Unify per-chunk t_scales into a SINGLE global tensor_scale + re-encoded E4M4 bytes (zero runtime overhead!)."""
    if len(t_scale_chunks) == 1:
        return sc_u8, float(t_scale_chunks[0])
    sc_2d = sc_u8.reshape(M, K // 64)
    e = ((sc_2d.astype(np.int32) >> 4) & 0xF).astype(np.float32)
    m = (sc_2d.astype(np.int32) & 0xF).astype(np.float32)
    d = np.where(sc_2d == 0, 0.0, (2.0 ** (e - E4M4_BIAS)) * (1.0 + m / 16.0))
    for ci, tsc in enumerate(t_scale_chunks):
        r0 = ci * row_chunk
        r1 = min(M, r0 + row_chunk)
        d[r0:r1] *= float(tsc)
    pos = d[d > 1e-12]
    g_scale = max(float(np.median(pos)) if pos.size > 0 else 1.0, 1e-12)
    out_sc = encode_e4m4_np(d / g_scale).reshape(-1)
    return out_sc, g_scale


def read_raw_gguf_kvs(src_gguf: Path, only_prefix: str | None = None) -> List[bytes]:
    with src_gguf.open("rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        raw_kvs = []
        for _ in range(n_kv):
            p0 = f.tell()
            kl = struct.unpack("<Q", f.read(8))[0]
            k = f.read(kl).decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif vt == 9:
                at, al = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    for _ in range(al):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                else:
                    f.seek(sz[at] * al, 1)
            else:
                f.seek(sz[vt], 1)
            p1 = f.tell()
            f.seek(p0)
            b = f.read(p1 - p0)
            if only_prefix is not None:
                if k.startswith(only_prefix):
                    raw_kvs.append(b)
            elif k != "general.file_type" and not k.startswith("rdnaq.") and not k.startswith("prism."):
                raw_kvs.append(b)
    return raw_kvs


def convert_08b_rdnaq_to_gguf(rdnaq_path: Path, base_gguf: Path, out_gguf: Path) -> None:
    t0 = time.time()
    data = torch.load(rdnaq_path, map_location="cpu", weights_only=False)
    fmt = data["format"]
    raw_kvs = read_raw_gguf_kvs(base_gguf)

    # Pack codebooks to uint32 words matching RDNA4 VGPR layout!
    b64 = np.ascontiguousarray(data["codebooks"]["v4_64_b"], dtype=np.int8)  # (32, 4)
    lut32 = b64.view(np.uint32).reshape(32)
    b16 = np.ascontiguousarray(data["codebooks"]["s4_8b_b"], dtype=np.uint8)  # (16, 4)
    shape16 = b16.view(np.uint32).reshape(16)

    sign_widths = sorted(int(k) for k in data["signs"].keys())
    sign_vals = np.concatenate([np.asarray(data["signs"][w], dtype=np.int32) for w in sign_widths])

    tscale_names: List[str] = []
    tscale_vals: List[float] = []
    tensor_metas = []
    tensor_blobs = []
    off = 0

    def add_tensor(name: str, dims_gguf: Tuple[int, ...], ttype: int, blob: bytes):
        nonlocal off
        pad = (-off) & 31
        off += pad
        tensor_metas.append((name, dims_gguf, ttype, off))
        tensor_blobs.append((pad, blob))
        off += len(blob)

    for name, entry in data["quant_tensors"].items():
        et = entry["type"]
        if et == "stratified":
            raise NotImplementedError("Stratified token_embd GGUF export coming in v2; use pure format for GGUF v1")
        M, K = entry["shape"]
        sc_u8, g_scale = renormalize_chunked_scales(
            entry["sc_e4m4"], entry["t_scale_chunks"], M, K, entry.get("row_chunk", M)
        )
        tscale_names.append(name)
        tscale_vals.append(g_scale)
        if et == "rdna_v4_64":
            blob = pack_v4_64_blocks(entry["codes_6b_u8"], sc_u8)
            add_tensor(name, (K, M), RDNA_TYPE_V4_64, blob)
        elif et == "rdna_q2u":
            blob = pack_q2u_blocks(entry["codes_2b"], sc_u8)
            add_tensor(name, (K, M), RDNA_TYPE_Q2U, blob)
        elif et == "rdna_s4_8b":
            blob = pack_s4_8b_blocks(entry["codes_8b"], sc_u8)
            add_tensor(name, (K, M), RDNA_TYPE_S4_8B, blob)
        elif et == "q4i":
            blob = pack_q4i_blocks(entry["codes_4b"], sc_u8)
            add_tensor(name, (K, M), RDNA_TYPE_Q4I, blob)
        elif et == "rdna_q3g_perm":
            blob = pack_q3g_perm_blocks(entry["codes_abc_u32"], sc_u8)
            add_tensor(name, (K, M), RDNA_TYPE_Q3G_PERM, blob)
        else:
            raise ValueError(f"Unsupported quant tensor type in RDNA-GGUF: {et}")

    for name, arr in data["small_tensors"].items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims_gguf = tuple(int(d) for d in reversed(a.shape))
        add_tensor(name, dims_gguf, GGML_TYPE_F32, a.tobytes())

    ftype = {
        "rdna_v4_64": RDNA_TYPE_V4_64, "rdna_q2u": RDNA_TYPE_Q2U,
        "rdna_s4_8b": RDNA_TYPE_S4_8B, "rdna_q4i": RDNA_TYPE_Q4I,
        "rdna_q3g_perm": RDNA_TYPE_Q3G_PERM,
        "rdna_s4_antiloop_24": RDNA_TYPE_S4_8B,
        "rdna_q3_mix": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q3_eq": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q28_eq": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q25_eq": RDNA_TYPE_Q3G_PERM,
    }.get(fmt, RDNA_TYPE_Q2U)
    extra_kvs = [
        _kv_u32("general.file_type", ftype),
        _kv_u32("rdnaq.version", 1),
        _kv_u32("rdnaq.hadamard_block_size", int(data.get("block_size", 512))),
        _kv_bool("rdnaq.tied_output", True),
        _kv_bool("rdnaq.gdn_grouped_heads", False),
        _kv_arr_i32("rdnaq.sign_widths", sign_widths),
        _kv_arr_i32("rdnaq.sign_values", sign_vals),
        _kv_arr_u32("rdnaq.v4_64_lut32", lut32),
        _kv_arr_u32("rdnaq.s4_8b_shape16", shape16),
        _kv_arr_str("rdnaq.tscale_names", tscale_names),
        _kv_arr_f32("rdnaq.tscale_values", tscale_vals),
    ]
    all_kvs = raw_kvs + extra_kvs

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with out_gguf.open("wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(tensor_metas), len(all_kvs)))
        for kv in all_kvs:
            out.write(kv)
        for name, dims, ttype, toff in tensor_metas:
            nb = name.encode("utf-8")
            out.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", ttype, toff))
        hpad = (-out.tell()) & 31
        if hpad:
            out.write(b"\x00" * hpad)
        for pad, blob in tensor_blobs:
            if pad:
                out.write(b"\x00" * pad)
            out.write(blob)

    print(f"[PACKED] {out_gguf} ({out_gguf.stat().st_size:,} B = {out_gguf.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


def pack_meta_blob(fmt: str, codes: np.ndarray, sc_u8: np.ndarray, zp_u8: np.ndarray | None = None) -> Tuple[int, bytes]:
    if fmt == "rdna_v4_64":
        return RDNA_TYPE_V4_64, pack_v4_64_blocks(codes, sc_u8)
    if fmt == "rdna_q2u":
        return RDNA_TYPE_Q2U, pack_q2u_blocks(codes, sc_u8)
    if fmt == "rdna_s4_8b":
        return RDNA_TYPE_S4_8B, pack_s4_8b_blocks(codes, sc_u8)
    if fmt in ("q4i", "rdna_q4i"):
        return RDNA_TYPE_Q4I, pack_q4i_blocks(codes, sc_u8)
    if fmt == "rdna_q3g_perm":
        return RDNA_TYPE_Q3G_PERM, pack_q3g_perm_blocks(codes, sc_u8)
    if fmt in ("q8i", "rdna_q8i"):
        return RDNA_TYPE_Q8I, pack_q8i_blocks(codes, sc_u8)
    if fmt in ("q4a", "rdna_q4a"):
        assert zp_u8 is not None, "rdna_q4a requires zp_u8"
        return RDNA_TYPE_Q4A, pack_q4a_blocks(codes, sc_u8, zp_u8)
    if fmt in ("q6i", "rdna_q6i"):
        return RDNA_TYPE_Q6I, pack_q6i_blocks(codes, sc_u8)
    if fmt in ("q5a", "rdna_q5a"):
        assert zp_u8 is not None, "rdna_q5a requires zp_u8"
        return RDNA_TYPE_Q5A, pack_q5a_blocks(codes, sc_u8, zp_u8)
    if fmt in ("q3a", "rdna_q3a"):
        assert zp_u8 is not None, "rdna_q3a requires zp_u8"
        return RDNA_TYPE_Q3A, pack_q3a_blocks(codes, sc_u8, zp_u8)
    raise ValueError(f"Unsupported RDNA format: {fmt}")


def convert_27b_dir_to_gguf(
    fmt_dir: Path, out_gguf: Path, base_gguf: Path | None = None, tokenizer_gguf: Path | None = None
) -> None:
    """Stream a 64-layer 27B Colab output folder directly into a hardware-ready RDNA-GGUF v3 file."""
    t0 = time.time()
    manifest = torch.load(fmt_dir / "manifest_meta.pt", map_location="cpu", weights_only=False)
    tc = manifest["tc"]
    fmt = manifest["format"]
    n_layer = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    d_ff = int(tc["intermediate_size"])
    n_head = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc.get("head_dim", 256))
    rope_dim = int(round(head_dim * float(tc.get("partial_rotary_factor", 0.25))))
    rp = tc.get("rope_parameters") or {}
    rope_base = float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0)))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    fa_int = int(tc.get("full_attention_interval", 4))
    gdn_nk = int(tc["linear_num_key_heads"])
    gdn_nv = int(tc["linear_num_value_heads"])
    gdn_hd = int(tc["linear_value_head_dim"])
    gdn_inner = gdn_nv * gdn_hd
    gdn_conv = int(tc.get("linear_conv_kernel_dim", 4))

    b64 = np.ascontiguousarray(manifest["codebooks"]["v4_64_b"], dtype=np.int8)
    lut32 = b64.view(np.uint32).reshape(32)
    b16 = np.ascontiguousarray(manifest["codebooks"]["s4_8b_b"], dtype=np.uint8)
    shape16 = b16.view(np.uint32).reshape(16)
    sign_widths = sorted(int(k) for k in manifest["signs"].keys())
    sign_vals = np.concatenate([np.asarray(manifest["signs"][w], dtype=np.int32) for w in sign_widths])

    # Pass 1: Collect tensor metadata & unified t_scales (two-pass streaming keeps RAM < 3 GB!)
    tscale_names: List[str] = []
    tscale_vals: List[float] = []
    tensor_metas: List[Tuple[str, Tuple[int, ...], int, int]] = []
    tensor_sources: List[Tuple[str, object]] = []
    off = 0

    def reg(name: str, dims_gguf: Tuple[int, ...], ttype: int, nbytes: int, src_spec: object):
        nonlocal off
        pad = (-off) & 31
        off += pad
        tensor_metas.append((name, dims_gguf, ttype, off))
        tensor_sources.append((name, (pad, nbytes, src_spec)))
        off += nbytes

    def reg_chunked_pt(pt_name: str, gguf_name: str):
        obj = torch.load(fmt_dir / pt_name, map_location="cpu", weights_only=False)
        efmt = obj["fmt"]
        chunks = obj["chunks"]
        M = sum(int(c["shape"][0]) for c in chunks)
        K = int(chunks[0]["shape"][1])
        sc_all = np.concatenate([c["sc"] for c in chunks], axis=0)
        tsc_list = [float(c["t_scale"]) for c in chunks]
        sc_u8, g_sc = renormalize_chunked_scales(sc_all, tsc_list, M, K, int(chunks[0]["shape"][0]))
        tscale_names.append(gguf_name)
        tscale_vals.append(g_sc)
        ttype = {"rdna_v4_64": RDNA_TYPE_V4_64, "rdna_q2u": RDNA_TYPE_Q2U, "rdna_s4_8b": RDNA_TYPE_S4_8B, "rdna_q4i": RDNA_TYPE_Q4I, "rdna_q3g_perm": RDNA_TYPE_Q3G_PERM}[efmt]
        bpb = {RDNA_TYPE_V4_64: 52, RDNA_TYPE_Q2U: 68, RDNA_TYPE_S4_8B: 68, RDNA_TYPE_Q4I: 132, RDNA_TYPE_Q3G_PERM: 100}[ttype]
        reg(gguf_name, (K, M), ttype, (M * K // 256) * bpb, ("chunked", pt_name, efmt, sc_u8))

    reg_chunked_pt("token_embd.pt", "token_embd.weight")
    reg_chunked_pt("lm_head.pt", "output.weight")
    on_arr = np.ascontiguousarray(manifest["output_norm"], dtype=np.float32)
    reg("output_norm.weight", (d_model,), GGML_TYPE_F32, on_arr.nbytes, ("raw_arr", on_arr))

    small_name_map = {
        "attn_norm": "attn_norm.weight",
        "post_attn_norm": "post_attention_norm.weight",
        "q_norm": "attn_q_norm.weight",
        "k_norm": "attn_k_norm.weight",
        "ssm_alpha": "ssm_alpha.weight",
        "ssm_beta": "ssm_beta.weight",
        "ssm_conv1d": "ssm_conv1d.weight",
        "ssm_dt_bias": "ssm_dt.bias",
        "ssm_a": "ssm_a",
        "ssm_norm": "ssm_norm.weight",
    }
    for il in range(n_layer):
        lp = fmt_dir / f"layer_{il:02d}.pt"
        ld = torch.load(lp, map_location="cpu", weights_only=False)
        p = f"blk.{il}."
        for k_lin, meta in ld["packed"].items():
            M_l, K_l = meta["shape"]
            efmt = meta["fmt"]
            gname = k_lin if k_lin.startswith("blk.") else (p + k_lin)
            tscale_names.append(gname)
            tscale_vals.append(float(meta["t_scale"]))
            ttype = {"rdna_v4_64": RDNA_TYPE_V4_64, "rdna_q2u": RDNA_TYPE_Q2U, "rdna_s4_8b": RDNA_TYPE_S4_8B, "rdna_q4i": RDNA_TYPE_Q4I, "rdna_q3g_perm": RDNA_TYPE_Q3G_PERM}[efmt]
            bpb = {RDNA_TYPE_V4_64: 52, RDNA_TYPE_Q2U: 68, RDNA_TYPE_S4_8B: 68, RDNA_TYPE_Q4I: 132, RDNA_TYPE_Q3G_PERM: 100}[ttype]
            reg(gname, (K_l, M_l), ttype, (M_l * K_l // 256) * bpb, ("layer_q", il, k_lin))
        for s_k, arr in ld["small"].items():
            a = np.ascontiguousarray(arr, dtype=np.float32)
            dims_gguf = tuple(int(d) for d in reversed(a.shape))
            reg(p + small_name_map[s_k], dims_gguf, GGML_TYPE_F32, a.nbytes, ("layer_sm", il, s_k))

    raw_kvs = read_raw_gguf_kvs(base_gguf) if base_gguf is not None else [
        _kv_str("general.architecture", "qwen35"),
        _kv_str("general.name", "Huihui-Qwen3.8-27B-abliterated-RDNA"),
        _kv_u32("general.alignment", 32),
        _kv_u32("qwen35.block_count", n_layer),
        _kv_u32("qwen35.embedding_length", d_model),
        _kv_u32("qwen35.feed_forward_length", d_ff),
        _kv_u32("qwen35.attention.head_count", n_head),
        _kv_u32("qwen35.attention.head_count_kv", n_kv),
        _kv_u32("qwen35.attention.key_length", head_dim),
        _kv_u32("qwen35.rope.dimension_count", rope_dim),
        _kv_f32("qwen35.rope.freq_base", rope_base),
        _kv_f32("qwen35.attention.layer_norm_rms_epsilon", rms_eps),
        _kv_u32("qwen35.full_attention_interval", fa_int),
        _kv_u32("qwen35.ssm.inner_size", gdn_inner),
        _kv_u32("qwen35.ssm.state_size", gdn_hd),
        _kv_u32("qwen35.ssm.group_count", gdn_nk),
        _kv_u32("qwen35.ssm.time_step_rank", gdn_nv),
        _kv_u32("qwen35.ssm.conv_kernel", gdn_conv),
    ]
    if base_gguf is None and tokenizer_gguf is not None and tokenizer_gguf.exists():
        tok_kvs = read_raw_gguf_kvs(tokenizer_gguf, only_prefix="tokenizer.")
        print(f"  Embedding {len(tok_kvs)} tokenizer.* KVs from {tokenizer_gguf.name}", flush=True)
        raw_kvs = raw_kvs + tok_kvs
    ftype = {
        "rdna_v4_64": RDNA_TYPE_V4_64, "rdna_q2u": RDNA_TYPE_Q2U,
        "rdna_s4_8b": RDNA_TYPE_S4_8B, "rdna_q4i": RDNA_TYPE_Q4I,
        "rdna_q3g_perm": RDNA_TYPE_Q3G_PERM,
        "rdna_s4_antiloop_24": RDNA_TYPE_S4_8B,
        "rdna_q3_mix": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q3_eq": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q28_eq": RDNA_TYPE_Q3G_PERM,
        "rdna_dp_q25_eq": RDNA_TYPE_Q3G_PERM,
    }.get(fmt, RDNA_TYPE_Q2U)
    all_kvs = raw_kvs + [
        _kv_u32("general.file_type", ftype),
        _kv_u32("rdnaq.version", 1),
        _kv_u32("rdnaq.hadamard_block_size", int(manifest.get("block_size", 512))),
        _kv_bool("rdnaq.tied_output", False),
        _kv_bool("rdnaq.gdn_grouped_heads", True),
        _kv_arr_i32("rdnaq.sign_widths", sign_widths),
        _kv_arr_i32("rdnaq.sign_values", sign_vals),
        _kv_arr_u32("rdnaq.v4_64_lut32", lut32),
        _kv_arr_u32("rdnaq.s4_8b_shape16", shape16),
        _kv_arr_str("rdnaq.tscale_names", tscale_names),
        _kv_arr_f32("rdnaq.tscale_values", tscale_vals),
    ]

    # Pass 2: Stream tensor payloads directly to disk!
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    cached_layer = (-1, None)
    with out_gguf.open("wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(tensor_metas), len(all_kvs)))
        for kv in all_kvs:
            out.write(kv)
        for name, dims, ttype, toff in tensor_metas:
            nb = name.encode("utf-8")
            out.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", ttype, toff))
        hpad = (-out.tell()) & 31
        if hpad:
            out.write(b"\x00" * hpad)

        for name, (pad, nbytes, spec) in tensor_sources:
            if pad:
                out.write(b"\x00" * pad)
            kind = spec[0]
            if kind == "raw_arr":
                blob = spec[1].tobytes()
            elif kind == "chunked":
                _, pt_name, efmt, sc_u8 = spec
                obj = torch.load(fmt_dir / pt_name, map_location="cpu", weights_only=False)
                codes_all = np.concatenate([c["codes"] for c in obj["chunks"]], axis=0)
                _, blob = pack_meta_blob(efmt, codes_all, sc_u8)
            elif kind == "layer_q":
                _, il, k_lin = spec
                if cached_layer[0] != il:
                    cached_layer = (il, torch.load(fmt_dir / f"layer_{il:02d}.pt", map_location="cpu", weights_only=False))
                meta = cached_layer[1]["packed"][k_lin]
                _, blob = pack_meta_blob(meta["fmt"], meta["codes"], meta["sc"])
            elif kind == "layer_sm":
                _, il, s_k = spec
                if cached_layer[0] != il:
                    cached_layer = (il, torch.load(fmt_dir / f"layer_{il:02d}.pt", map_location="cpu", weights_only=False))
                blob = np.ascontiguousarray(cached_layer[1]["small"][s_k], dtype=np.float32).tobytes()
            else:
                raise ValueError(kind)
            assert len(blob) == nbytes, f"Byte size mismatch on {name}: {len(blob)} != {nbytes}"
            out.write(blob)

    print(f"[PACKED 27B] {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) in {time.time()-t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdnaq", type=str, default="", help="0.8B single-file .rdnaq checkpoint")
    ap.add_argument("--from-27b-dir", type=str, default="", help="27B Colab format directory (manifest_meta.pt + layer_*.pt)")
    ap.add_argument("--base-gguf", type=str, default="", help="Base GGUF for tokenizer/KV metadata (required for 0.8B, optional for 27B)")
    ap.add_argument("--tokenizer-gguf", type=str, default="", help="Reference Qwen3.5 GGUF to copy tokenizer.* KVs from (keeps 27B arch hyperparams!)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    if args.from_27b_dir:
        convert_27b_dir_to_gguf(
            Path(args.from_27b_dir),
            Path(args.out),
            Path(args.base_gguf) if args.base_gguf else None,
            Path(args.tokenizer_gguf) if args.tokenizer_gguf else None,
        )
    elif args.rdnaq:
        assert args.base_gguf, "--base-gguf is required for 0.8B .rdnaq conversion"
        convert_08b_rdnaq_to_gguf(Path(args.rdnaq), Path(args.base_gguf), Path(args.out))
    else:
        ap.error("Provide either --rdnaq or --from-27b-dir")
    return 0


if __name__ == "__main__":
    sys.exit(main())
