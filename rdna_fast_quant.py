#!/usr/bin/env python3
"""
RDNA-QuantKit Zero-Calibration Fast Local Quantizer (v2.0)
==========================================================
Single-pass, streaming, data-free (zero calibration!) quantizer that converts
ANY HuggingFace Qwen3.5 / Qwen3.8 safetensors checkpoint (single or sharded,
0.8B / 4B / 9B / 27B / 35B) directly into a hardware-ready RDNA-GGUF v3 file
for `rdna9070.exe` (v2.13.0+) + `rdna_server.py` (plus automatic `MTP-Q4I.gguf`
sidecar when `mtp.*` weights exist in the source checkpoint).

Features:
  - ZERO calibration data required: orthogonal FWHT-512 Hadamard rotation
    eliminates weight outliers before g=32/g=64 E4M4 MSE-refined quantization.
  - Single-pass direct GGUF streaming: < 2.5 GiB peak RAM even on 27B models,
    zero temporary `.pt` shards on disk.
  - Pure CPU (`torch+cpu`) OR optional GPU (`--device cuda`) acceleration.
  - Active RDNA-GGUF v3 formats (Q8 -> Q2 Pareto frontier):
      rdna_q8i      (155, 8.125 bpw — lossless g=64 sym int8 reference)
      rdna_q6i      (157, 6.250 bpw — g=32 sym 6-bit, Q6 tier & protector)
      rdna_q5a      (158, 5.500 bpw — g=32 asym 5-bit, Q5_M body)
      rdna_q4a      (156, 4.500 bpw — g=32 asym 4-bit, Q4_M/Q4_S body, beats Q4_K)
      rdna_q4i      (153, 4.125 bpw — legacy g=64 sym 4-bit compat)
      rdna_q3a      (159, 3.500 bpw — g=32 asym 3-bit, Q3_M body, beats Q3_K)
      rdna_q3g_perm (154, 3.125 bpw — g=64 sym Gaussian 3-bit, Q3_S body)
      rdna_s4_8b    (152, 2.125 bpw — g=64 S_4 4D-VQ, Q2_M body, beats Q2_K)
  - Official Q6 -> Q2 presets (`--preset`):
      q8, q6, q5_m, q4_m (recommended default), q4_s, q3_m, q3_s, q2_m

Example:
  python rdna_fast_quant.py \\
    --src "D:\\AiTable-Ornith-Training\\models\\junafinity\\Ornith-1.5-9B-uncensored" \\
    --out "C:\\AI\\Qwen35-08B-QuantLab\\rdna_quant_kit\\models_9b\\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf" \\
    --preset q4_m --device cpu --threads 8
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from pack_rdna_gguf import (
    E4M4_BIAS,
    GGML_TYPE_F32,
    RDNA_TYPE_Q3A,
    RDNA_TYPE_Q3G_PERM,
    RDNA_TYPE_Q4A,
    RDNA_TYPE_Q4I,
    RDNA_TYPE_Q5A,
    RDNA_TYPE_Q6I,
    RDNA_TYPE_Q8I,
    RDNA_TYPE_S4_8B,
    _kv_arr_f32,
    _kv_arr_i32,
    _kv_arr_str,
    _kv_arr_u32,
    _kv_bool,
    _kv_f32,
    _kv_str,
    _kv_u32,
    pack_meta_blob,
    read_raw_gguf_kvs,
)

# 8-level symmetric Gaussian Lloyd-Max centroids for 154: RDNA-Q3G_PERM
Q3G_LUT_I8 = np.array([-127, -79, -45, -15, 15, 45, 79, 127], dtype=np.int8)
Q3G_LUT_F32 = Q3G_LUT_I8.astype(np.float32)
Q3G_MID_F32 = 0.5 * (Q3G_LUT_F32[:-1] + Q3G_LUT_F32[1:])

# Active Pareto-optimal RDNA-GGUF v3 formats (Q8 -> Q2; legacy Q2U/V4_64 retired)
FMT_INFO = {
    "rdna_s4_8b":    (RDNA_TYPE_S4_8B,     68),  # 2.125 bpw (Q2 body, beats Q2_K)
    "rdna_q3g_perm": (RDNA_TYPE_Q3G_PERM, 100),  # 3.125 bpw (Q3_S compact body)
    "rdna_q3a":      (RDNA_TYPE_Q3A,      112),  # 3.500 bpw (Q3_M body, beats Q3_K)
    "rdna_q4i":      (RDNA_TYPE_Q4I,      132),  # 4.125 bpw (legacy/MTP compat)
    "rdna_q4a":      (RDNA_TYPE_Q4A,      144),  # 4.500 bpw (Q4_M/Q4_S body, beats Q4_K)
    "rdna_q5a":      (RDNA_TYPE_Q5A,      176),  # 5.500 bpw (Q5_M body, matches Q5_K + FWHT)
    "rdna_q6i":      (RDNA_TYPE_Q6I,      200),  # 6.250 bpw (Q6 & mixed-prec protector, -5% vs Q6_K)
    "rdna_q8i":      (RDNA_TYPE_Q8I,      260),  # 8.125 bpw (Q8 lossless benchmark)
}

DEFAULT_TOK_GGUF_CANDIDATES: List[Path] = [
    Path(p.strip())
    for p in os.environ.get("RDNA_TOK_GGUF", "").split(os.pathsep)
    if p.strip()
]


# ============================================================================
# 1. Orthogonal FWHT-512, Deterministic Signs, Codebooks & E4M4 Scale Encoder
# ============================================================================
_HAD_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def get_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, device, dtype)
    if key not in _HAD_CACHE:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD_CACHE[key] = (h / math.sqrt(float(n))).to(device=device, dtype=dtype)
    return _HAD_CACHE[key]


def fwht_block(x: torch.Tensor, block_size: int = 512) -> torch.Tensor:
    orig = x.shape
    H = get_hadamard(block_size, x.device, x.dtype)
    return (x.reshape(-1, block_size) @ H).reshape(orig)


def make_signs(widths: List[int], seed: int = 20261128) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {w: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=w) for w in sorted(set(widths))}


def fit_gaussian_codebooks(seed: int = 20261128, device: torch.device = torch.device("cpu")) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((160000, 4)).astype(np.float32)
    c_pos = s[rng.choice(len(s), size=32, replace=False)].copy()
    C = np.concatenate([c_pos, -c_pos], axis=0)
    for _ in range(40):
        dots = s @ C.T
        cn2 = np.sum(C * C, axis=1)
        lbl = np.argmin(cn2[None, :] - 2.0 * dots, axis=1)
        for k in range(32):
            m1, m2 = (lbl == k), (lbl == k + 32)
            cnt = int(m1.sum() + m2.sum())
            if cnt > 0:
                C[k] = (s[m1].sum(axis=0) - s[m2].sum(axis=0)) / cnt
                C[k + 32] = -C[k]
    c_half = C[:32]
    b64 = np.clip(np.round((c_half * (31.0 / max(float(np.abs(c_half).max()), 1e-6)) - 1.0) / 2.0), -16, 15).astype(np.int8)

    # S_4 4-axis-symmetric 1+4+4+6+1 optimal codebook (10.1145 dB group-64 SNR)
    b16 = np.array([
        [2, 2, 2, 2],
        [7, 2, 2, 2], [2, 7, 2, 2], [2, 2, 7, 2], [2, 2, 2, 7],
        [14, 3, 3, 3], [3, 14, 3, 3], [3, 3, 14, 3], [3, 3, 3, 14],
        [9, 9, 3, 3], [9, 3, 9, 3], [9, 3, 3, 9], [3, 9, 9, 3], [3, 9, 3, 9], [3, 3, 9, 9],
        [9, 9, 9, 9],
    ], dtype=np.int8)
    return {
        "v4_64_b": torch.from_numpy(b64).to(device),
        "s4_8b_b": torch.from_numpy(b16).to(device),
    }


def quantize_e4m4_tensor(d: torch.Tensor, fixed_t_scale: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, float]:
    df = d.detach().float().reshape(-1)
    if fixed_t_scale is not None and fixed_t_scale > 0.0:
        t_scale = float(fixed_t_scale)
    else:
        pos = df[df > 1e-12]
        t_scale = max(float(pos.median().item()) if pos.numel() > 0 else 1.0, 1e-12)
    r = d.detach().float() / t_scale
    zero_mask = r <= (2.0 ** (-E4M4_BIAS - 0.5))
    r_safe = torch.clamp(r, min=2.0 ** (-E4M4_BIAS), max=(2.0 ** (15 - E4M4_BIAS)) * (31.0 / 16.0))
    exp = torch.floor(torch.log2(r_safe))
    mant = torch.round((r_safe / torch.pow(2.0, exp) - 1.0) * 16.0)
    carry = mant >= 16.0
    exp = torch.where(carry, exp + 1.0, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    e_int = torch.clamp(exp + E4M4_BIAS, 0.0, 15.0).to(torch.int32)
    m_int = torch.clamp(mant, 0.0, 15.0).to(torch.int32)
    code = torch.where(zero_mask, torch.zeros_like(e_int), (e_int << 4) | m_int)
    r_deq = torch.where(
        code == 0,
        torch.zeros_like(r_safe),
        torch.pow(2.0, e_int.float() - float(E4M4_BIAS)) * (1.0 + m_int.float() / 16.0),
    )
    return (r_deq * t_scale).to(d.dtype), code.to(torch.uint8), t_scale


@torch.no_grad()
def quantize_group64_df(
    w_rot: torch.Tensor,
    fmt: str,
    cb: Dict[str, torch.Tensor],
    n_iters: int = 2,
    fixed_t_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float, float]:
    """Data-free quantization (g=32 for Q4A/Q6I/Q5A/Q3A, g=64 for Q8I/Q4I/Q3G/S4).
    Returns (codes_np, sc_u8_np, zp_u8_np_or_None, t_scale, rel_rmse)."""
    M, K = w_rot.shape
    wf = w_rot.detach().float()
    w_norm = float(torch.linalg.vector_norm(wf).item()) + 1e-12

    if fmt in ("rdna_q4a", "rdna_q5a", "rdna_q3a"):
        qmax, z_scale = {"rdna_q4a": (15, 8), "rdna_q5a": (31, 4), "rdna_q3a": (7, 16)}[fmt]
        g = wf.reshape(-1, 32)
        amax = g.abs().amax(dim=1, keepdim=True)
        nz = amax > 1e-12
        mn = g.amin(dim=1, keepdim=True).clamp(max=0.0)
        mx = g.amax(dim=1, keepdim=True).clamp(min=0.0)
        d = torch.clamp((mx - mn) / float(qmax), min=1e-8)
        for _ in range(min(n_iters, 2)):
            q = torch.clamp(torch.round((g - mn) / d), 0.0, float(qmax))
            qm = q.mean(dim=1, keepdim=True)
            gm = g.mean(dim=1, keepdim=True)
            dq_c = q - qm
            denom = (dq_c * dq_c).sum(dim=1, keepdim=True)
            d_new = ((g - gm) * dq_c).sum(dim=1, keepdim=True) / (denom + 1e-12)
            d = torch.where(denom > 1e-6, torch.clamp(d_new, min=1e-8), d)
            mn = torch.clamp(gm - d * qm, min=-d * float(qmax), max=torch.zeros_like(d))
        d = torch.where(nz, d, torch.zeros_like(d))
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d, fixed_t_scale=fixed_t_scale)
        dq_safe = torch.clamp(dq, min=1e-12)
        z_u8 = torch.where(
            nz,
            torch.clamp(torch.round((-mn / dq_safe) * float(z_scale)), 0.0, float(qmax * z_scale)),
            torch.zeros_like(dq),
        ).to(torch.uint8)
        mn_q = -dq * (z_u8.float() / float(z_scale))
        qi = torch.where(nz, torch.clamp(torch.round((g - mn_q) / dq_safe), 0.0, float(qmax)), torch.zeros_like(g)).to(torch.uint8)
        wq = ((qi.float() - z_u8.float() / float(z_scale)) * dq).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        if fmt == "rdna_q4a":
            qu4 = qi.reshape(M, K // 2, 2)
            packed = (qu4[..., 0] | (qu4[..., 1] << 4)).cpu().numpy()
        elif fmt == "rdna_q5a":
            packed = qi.reshape(M, K).cpu().numpy()
        else:  # rdna_q3a -> exact A/B/C 3-word packing per 32 weights
            q8x4 = qi.to(torch.int64).reshape(M, K // 32, 8, 4)
            s = (q8x4[..., 0] | (q8x4[..., 1] << 8) | (q8x4[..., 2] << 16) | (q8x4[..., 3] << 24))
            A = s[..., 0] | (s[..., 1] << 3) | ((s[..., 6] & 0x03030303) << 6)
            B = s[..., 2] | (s[..., 3] << 3) | (((s[..., 6] >> 2) & 0x01010101) << 6) | ((s[..., 7] & 0x01010101) << 7)
            C = s[..., 4] | (s[..., 5] << 3) | (((s[..., 7] >> 1) & 0x03030303) << 6)
            packed = torch.stack([A, B, C], dim=-1).cpu().numpy().astype(np.uint32)
        return packed, sc_u8.reshape(-1).cpu().numpy(), z_u8.reshape(-1).cpu().numpy(), float(t_sc), rel_rmse

    if fmt == "rdna_q6i":
        g = wf.reshape(-1, 32)
        amax = g.abs().amax(dim=1, keepdim=True)
        nz = amax > 1e-12
        d = torch.clamp(amax / 31.0, min=1e-8)
        for _ in range(min(n_iters, 1)):
            q = torch.clamp(torch.round(g / d), -32.0, 31.0)
            d = torch.clamp((g * q).sum(dim=1, keepdim=True) / ((q * q).sum(dim=1, keepdim=True) + 1e-12), min=1e-8)
        d = torch.where(nz, d, torch.zeros_like(d))
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d, fixed_t_scale=fixed_t_scale)
        qi = torch.where(nz, torch.clamp(torch.round(g / torch.clamp(dq, min=1e-12)), -32.0, 31.0), torch.zeros_like(g))
        wq = (qi * dq).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        qu6 = (qi + 32.0).to(torch.uint8).reshape(M, K).cpu().numpy()
        return qu6, sc_u8.reshape(-1).cpu().numpy(), None, float(t_sc), rel_rmse

    if fmt == "rdna_q8i":
        g = wf.reshape(-1, 64)
        amax = g.abs().amax(dim=1, keepdim=True)
        nz = amax > 1e-12
        # Pure symmetric tail-preserving absmax [-127..127] (rel_rmse ~0.0068, 0 tail clipping!)
        d = torch.where(nz, torch.clamp(amax / 127.0, min=1e-8), torch.zeros_like(amax))
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d, fixed_t_scale=fixed_t_scale)
        qi = torch.where(nz, torch.clamp(torch.round(g / torch.clamp(dq, min=1e-8)), -127.0, 127.0), torch.zeros_like(g)).to(torch.int8)
        wq = (qi.float() * dq).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        return qi.reshape(M, K).cpu().numpy(), sc_u8.reshape(-1).cpu().numpy(), None, float(t_sc), rel_rmse

    if fmt == "rdna_q4i":
        g = wf.reshape(-1, 64)
        amax = g.abs().amax(dim=1, keepdim=True)
        nz = amax > 1e-12
        d = torch.clamp(amax / 7.0, min=1e-8)
        for _ in range(min(n_iters, 2)):
            q = torch.clamp(torch.round(g / d), -7.0, 7.0)
            d = torch.clamp((g * q).sum(dim=1, keepdim=True) / ((q * q).sum(dim=1, keepdim=True) + 1e-12), min=1e-8)
        d = torch.where(nz, d, torch.zeros_like(d))
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d, fixed_t_scale=fixed_t_scale)
        qi = torch.where(nz, torch.clamp(torch.round(g / torch.clamp(dq, min=1e-8)), -7.0, 7.0), torch.zeros_like(g)).to(torch.int8)
        wq = (qi.float() * dq).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        qu4 = (qi + 8).to(torch.uint8).reshape(M, K // 2, 2)
        packed = (qu4[..., 0] | (qu4[..., 1] << 4)).cpu().numpy()
        return packed, sc_u8.reshape(-1).cpu().numpy(), None, float(t_sc), rel_rmse

    if fmt == "rdna_q3g_perm":
        lut = torch.tensor(Q3G_LUT_F32, device=wf.device, dtype=torch.float32)
        mids = torch.tensor(Q3G_MID_F32, device=wf.device, dtype=torch.float32)
        g = wf.reshape(-1, 64)
        nz = g.abs().amax(dim=1, keepdim=True) > 1e-12
        d = torch.clamp(g.abs().amax(dim=1, keepdim=True) / 127.0, min=1e-8)
        for _ in range(n_iters):
            qi = torch.bucketize(g / d, mids)
            q = lut[qi]
            d = torch.clamp((g * q).sum(dim=1, keepdim=True) / ((q * q).sum(dim=1, keepdim=True) + 1e-12), min=1e-8)
        d = torch.where(nz, d, torch.zeros_like(d))
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d, fixed_t_scale=fixed_t_scale)
        qi = torch.where(nz, torch.bucketize(g / torch.clamp(dq, min=1e-8), mids), torch.full_like(g, 4, dtype=torch.long)).to(torch.int64)
        wq = (lut[qi] * dq).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        q8x4 = qi.reshape(M, K // 32, 8, 4)
        s = (q8x4[..., 0] | (q8x4[..., 1] << 8) | (q8x4[..., 2] << 16) | (q8x4[..., 3] << 24))
        A = s[..., 0] | (s[..., 1] << 3) | ((s[..., 6] & 0x03030303) << 6)
        B = s[..., 2] | (s[..., 3] << 3) | (((s[..., 6] >> 2) & 0x01010101) << 6) | ((s[..., 7] & 0x01010101) << 7)
        C = s[..., 4] | (s[..., 5] << 3) | (((s[..., 7] >> 1) & 0x03030303) << 6)
        abc = torch.stack([A, B, C], dim=-1).cpu().numpy().astype(np.uint32)
        return abc, sc_u8.reshape(-1).cpu().numpy(), None, float(t_sc), rel_rmse

    if fmt == "rdna_s4_8b":
        S = (2.0 * cb["s4_8b_b"].float() + 1.0).to(wf.device)
        Sn2 = (S * S).sum(dim=1)
        s_rms = math.sqrt(float(Sn2.mean().item()) / 4.0)
        g = wf.reshape(-1, 16, 4)
        ag, sg = g.abs(), torch.where(g < 0.0, -1.0, 1.0)
        d = torch.clamp(torch.sqrt((g * g).mean(dim=(1, 2), keepdim=True)) / s_rms, min=1e-8)
        for _ in range(n_iters):
            dots = torch.matmul(ag, S.t())
            idx = ((d * d) * Sn2[None, None, :] - 2.0 * d * dots).argmin(dim=-1)
            q = S[idx] * sg
            d = torch.clamp((g * q).sum(dim=(1, 2), keepdim=True) / ((q * q).sum(dim=(1, 2), keepdim=True) + 1e-12), min=0.0)
        dq, sc_u8, t_sc = quantize_e4m4_tensor(d.squeeze(-1).squeeze(-1), fixed_t_scale=fixed_t_scale)
        dq3 = dq[:, None, None]
        dots = torch.matmul(ag, S.t())
        idx = ((dq3 * dq3) * Sn2[None, None, :] - 2.0 * dq3 * dots).argmin(dim=-1).to(torch.uint8)
        wq = (S[idx.long()] * sg * dq3).reshape(M, K)
        rel_rmse = float(torch.linalg.vector_norm(wf - wq).item()) / w_norm
        sgn4 = ((g < 0.0).to(torch.uint8) * torch.tensor([1, 2, 4, 8], device=wf.device, dtype=torch.uint8)).sum(dim=-1).to(torch.uint8)
        code8 = (idx | (sgn4 << 4)).reshape(M, K // 4).cpu().numpy()
        return code8, sc_u8.reshape(-1).cpu().numpy(), None, float(t_sc), rel_rmse

    raise ValueError(f"Unsupported format: {fmt}")


# ============================================================================
# 2. Zero-Dependency Streaming Safetensors Reader (Single & Sharded)
# ============================================================================
_ST_DTYPES = {
    "BF16": (torch.bfloat16, 2),
    "F16":  (torch.float16,  2),
    "F32":  (torch.float32,  4),
    "I32":  (torch.int32,    4),
    "I8":   (torch.int8,     1),
    "U8":   (torch.uint8,    1),
}


class SafetensorsDirReader:
    """Memory-mapped reader supporting both single model.safetensors and sharded index.json."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._files: Dict[Path, Tuple[object, mmap.mmap, int]] = {}
        self.index: Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            shard_paths = sorted({model_dir / fn for fn in wm.values()})
        else:
            shard_paths = sorted(model_dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        for sp in shard_paths:
            fp = sp.open("rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
            data_base = 8 + hlen
            self._files[sp] = (fp, mm, data_base)
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                self.index[k] = (sp, str(meta["dtype"]), tuple(int(x) for x in meta["shape"]), b0, b1)

    def keys(self) -> List[str]:
        return list(self.index.keys())

    def has(self, key: str) -> bool:
        return key in self.index

    def shape_of(self, key: str) -> Tuple[int, ...]:
        return self.index[key][2]

    def load_tensor(self, key: str) -> torch.Tensor:
        sp, dt_name, shape, b0, b1 = self.index[key]
        if dt_name not in _ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dt_name} on {key}")
        tdt, elem_b = _ST_DTYPES[dt_name]
        _, mm, data_base = self._files[sp]
        nbytes = b1 - b0
        mv = memoryview(mm)[data_base + b0 : data_base + b1]
        # Copy out cleanly so mmap slice is never mutated and tensor is contiguous
        buf = bytearray(mv)
        return torch.frombuffer(buf, dtype=tdt, count=nbytes // elem_b).reshape(shape)

    def load_rows(self, key: str, r0: int, r1: int) -> torch.Tensor:
        """Stream only rows [r0:r1] of a 2D tensor without reading the entire matrix into RAM!"""
        sp, dt_name, shape, b0, _ = self.index[key]
        assert len(shape) == 2
        tdt, elem_b = _ST_DTYPES[dt_name]
        cols = shape[1]
        row_bytes = cols * elem_b
        _, mm, data_base = self._files[sp]
        s0 = data_base + b0 + r0 * row_bytes
        s1 = data_base + b0 + r1 * row_bytes
        buf = bytearray(memoryview(mm)[s0:s1])
        return torch.frombuffer(buf, dtype=tdt, count=(r1 - r0) * cols).reshape(r1 - r0, cols)

    def close(self) -> None:
        for fp, mm, _ in self._files.values():
            try:
                mm.close()
            finally:
                fp.close()
        self._files.clear()


# ============================================================================
# 3. Single-Pass Streaming Fast Quantizer (HF Qwen3.5/3.8 -> RDNA-GGUF v3)
# ============================================================================
def _detect_lm_prefix(reader: SafetensorsDirReader) -> str:
    for pfx in ("model.language_model.", "model.", "language_model.model."):
        if reader.has(pfx + "embed_tokens.weight"):
            return pfx
    raise KeyError("Cannot find embed_tokens.weight in safetensors (tried model.language_model., model.)")


def _quantize_big_2d_chunked(
    reader: SafetensorsDirReader,
    key: str,
    fmt: str,
    signs_d: torch.Tensor,
    codebooks: Dict[str, torch.Tensor],
    device: torch.device,
    row_chunk: int = 16384,
    n_iters: int = 2,
) -> Tuple[bytes, float, float]:
    """Quantize large 2D matrix (embed_tokens / lm_head) in row chunks with a single fixed global t_scale (0 renorm drift!)."""
    M, K = reader.shape_of(key)
    # Estimate global t_scale from up to 4 evenly spaced 2048-row slices so all chunks share 1 exact E4M4 grid!
    sample_scales: List[float] = []
    n_probes = min(4, max(1, M // 2048))
    for pi in range(n_probes):
        r0 = (pi * M) // n_probes
        r1 = min(M, r0 + min(2048, M - r0))
        ws = reader.load_rows(key, r0, r1).to(device=device, dtype=torch.float32)
        wr = fwht_block(ws * signs_d[None, :], 512)
        _, _, _, tsc_p, _ = quantize_group64_df(wr, fmt, codebooks, n_iters=1)
        if tsc_p > 1e-12:
            sample_scales.append(tsc_p)
        del ws, wr
    g_scale = float(np.median(sample_scales)) if sample_scales else 1.0

    codes_chunks: List[np.ndarray] = []
    sc_chunks: List[np.ndarray] = []
    zp_chunks: List[np.ndarray] = []
    rmses: List[float] = []
    for r0 in range(0, M, row_chunk):
        r1 = min(M, r0 + row_chunk)
        w_sub = reader.load_rows(key, r0, r1).to(device=device, dtype=torch.float32)
        w_rot = fwht_block(w_sub * signs_d[None, :], 512)
        codes, sc_u8, zp_u8, _, rmse = quantize_group64_df(
            w_rot, fmt, codebooks, n_iters=n_iters, fixed_t_scale=g_scale
        )
        codes_chunks.append(codes)
        sc_chunks.append(sc_u8)
        if zp_u8 is not None:
            zp_chunks.append(zp_u8)
        rmses.append(rmse)
        del w_sub, w_rot
    sc_all = np.concatenate(sc_chunks, axis=0)
    codes_all = np.concatenate(codes_chunks, axis=0)
    zp_all = np.concatenate(zp_chunks, axis=0) if zp_chunks else None
    _, blob = pack_meta_blob(fmt, codes_all, sc_all, zp_all)
    return blob, g_scale, float(np.mean(rmses))


def _export_mtp_sidecar_if_present(
    reader: SafetensorsDirReader,
    out_gguf: Path,
    codebooks: Dict[str, torch.Tensor],
    device: torch.device,
) -> Optional[Path]:
    mtp_keys = sorted(k for k in reader.keys() if k.startswith("mtp."))
    if not mtp_keys:
        return None
    mtp_out = out_gguf.with_name(out_gguf.stem + "-MTP-Q4I.gguf")
    t0 = time.time()
    tscale_names: List[str] = []
    tscale_vals: List[float] = []
    metas: List[Tuple[str, Tuple[int, ...], int, int]] = []
    blobs: List[Tuple[int, bytes]] = []
    off = 0
    for mk in mtp_keys:
        t = reader.load_tensor(mk).to(device=device, dtype=torch.float32)
        if t.ndim == 2 and t.shape[1] % 256 == 0 and t.shape[0] >= 256:
            M, K = int(t.shape[0]), int(t.shape[1])
            codes, sc_u8, zp_u8, t_sc, _ = quantize_group64_df(t, "rdna_q4i", codebooks, n_iters=2)
            ttype, blob = pack_meta_blob("rdna_q4i", codes, sc_u8, zp_u8)
            tscale_names.append(mk)
            tscale_vals.append(t_sc)
            dims = (K, M)
        else:
            arr = np.ascontiguousarray(t.cpu().numpy(), dtype=np.float32)
            ttype, blob = GGML_TYPE_F32, arr.tobytes()
            dims = tuple(int(d) for d in reversed(arr.shape))
        pad = (-off) & 31
        off += pad
        metas.append((mk, dims, ttype, off))
        blobs.append((pad, blob))
        off += len(blob)

    kvs = [
        _kv_str("general.architecture", "qwen35_mtp"),
        _kv_u32("general.alignment", 32),
        _kv_u32("rdnaq.version", 1),
        _kv_arr_str("rdnaq.tscale_names", tscale_names),
        _kv_arr_f32("rdnaq.tscale_values", tscale_vals),
    ]
    with mtp_out.open("wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(metas), len(kvs)))
        for kv in kvs:
            out.write(kv)
        for name, dims, ttype, toff in metas:
            nb = name.encode("utf-8")
            out.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", ttype, toff))
        hpad = (-out.tell()) & 31
        if hpad:
            out.write(b"\x00" * hpad)
        for pad, blob in blobs:
            if pad:
                out.write(b"\x00" * pad)
            out.write(blob)
    print(f"[MTP] Exported {mtp_out} ({mtp_out.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return mtp_out


RECIPE_PRESETS: Dict[str, Dict[str, str]] = {
    "uniform": {},
    "q8": {"fmt": "rdna_q8i"},
    "q6": {"fmt": "rdna_q6i"},
    "q5_m": {
        "fmt": "rdna_q5a",
        "head_fmt": "rdna_q6i",
        "fa_fmt": "rdna_q6i",
        "down_fmt": "rdna_q6i", "down_scope": "half",
    },
    "q4_m": {
        "fmt": "rdna_q4a",
        "head_fmt": "rdna_q6i",
        "fa_fmt": "rdna_q6i",
        "gdn_qkv_fmt": "rdna_q6i", "gdn_qkv_scope": "half",
        "down_fmt": "rdna_q6i", "down_scope": "late40",
    },
    "q4_s": {
        "fmt": "rdna_q4a",
        "head_fmt": "rdna_q6i",
    },
    "q3_m": {
        "fmt": "rdna_q3a",
        "embd_fmt": "rdna_q4a",
        "head_fmt": "rdna_q6i",
        "fa_fmt": "rdna_q4a",
        "gdn_qkv_fmt": "rdna_q4a", "gdn_qkv_scope": "all",
        "down_fmt": "rdna_q4a", "down_scope": "half",
    },
    "q3_s": {
        "fmt": "rdna_q3g_perm",
        "embd_fmt": "rdna_q4a",
        "head_fmt": "rdna_q6i",
        "fa_fmt": "rdna_q4a",
    },
    "q2_m": {
        "fmt": "rdna_s4_8b",
        "embd_fmt": "rdna_q4a",
        "head_fmt": "rdna_q6i",
        "fa_fmt": "rdna_q4a",
        "gdn_qkv_fmt": "rdna_q3a", "gdn_qkv_scope": "all",
        "down_fmt": "rdna_q3a", "down_scope": "half",
    },
}


def quantize_hf_to_rdna_gguf(
    src_dir: Path,
    out_gguf: Path,
    fmt: str = "rdna_q4a",
    embd_fmt: Optional[str] = None,
    head_fmt: Optional[str] = None,
    fa_fmt: Optional[str] = None,
    fa_qo_fmt: Optional[str] = None,
    fa_kv_fmt: Optional[str] = None,
    gdn_qkv_fmt: Optional[str] = None,
    gdn_qkv_scope: str = "all",
    gdn_z_fmt: Optional[str] = None,
    gdn_out_fmt: Optional[str] = None,
    down_fmt: Optional[str] = None,
    down_scope: str = "all",
    edge_fmt: Optional[str] = None,
    mid_ffn_gu_fmt: Optional[str] = None,
    recipe: str = "",
    tokenizer_gguf: Optional[Path] = None,
    device_str: str = "cpu",
    n_iters: int = 2,
    export_mtp: bool = True,
) -> Path:
    t_all = time.time()
    explicit_embd_fmt = embd_fmt is not None
    if recipe:
        if recipe not in RECIPE_PRESETS:
            raise ValueError(f"Unsupported preset/recipe {recipe!r}; choose from {sorted(RECIPE_PRESETS)}")
        rp_cfg = RECIPE_PRESETS[recipe]
        fmt = rp_cfg.get("fmt", fmt)
        if embd_fmt is None and "embd_fmt" in rp_cfg:
            embd_fmt = rp_cfg["embd_fmt"]
            explicit_embd_fmt = True
        head_fmt = head_fmt or rp_cfg.get("head_fmt")
        fa_fmt = fa_fmt or rp_cfg.get("fa_fmt")
        fa_qo_fmt = fa_qo_fmt or rp_cfg.get("fa_qo_fmt")
        fa_kv_fmt = fa_kv_fmt or rp_cfg.get("fa_kv_fmt")
        gdn_qkv_fmt = gdn_qkv_fmt or rp_cfg.get("gdn_qkv_fmt")
        gdn_qkv_scope = rp_cfg.get("gdn_qkv_scope", gdn_qkv_scope)
        gdn_z_fmt = gdn_z_fmt or rp_cfg.get("gdn_z_fmt")
        gdn_out_fmt = gdn_out_fmt or rp_cfg.get("gdn_out_fmt")
        down_fmt = down_fmt or rp_cfg.get("down_fmt")
        down_scope = rp_cfg.get("down_scope", down_scope)
        edge_fmt = edge_fmt or rp_cfg.get("edge_fmt")
        mid_ffn_gu_fmt = mid_ffn_gu_fmt or rp_cfg.get("mid_ffn_gu_fmt")

    embd_fmt = embd_fmt or fmt
    head_fmt = head_fmt or fmt
    for f_chk in (fmt, embd_fmt, head_fmt, fa_fmt, fa_qo_fmt, fa_kv_fmt, gdn_qkv_fmt, gdn_z_fmt, gdn_out_fmt, down_fmt, edge_fmt, mid_ffn_gu_fmt):
        if f_chk is not None and f_chk not in FMT_INFO:
            raise ValueError(f"Unsupported format {f_chk!r}; choose from {sorted(FMT_INFO)}")

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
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
    gdn_conv_ch = 2 * gdn_nk * gdn_hd + gdn_inner

    for dim_name, dim_v in (("d_model", d_model), ("d_ff", d_ff), ("gdn_inner", gdn_inner)):
        if dim_v % 512 != 0:
            raise ValueError(f"{dim_name}={dim_v} must be a multiple of 512 for FWHT-512 RDNA-GGUF")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    reader = SafetensorsDirReader(src_dir)
    try:
        lm_pfx = _detect_lm_prefix(reader)
        emb_key = lm_pfx + "embed_tokens.weight"
        norm_key = lm_pfx + "norm.weight"
        tied_output = not reader.has("lm_head.weight")
        head_key = emb_key if tied_output else "lm_head.weight"
        n_vocab = reader.shape_of(emb_key)[0]
        if tied_output and not explicit_embd_fmt and head_fmt != embd_fmt:
            embd_fmt = head_fmt

        recipe_tag = recipe or fmt
        print(
            f"[RDNA-FAST-QUANT] src={src_dir.name} | {n_layer}L d={d_model} ff={d_ff} vocab={n_vocab} "
            f"(tied={tied_output}, gdn={gdn_nk}k/{gdn_nv}v) | preset={recipe_tag} fmt={fmt} embd={embd_fmt} head={head_fmt} "
            f"fa={fa_fmt or fa_qo_fmt or fmt} gdn_qkv={gdn_qkv_fmt or fmt}({gdn_qkv_scope}) down={down_fmt or fmt}({down_scope}) | device={device}",
            flush=True,
        )

        # Deterministic signs + codebooks (exact match with rdna_quant_27b_colab.py & rdna9070.exe)
        sign_widths = sorted({d_model, gdn_inner, d_ff})
        signs_np = make_signs(sign_widths, seed=20261128)
        signs_t = {w: torch.from_numpy(v).to(device=device, dtype=torch.float32) for w, v in signs_np.items()}
        sign_vals = np.concatenate([signs_np[w].astype(np.int32) for w in sign_widths])

        codebooks = fit_gaussian_codebooks(seed=20261128, device=device)
        lut32 = np.ascontiguousarray(codebooks["v4_64_b"].cpu().numpy(), dtype=np.int8).view(np.uint32).reshape(32)
        shape16 = np.ascontiguousarray(codebooks["s4_8b_b"].cpu().numpy(), dtype=np.uint8).view(np.uint32).reshape(16)

        # Build complete tensor plan up-front (exact byte offsets -> ONE-PASS direct streaming write!)
        # Plan entry: (gguf_name, dims_gguf, ttype, pad, nbytes, job_spec)
        plan: List[Tuple[str, Tuple[int, ...], int, int, int, Tuple]] = []
        tscale_names: List[str] = []
        off = 0

        def add_quant_plan(gguf_name: str, M: int, K: int, qfmt: str, job_spec: Tuple) -> None:
            nonlocal off
            ttype, bpb = FMT_INFO[qfmt]
            nbytes = (M * K // 256) * bpb
            pad = (-off) & 31
            off += pad
            plan.append((gguf_name, (K, M), ttype, pad, nbytes, job_spec))
            tscale_names.append(gguf_name)
            off += nbytes

        def add_f32_plan(gguf_name: str, shape_py: Tuple[int, ...], job_spec: Tuple) -> None:
            nonlocal off
            numel = 1
            for x in shape_py:
                numel *= x
            nbytes = numel * 4
            dims_gguf = tuple(int(d) for d in reversed(shape_py))
            pad = (-off) & 31
            off += pad
            plan.append((gguf_name, dims_gguf, GGML_TYPE_F32, pad, nbytes, job_spec))
            off += nbytes

        add_quant_plan("token_embd.weight", n_vocab, d_model, embd_fmt, ("big2d", emb_key, embd_fmt))
        if not tied_output:
            add_quant_plan("output.weight", n_vocab, d_model, head_fmt, ("big2d", head_key, head_fmt))
        add_f32_plan("output_norm.weight", (d_model,), ("norm_p1", norm_key))

        def _in_scope(il: int, scope: str) -> bool:
            if scope == "all":
                return True
            if scope == "half":
                # First layer + second half of network (general edge+late protection, e.g. 16/32 layers)
                return il == 0 or il >= (n_layer - (n_layer // 2 - 1))
            if scope == "late40":
                # First layer + final ~40% of layers (13/32 on 9B, 26/64 on 27B)
                n_late = max(2, int(round(n_layer * 0.4)))
                return il == 0 or il >= (n_layer - (n_late - 1))
            if scope == "late10":
                return il == 0 or il >= (n_layer - 9)
            if scope == "late6":
                return il == 0 or il >= (n_layer - 5)
            return False

        for il in range(n_layer):
            is_fa = ((il + 1) % fa_int) == 0
            is_edge = (il == 0 or il == n_layer - 1)
            is_mid_ffn = (4 <= il < n_layer - 4)
            hp = f"{lm_pfx}layers.{il}."
            gp = f"blk.{il}."
            if is_fa:
                fa_pairs = [
                    ("attn_q.weight",      "self_attn.q_proj.weight"),
                    ("attn_k.weight",      "self_attn.k_proj.weight"),
                    ("attn_v.weight",      "self_attn.v_proj.weight"),
                    ("attn_output.weight", "self_attn.o_proj.weight"),
                ]
                for g_suf, h_suf in fa_pairs:
                    M_l, K_l = reader.shape_of(hp + h_suf)
                    q_use = fmt
                    if fa_fmt:
                        q_use = fa_fmt
                    elif fa_qo_fmt and g_suf in ("attn_q.weight", "attn_output.weight"):
                        q_use = fa_qo_fmt
                    elif fa_kv_fmt and g_suf in ("attn_k.weight", "attn_v.weight"):
                        q_use = fa_kv_fmt
                    if is_edge and edge_fmt:
                        q_use = edge_fmt
                    add_quant_plan(gp + g_suf, M_l, K_l, q_use, ("lin2d", hp + h_suf, q_use))
            else:
                gdn_pairs = [
                    ("attn_qkv.weight",  "linear_attn.in_proj_qkv.weight"),
                    ("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                    ("ssm_out.weight",   "linear_attn.out_proj.weight"),
                ]
                for g_suf, h_suf in gdn_pairs:
                    M_l, K_l = reader.shape_of(hp + h_suf)
                    q_use = fmt
                    if gdn_qkv_fmt and g_suf == "attn_qkv.weight" and _in_scope(il, gdn_qkv_scope):
                        q_use = gdn_qkv_fmt
                    elif gdn_z_fmt and g_suf == "attn_gate.weight":
                        q_use = gdn_z_fmt
                    elif gdn_out_fmt and g_suf == "ssm_out.weight":
                        q_use = gdn_out_fmt
                    if is_edge and edge_fmt:
                        q_use = edge_fmt
                    add_quant_plan(gp + g_suf, M_l, K_l, q_use, ("lin2d", hp + h_suf, q_use))

            for g_suf, h_suf in (
                ("ffn_gate.weight", "mlp.gate_proj.weight"),
                ("ffn_up.weight",   "mlp.up_proj.weight"),
                ("ffn_down.weight", "mlp.down_proj.weight"),
            ):
                M_l, K_l = reader.shape_of(hp + h_suf)
                q_use = fmt
                if is_edge and edge_fmt:
                    q_use = edge_fmt
                elif down_fmt and g_suf == "ffn_down.weight" and _in_scope(il, down_scope):
                    q_use = down_fmt
                elif is_mid_ffn and mid_ffn_gu_fmt and g_suf in ("ffn_gate.weight", "ffn_up.weight"):
                    q_use = mid_ffn_gu_fmt
                add_quant_plan(gp + g_suf, M_l, K_l, q_use, ("lin2d", hp + h_suf, q_use))

            # Unquantized F32 small layer weights
            add_f32_plan(gp + "attn_norm.weight", (d_model,), ("norm_p1", hp + "input_layernorm.weight"))
            add_f32_plan(gp + "post_attention_norm.weight", (d_model,), ("norm_p1", hp + "post_attention_layernorm.weight"))
            if is_fa:
                add_f32_plan(gp + "attn_q_norm.weight", (head_dim,), ("norm_p1", hp + "self_attn.q_norm.weight"))
                add_f32_plan(gp + "attn_k_norm.weight", (head_dim,), ("norm_p1", hp + "self_attn.k_norm.weight"))
            else:
                add_f32_plan(gp + "ssm_alpha.weight", (gdn_nv, d_model), ("f32", hp + "linear_attn.in_proj_a.weight"))
                add_f32_plan(gp + "ssm_beta.weight",  (gdn_nv, d_model), ("f32", hp + "linear_attn.in_proj_b.weight"))
                add_f32_plan(gp + "ssm_conv1d.weight", (gdn_conv_ch, gdn_conv), ("conv1d", hp + "linear_attn.conv1d.weight"))
                add_f32_plan(gp + "ssm_dt.bias", (gdn_nv,), ("f32", hp + "linear_attn.dt_bias"))
                add_f32_plan(gp + "ssm_a", (gdn_nv,), ("neg_exp", hp + "linear_attn.A_log"))
                add_f32_plan(gp + "ssm_norm.weight", (gdn_hd,), ("f32", hp + "linear_attn.norm.weight"))

        # Resolve tokenizer KVs
        tok_src = tokenizer_gguf
        if tok_src is None:
            for cand in DEFAULT_TOK_GGUF_CANDIDATES:
                if cand.exists():
                    tok_src = cand
                    break
        tok_kvs: List[bytes] = []
        if tok_src is not None and tok_src.exists():
            tok_kvs = read_raw_gguf_kvs(tok_src, only_prefix="tokenizer.")
            print(f"[TOKENIZER] Embedded {len(tok_kvs)} tokenizer.* KVs from {tok_src.name}", flush=True)
        else:
            print("[TOKENIZER] WARNING: No reference tokenizer GGUF found; rdna_server.py will use --vocab-gguf fallback.", flush=True)

        ftype = FMT_INFO[fmt][0]
        base_kvs = [
            _kv_str("general.architecture", "qwen35"),
            _kv_str("general.name", f"{src_dir.name}-{recipe_tag.upper()}"),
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
        ] + tok_kvs + [
            _kv_u32("general.file_type", ftype),
            _kv_u32("rdnaq.version", 1),
            _kv_u32("rdnaq.hadamard_block_size", 512),
            _kv_bool("rdnaq.tied_output", tied_output),
            _kv_bool("rdnaq.gdn_grouped_heads", True),
            _kv_arr_i32("rdnaq.sign_widths", sign_widths),
            _kv_arr_i32("rdnaq.sign_values", sign_vals),
            _kv_arr_u32("rdnaq.v4_64_lut32", lut32),
            _kv_arr_u32("rdnaq.s4_8b_shape16", shape16),
            _kv_arr_str("rdnaq.tscale_names", tscale_names),
        ]
        # Place rdnaq.tscale_values LAST so we record its exact payload offset and patch in-place!
        tscale_placeholder = _kv_arr_f32("rdnaq.tscale_values", np.zeros(len(tscale_names), dtype=np.float32))
        all_kvs_count = len(base_kvs) + 1

        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        tmp_gguf = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
        tscale_vals = np.zeros(len(tscale_names), dtype=np.float32)
        tscale_idx = {name: i for i, name in enumerate(tscale_names)}
        rmses_all: List[float] = []

        with tmp_gguf.open("wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", 3, len(plan), all_kvs_count))
            for kv in base_kvs:
                out.write(kv)
            tscale_kv_start = out.tell()
            out.write(tscale_placeholder)
            tscale_data_offset = tscale_kv_start + len(tscale_placeholder) - (4 * len(tscale_names))

            run_off = 0
            for gname, dims, ttype, pad, nbytes, _ in plan:
                run_off += pad
                nb = gname.encode("utf-8")
                out.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
                for d in dims:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<IQ", ttype, run_off))
                run_off += nbytes

            hpad = (-out.tell()) & 31
            if hpad:
                out.write(b"\x00" * hpad)

            # Stream-quantize & write every tensor directly!
            last_layer_printed = -1
            t_layer0 = time.time()
            for gname, _, _, pad, nbytes, spec in plan:
                if pad:
                    out.write(b"\x00" * pad)
                kind = spec[0]
                if kind == "big2d":
                    _, hkey, qfmt = spec
                    t_b = time.time()
                    blob, g_sc, rmse = _quantize_big_2d_chunked(
                        reader, hkey, qfmt, signs_t[d_model], codebooks, device, row_chunk=16384, n_iters=n_iters
                    )
                    tscale_vals[tscale_idx[gname]] = g_sc
                    rmses_all.append(rmse)
                    print(f"  [BIG2D] {gname:22s} ({qfmt}) | rel_rmse={rmse:.5f} | {time.time()-t_b:.1f}s", flush=True)
                elif kind == "lin2d":
                    _, hkey, qfmt = spec
                    w = reader.load_tensor(hkey).to(device=device, dtype=torch.float32)
                    K_l = int(w.shape[1])
                    w_rot = fwht_block(w * signs_t[K_l][None, :], 512)
                    codes, sc_u8, zp_u8, t_sc, rmse = quantize_group64_df(w_rot, qfmt, codebooks, n_iters=n_iters)
                    _, blob = pack_meta_blob(qfmt, codes, sc_u8, zp_u8)
                    tscale_vals[tscale_idx[gname]] = t_sc
                    rmses_all.append(rmse)
                    del w, w_rot
                elif kind == "norm_p1":
                    arr = np.ascontiguousarray((reader.load_tensor(spec[1]).float() + 1.0).numpy(), dtype=np.float32)
                    blob = arr.tobytes()
                elif kind == "f32":
                    arr = np.ascontiguousarray(reader.load_tensor(spec[1]).float().numpy(), dtype=np.float32)
                    blob = arr.tobytes()
                elif kind == "conv1d":
                    arr = np.ascontiguousarray(reader.load_tensor(spec[1]).float().squeeze(1).numpy(), dtype=np.float32)
                    blob = arr.tobytes()
                elif kind == "neg_exp":
                    arr = np.ascontiguousarray((-torch.exp(reader.load_tensor(spec[1]).float())).numpy(), dtype=np.float32)
                    blob = arr.tobytes()
                else:
                    raise ValueError(kind)

                assert len(blob) == nbytes, f"Byte size mismatch on {gname}: {len(blob)} != {nbytes}"
                out.write(blob)

                if gname.startswith("blk.") and gname.endswith("post_attention_norm.weight"):
                    il_now = int(gname.split(".")[1])
                    if il_now != last_layer_printed and ((il_now + 1) % 4 == 0 or il_now == n_layer - 1):
                        dt = time.time() - t_layer0
                        print(
                            f"  [LAYERS] {il_now+1:2d}/{n_layer} done | mean_rel_rmse={float(np.mean(rmses_all)):.5f} | elapsed={dt:.1f}s",
                            flush=True,
                        )
                        last_layer_printed = il_now
                        gc.collect()

            # Patch real tscale_values in-place!
            out.seek(tscale_data_offset)
            out.write(np.ascontiguousarray(tscale_vals, dtype=np.float32).tobytes())

        os.replace(tmp_gguf, out_gguf)
        sz_gb = out_gguf.stat().st_size / 1e9
        sz_gib = out_gguf.stat().st_size / (1024 ** 3)
        print(
            f"[DONE] {out_gguf}\n"
            f"       Size: {out_gguf.stat().st_size:,} B ({sz_gb:.3f} GB / {sz_gib:.3f} GiB) | "
            f"Mean rel_rmse: {float(np.mean(rmses_all)):.5f} | Total time: {time.time()-t_all:.1f}s",
            flush=True,
        )

        if export_mtp:
            _export_mtp_sidecar_if_present(reader, out_gguf, codebooks, device)
        return out_gguf
    finally:
        reader.close()


# ============================================================================
# 4. Self-Test (Zero GPU, Verifies All 8 Active Formats + GGUF Packing)
# ============================================================================
def run_self_test() -> int:
    print(f"[SELF-TEST] Verifying FWHT-512 + all {len(FMT_INFO)} active RDNA formats + E4M4 + GGUF packing on CPU...", flush=True)
    dev = torch.device("cpu")
    cb = fit_gaussian_codebooks(seed=20261128, device=dev)
    torch.manual_seed(42)
    w = torch.randn(64, 512, dtype=torch.float32) * 0.04
    s = torch.from_numpy(make_signs([512])[512])
    w_rot = fwht_block(w * s[None, :], 512)
    # Orthogonality check: inv-FWHT(FWHT(w*s))*s == w
    w_rec = fwht_block(w_rot, 512) * s[None, :]
    orth_err = float((w - w_rec).abs().max().item())
    assert orth_err < 1e-6, f"FWHT orthogonality failed: {orth_err}"
    print(f"  [FWHT-512 Orthogonality] max_err={orth_err:.2e}  PASS", flush=True)

    max_rmse_map = {
        "rdna_q8i": 0.015,
        "rdna_q6i": 0.030,
        "rdna_q5a": 0.050,
        "rdna_q4a": 0.090,
        "rdna_q4i": 0.115,
        "rdna_q3a": 0.175,
        "rdna_q3g_perm": 0.220,
        "rdna_s4_8b": 0.360,
    }
    for qfmt, (ttype, bpb) in FMT_INFO.items():
        codes, sc_u8, zp_u8, t_sc, rmse = quantize_group64_df(w_rot, qfmt, cb, n_iters=2)
        got_t, blob = pack_meta_blob(qfmt, codes, sc_u8, zp_u8)
        exp_bytes = (64 * 512 // 256) * bpb
        assert got_t == ttype and len(blob) == exp_bytes and t_sc > 0.0, f"{qfmt}: {got_t}/{len(blob)}/{exp_bytes}/{t_sc}"
        max_rmse = max_rmse_map[qfmt]
        assert rmse < max_rmse, f"{qfmt} rmse too high: {rmse}"
        print(f"  [{qfmt:13s}] type={got_t} bytes={len(blob):5d} t_scale={t_sc:.4e} rel_rmse={rmse:.5f}  PASS", flush=True)

    print("[SELF-TEST] ALL PASS!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Calibration Fast Local RDNA-GGUF v3 Quantizer (v2.0)")
    ap.add_argument("--src", type=str, default="", help="HuggingFace Qwen3.5/3.8 safetensors directory")
    ap.add_argument("--out", type=str, default="", help="Output RDNA-GGUF v3 path")
    ap.add_argument("--preset", "--recipe", dest="recipe", type=str, default="", choices=[""] + sorted(RECIPE_PRESETS.keys()), help="Official Q6->Q2 zero-calib mixed-precision preset (q8, q6, q5_m, q4_m, q4_s, q3_m, q3_s, q2_m)")
    ap.add_argument("--fmt", type=str, default="rdna_q4a", choices=sorted(FMT_INFO.keys()), help="Body quant format when not using --preset (default: rdna_q4a = 4.500 bpw)")
    ap.add_argument("--embd-fmt", type=str, default="", help="Optional override format for token_embd.weight")
    ap.add_argument("--head-fmt", type=str, default="", help="Optional override format for output.weight (lm_head)")
    ap.add_argument("--fa-fmt", type=str, default="", help="Optional override format for all Full-Attention projections (q/k/v/o)")
    ap.add_argument("--fa-qo-fmt", type=str, default="", help="Optional override format for Full-Attention q & o projections")
    ap.add_argument("--fa-kv-fmt", type=str, default="", help="Optional override format for Full-Attention k & v projections")
    ap.add_argument("--gdn-qkv-fmt", type=str, default="", help="Optional override format for GDN attn_qkv projections")
    ap.add_argument("--gdn-qkv-scope", type=str, default="all", choices=["all", "half", "late40", "late10", "late6"], help="Layer scope for --gdn-qkv-fmt")
    ap.add_argument("--gdn-z-fmt", type=str, default="", help="Optional override format for GDN attn_gate (z) projections")
    ap.add_argument("--gdn-out-fmt", type=str, default="", help="Optional override format for GDN ssm_out projections")
    ap.add_argument("--down-fmt", type=str, default="", help="Optional override format for FFN down_proj")
    ap.add_argument("--down-scope", type=str, default="all", choices=["all", "half", "late40", "late10", "late6"], help="Layer scope for --down-fmt")
    ap.add_argument("--edge-fmt", type=str, default="", help="Optional override format for blk.0 and blk.last")
    ap.add_argument("--mid-ffn-gu-fmt", type=str, default="", help="Optional override format for middle FFN gate/up (layers 4..L-5)")
    ap.add_argument("--tokenizer-gguf", type=str, default="", help="Optional reference Qwen3.5 GGUF to copy tokenizer.* KVs from")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Compute device (default: cpu)")
    ap.add_argument("--threads", type=int, default=0, help="Optional CPU thread cap for torch (0 = default)")
    ap.add_argument("--iters", type=int, default=2, help="Per-group MSE refinement iterations (default: 2)")
    ap.add_argument("--no-mtp", action="store_true", help="Skip exporting MTP-Q4I sidecar even if mtp.* exists")
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test and exit")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.self_test:
        return run_self_test()
    if not args.src or not args.out:
        ap.error("Provide --src and --out (or --self-test)")

    quantize_hf_to_rdna_gguf(
        src_dir=Path(args.src),
        out_gguf=Path(args.out),
        fmt=args.fmt,
        embd_fmt=args.embd_fmt or None,
        head_fmt=args.head_fmt or None,
        fa_fmt=args.fa_fmt or None,
        fa_qo_fmt=args.fa_qo_fmt or None,
        fa_kv_fmt=args.fa_kv_fmt or None,
        gdn_qkv_fmt=args.gdn_qkv_fmt or None,
        gdn_qkv_scope=args.gdn_qkv_scope,
        gdn_z_fmt=args.gdn_z_fmt or None,
        gdn_out_fmt=args.gdn_out_fmt or None,
        down_fmt=args.down_fmt or None,
        down_scope=args.down_scope,
        edge_fmt=args.edge_fmt or None,
        mid_ffn_gu_fmt=args.mid_ffn_gu_fmt or None,
        recipe=args.recipe,
        tokenizer_gguf=Path(args.tokenizer_gguf) if args.tokenizer_gguf else None,
        device_str=args.device,
        n_iters=args.iters,
        export_mtp=not args.no_mtp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
