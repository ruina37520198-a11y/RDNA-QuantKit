#!/usr/bin/env python3
"""
pack_qwen3_embed_cpu.py — Zero-dependency packer converting Qwen3-Embedding-0.6B-ONNX-INT8
(model_int8.onnx) into a 64-byte-aligned, VNNI-prepacked `.remb` v1 binary for `rdna_embed_cpu.exe`.

Features:
  - Pure Python stdlib + numpy (no `onnx` / `protobuf` pip dependency required).
  - Preserves exact INT8 weights, scales, U8 embeddings, RoPE caches, and RMSNorms from `model_int8.onnx`
    while `rdna_embed_cpu.exe` uses higher-precision per-token dynamic activation quantization
    (closer to exact FP32 activation math than ONNX's per-sequence quantization; re-index existing
    ONNX vector stores when migrating, or pass `--per-seq-compat` for closer ONNX alignment).
  - Fuses Q+K+V ([1024 -> 4096]) and Gate+Up ([1024 -> 6144]) into single VNNI-tiled [N/16, K/4, 16, 4]
    panels with precomputed int32 column sums for zero-overhead `vpdpbusd` execution.
"""
from __future__ import annotations

import argparse
import hashlib
import mmap
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"REMB0001"
ALIGN = 64


def _read_varint(buf: mmap.mmap, pos: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _skip_field(buf: mmap.mmap, pos: int, wt: int) -> int:
    if wt == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wt == 1:
        return pos + 8
    if wt == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wt == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wt}")


def _parse_tensor_proto(buf: mmap.mmap, start: int, end: int) -> Tuple[str, List[int], int, Optional[Tuple[int, int]], List[float], List[int]]:
    pos = start
    dims: List[int] = []
    dtype = 0
    name = ""
    raw: Optional[Tuple[int, int]] = None
    fvals: List[float] = []
    ivals: List[int] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0:
            v, pos = _read_varint(buf, pos)
            dims.append(v)
        elif fn == 1 and wt == 2:
            length, pos = _read_varint(buf, pos)
            e2 = pos + length
            while pos < e2:
                v, pos = _read_varint(buf, pos)
                dims.append(v)
        elif fn == 2 and wt == 0:
            dtype, pos = _read_varint(buf, pos)
        elif fn == 4 and wt == 5:
            fvals.append(struct.unpack("<f", buf[pos:pos + 4])[0])
            pos += 4
        elif fn == 4 and wt == 2:
            length, pos = _read_varint(buf, pos)
            fvals.extend(struct.unpack(f"<{length // 4}f", buf[pos:pos + length]))
            pos += length
        elif fn == 5 and wt == 0:
            v, pos = _read_varint(buf, pos)
            ivals.append(v)
        elif fn == 5 and wt == 2:
            length, pos = _read_varint(buf, pos)
            e2 = pos + length
            while pos < e2:
                v, pos = _read_varint(buf, pos)
                ivals.append(v)
        elif fn == 8 and wt == 2:
            length, pos = _read_varint(buf, pos)
            name = bytes(buf[pos:pos + length]).decode("utf-8", "replace")
            pos += length
        elif fn == 9 and wt == 2:
            length, pos = _read_varint(buf, pos)
            raw = (pos, length)
            pos += length
        else:
            pos = _skip_field(buf, pos, wt)
    return name, dims, dtype, raw, fvals, ivals


def _load_onnx_initializers(mm: mmap.mmap) -> Dict[str, Tuple[List[int], int, Optional[Tuple[int, int]], List[float], List[int]]]:
    pos = 0
    end = len(mm)
    g_start = g_end = 0
    while pos < end:
        tag, pos = _read_varint(mm, pos)
        fn, wt = tag >> 3, tag & 7
        if fn == 7 and wt == 2:
            length, pos = _read_varint(mm, pos)
            g_start, g_end = pos, pos + length
            break
        pos = _skip_field(mm, pos, wt)
    if g_end <= g_start:
        raise ValueError("GraphProto not found in ONNX file")

    inits: Dict[str, Tuple[List[int], int, Optional[Tuple[int, int]], List[float], List[int]]] = {}
    pos = g_start
    while pos < g_end:
        tag, pos = _read_varint(mm, pos)
        fn, wt = tag >> 3, tag & 7
        if fn == 5 and wt == 2:
            length, pos = _read_varint(mm, pos)
            name, dims, dt, raw, fvals, ivals = _parse_tensor_proto(mm, pos, pos + length)
            inits[name] = (dims, dt, raw, fvals, ivals)
            pos += length
        else:
            pos = _skip_field(mm, pos, wt)
    return inits


def _get_array(mm: mmap.mmap, inits: dict, name: str, expected_np_dtype) -> np.ndarray:
    dt_obj = np.dtype(expected_np_dtype)
    dims, dt, raw, fvals, ivals = inits[name]
    if raw is not None:
        arr = np.frombuffer(mm, dtype=dt_obj, count=raw[1] // dt_obj.itemsize, offset=raw[0])
        return arr.reshape(dims) if dims else arr
    if dt_obj == np.float32 and fvals:
        arr = np.array(fvals, dtype=np.float32)
        return arr.reshape(dims) if dims else arr
    if ivals:
        arr = np.array(ivals, dtype=dt_obj)
        return arr.reshape(dims) if dims else arr
    raise ValueError(f"Empty initializer: {name}")


def _get_scalar_f32(mm: mmap.mmap, inits: dict, name: str) -> float:
    return float(_get_array(mm, inits, name, np.float32).reshape(-1)[0])


def _get_scalar_int(mm: mmap.mmap, inits: dict, name: str) -> int:
    dims, dt, raw, fvals, ivals = inits[name]
    if ivals:
        val = int(ivals[0])
    elif raw is not None and raw[1] == 1:
        val = int(mm[raw[0]])
    else:
        raise ValueError(f"Unsupported zero_point tensor {name}: dims={dims} dt={dt} raw={raw}")
    if dt == 3 and val >= 128:
        val -= 256
    return val


def _pack_vnni_panel(w_kn: np.ndarray, col_scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pack int8 W[K, N] into [N/16, K/4, 16, 4] int8 for AVX-512 VNNI vpdpbusd (and AVX2).
    Also computes int32 col_sum[N] = sum_k W[k, n].
    """
    assert w_kn.dtype == np.int8 and w_kn.ndim == 2
    K, N = w_kn.shape
    assert K % 4 == 0 and N % 16 == 0, f"Dimensions must be multiples of (4, 16), got {(K, N)}"
    assert col_scale.shape == (N,) and col_scale.dtype == np.float32
    col_sum = w_kn.astype(np.int32).sum(axis=0, dtype=np.int32)
    # Transpose to [N, K] -> reshape [N/16, 16, K/4, 4] -> transpose to [N/16, K/4, 16, 4]
    w_nk = np.ascontiguousarray(w_kn.T)
    packed = np.ascontiguousarray(w_nk.reshape(N // 16, 16, K // 4, 4).transpose(0, 2, 1, 3))
    return packed, np.ascontiguousarray(col_sum), np.ascontiguousarray(col_scale)


def _write_aligned(fp, data: bytes) -> int:
    pos = fp.tell()
    pad = (-pos) & (ALIGN - 1)
    if pad:
        fp.write(b"\x00" * pad)
    off = fp.tell()
    fp.write(data)
    return off


def pack_onnx_to_remb(onnx_path: Path, out_path: Path, max_pos: int = 4096, eos_token_id: int = 151643) -> None:
    t0 = time.perf_counter()
    print(f"[PACK-REMB] Hashing source {onnx_path.name} ...", flush=True)
    h = hashlib.sha256()
    with onnx_path.open("rb") as hf:
        while True:
            chunk = hf.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    src_sha256 = h.hexdigest().encode("ascii")
    assert len(src_sha256) == 64

    def _pack_from_mm(mm: mmap.mmap) -> int:
        inits = _load_onnx_initializers(mm)

        emb_u8 = _get_array(mm, inits, "model.embed_tokens.weight_quantized", np.uint8)
        emb_scale = _get_scalar_f32(mm, inits, "model.embed_tokens.weight_scale")
        emb_zp = _get_scalar_int(mm, inits, "model.embed_tokens.weight_zero_point")
        vocab_size, d_model = int(emb_u8.shape[0]), int(emb_u8.shape[1])

        cos_full = _get_array(mm, inits, "cos_cache", np.float32)
        sin_full = _get_array(mm, inits, "sin_cache", np.float32)
        use_max_pos = min(max_pos, int(cos_full.shape[0]))
        half_hd = int(cos_full.shape[1])
        head_dim = half_hd * 2

        # Infer n_layers, n_heads, n_kv_heads, d_ff directly from Layer 0
        q0 = _get_array(mm, inits, "model.layers.0.attn.q_proj.MatMul.weight_quantized", np.int8)
        k0 = _get_array(mm, inits, "model.layers.0.attn.k_proj.MatMul.weight_quantized", np.int8)
        g0 = _get_array(mm, inits, "model.layers.0.mlp.gate_proj.MatMul.weight_quantized", np.int8)
        n_heads = int(q0.shape[1]) // head_dim
        n_kv_heads = int(k0.shape[1]) // head_dim
        d_ff = int(g0.shape[1])

        n_layers = 0
        while f"model.layers.{n_layers}.input_layernorm.weight" in inits:
            n_layers += 1
        final_norm_key = f"model.layers.{n_layers}.final_norm_layernorm.weight"
        if final_norm_key not in inits:
            final_norm_key = "model.norm.weight"
        final_norm = np.ascontiguousarray(_get_array(mm, inits, final_norm_key, np.float32))

        print(
            f"[PACK-REMB] Qwen3-Embedding: {n_layers}L d={d_model} ff={d_ff} heads={n_heads}/{n_kv_heads} "
            f"hd={head_dim} vocab={vocab_size} max_pos={use_max_pos} emb_scale={emb_scale:.6g} emb_zp={emb_zp}",
            flush=True,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as out:
            out.write(b"\x00" * 256)

            off_embed = _write_aligned(out, np.ascontiguousarray(emb_u8).tobytes())
            off_cos = _write_aligned(out, np.ascontiguousarray(cos_full[:use_max_pos]).tobytes())
            off_sin = _write_aligned(out, np.ascontiguousarray(sin_full[:use_max_pos]).tobytes())
            off_final_norm = _write_aligned(out, final_norm.tobytes())

            pad0 = (-out.tell()) & (ALIGN - 1)
            if pad0:
                out.write(b"\x00" * pad0)
            off_layers = out.tell()

            for il in range(n_layers):
                pfx = f"model.layers.{il}."
                in_ln = np.ascontiguousarray(_get_array(mm, inits, pfx + "input_layernorm.weight", np.float32))
                post_ln = np.ascontiguousarray(_get_array(mm, inits, pfx + "post_attention_layernorm.weight", np.float32))
                q_ln = np.ascontiguousarray(_get_array(mm, inits, pfx + "attn.q_norm.layernorm.weight", np.float32))
                k_ln = np.ascontiguousarray(_get_array(mm, inits, pfx + "attn.k_norm.layernorm.weight", np.float32))

                _write_aligned(out, in_ln.tobytes())
                _write_aligned(out, post_ln.tobytes())
                _write_aligned(out, q_ln.tobytes())
                _write_aligned(out, k_ln.tobytes())

                def load_proj(sub: str) -> Tuple[np.ndarray, float]:
                    w = _get_array(mm, inits, pfx + sub + ".MatMul.weight_quantized", np.int8)
                    sc = _get_scalar_f32(mm, inits, pfx + sub + ".MatMul.weight_scale")
                    zp = _get_scalar_int(mm, inits, pfx + sub + ".MatMul.weight_zero_point")
                    if zp != 0:
                        raise ValueError(f"Non-zero weight_zero_point={zp} on {pfx}{sub}")
                    return w, sc

                wq, sq = load_proj("attn.q_proj")
                wk, sk = load_proj("attn.k_proj")
                wv, sv = load_proj("attn.v_proj")
                wo, so = load_proj("attn.o_proj")
                wg, sg = load_proj("mlp.gate_proj")
                wu, su = load_proj("mlp.up_proj")
                wd, sd = load_proj("mlp.down_proj")

                w_qkv = np.concatenate([wq, wk, wv], axis=1)
                sc_qkv = np.concatenate([
                    np.full(wq.shape[1], sq, dtype=np.float32),
                    np.full(wk.shape[1], sk, dtype=np.float32),
                    np.full(wv.shape[1], sv, dtype=np.float32),
                ])
                sc_o = np.full(wo.shape[1], so, dtype=np.float32)
                w_gu = np.concatenate([wg, wu], axis=1)
                sc_gu = np.concatenate([
                    np.full(wg.shape[1], sg, dtype=np.float32),
                    np.full(wu.shape[1], su, dtype=np.float32),
                ])
                sc_d = np.full(wd.shape[1], sd, dtype=np.float32)

                for w_mat, sc_vec in ((w_qkv, sc_qkv), (wo, sc_o), (w_gu, sc_gu), (wd, sc_d)):
                    wp, csum, csc = _pack_vnni_panel(w_mat, sc_vec)
                    _write_aligned(out, wp.tobytes())
                    _write_aligned(out, csum.tobytes())
                    _write_aligned(out, csc.tobytes())

            total_bytes = out.tell()
            hdr = bytearray(256)
            hdr[0:8] = MAGIC
            struct.pack_into(
                "<10IffiI",
                hdr,
                8,
                1,
                n_layers,
                d_model,
                n_heads,
                n_kv_heads,
                head_dim,
                d_ff,
                vocab_size,
                use_max_pos,
                eos_token_id,
                1e-6,
                emb_scale,
                emb_zp,
                0,
            )
            hdr[64:128] = src_sha256
            struct.pack_into("<5Q", hdr, 128, off_embed, off_cos, off_sin, off_final_norm, off_layers)
            out.seek(0)
            out.write(hdr)
            return total_bytes

    with onnx_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        total_bytes = _pack_from_mm(mm)

    dt = time.perf_counter() - t0
    print(f"[PACK-REMB] Wrote {out_path} ({total_bytes / 1048576:.2f} MiB) in {dt:.2f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen3-Embedding-0.6B-ONNX-INT8 into VNNI .remb format")
    ap.add_argument("--onnx", required=True, help="Path to model_int8.onnx")
    ap.add_argument("--out", required=True, help="Output .remb path")
    ap.add_argument("--max-pos", type=int, default=4096, help="Max RoPE positions to store (default: 4096)")
    ap.add_argument("--eos-id", type=int, default=151643, help="EOS token ID (default: 151643)")
    args = ap.parse_args()
    pack_onnx_to_remb(Path(args.onnx), Path(args.out), max_pos=args.max_pos, eos_token_id=args.eos_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
