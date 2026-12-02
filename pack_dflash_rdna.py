#!/usr/bin/env python3
"""
RDNA-QuantKit DFlash Block-Diffusion Draft Sidecar Quantizer & GGUF v3 Packer
=============================================================================
Converts any HuggingFace `DFlashDraftModel` safetensors checkpoint (e.g.
`ornith-ai/Ornith-1.5-9B-DFlash`, `z-lab/Qwen3.5-9B-DFlash`, `z-lab/Qwen3.5-27B-DFlash`)
into a compact, hardware-ready `RDNA-DFLASH` GGUF v3 sidecar (~680-725 MiB in Q4 for 9B!).

Features:
  - Zero calibration required: FWHT-512 orthogonal rotation + A1/A2 exact E4M4 LUT & joint search.
  - Preserves all DFlash architectural metadata (block_size, mask_token_id, target_layer_ids,
    sliding_window, layer_types, rope_theta, rms_norm_eps) inside GGUF KVs.
  - Supports mixed precision (e.g. --fmt rdna_q4a --fc-fmt rdna_q6i for the 8-layer feature fusion fc).
  - Pure CPU (--device cpu) or optional GPU (--device cuda).

Usage:
  python pack_dflash_rdna.py --self-test
  python pack_dflash_rdna.py --src <dflash_hf_dir> --out <Ornith-1.5-9B-DFlash-Q4A.gguf> --fmt rdna_q4a --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from pack_rdna_gguf import (
    GGML_TYPE_F32,
    _kv_arr_f32,
    _kv_arr_i32,
    _kv_arr_str,
    _kv_arr_u32,
    _kv_f32,
    _kv_str,
    _kv_u32,
    pack_meta_blob,
)
import rdna_fast_quant as rfq


def _parse_dflash_config(cfg: dict) -> dict:
    dc = cfg.get("dflash_config") or {}
    n_layer = int(cfg["num_hidden_layers"])
    n_target_layers = int(cfg.get("num_target_layers", 32))
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden_size // n_head))
    block_size = int(dc.get("block_size", cfg.get("block_size", 16)))
    mask_token_id = int(dc.get("mask_token_id", cfg.get("mask_token_id", -1)))
    target_layer_ids = [int(x) for x in dc.get("target_layer_ids", [])]
    if not target_layer_ids:
        raise ValueError("Missing dflash_config.target_layer_ids in config.json")
    layer_types = list(cfg.get("layer_types") or (["full_attention"] * n_layer))
    if len(layer_types) != n_layer:
        raise ValueError(f"layer_types length {len(layer_types)} != num_hidden_layers {n_layer}")
    sliding_window = int(cfg.get("sliding_window") or 0)
    rp = cfg.get("rope_parameters") or {}
    rope_theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    vocab_size = int(cfg.get("vocab_size", 248320))
    return {
        "n_layer": n_layer,
        "n_target_layers": n_target_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "n_head": n_head,
        "n_kv": n_kv,
        "head_dim": head_dim,
        "block_size": block_size,
        "mask_token_id": mask_token_id,
        "target_layer_ids": target_layer_ids,
        "layer_types": layer_types,
        "sliding_window": sliding_window,
        "rope_theta": rope_theta,
        "rms_eps": rms_eps,
        "vocab_size": vocab_size,
    }


def _read_gguf_header_summary(gguf_path: Path) -> Tuple[int, int, Dict[str, object]]:
    """Minimal GGUF v3 header reader for self-test round-trip verification."""
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Bad GGUF magic: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"Unexpected GGUF version: {ver}")
        kvs: Dict[str, object] = {}
        sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmt_map = {4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q"}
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
                    kvs[k] = f"<array type={at} len={al}>"
            elif vt in fmt_map:
                kvs[k] = struct.unpack(fmt_map[vt], f.read(sz_map[vt]))[0]
            else:
                f.seek(sz_map[vt], 1)
                kvs[k] = f"<scalar type={vt}>"
    return int(n_tensors), int(n_kv), kvs


def pack_dflash_to_rdna_gguf(
    src_dir: Path,
    out_gguf: Path,
    fmt: str = "rdna_q4a",
    fc_fmt: Optional[str] = None,
    use_fwht: bool = True,
    device_str: str = "cpu",
    n_iters: int = 2,
    joint_search: bool = True,
) -> Path:
    t0 = time.time()
    fc_fmt_eff = fc_fmt or fmt
    for chk in (fmt, fc_fmt_eff):
        if chk not in rfq.FMT_INFO:
            raise ValueError(f"Unsupported format {chk!r}; choose from {sorted(rfq.FMT_INFO)}")

    cfg_raw = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    meta = _parse_dflash_config(cfg_raw)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    reader = rfq.SafetensorsDirReader(src_dir)
    try:
        all_keys = sorted(reader.keys())
        fc_in_dim = len(meta["target_layer_ids"]) * meta["hidden_size"]
        sign_widths = sorted({meta["hidden_size"], meta["intermediate_size"], fc_in_dim})
        for w_chk in sign_widths:
            if use_fwht and w_chk % 512 != 0:
                raise ValueError(f"Dimension {w_chk} is not divisible by 512 for FWHT-512 rotation")

        signs_np = rfq.make_signs(sign_widths, seed=20261128)
        signs_t = {w: torch.from_numpy(v).to(device=device, dtype=torch.float32) for w, v in signs_np.items()}
        sign_vals = np.concatenate([signs_np[w].astype(np.int32) for w in sign_widths])
        codebooks = rfq.fit_gaussian_codebooks(seed=20261128, device=device)
        lut32 = np.ascontiguousarray(codebooks["v4_64_b"].cpu().numpy(), dtype=np.int8).view(np.uint32).reshape(32)
        shape16 = np.ascontiguousarray(codebooks["s4_8b_b"].cpu().numpy(), dtype=np.uint8).view(np.uint32).reshape(16)

        tscale_names: List[str] = []
        tscale_vals: List[float] = []
        tensor_metas: List[Tuple[str, Tuple[int, ...], int, int]] = []
        blobs: List[Tuple[int, bytes]] = []
        rmses: List[float] = []
        off = 0

        print(
            f"[PACK-DFLASH] src={src_dir.name} | {meta['n_layer']}L d={meta['hidden_size']} "
            f"ff={meta['intermediate_size']} block={meta['block_size']} mask={meta['mask_token_id']} | "
            f"fmt={fmt} fc_fmt={fc_fmt_eff} fwht={use_fwht} device={device}",
            flush=True,
        )

        for k in all_keys:
            t = reader.load_tensor(k).to(device=device, dtype=torch.float32)
            if t.ndim == 2 and t.shape[1] % 512 == 0 and t.shape[0] >= 256:
                M, K = int(t.shape[0]), int(t.shape[1])
                qfmt = fc_fmt_eff if k == "fc.weight" else fmt
                if use_fwht:
                    t_in = rfq.fwht_block(t * signs_t[K][None, :], 512)
                else:
                    t_in = t
                codes, sc_u8, zp_u8, t_sc, rmse = rfq.quantize_group64_df(
                    t_in, qfmt, codebooks, n_iters=n_iters, joint_search=joint_search
                )
                ttype, blob = pack_meta_blob(qfmt, codes, sc_u8, zp_u8)
                tscale_names.append(k)
                tscale_vals.append(t_sc)
                rmses.append(rmse)
                dims = (K, M)
                print(f"  [QUANT] {k:42s} {M:5d}x{K:<5d} ({qfmt}) rel_rmse={rmse:.5f} bytes={len(blob):,}", flush=True)
            else:
                arr = np.ascontiguousarray(t.cpu().numpy(), dtype=np.float32)
                ttype, blob = GGML_TYPE_F32, arr.tobytes()
                dims = tuple(int(d) for d in reversed(arr.shape))
            pad = (-off) & 31
            off += pad
            tensor_metas.append((k, dims, ttype, off))
            blobs.append((pad, blob))
            off += len(blob)
            del t

        kvs = [
            _kv_str("general.architecture", "qwen35_dflash"),
            _kv_u32("general.alignment", 32),
            _kv_u32("rdnaq.version", 3),
            _kv_u32("rdnaq.hadamard_block", 512 if use_fwht else 0),
            _kv_arr_u32("rdnaq.sign_widths", np.array(sign_widths, dtype=np.uint32)),
            _kv_arr_i32("rdnaq.sign_values", sign_vals),
            _kv_arr_u32("rdnaq.v4_64_lut32", lut32),
            _kv_arr_u32("rdnaq.s4_8b_shape16", shape16),
            _kv_arr_str("rdnaq.tscale_names", tscale_names),
            _kv_arr_f32("rdnaq.tscale_values", np.array(tscale_vals, dtype=np.float32)),
            _kv_u32("dflash.num_hidden_layers", meta["n_layer"]),
            _kv_u32("dflash.num_target_layers", meta["n_target_layers"]),
            _kv_u32("dflash.hidden_size", meta["hidden_size"]),
            _kv_u32("dflash.intermediate_size", meta["intermediate_size"]),
            _kv_u32("dflash.num_attention_heads", meta["n_head"]),
            _kv_u32("dflash.num_key_value_heads", meta["n_kv"]),
            _kv_u32("dflash.head_dim", meta["head_dim"]),
            _kv_u32("dflash.block_size", meta["block_size"]),
            _kv_u32("dflash.mask_token_id", max(0, meta["mask_token_id"])),
            _kv_u32("dflash.sliding_window", meta["sliding_window"]),
            _kv_u32("dflash.vocab_size", meta["vocab_size"]),
            _kv_f32("dflash.rope_theta", meta["rope_theta"]),
            _kv_f32("dflash.rms_norm_eps", meta["rms_eps"]),
            _kv_arr_i32("dflash.target_layer_ids", np.array(meta["target_layer_ids"], dtype=np.int32)),
            _kv_arr_str("dflash.layer_types", meta["layer_types"]),
        ]

        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        tmp_gguf = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
        with tmp_gguf.open("wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", 3, len(tensor_metas), len(kvs)))
            for kv in kvs:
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
            for pad, blob in blobs:
                if pad:
                    out.write(b"\x00" * pad)
                out.write(blob)
        os.replace(tmp_gguf, out_gguf)

        sz_mib = out_gguf.stat().st_size / (1024.0 * 1024.0)
        mean_rmse = float(np.mean(rmses)) if rmses else 0.0
        print(
            f"[DONE] {out_gguf} ({sz_mib:.2f} MiB | mean_rel_rmse={mean_rmse:.5f} | {time.time()-t0:.2f}s)",
            flush=True,
        )
        return out_gguf
    finally:
        reader.close()


def _write_minimal_safetensors(path: Path, tensors: Dict[str, torch.Tensor]) -> None:
    hdr: Dict[str, dict] = {}
    payloads: List[bytes] = []
    off = 0
    for name, t in tensors.items():
        tc = t.detach().cpu().contiguous()
        if tc.dtype == torch.bfloat16:
            raw_u16 = tc.view(torch.uint16).numpy()
            b = raw_u16.tobytes()
            dtype_str = "BF16"
            shape_list = list(tc.shape)
        elif tc.dtype == torch.float16:
            arr = np.ascontiguousarray(tc.numpy(), dtype=np.float16)
            b = arr.tobytes()
            dtype_str = "F16"
            shape_list = list(arr.shape)
        else:
            arr = np.ascontiguousarray(tc.float().numpy(), dtype=np.float32)
            b = arr.tobytes()
            dtype_str = "F32"
            shape_list = list(arr.shape)
        hdr[name] = {"dtype": dtype_str, "shape": shape_list, "data_offsets": [off, off + len(b)]}
        payloads.append(b)
        off += len(b)
    hb = json.dumps(hdr).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for p in payloads:
            f.write(p)


def run_self_test() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    print("[PACK-DFLASH SELF-TEST] Synthetic 2-layer DFlash -> RDNA-DFLASH GGUF v3 on CPU...", flush=True)
    torch.manual_seed(20261202)
    d, ff, hd, nh, nkv = 512, 1024, 128, 4, 2
    t_layers = [1, 5, 9, 13]
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        src.mkdir()
        cfg = {
            "architectures": ["DFlashDraftModel"],
            "hidden_size": d,
            "intermediate_size": ff,
            "num_hidden_layers": 2,
            "num_target_layers": 16,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "vocab_size": 32000,
            "rms_norm_eps": 1e-6,
            "sliding_window": 4096,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000000.0},
            "dflash_config": {"block_size": 16, "mask_token_id": 31999, "target_layer_ids": t_layers},
        }
        (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        tensors = {
            "fc.weight": torch.randn(d, len(t_layers) * d) * 0.03,
            "hidden_norm.weight": torch.ones(d),
            "norm.weight": torch.ones(d),
        }
        for i in range(2):
            tensors[f"layers.{i}.input_layernorm.weight"] = torch.ones(d)
            tensors[f"layers.{i}.post_attention_layernorm.weight"] = torch.ones(d)
            tensors[f"layers.{i}.self_attn.q_norm.weight"] = torch.ones(hd)
            tensors[f"layers.{i}.self_attn.k_norm.weight"] = torch.ones(hd)
            tensors[f"layers.{i}.self_attn.q_proj.weight"] = torch.randn(nh * hd, d) * 0.03
            tensors[f"layers.{i}.self_attn.k_proj.weight"] = torch.randn(nkv * hd, d) * 0.03
            tensors[f"layers.{i}.self_attn.v_proj.weight"] = torch.randn(nkv * hd, d) * 0.03
            tensors[f"layers.{i}.self_attn.o_proj.weight"] = torch.randn(d, nh * hd) * 0.03
            tensors[f"layers.{i}.mlp.gate_proj.weight"] = torch.randn(ff, d) * 0.03
            tensors[f"layers.{i}.mlp.up_proj.weight"] = torch.randn(ff, d) * 0.03
            tensors[f"layers.{i}.mlp.down_proj.weight"] = torch.randn(d, ff) * 0.03
        _write_minimal_safetensors(src / "model.safetensors", tensors)

        out_g = Path(td) / "test_dflash.gguf"
        pack_dflash_to_rdna_gguf(src, out_g, fmt="rdna_q4a", fc_fmt="rdna_q6i", device_str="cpu")
        n_t, n_kv, kvs = _read_gguf_header_summary(out_g)
        assert n_t == len(tensors), f"Tensor count mismatch: {n_t} != {len(tensors)}"
        assert kvs["general.architecture"] == "qwen35_dflash"
        assert kvs["dflash.block_size"] == 16
        assert kvs["dflash.mask_token_id"] == 31999
        assert kvs["dflash.target_layer_ids"] == t_layers
        assert kvs["dflash.layer_types"] == ["sliding_attention", "full_attention"]
        print(f"  GGUF round-trip verified: tensors={n_t}, kvs={n_kv}  PASS", flush=True)
    print("[PACK-DFLASH SELF-TEST] ALL PASS!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack HF DFlashDraftModel into RDNA-DFLASH GGUF v3 sidecar")
    ap.add_argument("--src", type=str, default="", help="HF DFlash safetensors directory")
    ap.add_argument("--out", type=str, default="", help="Output RDNA-DFLASH GGUF path")
    ap.add_argument("--fmt", type=str, default="rdna_q4a", choices=sorted(rfq.FMT_INFO.keys()), help="Layer linear format (default: rdna_q4a)")
    ap.add_argument("--fc-fmt", type=str, default="", help="Optional format override for feature fusion fc.weight (e.g. rdna_q6i)")
    ap.add_argument("--no-fwht", action="store_true", help="Disable FWHT-512 rotation")
    ap.add_argument("--no-joint-search", action="store_true", help="Disable A2 discrete joint search")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.src or not args.out:
        ap.error("Provide --src and --out (or --self-test)")
    pack_dflash_to_rdna_gguf(
        src_dir=Path(args.src),
        out_gguf=Path(args.out),
        fmt=args.fmt,
        fc_fmt=args.fc_fmt or None,
        use_fwht=not args.no_fwht,
        device_str=args.device,
        n_iters=args.iters,
        joint_search=not args.no_joint_search,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
