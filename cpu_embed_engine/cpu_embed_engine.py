#!/usr/bin/env python3
"""
cpu_embed_engine.py — Thread-safe Python client & AiTable-compatible Engine wrapper
for the native Zen 5 AVX-512 VNNI / AVX2 pure-CPU Qwen3-Embedding daemon (`rdna_embed_cpu.exe`).

Zero GPU VRAM, zero ONNX Runtime / GPU DLL dependencies, instant mmap startup,
multi-slot read-only instruction-prefix KV cache, and zero-padding varlen batching.
"""
from __future__ import annotations

import atexit
import math
import os
import struct
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

OP_INFO = 1
OP_REGISTER_PREFIX = 2
OP_EMBED_BATCH_AUTO = 4
OP_CLEAR_PREFIXES = 5
OP_QUIT = 99

DEFAULT_AITABLE_PREFIXES: Tuple[str, ...] = (
    "Instruct: Retrieve behavior and animation descriptions relevant to the avatar's current emotion, intent, action, posture and style.\nQuery: ",
    "Instruct: Retrieve prior interactions and memories relevant to the current conversation and avatar state.\nQuery: ",
    "Instruct: Retrieve character knowledge, preferences and persona rules relevant to the current situation.\nQuery: ",
    "Instruct: Retrieve world facts, scene context and interaction rules relevant to the current situation.\nQuery: ",
    "Instruct: Retrieve relevant documents for the given query.\nQuery: ",
)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"rdna_embed_cpu daemon pipe closed ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


class CpuEmbeddingEngine:
    """
    Drop-in CPU Qwen3-Embedding engine backed by `rdna_embed_cpu.exe --daemon`.
    Compatible with both OpenAI `/v1/embeddings` and AiTable's `Engine.embed(text, cancel)` contract.
    """

    def __init__(
        self,
        remb_path: str | Path,
        tokenizer_path: str | Path = "",
        exe_path: str | Path = "",
        threads: int = 6,
        context_size: int = 512,
        preload_prefixes: Optional[Sequence[str]] = DEFAULT_AITABLE_PREFIXES,
        per_seq_compat: bool = False,
    ) -> None:
        self.remb_path = Path(remb_path).resolve()
        if not self.remb_path.is_file():
            raise FileNotFoundError(f"REMB weight file not found: {self.remb_path}")

        if tokenizer_path:
            self.tokenizer_path = Path(tokenizer_path).resolve()
        else:
            cand = None
            for name in ("tokenizer.data", "tokenizer.json"):
                p = self.remb_path.with_name(name)
                if p.is_file():
                    cand = p
                    break
            if cand is None:
                raise FileNotFoundError(f"tokenizer.data / tokenizer.json not found next to {self.remb_path}")
            self.tokenizer_path = cand.resolve()

        if exe_path:
            self.exe_path = Path(exe_path).resolve()
        else:
            self.exe_path = (Path(__file__).resolve().parent / "rdna_embed_cpu.exe").resolve()
        if not self.exe_path.is_file():
            raise FileNotFoundError(f"rdna_embed_cpu executable not found: {self.exe_path}")

        from tokenizers import Tokenizer  # lazy import

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.threads = max(1, min(int(threads), 32))
        self.context_size = max(16, int(context_size))
        self._lock = threading.Lock()
        self._closed = False

        cmd = [
            str(self.exe_path),
            "--model", str(self.remb_path),
            "--threads", str(self.threads),
            "--daemon",
        ]
        if per_seq_compat:
            cmd.append("--per-seq-compat")

        creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        atexit.register(self.close)

        self._info = self._fetch_info_locked()
        self.eos_token_id = int(self._info["eos_token_id"])
        self.d_model = int(self._info["d_model"])
        self.max_pos = int(self._info["max_pos"])
        if self.context_size > self.max_pos:
            self.context_size = self.max_pos

        if preload_prefixes:
            for ptxt in preload_prefixes:
                if ptxt:
                    self.register_prefix(ptxt)

    def _rpc_locked(self, op: int, payload: bytes = b"") -> bytes:
        if self._closed or self._proc.poll() is not None:
            raise RuntimeError("rdna_embed_cpu daemon is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(struct.pack("<II", op, len(payload)) + payload)
        self._proc.stdin.flush()
        rop, rlen = struct.unpack("<II", _read_exact(self._proc.stdout, 8))
        if rop != op:
            raise RuntimeError(f"rdna_embed_cpu RPC op mismatch: expected {op}, got {rop}")
        return _read_exact(self._proc.stdout, rlen) if rlen > 0 else b""

    def _fetch_info_locked(self) -> Dict[str, object]:
        raw = self._rpc_locked(OP_INFO)
        if len(raw) < 96:
            raise RuntimeError(f"Invalid OP_INFO response length: {len(raw)}")
        d_model, n_layers, max_pos, eos_id, isa_bits, threads, n_pref, ver = struct.unpack("<8I", raw[:32])
        src_sha = raw[32:96].decode("ascii", errors="replace").rstrip("\x00")
        isa_name = "AVX-512-VNNI" if (isa_bits & 2) else ("AVX2" if (isa_bits & 1) else "SCALAR")
        return {
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "max_pos": int(max_pos),
            "eos_token_id": int(eos_id),
            "isa": isa_name,
            "threads": int(threads),
            "prefix_slots": int(n_pref),
            "version": int(ver),
            "source_sha256": src_sha,
        }

    def info(self) -> Dict[str, object]:
        with self._lock:
            self._info = self._fetch_info_locked()
            return dict(self._info)

    def register_prefix(self, prefix_text: str) -> int:
        # Strip trailing ASCII spaces before tokenizing: Qwen3 BPE merges a trailing space with
        # the leading byte of the following EN/ZH/JA word, so caching a bare trailing-space token
        # would cause real queries to miss the prefix KV cache.
        clean_prefix = prefix_text.rstrip(" ") or prefix_text
        ids = self.tokenizer.encode(clean_prefix, add_special_tokens=False).ids
        if not ids:
            return -1
        if len(ids) >= self.context_size:
            raise ValueError(f"Prefix token length {len(ids)} exceeds context_size {self.context_size}")
        payload = struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids)
        with self._lock:
            raw = self._rpc_locked(OP_REGISTER_PREFIX, payload)
            return int(struct.unpack("<i", raw)[0])

    def clear_prefixes(self) -> None:
        with self._lock:
            self._rpc_locked(OP_CLEAR_PREFIXES)

    def _encode_one(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids + [self.eos_token_id]
        if len(ids) > self.context_size:
            raise ValueError(f"Embedding input ({len(ids)} tokens) exceeds context_size ({self.context_size})")
        return ids

    def embed_batch(
        self,
        texts: Sequence[str],
        cancel: Optional[threading.Event] = None,
    ) -> Optional[List[List[float]]]:
        if cancel is not None and cancel.is_set():
            return None
        if not texts:
            return []
        id_lists = [self._encode_one(t) for t in texts]
        parts = [struct.pack("<I", len(id_lists))]
        for ids in id_lists:
            parts.append(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
        payload = b"".join(parts)

        with self._lock:
            if cancel is not None and cancel.is_set():
                return None
            raw = self._rpc_locked(OP_EMBED_BATCH_AUTO, payload)

        if cancel is not None and cancel.is_set():
            return None
        expected_floats = len(id_lists) * self.d_model
        if len(raw) != expected_floats * 4:
            raise RuntimeError(f"Invalid embedding payload size: got {len(raw)} bytes, expected {expected_floats * 4}")
        floats = struct.unpack(f"<{expected_floats}f", raw)
        out: List[List[float]] = []
        d = self.d_model
        for i in range(len(id_lists)):
            vec = list(floats[i * d : (i + 1) * d])
            if not all(math.isfinite(x) for x in vec):
                raise ValueError("Non-finite embedding vector returned by rdna_embed_cpu")
            out.append(vec)
        return out

    def embed(
        self,
        text: str,
        cancel: Optional[threading.Event] = None,
    ) -> Optional[List[float]]:
        res = self.embed_batch([text], cancel=cancel)
        if res is None:
            return None
        return res[0]

    def unload(self) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(struct.pack("<II", OP_QUIT, 0))
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    try:
                        if stream is not None:
                            stream.close()
                    except Exception:
                        pass

    def __enter__(self) -> "CpuEmbeddingEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()
