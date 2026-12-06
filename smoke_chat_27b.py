#!/usr/bin/env python3
"""Real Qwen3.5 BPE Chat & Coherence Smoke Test for rdna9070.exe (0.8B & 27B)."""
from __future__ import annotations

import argparse
import functools
import re
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple


def _read_gguf_tokenizer_kvs(gguf_path: Path) -> Dict[str, object]:
    """Read tokenizer.* and architecture metadata directly from any GGUF v3 (including custom types 150..159)."""
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    wanted = {
        "general.architecture",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.add_bos_token",
        "minicpm5_moe.attention.head_count_kv",
        "qwen35.attention.head_count_kv",
    }
    out: Dict[str, object] = {}
    with gguf_path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            kl = struct.unpack("<Q", f.read(8))[0]
            k = f.read(kl).decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8:
                vl = struct.unpack("<Q", f.read(8))[0]
                if k in wanted:
                    out[k] = f.read(vl).decode("utf-8", errors="replace")
                else:
                    f.seek(vl, 1)
            elif vt == 9:
                at, al = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    if k in wanted:
                        arr = []
                        for _ in range(al):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            arr.append(f.read(sl).decode("utf-8", errors="replace"))
                        out[k] = arr
                    else:
                        for _ in range(al):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            f.seek(sl, 1)
                elif at == 5 and k in wanted:
                    out[k] = list(struct.unpack(f"<{al}i", f.read(4 * al)))
                else:
                    f.seek(sz[at] * al, 1)
            else:
                if k in wanted and vt == 4:
                    out[k] = struct.unpack("<I", f.read(4))[0]
                elif k in wanted and vt == 7:
                    out[k] = bool(struct.unpack("<?", f.read(1))[0])
                else:
                    f.seek(sz[vt], 1)
    return out


def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_sym(ch: str) -> bool:
    return (not ch.isspace()) and (not _is_letter(ch)) and (not _is_number(ch))


def qwen35_pretokenize(text: str) -> List[str]:
    r"""Exact pure-Python implementation of Qwen2/Qwen3.5 regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    """
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'":
            if i + 2 < n and text[i + 1 : i + 3].lower() in ("re", "ve", "ll"):
                out.append(text[i : i + 3])
                i += 3
                continue
            if i + 1 < n and text[i + 1].lower() in ("s", "t", "m", "d"):
                out.append(text[i : i + 2])
                i += 2
                continue
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_letter(ch):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and (not _is_number(ch)) and i + 1 < n and _is_letter(text[i + 1]):
            j = i + 2
            while j < n and _is_letter(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 3. \p{N} (single digit)
        if _is_number(ch):
            out.append(ch)
            i += 1
            continue
        # 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if _is_sym(ch) or (ch == " " and i + 1 < n and _is_sym(text[i + 1])):
            j = i + (1 if ch == " " else 0)
            while j < n and _is_sym(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            j = i
            last_nl = -1
            while j < n and text[j].isspace():
                if text[j] in ("\r", "\n"):
                    last_nl = j
                j += 1
            if last_nl >= i:
                out.append(text[i : last_nl + 1])
                i = last_nl + 1
            elif j == n:
                out.append(text[i:j])
                i = j
            elif j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
            else:
                out.append(text[i:j])
                i = j
            continue
        out.append(ch)
        i += 1
    return out


def minicpm5_pretokenize(text: str) -> List[str]:
    r"""Exact pure-Python two-stage MiniCPM5 pre-tokenizer:
    Stage 1 isolates \p{N}{1,3} runs; Stage 2 applies Qwen/GPT-4 regex to each non-number span.
    100% ID parity with llama.cpp LLAMA_VOCAB_PRE_TYPE_MINICPM5.
    """
    out: List[str] = []
    n = len(text)
    i = 0
    start = 0
    while i < n:
        if _is_number(text[i]):
            if i > start:
                out.extend(qwen35_pretokenize(text[start:i]))
            j = i + 1
            while j < n and (j - i) < 3 and _is_number(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            start = j
        else:
            i += 1
    if start < n:
        out.extend(qwen35_pretokenize(text[start:n]))
    return out


class Qwen35GGUFTokenizer:
    def __init__(self, gguf_path: Path, fallback_gguf: Path | None = None):
        kvs = _read_gguf_tokenizer_kvs(gguf_path)
        self.arch: str = str(kvs.get("general.architecture", ""))
        kv_hk = kvs.get("minicpm5_moe.attention.head_count_kv", kvs.get("qwen35.attention.head_count_kv"))
        self.n_head_kv: int = int(kv_hk) if kv_hk is not None else 0  # type: ignore[arg-type]
        if "tokenizer.ggml.tokens" not in kvs or "tokenizer.ggml.merges" not in kvs:
            if fallback_gguf is None or not fallback_gguf.exists():
                raise ValueError(f"GGUF {gguf_path} missing tokenizer metadata and no fallback provided")
            kvs = _read_gguf_tokenizer_kvs(fallback_gguf)
            self.source_path = fallback_gguf
            if not self.arch:
                self.arch = str(kvs.get("general.architecture", ""))
        else:
            self.source_path = gguf_path
        self.pre_type: str = str(kvs.get("tokenizer.ggml.pre", ""))
        self.is_minicpm5: bool = (self.arch == "minicpm5_moe") or (self.pre_type == "minicpm5")
        self.id2tok: List[str] = list(kvs["tokenizer.ggml.tokens"])  # type: ignore[arg-type]
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.id2tok)}
        merges: List[str] = list(kvs["tokenizer.ggml.merges"])  # type: ignore[arg-type]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = i
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        ttypes = kvs.get("tokenizer.ggml.token_type")
        if self.is_minicpm5 and isinstance(ttypes, list) and len(ttypes) == len(self.id2tok):
            self.special = {self.id2tok[i]: i for i, tt in enumerate(ttypes) if tt != 1}
        else:
            self.special = {
                t: i for t, i in self.tok2id.items()
                if (t.startswith("<|") and t.endswith("|>"))
                or t in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
            }
        self.bos_id: int | None = (
            int(kvs["tokenizer.ggml.bos_token_id"]) if "tokenizer.ggml.bos_token_id" in kvs else None  # type: ignore[arg-type]
        )
        self.add_bos_token: bool = bool(kvs.get("tokenizer.ggml.add_bos_token", False))
        self.eos_id = int(kvs["tokenizer.ggml.eos_token_id"]) if "tokenizer.ggml.eos_token_id" in kvs else self.tok2id.get("<|im_end|>", 248046)  # type: ignore[arg-type]
        if "tokenizer.ggml.eot_token_id" in kvs:
            self.eot_id = int(kvs["tokenizer.ggml.eot_token_id"])  # type: ignore[arg-type]
        elif self.is_minicpm5:
            self.eot_id = self.tok2id.get("<|im_end|>", self.eos_id)
        else:
            self.eot_id = self.tok2id.get("<|endoftext|>", 248044)
        self.chat_eos_id: int = self.tok2id.get("<|im_end|>", self.eos_id)
        self._sp_re = (
            re.compile("(" + "|".join(re.escape(k) for k in sorted(self.special.keys(), key=len, reverse=True)) + ")")
            if self.special
            else None
        )
        bpe_ranks = self.bpe_ranks

        @functools.lru_cache(maxsize=65536)
        def _bpe_cached(token: str) -> Tuple[str, ...]:
            word = tuple(token)
            if len(word) <= 1:
                return word
            while True:
                best_rank = 1 << 60
                best_pair: Tuple[str, str] | None = None
                for idx in range(len(word) - 1):
                    p = (word[idx], word[idx + 1])
                    r = bpe_ranks.get(p)
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = p
                if best_pair is None:
                    break
                first, second = best_pair
                new_word: List[str] = []
                i = 0
                n_w = len(word)
                while i < n_w:
                    if i + 1 < n_w and word[i] == first and word[i + 1] == second:
                        new_word.append(first + second)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                word = tuple(new_word)
                if len(word) == 1:
                    break
            return word

        self._bpe_cached = _bpe_cached

    def _bpe(self, token: str) -> Tuple[str, ...]:
        return self._bpe_cached(token)

    def pretokenize(self, text: str) -> List[str]:
        if self.is_minicpm5:
            return minicpm5_pretokenize(text)
        return qwen35_pretokenize(text)

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        segs = self._sp_re.split(text) if self._sp_re is not None else [text]
        for seg in segs:
            if not seg:
                continue
            if seg in self.special:
                ids.append(self.special[seg])
                continue
            for ch in self.pretokenize(seg):
                u = "".join(self.b2u[b] for b in ch.encode("utf-8"))
                for piece in self._bpe(u):
                    tid = self.tok2id.get(piece)
                    if tid is not None:
                        ids.append(tid)
        if add_bos and self.add_bos_token and self.bos_id is not None:
            if not ids or ids[0] != self.bos_id:
                ids.insert(0, self.bos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        out_parts: List[str] = []
        buf = bytearray()
        for tid in ids:
            t = self.id2tok[tid] if 0 <= tid < len(self.id2tok) else ""
            if t in self.special:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out_parts.append(t)
            else:
                for ch in t:
                    if ch in self.u2b:
                        buf.append(self.u2b[ch])
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def run_prompt(model_path: str, kv: str, tok: Qwen35GGUFTokenizer, prompt: str, n_predict: int, fp8: bool, mtp_path: str = "") -> Tuple[str, str, str, str]:
    ids = tok.encode(prompt)
    stop_arg = ",".join(str(x) for x in sorted({tok.eos_id, tok.eot_id}))
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File",
        str(Path(__file__).resolve().parent / "rdna9070_engine" / "run_rdna9070.ps1"),
        "--model", model_path, "--kv", kv,
        "--tokens", ",".join(str(i) for i in ids),
        "--n-predict", str(n_predict),
        "--stop-ids", stop_arg,
    ]
    if fp8:
        cmd.append("--pp-fp8")
    if mtp_path:
        cmd.extend(["--mtp", mtp_path])
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    gen_ids: List[int] = []
    speed = ""
    stop_reason = ""
    mtp_stats = ""
    for line in p.stdout.splitlines():
        if line.startswith("GENERATED_TOKENS"):
            raw = line.split(":", 1)[1].strip()
            gen_ids = [int(x) for x in raw.split(",") if x.strip()] if raw else []
        elif line.startswith("DECODE_SPEED:"):
            speed = line
        elif line.startswith("STOP_REASON:"):
            stop_reason = line
        elif line.startswith("MTP_STATS"):
            mtp_stats = line
    return tok.decode(gen_ids), speed, stop_reason, mtp_stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="")
    ap.add_argument("--kv", default="rdna2_k4")
    ap.add_argument("--n-predict", type=int, default=192)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--vocab-gguf", default="")
    args = ap.parse_args()

    vocab_fb = Path(args.vocab_gguf) if args.vocab_gguf else None
    tok = Qwen35GGUFTokenizer(Path(args.model), fallback_gguf=vocab_fb)
    print(f"[TOKENIZER] loaded from {tok.source_path.name} (eos={tok.eos_id}, eot={tok.eot_id})", flush=True)
    prompts = [
        ("EN_Explain", "<|im_start|>user\nExplain in two concise sentences why Fast Walsh-Hadamard Transform helps 2-bit weight quantization.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
        ("ZH_TW", "<|im_start|>user\n請用兩句繁體中文說明為什麼顯示卡的顯存頻寬決定了大型語言模型的解碼速度。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
        ("Python_Code", "<|im_start|>user\nWrite a clean Python function `binary_search(arr, target)` with docstring and no extra commentary.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
    ]
    for label, pr in prompts:
        txt, spd, sr, ms = run_prompt(args.model, args.kv, tok, pr, args.n_predict, args.fp8, args.mtp)
        extra = f" | {ms}" if ms else ""
        print(f"\n=== [{label}] ({args.kv}, fp8={int(args.fp8)}, mtp={int(bool(args.mtp))}) | {sr} | {spd}{extra} ===")
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
