#!/usr/bin/env python3
"""
RDNA-QuantKit One-Click Engine & Quantization Health Checker (v1.0)
===================================================================
Catches BOTH synthetic kernel regressions AND real-model long-context/quantization drift:
  1. Hardware Kernel Unit Tests (`rdna9070.exe --unit-test`: all 10 formats 150..159,
     WMMA INT8/FP8, FA-WMMA, GDN-WY, Leviathan K2/K3, Host-RAM Multi-Slab KV snapshot).
  2. Multi-Length Prefill vs Sequential Decode Verification (`--pp-verify` at N=24, 128, 556
     across chunk=64 GDN-WY and chunk=512 prefill boundaries).
  3. Cross-Backend Numerical Consistency (`i8-fused` vs `fp16` vs `native` KLD & Top-1).
  4. Optional Gold BF16 Reference KLD Audit (`--bf16-ref <npz> --prompts-json <json>`).

Example:
  python check_engine_health.py --model models_9b/Ornith-1.5-9B-uncensored-RDNA-Q4I-Q8H.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # Allow --unit-test and helper imports without numpy installed
    np = None  # type: ignore[assignment]

KIT_DIR = Path(__file__).resolve().parent
DEFAULT_EXE = KIT_DIR / "rdna9070_engine" / "rdna9070.exe"


def _require_numpy() -> Any:
    if np is None:
        raise RuntimeError("numpy is required for --model / logits KLD checks")
    return np


def _clean_dir_entry(raw_val: str) -> str:
    s = str(raw_val).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _discover_rocm_dirs(exe: Path, explicit_dirs: Optional[List[str]] = None) -> List[Path]:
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
    exe_dir = exe.resolve().parent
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
    seen = set()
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


def _rocm_env(exe: Path, explicit_dirs: Optional[List[str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    dirs = _discover_rocm_dirs(exe, explicit_dirs)
    if dirs:
        env["PATH"] = os.pathsep.join(str(p) for p in dirs) + os.pathsep + env.get("PATH", "")
    if not env.get("ROCBLAS_TENSILE_LIBPATH", "").strip():
        for d_p in dirs:
            rb = d_p / "rocblas" / "library"
            if rb.is_dir():
                env["ROCBLAS_TENSILE_LIBPATH"] = str(rb)
                break
    if not env.get("HIPBLASLT_TENSILE_LIBPATH", "").strip():
        for d_p in dirs:
            lt_g = d_p / "hipblaslt" / "library" / "gfx1201"
            lt_r = d_p / "hipblaslt" / "library"
            if lt_g.is_dir():
                env["HIPBLASLT_TENSILE_LIBPATH"] = str(lt_g)
                break
            if lt_r.is_dir():
                env["HIPBLASLT_TENSILE_LIBPATH"] = str(lt_r)
                break
    return env


def _dll_hint(rc: int) -> str:
    if rc in (3221225781, -1073741515):
        return (
            " [STATUS_DLL_NOT_FOUND: ensure amdhip64_7.dll, rocblas.dll, and libhipblaslt.dll "
            "are co-located with rdna9070.exe or provided via --rocm-bin / RDNA_ROCM_BIN / AITABLE_ROOT]"
        )
    return ""


def _kl_div(ref_logits: Any, q_logits: Any) -> float:
    npa = _require_numpy()
    r = ref_logits.astype(npa.float64)
    q = q_logits.astype(npa.float64)
    lr = r - r.max()
    lr -= npa.log(npa.exp(lr).sum())
    lq = q - q.max()
    lq -= npa.log(npa.exp(lq).sum())
    return float(npa.sum(npa.exp(lr) * (lr - lq)))


def _dump_logits(
    exe: Path, model: Path, tokens: List[int], kv: str, pp_mode: str, max_ctx: int, env: Dict[str, str]
) -> Any:
    npa = _require_numpy()
    with tempfile.NamedTemporaryFile(prefix="rdna_hc_", suffix=".bin", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [
            str(exe),
            "--model", str(model),
            "--kv", kv,
            "--pp-mode", pp_mode,
            "--max-ctx", str(max_ctx),
            "--tokens", ",".join(str(x) for x in tokens),
            "--n-predict", "1",
            "--dump-step0-logits", str(tmp_path),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"dump_logits failed ({pp_mode}): rc={res.returncode}{_dll_hint(res.returncode)}\n{res.stdout}\n{res.stderr}")
        return npa.fromfile(tmp_path, dtype=npa.float32)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def check_unit_tests(exe: Path, env: Dict[str, str]) -> bool:
    t0 = time.time()
    res = subprocess.run([str(exe), "--unit-test"], env=env, capture_output=True, text=True)
    n_pass = len(re.findall(r"\bPASS\b", res.stdout))
    n_fail = len(re.findall(r"\bFAIL\b", res.stdout))
    ok = (res.returncode == 0) and (n_fail == 0) and (n_pass > 0 or "ALL UNIT TESTS PASSED" in res.stdout)
    print(f"[1. KERNEL UNIT TESTS] {'PASS' if ok else 'FAIL'} :: rc={res.returncode} pass={n_pass} fail={n_fail} ({time.time()-t0:.1f}s){_dll_hint(res.returncode)}", flush=True)
    if not ok:
        if res.stdout:
            print(res.stdout[-1500:], flush=True)
        if res.stderr:
            print(res.stderr[-1000:], flush=True)
    return ok


def check_multilen_pp_verify(
    exe: Path, model: Path, kv: str, max_ctx: int, env: Dict[str, str]
) -> bool:
    # Deterministic diverse token stream covering short (24), GDN-WY boundary (128), and chunk-512 boundary (556)
    seq_full = [9707, 11, 358, 1079, 264, 5629, 11017, 13, 358, 646, 1492, 498, 448, 3897, 323, 2038, 13, 198]
    while len(seq_full) < 556:
        i = len(seq_full)
        seq_full.append(100 + ((i * 257 + 17) % 12000))

    all_ok = True
    print("[2. MULTI-LENGTH PREFILL VS DECODE (--pp-verify)]", flush=True)
    for n_len in (24, 128, 556):
        toks = seq_full[:n_len]
        for mode, mean_tol in (("native", 0.20), ("i8-fused", 0.35)):
            cmd = [
                str(exe),
                "--model", str(model),
                "--kv", kv,
                "--pp-mode", mode,
                "--max-ctx", str(max(max_ctx, n_len + 64)),
                "--tokens", ",".join(str(x) for x in toks),
                "--pp-verify",
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  N={n_len:3d} {mode:8s} :: ERROR (rc={res.returncode}){_dll_hint(res.returncode)}", flush=True)
                all_ok = False
                continue
            line = ""
            for ln in res.stdout.splitlines():
                if "PP_VERIFY" in ln:
                    line = ln.strip()
            m_top = re.search(r"top1_seq=(\d+).*top1_pp=(\d+)", line)
            m_diff = re.search(r"full_vocab_max_diff=([0-9.]+)\s+mean_diff=([0-9.]+)", line)
            if not m_top or not m_diff:
                print(f"  N={n_len:3d} {mode:8s} :: ERROR (missing PP_VERIFY output)", flush=True)
                all_ok = False
                continue
            t_seq, t_pp = int(m_top.group(1)), int(m_top.group(2))
            max_d, mean_d = float(m_diff.group(1)), float(m_diff.group(2))
            ok = (t_seq == t_pp) and (mean_d <= mean_tol)
            if not ok:
                all_ok = False
            print(
                f"  N={n_len:3d} {mode:8s} :: top1={t_seq}/{t_pp} | mean_diff={mean_d:.5f} (<= {mean_tol:.2f}) | max_diff={max_d:.4f} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
    return all_ok


def check_cross_backend_kld(
    exe: Path, model: Path, kv: str, max_ctx: int, env: Dict[str, str],
    prompts: Optional[List[dict]] = None,
) -> bool:
    if prompts:
        test_cases = [(c["name"], c["ids"]) for c in prompts[:3]]
    else:
        base = [9707, 11, 358, 1079, 264, 5629, 11017, 13, 358, 646, 1492, 498, 448, 3897, 323, 2038, 13, 198]
        test_cases = [
            ("short_48", (base * 3)[:48]),
            ("long_540", [100 + ((i * 257 + 17) % 12000) for i in range(540)]),
        ]
    npa = _require_numpy()
    print("[3. CROSS-BACKEND CONSISTENCY (i8-fused vs native FP16)]", flush=True)
    all_ok = True
    for name, toks in test_cases:
        l_nat = _dump_logits(exe, model, toks, kv, "native", max(max_ctx, len(toks) + 64), env)
        l_i8 = _dump_logits(exe, model, toks, kv, "i8-fused", max(max_ctx, len(toks) + 64), env)
        kld = _kl_div(l_nat, l_i8)
        t_nat, t_i8 = int(npa.argmax(l_nat)), int(npa.argmax(l_i8))
        ok = kld < 0.08
        if not ok:
            all_ok = False
        print(f"  {name:18s} (N={len(toks):3d}) :: KL(native||i8)={kld:.5f} | top1={t_nat}/{t_i8} -> {'PASS' if ok else 'WARN'}", flush=True)
    return all_ok


def check_bf16_ref(
    exe: Path, model: Path, kv: str, max_ctx: int, bf16_npz: Path, prompts: List[dict], env: Dict[str, str]
) -> Tuple[bool, float]:
    npa = _require_numpy()
    ref = npa.load(bf16_npz)["logits"]
    kls = []
    top1 = 0
    top5 = 0
    print(f"[4. GOLD BF16 REFERENCE AUDIT ({len(prompts)} prompts)]", flush=True)
    for ci, c in enumerate(prompts):
        ql = _dump_logits(exe, model, c["ids"], kv, "i8-fused", max(max_ctx, len(c["ids"]) + 64), env)
        k = _kl_div(ref[ci], ql)
        kls.append(k)
        r1 = int(npa.argmax(ref[ci]))
        q5 = npa.argsort(-ql)[:5].tolist()
        if q5[0] == r1:
            top1 += 1
        if r1 in q5:
            top5 += 1
        print(f"  {c['name']:18s} (N={len(c['ids']):3d}) :: KLD={k:.5f} | top1 ref={r1:6d} got={q5[0]:6d} {'OK' if q5[0]==r1 else 'DIFF'}", flush=True)
    mean_kl = float(npa.mean(kls))
    print(f"  SUMMARY :: mean_KLD={mean_kl:.5f} | Top1={top1}/{len(prompts)} | Top5={top5}/{len(prompts)}", flush=True)
    return True, mean_kl


def main() -> int:
    ap = argparse.ArgumentParser(description="RDNA-QuantKit One-Click Engine & Quantization Health Checker")
    ap.add_argument("--exe", default=str(DEFAULT_EXE), help="Path to rdna9070.exe")
    ap.add_argument("--model", default="", help="Optional RDNA-GGUF model for real-model checks")
    ap.add_argument("--kv", default="q8_0", choices=["q8_0", "rdna2", "rdna2_k4"])
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--skip-unit", action="store_true", help="Skip --unit-test")
    ap.add_argument("--bf16-ref", default="", help="Optional .npz containing exact BF16 logits array 'logits'")
    ap.add_argument("--prompts-json", default="", help="Optional JSON prompt list matching --bf16-ref")
    ap.add_argument("--rocm-bin", action="append", default=[], help="Optional ROCm DLL directory (also reads RDNA_ROCM_BIN)")
    args = ap.parse_args()

    exe = Path(args.exe)
    if args.skip_unit and not args.model:
        print("[ENGINE HEALTH CHECK] ERROR: Nothing to run (--skip-unit requires --model)", flush=True)
        return 1
    if args.bf16_ref and (not args.model or not args.prompts_json):
        print("[ENGINE HEALTH CHECK] ERROR: --bf16-ref requires both --model and --prompts-json", flush=True)
        return 1
    if not exe.is_file():
        print(f"[ENGINE HEALTH CHECK] ERROR: Engine binary not found: {exe}", flush=True)
        return 1

    model: Optional[Path] = None
    prompts: Optional[List[dict]] = None
    bf16_path: Optional[Path] = None
    if args.model:
        model = Path(args.model)
        if not model.is_file():
            print(f"[ENGINE HEALTH CHECK] ERROR: Model file not found: {model}", flush=True)
            return 1
        if np is None:
            print("[ENGINE HEALTH CHECK] ERROR: numpy is required for --model / logits KLD checks", flush=True)
            return 1
        if args.prompts_json:
            prompts_p = Path(args.prompts_json)
            if not prompts_p.is_file():
                print(f"[ENGINE HEALTH CHECK] ERROR: Prompts JSON not found: {prompts_p}", flush=True)
                return 1
            prompts = json.loads(prompts_p.read_text(encoding="utf-8"))
        if args.bf16_ref:
            bf16_path = Path(args.bf16_ref)
            if not bf16_path.is_file():
                print(f"[ENGINE HEALTH CHECK] ERROR: BF16 reference file not found: {bf16_path}", flush=True)
                return 1

    env = _rocm_env(exe, args.rocm_bin)
    ok_all = True

    if not args.skip_unit:
        if not check_unit_tests(exe, env):
            ok_all = False

    if model is not None:
        if not check_multilen_pp_verify(exe, model, args.kv, args.max_ctx, env):
            ok_all = False
        if not check_cross_backend_kld(exe, model, args.kv, args.max_ctx, env, prompts=prompts):
            ok_all = False
        if bf16_path is not None and prompts:
            check_bf16_ref(exe, model, args.kv, args.max_ctx, bf16_path, prompts, env)

    print(f"\n[ENGINE HEALTH CHECK] {'ALL PASS' if ok_all else 'ISSUES FOUND'}", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
