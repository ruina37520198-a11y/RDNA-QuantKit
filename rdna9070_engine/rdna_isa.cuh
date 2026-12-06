#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// RDNA Family Compile-Time ISA Detection (RDNA 1 / 2 / 3 / 3.5 / 4)
// Supports single-arch and multi-arch fat binaries (--offload-arch=...)
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    #define RDNA_ARCH_GEN 40
#elif defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    #define RDNA_ARCH_GEN 35
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    #define RDNA_ARCH_GEN 30
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    #define RDNA_ARCH_GEN 20
#elif defined(__gfx1012__)
    #define RDNA_ARCH_GEN 12
#elif defined(__gfx1010__) || defined(__gfx1011__)
    #define RDNA_ARCH_GEN 10
#else
    #define RDNA_ARCH_GEN 0
#endif

#define RDNA_HAS_SUDOT4   (RDNA_ARCH_GEN >= 30)  // v_dot4_i32_iu8 (RDNA 3 / 3.5 / 4)
#define RDNA_HAS_SDOT4    (RDNA_ARCH_GEN >= 12)  // v_dot4_i32_i8  (RDNA 1.2 / 2 / 3 / 3.5 / 4)
#define RDNA_HAS_HW_FP8   (RDNA_ARCH_GEN >= 40)  // Native OCP FP8 E4M3 WMMA + v_cvt_pk_fp8_f32 (RDNA 4)
#define RDNA_HAS_WMMA_F16 (RDNA_ARCH_GEN >= 30)  // Native FP16 WMMA (RDNA 3 / 3.5 / 4)

// Hardware VGPR file per SIMD across the RDNA family:
//   - 1,536 VGPRs/SIMD: gfx1100 (Navi 31), gfx1101 (Navi 32), gfx1151 (Strix Halo), gfx1200/1201 (RDNA 4)
//   - 1,024 VGPRs/SIMD: gfx101x (RDNA 1), gfx103x (RDNA 2), gfx1102 (Navi 33), gfx1103 (Phoenix/Hawk),
//                       gfx1150 (Strix Point), gfx1152/1153 (Krackan/Gorgon)
// Matching __launch_bounds__ to the exact per-SIMD VGPR file guarantees 0 VGPR Spill across ALL 13+ RDNA targets!
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 12)
    #define RDNA_KV_LAUNCH_MIN_BLOCKS 1
    #define RDNA_GEMV_LAUNCH_MIN_WAVES 8
    #define RDNA_PTQ1_K3_LAUNCH_MIN_WAVES 6
    #define RDNA_Q4_0_K2_LAUNCH_MIN_WAVES 4
    #define RDNA_Q4_0_K3_LAUNCH_MIN_WAVES 4
#elif defined(__HIP_DEVICE_COMPILE__) && ( \
        ((RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 30)) || \
        defined(__gfx1102__) || defined(__gfx1103__) || \
        defined(__gfx1150__) || defined(__gfx1152__) || defined(__gfx1153__))
    #define RDNA_KV_LAUNCH_MIN_BLOCKS 2
    #define RDNA_GEMV_LAUNCH_MIN_WAVES 12
    #define RDNA_PTQ1_K3_LAUNCH_MIN_WAVES 8
    #define RDNA_Q4_0_K2_LAUNCH_MIN_WAVES RDNA_GEMV_LAUNCH_MIN_WAVES
    #define RDNA_Q4_0_K3_LAUNCH_MIN_WAVES RDNA_PTQ1_K3_LAUNCH_MIN_WAVES
#else
    #define RDNA_KV_LAUNCH_MIN_BLOCKS 4
    #define RDNA_GEMV_LAUNCH_MIN_WAVES 16
    #define RDNA_PTQ1_K3_LAUNCH_MIN_WAVES 16
    #define RDNA_Q4_0_K2_LAUNCH_MIN_WAVES RDNA_GEMV_LAUNCH_MIN_WAVES
    #define RDNA_Q4_0_K3_LAUNCH_MIN_WAVES RDNA_PTQ1_K3_LAUNCH_MIN_WAVES
#endif

// ============================================================================
// Portable Wave32 Dot-Product Intrinsics (1-cycle hardware on RDNA 2/3/3.5/4!)
// ============================================================================
// dp4a_ss: signed int8x4 . signed int8x4 + int32
__device__ __forceinline__ int dp4a_ss(int a, int b, int c) {
#if RDNA_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif RDNA_HAS_SDOT4
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int s = c;
    s += (int)(int8_t)( a        & 0xFF) * (int)(int8_t)( b        & 0xFF);
    s += (int)(int8_t)((a >>  8) & 0xFF) * (int)(int8_t)((b >>  8) & 0xFF);
    s += (int)(int8_t)((a >> 16) & 0xFF) * (int)(int8_t)((b >> 16) & 0xFF);
    s += (int)(int8_t)((a >> 24) & 0xFF) * (int)(int8_t)((b >> 24) & 0xFF);
    return s;
#endif
}

// dp4a_us: unsigned 4x[0..127] . signed int8x4 + int32
// All RDNA-QuantKit unsigned packed weights (Q2U in [0..3], Q4I in [0..15], KVRDNA4 in [1..15])
// have bit 7 == 0, so on RDNA 2 (which has sdot4 but not sudot4), sdot4((int)a, b, c) is
// BIT-EXACT in 1 single VALU cycle with ZERO extra instructions!
__device__ __forceinline__ int dp4a_us(uint32_t a, int b, int c) {
#if RDNA_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(false, (int)a, true, b, c, false);
#elif RDNA_HAS_SDOT4
    return __builtin_amdgcn_sdot4((int)a, b, c, false);
#else
    int s = c;
    s += (int)( a        & 0xFFu) * (int)(int8_t)( b        & 0xFF);
    s += (int)((a >>  8) & 0xFFu) * (int)(int8_t)((b >>  8) & 0xFF);
    s += (int)((a >> 16) & 0xFFu) * (int)(int8_t)((b >> 16) & 0xFF);
    s += (int)((a >> 24) & 0xFFu) * (int)(int8_t)((b >> 24) & 0xFF);
    return s;
#endif
}

// Portable OCP FP8 E4M3 (saturated finite, bias=7, max=448.0) conversion:
// Hardware v_cvt_pk_fp8_f32 on RDNA 4; clean branchless software fallback on RDNA 1/2/3/3.5
// so multi-arch fat binaries compile with 0 errors and 0 register bloat!
__device__ __forceinline__ uint8_t rdna_cvt_f32_to_fp8_e4m3(float f) {
#if RDNA_HAS_HW_FP8
    return (uint8_t)__hip_cvt_float_to_fp8(f, __HIP_SATFINITE, __HIP_E4M3);
#else
    uint32_t u = __float_as_uint(f);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu); // saturate +/-448.0
    if (abs_u < 0x3B000000u) return (uint8_t)sign;            // underflow to +/-0
    int exp = (int)((abs_u >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = abs_u & 0x7FFFFFu;
    if (exp <= 0) {
        uint32_t shift = (uint32_t)(1 - exp) + 20u;
        uint32_t sig = (0x800000u | mant);
        uint32_t m = (shift < 32u) ? ((sig + (1u << (shift - 1u))) >> shift) : 0u;
        if (m >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (m & 0x07u));
    }
    uint32_t r = (mant + 0x80000u) >> 20;
    if (r >= 8u) { r = 0u; exp += 1; }
    if (exp >= 15 && r >= 7u) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | (r & 0x07u));
#endif
}

// ============================================================================
// Runtime AMD RDNA GPU Capability Probe
// ============================================================================
struct RDNAArchInfo {
    int device_id = 0;
    std::string device_name;
    std::string gcn_arch;        // e.g. "gfx1201", "gfx1151", "gfx1100", "gfx1030"
    std::string gen_label;       // e.g. "RDNA 4", "RDNA 3.5", "RDNA 3", "RDNA 2", "RDNA 1"
    int gen = 0;                 // 40, 35, 30, 20, 12, 10
    int wgp_count = 16;          // hipDeviceProp_t::multiProcessorCount on RDNA (WGPs)
    int cu_count = 32;           // Logical CUs (~2 CUs per RDNA WGP)
    int warp_size = 32;
    size_t total_vram_bytes = 0;
    bool is_apu = false;
    bool has_hw_fp8 = false;
    bool has_wmma_f16 = false;
    bool has_sudot4 = false;
    bool has_sdot4 = false;
    int max_kv_gqa_tile = 4;     // 6 on RDNA 3/3.5/4 (1536 VGPR/SIMD), 4 on RDNA 2 (1024 VGPR/SIMD)
};

inline bool probe_rdna_arch(int device_id, RDNAArchInfo & info) {
    info = RDNAArchInfo{};
    info.device_id = device_id;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    info.device_name = prop.name;
    std::string raw_arch = prop.gcnArchName;
    size_t colon = raw_arch.find(':');
    info.gcn_arch = (colon == std::string::npos) ? raw_arch : raw_arch.substr(0, colon);
    info.wgp_count = prop.multiProcessorCount;
    info.cu_count  = prop.multiProcessorCount * 2; // RDNA groups 2 CUs per WGP; HIP reports WGPs on Windows
    info.warp_size = prop.warpSize;
    info.total_vram_bytes = prop.totalGlobalMem;
    info.is_apu = (prop.integrated != 0);

    if (info.gcn_arch.rfind("gfx12", 0) == 0) {
        info.gen = 40; info.gen_label = "RDNA 4";
        info.has_hw_fp8 = true; info.has_wmma_f16 = true; info.has_sudot4 = true; info.has_sdot4 = true;
        info.max_kv_gqa_tile = 6;
    } else if (info.gcn_arch.rfind("gfx115", 0) == 0) {
        info.gen = 35; info.gen_label = "RDNA 3.5";
        info.has_hw_fp8 = false; info.has_wmma_f16 = true; info.has_sudot4 = true; info.has_sdot4 = true;
        // Strix Halo (gfx1151) has 1536 VGPR/SIMD; Strix Point/Krackan (gfx1150/1152) have 1024 VGPR/SIMD
        info.max_kv_gqa_tile = (info.gcn_arch == "gfx1151") ? 6 : 4;
    } else if (info.gcn_arch.rfind("gfx11", 0) == 0) {
        info.gen = 30; info.gen_label = "RDNA 3";
        info.has_hw_fp8 = false; info.has_wmma_f16 = true; info.has_sudot4 = true; info.has_sdot4 = true;
        // Navi 31/32 (gfx1100/1101) have 1536 VGPR/SIMD; Navi 33/Phoenix (gfx1102/1103) have 1024 VGPR/SIMD
        info.max_kv_gqa_tile = (info.gcn_arch == "gfx1100" || info.gcn_arch == "gfx1101") ? 6 : 4;
    } else if (info.gcn_arch.rfind("gfx103", 0) == 0) {
        info.gen = 20; info.gen_label = "RDNA 2";
        info.has_hw_fp8 = false; info.has_wmma_f16 = false; info.has_sudot4 = false; info.has_sdot4 = true;
        info.max_kv_gqa_tile = 4;
    } else if (info.gcn_arch == "gfx1012") {
        info.gen = 12; info.gen_label = "RDNA 1 (sdot4)";
        info.has_hw_fp8 = false; info.has_wmma_f16 = false; info.has_sudot4 = false; info.has_sdot4 = true;
        info.max_kv_gqa_tile = 4;
    } else if (info.gcn_arch.rfind("gfx101", 0) == 0) {
        info.gen = 10; info.gen_label = "RDNA 1";
        info.has_hw_fp8 = false; info.has_wmma_f16 = false; info.has_sudot4 = false; info.has_sdot4 = false;
        info.max_kv_gqa_tile = 4;
    } else {
        info.gen = 0; info.gen_label = "Unknown/Non-RDNA";
        info.max_kv_gqa_tile = 4;
    }
    return true;
}

inline RDNAArchInfo detect_rdna_arch(int device_id = 0) {
    RDNAArchInfo info;
    if (!probe_rdna_arch(device_id, info)) {
        fprintf(stderr, "ERROR: hipGetDeviceProperties(%d) failed — no compatible AMD ROCm/HIP GPU detected!\n", device_id);
        exit(1);
    }
    if (info.warp_size != 32) {
        fprintf(stderr, "ERROR: RDNA-QuantKit requires Wave32 GPU (detected %s with warpSize=%d).\n",
                info.gcn_arch.c_str(), info.warp_size);
        exit(1);
    }
    return info;
}

// Pure deterministic ranking key for auto-selecting the best discrete RDNA GPU over an integrated iGPU.
// Returns false if `a` is ineligible (missing kernel binary, non-Wave32, or unknown non-RDNA arch).
struct RDNADeviceCandidate {
    RDNAArchInfo arch;
    bool has_binary = false;
};

inline bool rdna_candidate_eligible(const RDNADeviceCandidate & c) {
    return c.has_binary && c.arch.warp_size == 32 && c.arch.gen > 0;
}

inline bool rdna_candidate_better(const RDNADeviceCandidate & a, const RDNADeviceCandidate & b) {
    bool ea = rdna_candidate_eligible(a), eb = rdna_candidate_eligible(b);
    if (ea != eb) return ea;
    if (!ea) return false;
    // 1. Discrete GPU ALWAYS takes precedence over integrated APU/iGPU (prevents binding to 2-CU gfx1036!)
    bool da = !a.arch.is_apu, db = !b.arch.is_apu;
    if (da != db) return da;
    // 2. Higher compute capacity (WGPs)
    if (a.arch.wgp_count != b.arch.wgp_count) return a.arch.wgp_count > b.arch.wgp_count;
    // 3. Larger VRAM
    if (a.arch.total_vram_bytes != b.arch.total_vram_bytes) return a.arch.total_vram_bytes > b.arch.total_vram_bytes;
    // 4. Newer RDNA generation
    if (a.arch.gen != b.arch.gen) return a.arch.gen > b.arch.gen;
    return a.arch.device_id < b.arch.device_id;
}

// Choose target device index from probed candidates:
//   - req_device < 0 ("auto"): pick highest-ranked eligible GPU (discrete > APU > WGP > VRAM > gen).
//   - req_device == 0 && !strict_device: backward-compatible default (all legacy configs pass `--device 0`).
//     If device 0 is integrated (APU/iGPU) OR lacks a compiled kernel binary, and a better eligible
//     discrete GPU exists, auto-promote to that discrete GPU (pure APU-only machines still keep device 0!).
//   - req_device > 0 or strict_device: honor requested device index strictly.
inline int choose_rdna_device_index(
        const std::vector<RDNADeviceCandidate> & cands,
        int req_device,
        bool strict_device,
        bool * auto_promoted = nullptr) {
    if (auto_promoted) *auto_promoted = false;
    int n = (int)cands.size();
    if (n <= 0) return -1;

    int best_idx = -1;
    for (int i = 0; i < n; ++i) {
        if (!rdna_candidate_eligible(cands[i])) continue;
        if (best_idx < 0 || rdna_candidate_better(cands[i], cands[best_idx])) {
            best_idx = i;
        }
    }

    if (req_device < 0) {
        return best_idx;
    }
    if (req_device >= n) {
        return -1;
    }
    if (req_device == 0 && !strict_device) {
        const auto & c0 = cands[0];
        bool need_promote = (!rdna_candidate_eligible(c0)) || c0.arch.is_apu;
        if (need_promote && best_idx > 0 && rdna_candidate_eligible(cands[best_idx])) {
            // Only auto-promote from a valid APU to a discrete GPU (or from an ineligible device to any eligible GPU)
            if (!rdna_candidate_eligible(c0) || !cands[best_idx].arch.is_apu) {
                if (auto_promoted) *auto_promoted = true;
                return best_idx;
            }
        }
    }
    return req_device;
}

inline void print_rdna_arch_banner(const RDNAArchInfo & info) {
    printf("[RDNA-GPU] dev=%d | %s | arch=%s (%s%s) | WGPs=%d (~%d CUs) | wave=%d | VRAM=%.0f MiB | fp8_wmma=%d wmma_f16=%d sudot4=%d sdot4=%d kv_max_gqa=%d\n",
           info.device_id, info.device_name.c_str(), info.gcn_arch.c_str(), info.gen_label.c_str(),
           info.is_apu ? ", APU/Unified" : "",
           info.wgp_count, info.cu_count, info.warp_size, info.total_vram_bytes / (1024.0 * 1024.0),
           (int)info.has_hw_fp8, (int)info.has_wmma_f16, (int)info.has_sudot4, (int)info.has_sdot4,
           info.max_kv_gqa_tile);
}
