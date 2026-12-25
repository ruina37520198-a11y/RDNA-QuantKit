#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include "rdna_kernels.cuh"

// ============================================================================
// Hybrid Concurrent CPU + GPU MoE Execution Engine (rdna_moe_cpu.cuh)
//
// Enables arbitrary per-layer expert splitting (0 <= n_gpu_experts <= n_expert)
// where GPU computes Shared Expert + GPU-resident Routed Experts while CPU
// concurrently computes Host-RAM Routed Experts using runtime-dispatched
// AVX-512 VNNI -> AVX2+FMA -> Scalar kernels directly on GPU-produced Q8Blk128
// activations and raw GGML Q4_K / Q6_K blocks (zero conversion, zero PCIe weight
// transfer, zero per-layer hipStreamSynchronize, 100% static HIP Graph safe!).
// ============================================================================

static constexpr int MCPM_CPU_MAX_BATCH  = 3;
static constexpr int MCPM_CPU_MAX_USED   = 32;
static constexpr int MCPM_CPU_MAX_EMBD   = 8192;
static constexpr int MCPM_CPU_MAX_BLK128 = MCPM_CPU_MAX_EMBD / 128;

// Shared Coherent Pinned Mailbox between GPU HIP Graph and CPU Worker Pool
struct alignas(64) MoECpuMailbox {
    alignas(64) volatile uint32_t gpu_ready;   // modular monotonic counter incremented by GPU signal kernel
    alignas(64) volatile uint32_t cpu_done;    // modular monotonic counter written by CPU coordinator
    alignas(64) volatile uint32_t abort_flag;  // set to 1 on shutdown to prevent GPU spin hang
    alignas(64) volatile int32_t  layer_idx;   // active MoE layer index [0..n_layer-1]
    volatile int32_t  batch_size;              // 1 (K=1 decode) or 3 (K=3 verify)
    volatile uint32_t status_err;              // set to 1 by GPU on TDR spin timeout / abort (prevents dirty read!)
    int32_t pad_meta[13];
    alignas(64) int32_t  moe_idx[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_USED];
    alignas(64) float    moe_w[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_USED];
    alignas(64) Q8Blk128 q8_embd[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_BLK128];
    alignas(64) float    cpu_out[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_EMBD];
};

enum CpuSimdIsa {
    CPU_ISA_SCALAR      = 0,
    CPU_ISA_AVX2_FMA    = 1,
    CPU_ISA_AVX512_VNNI = 2,
};

static inline const char * cpu_isa_name(CpuSimdIsa isa) {
    switch (isa) {
        case CPU_ISA_AVX512_VNNI: return "AVX-512-VNNI";
        case CPU_ISA_AVX2_FMA:    return "AVX2+FMA";
        default:                  return "SCALAR";
    }
}

#if !defined(__HIP_DEVICE_COMPILE__)

#if defined(_MSC_VER) || defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <intrin.h>
  #include <immintrin.h>
  #include <malloc.h>
#else
  #include <cpuid.h>
  #include <immintrin.h>
#endif

static inline void cpu_pause_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

static inline int detect_physical_core_count() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
            int cores = 0;
            size_t off = 0;
            while (off < len) {
                auto * info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore) cores++;
                if (info->Size == 0) break;
                off += info->Size;
            }
            if (cores > 0) return cores;
        }
    }
#endif
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 8;
    return (hw >= 4) ? (int)(hw / 2) : (int)hw;
}

static inline CpuSimdIsa detect_cpu_simd_isa() {
#if defined(__x86_64__) || defined(_M_X64)
    int info[4] = {0, 0, 0, 0};
#if defined(_WIN32)
    __cpuidex(info, 0, 0);
#else
    __cpuid_count(0, 0, info[0], info[1], info[2], info[3]);
#endif
    if (info[0] < 7) return CPU_ISA_SCALAR;

    int l1[4] = {0, 0, 0, 0};
    int l7[4] = {0, 0, 0, 0};
#if defined(_WIN32)
    __cpuidex(l1, 1, 0);
    __cpuidex(l7, 7, 0);
#else
    __cpuid_count(1, 0, l1[0], l1[1], l1[2], l1[3]);
    __cpuid_count(7, 0, l7[0], l7[1], l7[2], l7[3]);
#endif
    bool has_osxsave = (l1[2] & (1 << 27)) != 0;
    bool has_avx     = (l1[2] & (1 << 28)) != 0;
    bool has_fma     = (l1[2] & (1 << 12)) != 0;
    bool has_f16c    = (l1[2] & (1 << 29)) != 0;
    if (!has_osxsave || !has_avx) return CPU_ISA_SCALAR;

    uint64_t xcr0 = _xgetbv(0);
    bool os_ymm = (xcr0 & 0x6ULL) == 0x6ULL;
    bool os_zmm = (xcr0 & 0xE6ULL) == 0xE6ULL;

    bool has_avx2     = (l7[1] & (1 << 5))  != 0;
    bool has_avx512f  = (l7[1] & (1 << 16)) != 0;
    bool has_avx512bw = (l7[1] & (1 << 30)) != 0;
    bool has_avx512vl = (l7[1] & (1 << 31)) != 0;
    bool has_vnni     = (l7[2] & (1 << 11)) != 0;

    if (os_zmm && has_avx512f && has_avx512bw && has_avx512vl && has_vnni && has_fma && has_f16c) {
        return CPU_ISA_AVX512_VNNI;
    }
    if (os_ymm && has_avx2 && has_fma && has_f16c) {
        return CPU_ISA_AVX2_FMA;
    }
#endif
    return CPU_ISA_SCALAR;
}

// Portable bit-exact IEEE-754 binary16 <-> float32 helpers
static inline float moe_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t moe_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) { rounded = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

// ============================================================================
// Pre-packed Cacheable Activation Buffer (L1-resident, zero-shuffle SIMD!)
// ============================================================================
struct alignas(64) CpuPackedX {
    int n_blk256 = 0;
    // Q4_K pair-packed [sub0|sub2], [sub1|sub3] per 128-elem half -> 2x64B per Q8Blk128
    std::vector<int8_t>  q4_lo;   // [n_blk256 * 128]
    std::vector<int8_t>  q4_hi;   // [n_blk256 * 128]
    // Linear int8 for Q6_K (256B per block)
    std::vector<int8_t>  q_lin;   // [n_blk256 * 256]
    // Scales & pre-ordered SIMD scale tables (eliminates per-row shuffles/inserts!)
    std::vector<float>   dx;      // [n_blk256 * 8]  linear [0..7]
    std::vector<float>   dx_q4;   // [n_blk256 * 8]  pre-ordered [0,2,1,3,4,6,5,7] for 1-load AVX-512 Q4_K
    std::vector<float>   dx_q6;   // [n_blk256 * 16] pre-duplicated [0,0,1,1,...,7,7] for 1-load AVX-512 Q6_K
    std::vector<float>   dx_isum; // [n_blk256 * 8]  = dx[s] * (float)isum[s]
    std::vector<int32_t> sum16;   // [n_blk256 * 16] per-16 subblock sum of x_i8
    std::vector<int32_t> s32_q6;  // [n_blk256 * 16] = sum16[i] * 32 for 1-load AVX-512 Q6_K

    void resize_for(int K) {
        int nb = K >> 8;
        if (nb == n_blk256) return;
        n_blk256 = nb;
        q4_lo.resize((size_t)nb * 128 + 64);
        q4_hi.resize((size_t)nb * 128 + 64);
        q_lin.resize((size_t)nb * 256 + 64);
        dx.resize((size_t)nb * 8 + 8);
        dx_q4.resize((size_t)nb * 8 + 8);
        dx_q6.resize((size_t)nb * 16 + 16);
        dx_isum.resize((size_t)nb * 8 + 8);
        sum16.resize((size_t)nb * 16 + 16);
        s32_q6.resize((size_t)nb * 16 + 16);
    }

    inline void finish_blk_tables(int kb) {
        const float * d = dx.data() + (size_t)kb * 8;
        float * q4 = dx_q4.data() + (size_t)kb * 8;
        q4[0] = d[0]; q4[1] = d[2]; q4[2] = d[1]; q4[3] = d[3];
        q4[4] = d[4]; q4[5] = d[6]; q4[6] = d[5]; q4[7] = d[7];
        float * q6 = dx_q6.data() + (size_t)kb * 16;
        for (int s = 0; s < 8; ++s) { q6[2 * s] = d[s]; q6[2 * s + 1] = d[s]; }
    }

    void pack_from_q8(const Q8Blk128 * src, int K) {
        resize_for(K);
        int nb = K >> 8;
        for (int kb = 0; kb < nb; ++kb) {
            for (int h = 0; h < 2; ++h) {
                const Q8Blk128 & blk = src[kb * 2 + h];
                const int8_t * qb = reinterpret_cast<const int8_t *>(blk.q);
                const uint16_t * ds_u16 = reinterpret_cast<const uint16_t *>(blk.ds);
                std::memcpy(q_lin.data() + (size_t)kb * 256 + h * 128, qb, 128);
                int8_t * dst_lo = q4_lo.data() + ((size_t)kb * 2 + h) * 64;
                int8_t * dst_hi = q4_hi.data() + ((size_t)kb * 2 + h) * 64;
                std::memcpy(dst_lo +  0, qb +  0, 32);
                std::memcpy(dst_lo + 32, qb + 64, 32);
                std::memcpy(dst_hi +  0, qb + 32, 32);
                std::memcpy(dst_hi + 32, qb + 96, 32);

                for (int sub = 0; sub < 4; ++sub) {
                    int sb = h * 4 + sub;
                    float d_s = moe_f16_to_f32(ds_u16[sub * 2 + 0]);
                    int16_t isum_s = (int16_t)ds_u16[sub * 2 + 1];
                    dx[kb * 8 + sb] = d_s;
                    dx_isum[kb * 8 + sb] = d_s * (float)isum_s;

                    const int8_t * sp = qb + sub * 32;
                    int32_t s0 = 0, s1 = 0;
                    for (int j = 0; j < 16; ++j) s0 += (int32_t)sp[j];
                    for (int j = 16; j < 32; ++j) s1 += (int32_t)sp[j];
                    sum16[kb * 16 + sb * 2 + 0]  = s0;
                    sum16[kb * 16 + sb * 2 + 1]  = s1;
                    s32_q6[kb * 16 + sb * 2 + 0] = s0 << 5;
                    s32_q6[kb * 16 + sb * 2 + 1] = s1 << 5;
                }
            }
            finish_blk_tables(kb);
        }
    }

    // Thread-safe per-32-element subblock quantize & pack (allows parallel quantization right inside Phase 1!)
    inline void quant_pack_sub32(int row0, const float * x32) {
        int kb  = row0 >> 8;
        int rem = row0 & 255;
        int h   = rem >> 7;
        int sub = (rem >> 5) & 3;
        int sb  = h * 4 + sub;

        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(x32[j]);
            if (a > amax) amax = a;
        }
        float d_raw = amax * (1.0f / 127.0f);
        float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        float d_s   = moe_f16_to_f32(moe_f32_to_f16(d_raw));

        int8_t * dst_q = q_lin.data() + (size_t)kb * 256 + h * 128 + sub * 32;
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 16; ++j) {
            int q = (amax > 1e-12f) ? std::max(-127, std::min(127, (int)std::lrintf(x32[j] * inv))) : 0;
            dst_q[j] = (int8_t)q;
            s0 += q;
        }
        for (int j = 16; j < 32; ++j) {
            int q = (amax > 1e-12f) ? std::max(-127, std::min(127, (int)std::lrintf(x32[j] * inv))) : 0;
            dst_q[j] = (int8_t)q;
            s1 += q;
        }

        // Write into pair-packed slot directly (disjoint 32B regions -> 100% thread-safe!)
        int8_t * pair_dst = ((sub & 1) == 0 ? q4_lo.data() : q4_hi.data())
                          + ((size_t)kb * 2 + h) * 64 + (sub >> 1) * 32;
        std::memcpy(pair_dst, dst_q, 32);

        dx[kb * 8 + sb] = d_s;
        dx_isum[kb * 8 + sb] = d_s * (float)(s0 + s1);
        sum16[kb * 16 + sb * 2 + 0]  = s0;
        sum16[kb * 16 + sb * 2 + 1]  = s1;
        s32_q6[kb * 16 + sb * 2 + 0] = s0 << 5;
        s32_q6[kb * 16 + sb * 2 + 1] = s1 << 5;

        // Write pre-ordered dx_q4 & dx_q6 slots (each sb maps to an exclusive index -> thread-safe!)
        static constexpr int Q4_SLOT[8] = {0, 2, 1, 3, 4, 6, 5, 7};
        dx_q4[kb * 8 + Q4_SLOT[sb]] = d_s;
        dx_q6[kb * 16 + sb * 2 + 0] = d_s;
        dx_q6[kb * 16 + sb * 2 + 1] = d_s;
    }

    void quant_pack_from_f32(const float * src, int K) {
        resize_for(K);
        for (int r = 0; r < K; r += 32) {
            quant_pack_sub32(r, src + r);
        }
    }
};

// ============================================================================
// 1. Scalar Reference Dot Products (GGML Q4_K / Q6_K x CpuPackedX)
// ============================================================================
static inline void cpu_unpack_q4k_scales(const uint8_t * sc_raw, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t s0, s1, s2;
    std::memcpy(&s0, sc_raw + 0, 4);
    std::memcpy(&s1, sc_raw + 4, 4);
    std::memcpy(&s2, sc_raw + 8, 4);
    uint32_t sc03 =  s0       & 0x3F3F3F3Fu;
    uint32_t m03  =  s1       & 0x3F3F3F3Fu;
    uint32_t sc47 = (s2       & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    uint32_t m47  = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    std::memcpy(sc + 0, &sc03, 4);
    std::memcpy(sc + 4, &sc47, 4);
    std::memcpy(mn + 0, &m03,  4);
    std::memcpy(mn + 4, &m47,  4);
}

static inline float dot_q4k_row_scalar(const uint8_t * row_ptr, const CpuPackedX & x) {
    float total = 0.0f;
    const int nb = x.n_blk256;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 144;
        uint16_t d_u, dm_u;
        std::memcpy(&d_u,  blk + 0, 2);
        std::memcpy(&dm_u, blk + 2, 2);
        float d    = moe_f16_to_f32(d_u);
        float dmin = moe_f16_to_f32(dm_u);
        uint8_t sc[8], mn[8];
        cpu_unpack_q4k_scales(blk + 4, sc, mn);
        const uint8_t * qs = blk + 16;
        const int8_t  * xl = x.q_lin.data() + (size_t)kb * 256;
        const float   * dx = x.dx.data() + (size_t)kb * 8;
        const float   * di = x.dx_isum.data() + (size_t)kb * 8;

        float ap = 0.0f, an = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const uint8_t * q32 = qs + c * 32;
            const int8_t  * x0  = xl + c * 64;
            const int8_t  * x1  = x0 + 32;
            int32_t dot0 = 0, dot1 = 0;
            for (int j = 0; j < 32; ++j) {
                uint8_t b = q32[j];
                dot0 += (int32_t)(b & 0x0Fu) * (int32_t)x0[j];
                dot1 += (int32_t)(b >> 4)    * (int32_t)x1[j];
            }
            int s0 = 2 * c, s1 = 2 * c + 1;
            ap += dx[s0] * (float)sc[s0] * (float)dot0 + dx[s1] * (float)sc[s1] * (float)dot1;
            an += di[s0] * (float)mn[s0] + di[s1] * (float)mn[s1];
        }
        total += d * ap - dmin * an;
    }
    return total;
}

static inline float dot_q6k_row_scalar(const uint8_t * row_ptr, const CpuPackedX & x) {
    float total = 0.0f;
    const int nb = x.n_blk256;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 210;
        const uint8_t * ql  = blk + 0;
        const uint8_t * qh  = blk + 128;
        const int8_t  * sc  = reinterpret_cast<const int8_t *>(blk + 192);
        uint16_t d_u;
        std::memcpy(&d_u, blk + 208, 2);
        float d = moe_f16_to_f32(d_u);
        const int8_t  * xl  = x.q_lin.data() + (size_t)kb * 256;
        const float   * dx  = x.dx.data() + (size_t)kb * 8;
        const int32_t * s16 = x.sum16.data() + (size_t)kb * 16;

        float acc = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql_h = ql + h * 64;
            const uint8_t * qh_h = qh + h * 32;
            const int8_t  * sc_h = sc + h * 8;
            const int8_t  * x_h  = xl + h * 128;
            const float   * dx_h = dx + h * 4;
            const int32_t * s_h  = s16 + h * 8;

            for (int is = 0; is < 2; ++is) {
                int32_t d1 = 0, d2 = 0, d3 = 0, d4 = 0;
                for (int j = 0; j < 16; ++j) {
                    int l = is * 16 + j;
                    uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhb = qh_h[l];
                    int32_t q1 = (int32_t)((ql0 & 0xFu) | (((qhb >> 0) & 3u) << 4));
                    int32_t q2 = (int32_t)((ql1 & 0xFu) | (((qhb >> 2) & 3u) << 4));
                    int32_t q3 = (int32_t)((ql0 >> 4)   | (((qhb >> 4) & 3u) << 4));
                    int32_t q4 = (int32_t)((ql1 >> 4)   | (((qhb >> 6) & 3u) << 4));
                    d1 += q1 * (int32_t)x_h[ 0 + l];
                    d2 += q2 * (int32_t)x_h[32 + l];
                    d3 += q3 * (int32_t)x_h[64 + l];
                    d4 += q4 * (int32_t)x_h[96 + l];
                }
                acc += dx_h[0] * (float)sc_h[is + 0] * (float)(d1 - 32 * s_h[is + 0]);
                acc += dx_h[1] * (float)sc_h[is + 2] * (float)(d2 - 32 * s_h[is + 2]);
                acc += dx_h[2] * (float)sc_h[is + 4] * (float)(d3 - 32 * s_h[is + 4]);
                acc += dx_h[3] * (float)sc_h[is + 6] * (float)(d4 - 32 * s_h[is + 6]);
            }
        }
        total += d * acc;
    }
    return total;
}

// ============================================================================
// 2. AVX2 + FMA + F16C Dot Products (Portable across Zen 1-5 & Intel Haswell+)
// ============================================================================
#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2,fma,f16c")))
static inline int32_t hsum_epi32_128(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma,f16c")))
static inline int32_t hsum_epi32_avx2(__m256i v) {
    return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q4k_row_batch_avx2(
        const uint8_t * __restrict__ row_ptr,
        const CpuPackedX * const * __restrict__ xs, int n_tok,
        float * __restrict__ out) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int nb = xs[0]->n_blk256;

    float acc[16];
    for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 144;
        uint16_t d_u, dm_u;
        std::memcpy(&d_u,  blk + 0, 2);
        std::memcpy(&dm_u, blk + 2, 2);
        float d = _cvtsh_ss(d_u), dmin = _cvtsh_ss(dm_u);
        uint8_t sc[8], mn[8];
        cpu_unpack_q4k_scales(blk + 4, sc, mn);
        const uint8_t * qs = blk + 16;

        __m256i w_lo[4], w_hi[4];
        for (int c = 0; c < 4; ++c) {
            __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + c * 32));
            w_lo[c] = _mm256_and_si256(q, mask0f);
            w_hi[c] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f);
        }

        for (int t = 0; t < n_tok; ++t) {
            const int8_t * xl = xs[t]->q_lin.data() + (size_t)kb * 256;
            const float  * dx = xs[t]->dx.data() + (size_t)kb * 8;
            const float  * di = xs[t]->dx_isum.data() + (size_t)kb * 8;
            float ap = 0.0f, an = 0.0f;
            for (int c = 0; c < 4; ++c) {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xl + c * 64));
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xl + c * 64 + 32));
                int32_t dot0 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(w_lo[c], x0), ones16));
                int32_t dot1 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(w_hi[c], x1), ones16));
                int s0 = 2 * c, s1 = 2 * c + 1;
                ap = std::fma(dx[s0] * (float)sc[s0], (float)dot0, ap);
                ap = std::fma(dx[s1] * (float)sc[s1], (float)dot1, ap);
                an = std::fma(di[s0], (float)mn[s0], an);
                an = std::fma(di[s1], (float)mn[s1], an);
            }
            acc[t] = std::fma(d, ap, acc[t] - dmin * an);
        }
    }
    for (int t = 0; t < n_tok; ++t) out[t] = acc[t];
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q6k_row_batch_avx2(
        const uint8_t * __restrict__ row_ptr,
        const CpuPackedX * const * __restrict__ xs, int n_tok,
        float * __restrict__ out) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int nb = xs[0]->n_blk256;

    float acc[16];
    for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 210;
        const uint8_t * ql  = blk + 0;
        const uint8_t * qh  = blk + 128;
        const int8_t  * sc  = reinterpret_cast<const int8_t *>(blk + 192);
        uint16_t d_u;
        std::memcpy(&d_u, blk + 208, 2);
        float d = _cvtsh_ss(d_u);

        __m256i wq[8];
        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + h * 64 + 0));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + h * 64 + 32));
            __m256i qhb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh + h * 32));
            __m256i h0  = _mm256_slli_epi16(_mm256_and_si256(qhb, mask03), 4);
            __m256i h1  = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), mask03), 4);
            __m256i h2  = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), mask03), 4);
            __m256i h3  = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), mask03), 4);
            wq[h * 4 + 0] = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), h0);
            wq[h * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, mask0f), h1);
            wq[h * 4 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), h2);
            wq[h * 4 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), h3);
        }

        for (int t = 0; t < n_tok; ++t) {
            const int8_t  * xl  = xs[t]->q_lin.data() + (size_t)kb * 256;
            const float   * dx  = xs[t]->dx.data() + (size_t)kb * 8;
            const int32_t * s16 = xs[t]->sum16.data() + (size_t)kb * 16;
            float bacc = 0.0f;
            for (int h = 0; h < 2; ++h) {
                const int8_t  * sc_h = sc + h * 8;
                const float   * dx_h = dx + h * 4;
                const int32_t * s_h  = s16 + h * 8;
                for (int q = 0; q < 4; ++q) {
                    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xl + h * 128 + q * 32));
                    __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(wq[h * 4 + q], xv), ones16);
                    int32_t d0 = hsum_epi32_128(_mm256_castsi256_si128(p));
                    int32_t d1 = hsum_epi32_128(_mm256_extracti128_si256(p, 1));
                    int si = q * 2;
                    float term = (float)sc_h[si + 0] * (float)(d0 - 32 * s_h[si + 0])
                               + (float)sc_h[si + 1] * (float)(d1 - 32 * s_h[si + 1]);
                    bacc = std::fma(dx_h[q], term, bacc);
                }
            }
            acc[t] = std::fma(d, bacc, acc[t]);
        }
    }
    for (int t = 0; t < n_tok; ++t) out[t] = acc[t];
}

// ============================================================================
// 3. Full-Width 512-bit AVX-512 VNNI Dot Products (Zen 4/5 9800X3D & Intel ICL+)
//    Zero cross-lane shuffles, pre-ordered scales, 4-row unrolling + prefetch!
// ============================================================================
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline __m256i reduce_4x512_to_8xi32_avx512(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    // Each __m512i holds two 256-bit (8-i32) subblocks: lo256 & hi256.
    // Reduces all 4 vectors into ONE __m256i of 8 int32 sums: [lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3]!
    // Uses pure single-cycle vertical adds + shuffles (0 slow hadd instructions!).
    __m256i a0 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1)),
        _mm256_unpackhi_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1)));
    __m256i a1 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1)),
        _mm256_unpackhi_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1)));
    __m256i a2 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1)),
        _mm256_unpackhi_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1)));
    __m256i a3 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1)),
        _mm256_unpackhi_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1)));
    // Each a_k has [lo0+1, hi0+1, lo2+3, hi2+3 | lo4+5, hi4+5, lo6+7, hi6+7]
    // Combine pairs via unpacklo/hi_epi64 -> [lo0..3, hi0..3]
    __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi64(a0, a1), _mm256_unpackhi_epi64(a0, a1));
    __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi64(a2, a3), _mm256_unpackhi_epi64(a2, a3));
    // b01 = [lo0_lo, hi0_lo, lo1_lo, hi1_lo | lo0_hi, hi0_hi, lo1_hi, hi1_hi]
    __m128i s01 = _mm_add_epi32(_mm256_castsi256_si128(b01), _mm256_extracti128_si256(b01, 1));
    __m128i s23 = _mm_add_epi32(_mm256_castsi256_si128(b23), _mm256_extracti128_si256(b23, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(s01), s23, 1);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline __m512i reduce_4x512_to_16xi32_avx512(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    // Each __m512i holds four 128-bit (4-i32) subblocks -> 16 total int32 sums in one __m512i!
    __m512i u0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
    __m512i u1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
    // u0 lane k = [p0_k(0+1), p1_k(0+1), p0_k(2+3), p1_k(2+3)]
    __m512i v  = _mm512_add_epi32(_mm512_unpacklo_epi64(u0, u1), _mm512_unpackhi_epi64(u0, u1));
    // v = [p0_0, p1_0, p2_0, p3_0 | p0_1, p1_1, p2_1, p3_1 | p0_2, p1_2, p2_2, p3_2 | p0_3, p1_3, p2_3, p3_3]
    // Permute to [p0_0..3, p1_0..3, p2_0..3, p3_0..3] in 1 single vpermd!
    const __m512i perm = _mm512_set_epi32(15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0);
    return _mm512_permutexvar_epi32(perm, v);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline float hsum_f32x8_fast(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline float eval_q4k_blk_avx512_preloaded(
        const uint8_t * __restrict__ blk,
        __m512i xl0, __m512i xh0, __m512i xl1, __m512i xh1,
        __m256 v_dx, __m256 v_di) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();
    uint16_t d_u, dm_u;
    std::memcpy(&d_u,  blk + 0, 2);
    std::memcpy(&dm_u, blk + 2, 2);
    float d = _cvtsh_ss(d_u), dmin = _cvtsh_ss(dm_u);
    uint8_t sc[8], mn[8];
    cpu_unpack_q4k_scales(blk + 4, sc, mn);
    const uint8_t * qs = blk + 16;
    __m512i q01 = _mm512_loadu_si512(qs + 0);
    __m512i q23 = _mm512_loadu_si512(qs + 64);

    __m512i p_lo0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q01, mask0f), xl0);
    __m512i p_hi0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q01, 4), mask0f), xh0);
    __m512i p_lo1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q23, mask0f), xl1);
    __m512i p_hi1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q23, 4), mask0f), xh1);

    __m256 v_dot = _mm256_cvtepi32_ps(reduce_4x512_to_8xi32_avx512(p_lo0, p_hi0, p_lo1, p_hi1));
    // Convert 8 u8 scales/mins directly via zero-extend (no 8x scalar set_ps!)
    __m128i sc_u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sc));
    __m128i mn_u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(mn));
    // Reorder sc_u8 to [0,2,1,3,4,6,5,7] in 1 pshufb!
    sc_u8 = _mm_shuffle_epi8(sc_u8, _mm_setr_epi8(0,2,1,3,4,6,5,7, 8,9,10,11,12,13,14,15));
    __m256 v_sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc_u8));
    __m256 v_mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn_u8));

    float ap = hsum_f32x8_fast(_mm256_mul_ps(_mm256_mul_ps(v_dot, v_sc), v_dx));
    float an = hsum_f32x8_fast(_mm256_mul_ps(v_di, v_mn));
    return std::fma(d, ap, -dmin * an);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline float eval_q6k_blk_avx512_preloaded(
        const uint8_t * __restrict__ blk,
        __m512i x0, __m512i x1, __m512i x2, __m512i x3,
        __m512 v_dx, __m512i v_s32) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m512i zero   = _mm512_setzero_si512();
    const uint8_t * ql = blk + 0;
    const uint8_t * qh = blk + 128;
    const int8_t  * sc = reinterpret_cast<const int8_t *>(blk + 192);
    uint16_t d_u;
    std::memcpy(&d_u, blk + 208, 2);
    float d = _cvtsh_ss(d_u);

    __m512i ql0 = _mm512_loadu_si512(ql + 0);
    __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh + 0));
    __m512i hi01 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh0, mask03), 4)),
        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask03), 4), 1);
    __m512i hi23 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask03), 4)),
        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask03), 4), 1);
    __m512i p0 = _mm512_dpbusd_epi32(zero, _mm512_or_si512(_mm512_and_si512(ql0, mask0f), hi01), x0);
    __m512i p1 = _mm512_dpbusd_epi32(zero, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), mask0f), hi23), x1);

    __m512i ql1 = _mm512_loadu_si512(ql + 64);
    __m256i qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh + 32));
    __m512i hi45 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh1, mask03), 4)),
        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 2), mask03), 4), 1);
    __m512i hi67 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 4), mask03), 4)),
        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 6), mask03), 4), 1);
    __m512i p2 = _mm512_dpbusd_epi32(zero, _mm512_or_si512(_mm512_and_si512(ql1, mask0f), hi45), x2);
    __m512i p3 = _mm512_dpbusd_epi32(zero, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), mask0f), hi67), x3);

    __m512i v_d  = reduce_4x512_to_16xi32_avx512(p0, p1, p2, p3);
    __m512  v_df = _mm512_cvtepi32_ps(_mm512_sub_epi32(v_d, v_s32));
    __m512  v_sc = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc))));
    return d * _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_mul_ps(v_df, v_sc), v_dx));
}

// 4-Row Unrolled AVX-512 VNNI Q4_K (1 token): loads X ONCE for 4 rows + software prefetch!
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void dot_q4k_4rows_1tok_avx512(
        const uint8_t * __restrict__ base, size_t row_bytes,
        const CpuPackedX & x, float out4[4]) {
    const int nb = x.n_blk256;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t * r0 = base;
    const uint8_t * r1 = base + row_bytes;
    const uint8_t * r2 = base + row_bytes * 2;
    const uint8_t * r3 = base + row_bytes * 3;
    const uint8_t * pf = base + row_bytes * 4;
    for (int kb = 0; kb < nb; ++kb) {
        _mm_prefetch(reinterpret_cast<const char *>(pf + (size_t)kb * 144), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(pf + row_bytes + (size_t)kb * 144), _MM_HINT_T0);
        const int8_t * xlo = x.q4_lo.data() + (size_t)kb * 128;
        const int8_t * xhi = x.q4_hi.data() + (size_t)kb * 128;
        __m512i xl0 = _mm512_loadu_si512(xlo + 0);
        __m512i xh0 = _mm512_loadu_si512(xhi + 0);
        __m512i xl1 = _mm512_loadu_si512(xlo + 64);
        __m512i xh1 = _mm512_loadu_si512(xhi + 64);
        __m256 v_dx = _mm256_loadu_ps(x.dx_q4.data() + (size_t)kb * 8);
        __m256 v_di = _mm256_loadu_ps(x.dx_isum.data() + (size_t)kb * 8);
        size_t off = (size_t)kb * 144;
        a0 += eval_q4k_blk_avx512_preloaded(r0 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        a1 += eval_q4k_blk_avx512_preloaded(r1 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        a2 += eval_q4k_blk_avx512_preloaded(r2 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        a3 += eval_q4k_blk_avx512_preloaded(r3 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
    }
    out4[0] = a0; out4[1] = a1; out4[2] = a2; out4[3] = a3;
}

// 4-Row Unrolled AVX-512 VNNI Q6_K (1 token): loads X ONCE for 4 rows + software prefetch!
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void dot_q6k_4rows_1tok_avx512(
        const uint8_t * __restrict__ base, size_t row_bytes,
        const CpuPackedX & x, float out4[4]) {
    const int nb = x.n_blk256;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t * r0 = base;
    const uint8_t * r1 = base + row_bytes;
    const uint8_t * r2 = base + row_bytes * 2;
    const uint8_t * r3 = base + row_bytes * 3;
    const uint8_t * pf = base + row_bytes * 4;
    for (int kb = 0; kb < nb; ++kb) {
        _mm_prefetch(reinterpret_cast<const char *>(pf + (size_t)kb * 210), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(pf + row_bytes + (size_t)kb * 210), _MM_HINT_T0);
        const int8_t * xl = x.q_lin.data() + (size_t)kb * 256;
        __m512i x0 = _mm512_loadu_si512(xl +   0);
        __m512i x1 = _mm512_loadu_si512(xl +  64);
        __m512i x2 = _mm512_loadu_si512(xl + 128);
        __m512i x3 = _mm512_loadu_si512(xl + 192);
        __m512  v_dx  = _mm512_loadu_ps(x.dx_q6.data() + (size_t)kb * 16);
        __m512i v_s32 = _mm512_loadu_si512(x.s32_q6.data() + (size_t)kb * 16);
        size_t off = (size_t)kb * 210;
        a0 += eval_q6k_blk_avx512_preloaded(r0 + off, x0, x1, x2, x3, v_dx, v_s32);
        a1 += eval_q6k_blk_avx512_preloaded(r1 + off, x0, x1, x2, x3, v_dx, v_s32);
        a2 += eval_q6k_blk_avx512_preloaded(r2 + off, x0, x1, x2, x3, v_dx, v_s32);
        a3 += eval_q6k_blk_avx512_preloaded(r3 + off, x0, x1, x2, x3, v_dx, v_s32);
    }
    out4[0] = a0; out4[1] = a1; out4[2] = a2; out4[3] = a3;
}

// 2-Row Paired Gate+Up AVX-512 VNNI Q4_K (1 token = 4 rows sharing X in ZMM regs!)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void dot_q4k_pair_2rows_1tok_avx512(
        const uint8_t * __restrict__ g0, const uint8_t * __restrict__ u0,
        size_t row_bytes, const CpuPackedX & x,
        float out_g[2], float out_u[2]) {
    const int nb = x.n_blk256;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    const uint8_t * g1 = g0 + row_bytes, * u1 = u0 + row_bytes;
    const uint8_t * gp = g0 + row_bytes * 2, * up = u0 + row_bytes * 2;
    for (int kb = 0; kb < nb; ++kb) {
        size_t off = (size_t)kb * 144;
        _mm_prefetch(reinterpret_cast<const char *>(gp + off), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(up + off), _MM_HINT_T0);
        const int8_t * xlo = x.q4_lo.data() + (size_t)kb * 128;
        const int8_t * xhi = x.q4_hi.data() + (size_t)kb * 128;
        __m512i xl0 = _mm512_loadu_si512(xlo + 0);
        __m512i xh0 = _mm512_loadu_si512(xhi + 0);
        __m512i xl1 = _mm512_loadu_si512(xlo + 64);
        __m512i xh1 = _mm512_loadu_si512(xhi + 64);
        __m256 v_dx = _mm256_loadu_ps(x.dx_q4.data() + (size_t)kb * 8);
        __m256 v_di = _mm256_loadu_ps(x.dx_isum.data() + (size_t)kb * 8);
        ag0 += eval_q4k_blk_avx512_preloaded(g0 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        au0 += eval_q4k_blk_avx512_preloaded(u0 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        ag1 += eval_q4k_blk_avx512_preloaded(g1 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
        au1 += eval_q4k_blk_avx512_preloaded(u1 + off, xl0, xh0, xl1, xh1, v_dx, v_di);
    }
    out_g[0] = ag0; out_u[0] = au0; out_g[1] = ag1; out_u[1] = au1;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void dot_q4k_row_batch_avx512(
        const uint8_t * __restrict__ row_ptr,
        const CpuPackedX * const * __restrict__ xs, int n_tok,
        float * __restrict__ out) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();
    const int nb = xs[0]->n_blk256;

    float acc[16];
    for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 144;
        uint16_t d_u, dm_u;
        std::memcpy(&d_u,  blk + 0, 2);
        std::memcpy(&dm_u, blk + 2, 2);
        float d = _cvtsh_ss(d_u), dmin = _cvtsh_ss(dm_u);
        uint8_t sc[8], mn[8];
        cpu_unpack_q4k_scales(blk + 4, sc, mn);

        const uint8_t * qs = blk + 16;
        __m512i q01   = _mm512_loadu_si512(qs + 0);
        __m512i q23   = _mm512_loadu_si512(qs + 64);
        __m512i w_lo0 = _mm512_and_si512(q01, mask0f);
        __m512i w_hi0 = _mm512_and_si512(_mm512_srli_epi16(q01, 4), mask0f);
        __m512i w_lo1 = _mm512_and_si512(q23, mask0f);
        __m512i w_hi1 = _mm512_and_si512(_mm512_srli_epi16(q23, 4), mask0f);

        __m128i sc_u8 = _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sc)),
                                         _mm_setr_epi8(0,2,1,3,4,6,5,7, 8,9,10,11,12,13,14,15));
        __m256 v_sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc_u8));
        __m256 v_mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(mn))));

        for (int t = 0; t < n_tok; ++t) {
            const int8_t * xlo = xs[t]->q4_lo.data() + (size_t)kb * 128;
            const int8_t * xhi = xs[t]->q4_hi.data() + (size_t)kb * 128;
            __m512i p_lo0 = _mm512_dpbusd_epi32(zero, w_lo0, _mm512_loadu_si512(xlo + 0));
            __m512i p_hi0 = _mm512_dpbusd_epi32(zero, w_hi0, _mm512_loadu_si512(xhi + 0));
            __m512i p_lo1 = _mm512_dpbusd_epi32(zero, w_lo1, _mm512_loadu_si512(xlo + 64));
            __m512i p_hi1 = _mm512_dpbusd_epi32(zero, w_hi1, _mm512_loadu_si512(xhi + 64));
            __m256 v_dot = _mm256_cvtepi32_ps(reduce_4x512_to_8xi32_avx512(p_lo0, p_hi0, p_lo1, p_hi1));
            __m256 v_dx  = _mm256_loadu_ps(xs[t]->dx_q4.data() + (size_t)kb * 8);
            __m256 v_di  = _mm256_loadu_ps(xs[t]->dx_isum.data() + (size_t)kb * 8);
            float ap = hsum_f32x8_fast(_mm256_mul_ps(_mm256_mul_ps(v_dot, v_sc), v_dx));
            float an = hsum_f32x8_fast(_mm256_mul_ps(v_di, v_mn));
            acc[t] = std::fma(d, ap, acc[t] - dmin * an);
        }
    }
    for (int t = 0; t < n_tok; ++t) out[t] = acc[t];
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void dot_q6k_row_batch_avx512(
        const uint8_t * __restrict__ row_ptr,
        const CpuPackedX * const * __restrict__ xs, int n_tok,
        float * __restrict__ out) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m512i zero   = _mm512_setzero_si512();
    const int nb = xs[0]->n_blk256;

    float acc[16];
    for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t * blk = row_ptr + (size_t)kb * 210;
        const uint8_t * ql  = blk + 0;
        const uint8_t * qh  = blk + 128;
        const int8_t  * sc  = reinterpret_cast<const int8_t *>(blk + 192);
        uint16_t d_u;
        std::memcpy(&d_u, blk + 208, 2);
        float d = _cvtsh_ss(d_u);

        __m512i wq[4];
        for (int h = 0; h < 2; ++h) {
            __m512i ql_h = _mm512_loadu_si512(ql + h * 64);
            __m256i qh_h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh + h * 32));
            __m512i hi01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh_h, mask03), 4)),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_h, 2), mask03), 4), 1);
            __m512i hi23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_h, 4), mask03), 4)),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_h, 6), mask03), 4), 1);
            wq[h * 2 + 0] = _mm512_or_si512(_mm512_and_si512(ql_h, mask0f), hi01);
            wq[h * 2 + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql_h, 4), mask0f), hi23);
        }
        __m512 v_sc = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc))));

        for (int t = 0; t < n_tok; ++t) {
            const int8_t * xl = xs[t]->q_lin.data() + (size_t)kb * 256;
            __m512i p0 = _mm512_dpbusd_epi32(zero, wq[0], _mm512_loadu_si512(xl +   0));
            __m512i p1 = _mm512_dpbusd_epi32(zero, wq[1], _mm512_loadu_si512(xl +  64));
            __m512i p2 = _mm512_dpbusd_epi32(zero, wq[2], _mm512_loadu_si512(xl + 128));
            __m512i p3 = _mm512_dpbusd_epi32(zero, wq[3], _mm512_loadu_si512(xl + 192));
            __m512i v_d  = reduce_4x512_to_16xi32_avx512(p0, p1, p2, p3);
            __m512i v_s  = _mm512_loadu_si512(xs[t]->s32_q6.data() + (size_t)kb * 16);
            __m512  v_df = _mm512_cvtepi32_ps(_mm512_sub_epi32(v_d, v_s));
            __m512  v_dx = _mm512_loadu_ps(xs[t]->dx_q6.data() + (size_t)kb * 16);
            acc[t] = std::fma(d, _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_mul_ps(v_df, v_sc), v_dx)), acc[t]);
        }
    }
    for (int t = 0; t < n_tok; ++t) out[t] = acc[t];
}

#endif // x86_64

static inline void cpu_dot_row_batch(
        CpuSimdIsa isa, uint32_t fmt,
        const uint8_t * row_ptr,
        const CpuPackedX * const * xs, int n_tok,
        float * out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CPU_ISA_AVX512_VNNI) {
        if (fmt == RDNA_TYPE_Q4_K) { dot_q4k_row_batch_avx512(row_ptr, xs, n_tok, out); return; }
        if (fmt == RDNA_TYPE_Q6_K) { dot_q6k_row_batch_avx512(row_ptr, xs, n_tok, out); return; }
    } else if (isa == CPU_ISA_AVX2_FMA) {
        if (fmt == RDNA_TYPE_Q4_K) { dot_q4k_row_batch_avx2(row_ptr, xs, n_tok, out); return; }
        if (fmt == RDNA_TYPE_Q6_K) { dot_q6k_row_batch_avx2(row_ptr, xs, n_tok, out); return; }
    }
#endif
    for (int t = 0; t < n_tok; ++t) {
        out[t] = (fmt == RDNA_TYPE_Q4_K)
            ? dot_q4k_row_scalar(row_ptr, *xs[t])
            : dot_q6k_row_scalar(row_ptr, *xs[t]);
    }
}

// ============================================================================
// Per-Layer CPU-Resident Routed Expert Weights Descriptor (Row-Major Raw GGML)
// ============================================================================
struct MoECpuLayerRef {
    int n_gpu_experts = 0;
    int n_cpu_experts = 0;
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    size_t gate_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    const uint8_t * gate_base = nullptr;
    const uint8_t * up_base   = nullptr;
    const uint8_t * down_base = nullptr;
};

// ============================================================================
// Persistent Low-Latency Multi-Threaded Hybrid MoE CPU Execution Engine
//   + Dynamic GPU Hot-Expert Cache (2-Hit LFU-LRU + Prefill Bulk Warmup)
// ============================================================================
class MoECpuEngine {
public:
    struct PromoTask {
        int il = 0;
        int e_hot = 0;
        int e_cold = 0;
        int slot = 0;
    };

    CpuSimdIsa isa = CPU_ISA_SCALAR;
    int n_threads = 0;
    int n_layer = 0, n_embd = 0, n_ff_exp = 0, n_expert = 0, n_used = 0;
    bool dynamic_cache = false;
    std::vector<MoECpuLayerRef> layers;

    MoECpuMailbox * h_mb = nullptr;
    MoECpuMailbox * d_mb = nullptr;

    // Ping-pong [2] pinned mapped Host RAM buffers for async-overlapped concurrent Prefill (Opt #3)
    int pp_max_chunk = 0;
    int32_t  * h_pp_idx[2]       = {nullptr, nullptr};
    float    * h_pp_w[2]         = {nullptr, nullptr};
    Q8Blk128 * h_pp_q8[2]        = {nullptr, nullptr};
    Q8Blk128 * d_pp_q8[2]        = {nullptr, nullptr};
    float    * h_pp_out[2]       = {nullptr, nullptr};
    float    * d_pp_out[2]       = {nullptr, nullptr};
    hipEvent_t ev_pp_ready[2]    = {nullptr, nullptr};
    hipEvent_t ev_pp_consumed[2] = {nullptr, nullptr};
    bool       pp_slot_busy[2]   = {false, false};

    std::atomic<uint64_t> stat_decode_layers{0};
    std::atomic<uint64_t> stat_decode_cpu_exps{0};
    std::atomic<uint64_t> stat_dec_gpu_hits{0};
    std::atomic<uint64_t> stat_dec_cpu_misses{0};
    std::atomic<uint64_t> stat_pp_gpu_hits{0};
    std::atomic<uint64_t> stat_pp_cpu_misses{0};
    uint64_t stat_promos_pp = 0;
    uint64_t stat_promos_dec = 0;
    double   stat_promo_ms = 0.0;

    ~MoECpuEngine() { shutdown(); }

    bool dynamic_cache_active() const { return initialized_ && dynamic_cache; }
    bool has_pending_decode_promos() const { return pending_dec_flag_.load(std::memory_order_acquire); }
    bool has_pending_prefill_promos() const { return pending_pp_flag_.load(std::memory_order_acquire); }

    const int16_t * layer_slot_table(int il) const {
        if (il < 0 || il >= (int)cache_.size() || cache_[il].h_exp_slot.empty()) return nullptr;
        return cache_[il].h_exp_slot.data();
    }

    void reset_stats() {
        stat_decode_layers.store(0, std::memory_order_relaxed);
        stat_decode_cpu_exps.store(0, std::memory_order_relaxed);
        stat_dec_gpu_hits.store(0, std::memory_order_relaxed);
        stat_dec_cpu_misses.store(0, std::memory_order_relaxed);
        stat_pp_gpu_hits.store(0, std::memory_order_relaxed);
        stat_pp_cpu_misses.store(0, std::memory_order_relaxed);
        stat_promos_pp = 0;
        stat_promos_dec = 0;
        stat_promo_ms = 0.0;
    }

    bool verify_bijection() const {
        for (int il = 0; il < n_layer && il < (int)cache_.size(); ++il) {
            const auto & ls = cache_[il];
            if (ls.h_exp_slot.empty()) continue;
            int gpu_cnt = 0;
            for (int s = 0; s < ls.n_gpu; ++s) {
                int e = ls.slot_owner[s];
                if (e < 0 || e >= n_expert || ls.h_exp_slot[e] != s) return false;
            }
            for (int e = 0; e < n_expert; ++e) {
                int s = ls.h_exp_slot[e];
                if (s >= 0) {
                    if (s >= ls.n_gpu || ls.slot_owner[s] != e) return false;
                    gpu_cnt++;
                } else if (s != -1) {
                    return false;
                }
            }
            if (gpu_cnt != ls.n_gpu) return false;
        }
        return true;
    }

    bool init(const std::vector<MoECpuLayerRef> & layer_refs,
              int n_layer_, int n_embd_, int n_ff_exp_, int n_expert_, int n_used_,
              int req_threads = 0, bool enable_dynamic_cache = true) {
        shutdown();
        isa = detect_cpu_simd_isa();
        n_layer  = n_layer_;
        n_embd   = n_embd_;
        n_ff_exp = n_ff_exp_;
        n_expert = n_expert_;
        n_used   = n_used_;
        layers   = layer_refs;

        if (n_embd > MCPM_CPU_MAX_EMBD || n_used > MCPM_CPU_MAX_USED) {
            fprintf(stderr, "ERROR: MoECpuEngine geometry exceeds mailbox limits (n_embd=%d, n_used=%d)\n",
                    n_embd, n_used);
            return false;
        }

        // Initialize per-layer exact bijection slot table & 2-Hit LFU-LRU state
        cache_.assign(n_layer, LayerCacheState{});
        bool any_hybrid = false;
        for (int il = 0; il < n_layer; ++il) {
            const MoECpuLayerRef & lr = layers[il];
            if (lr.n_cpu_experts <= 0) continue;
            LayerCacheState & ls = cache_[il];
            ls.n_gpu = std::max(0, std::min(n_expert, lr.n_gpu_experts));
            ls.h_exp_slot.assign(n_expert, (int16_t)-1);
            ls.slot_owner.resize(ls.n_gpu);
            for (int e = 0; e < ls.n_gpu; ++e) {
                ls.h_exp_slot[e] = (int16_t)e;
                ls.slot_owner[e] = (int16_t)e;
            }
            ls.hotness.assign(n_expert, 0u);
            ls.last_seen.assign(n_expert, 0u);
            ls.pp_counts.assign(n_expert, 0u);
            ls.step_clock = 0;
            ls.pp_dirty = false;
            ls.dec_dirty = false;
            if (ls.n_gpu > 0 && ls.n_gpu < n_expert) any_hybrid = true;
        }
        dynamic_cache = enable_dynamic_cache && any_hybrid;
        pending_dec_flag_.store(false, std::memory_order_release);
        pending_pp_flag_.store(false, std::memory_order_release);
        reset_stats();

        if (req_threads > 0) {
            n_threads = std::max(1, std::min(req_threads, 32));
        } else {
            // Default to exact physical core count (e.g., 8 on Ryzen 7 9800X3D -> zero SMT AVX-512 contention!)
            n_threads = std::max(1, std::min(detect_physical_core_count(), 24));
        }

        HIP_CHECK(hipHostMalloc(&h_mb, sizeof(MoECpuMailbox), hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(h_mb, 0, sizeof(MoECpuMailbox));
        HIP_CHECK(hipHostGetDevicePointer((void **)&d_mb, h_mb, 0));

        // Pre-allocate cacheable decode scratch (ZERO WC/UC reads or read-modify-writes!)
        for (int b = 0; b < MCPM_CPU_MAX_BATCH; ++b) {
            dec_x_[b].resize_for(n_embd);
        }
        int max_unique = MCPM_CPU_MAX_BATCH * n_used;
        dec_mid_x_.resize(max_unique);
        for (int i = 0; i < max_unique; ++i) dec_mid_x_[i].resize_for(n_ff_exp);
        dec_out_cache_.resize((size_t)MCPM_CPU_MAX_BATCH * (size_t)n_embd);

        coord_stop_.store(false, std::memory_order_release);
        helper_stop_.store(false, std::memory_order_release);
        active_flag_.store(true, std::memory_order_release);
        seen_seq_.store(0u, std::memory_order_release);
        pp_async_pending_.store(false, std::memory_order_release);
        pp_async_done_.store(true, std::memory_order_release);
        pp_async_failed_.store(false, std::memory_order_release);
        pp_async_err_.store(false, std::memory_order_release);
        helper_gen_.store(0, std::memory_order_release);
        helper_done_cnt_.store(0, std::memory_order_release);
        helpers_sleeping_.store(0, std::memory_order_release);

        helpers_.reserve(std::max(0, n_threads - 1));
        for (int tid = 1; tid < n_threads; ++tid) {
            helpers_.emplace_back(&MoECpuEngine::helper_loop, this, tid);
        }
        coord_thread_ = std::thread(&MoECpuEngine::coord_loop, this);
        initialized_ = true;
        return true;
    }

    // [P1-2 + Slice B P1] Inspect mailbox status_err (and async prefill error) after hipStreamSynchronize();
    // serialized under pool_mtx_ so coordinator cannot race completion/publication against host reset!
    bool check_and_reset_error() {
        if (!initialized_ || !h_mb) return false;
        uint32_t err = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
        bool pp_err = pp_async_err_.load(std::memory_order_acquire);
        bool pp_fail = pp_async_failed_.load(std::memory_order_acquire);
        if (err == 0u && !pp_err && !pp_fail) return false;
        std::lock_guard<std::mutex> plk(pool_mtx_);
        err = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
        pp_err = pp_async_err_.exchange(false, std::memory_order_acq_rel);
        pp_fail = pp_async_failed_.exchange(false, std::memory_order_acq_rel);
        uint32_t gr = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->gpu_ready).load(std::memory_order_acquire);
        uint32_t cd = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->cpu_done).load(std::memory_order_acquire);
        uint32_t cur_seen = seen_seq_.load(std::memory_order_acquire);
        fprintf(stderr,
                "[RDNA-MOE-CPU] ERROR: MoECpuMailbox/Prefill failure detected (status_err=%u, pp_err=%d, pp_fail=%d, gpu_ready=%u, cpu_done=%u, seen_seq=%u); resetting mailbox.\n",
                err, (int)pp_err, (int)pp_fail, gr, cd, cur_seen);
        // Align cpu_done & seen_seq_ to gpu_ready under pool_mtx_ so coordinator cannot publish a stale completion!
        seen_seq_.store(gr, std::memory_order_release);
        std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->cpu_done).store(gr, std::memory_order_release);
        std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(pp_done_mtx_);
            pp_async_failed_.store(false, std::memory_order_release);
            if (!pp_async_pending_.load(std::memory_order_acquire)) {
                pp_async_done_.store(true, std::memory_order_release);
            }
        }
        return true;
    }

    inline void mark_prefill_error() {
        pp_async_err_.store(true, std::memory_order_release);
        if (h_mb) {
            std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).store(1u, std::memory_order_release);
        }
    }

    void ensure_prefill_buffers(int chunk) {
        if (chunk <= pp_max_chunk && h_pp_out[0] != nullptr) return;
        free_prefill_buffers();
        pp_max_chunk = chunk;
        size_t tot_a = (size_t)chunk * (size_t)n_used;
        for (int sl = 0; sl < 2; ++sl) {
            HIP_CHECK(hipHostMalloc(&h_pp_idx[sl], tot_a * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_pp_w[sl],   tot_a * sizeof(float),   hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_pp_q8[sl],  (size_t)chunk * (n_embd / 128) * sizeof(Q8Blk128), hipHostMallocMapped | hipHostMallocCoherent));
            HIP_CHECK(hipHostGetDevicePointer((void **)&d_pp_q8[sl], h_pp_q8[sl], 0));
            HIP_CHECK(hipHostMalloc(&h_pp_out[sl], (size_t)chunk * (size_t)n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            HIP_CHECK(hipHostGetDevicePointer((void **)&d_pp_out[sl], h_pp_out[sl], 0));
            HIP_CHECK(hipEventCreateWithFlags(&ev_pp_ready[sl], hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&ev_pp_consumed[sl], hipEventDisableTiming));
            pp_slot_busy[sl] = false;
        }
        pp_xs_.resize(chunk);
        for (int i = 0; i < chunk; ++i) pp_xs_[i].resize_for(n_embd);
        pp_q8_cache_.resize((size_t)chunk * (n_embd / 128));
    }

    inline void wake() {
        if (!initialized_) return;
        if (!active_flag_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            active_flag_.store(true, std::memory_order_release);
            sleep_cv_.notify_all();
        }
    }

    // Opt #3: Wait for previous GPU consumer of ping-pong `slot` (2 layers ago -> usually already complete!)
    void wait_prefill_slot_free(int slot) {
        int sl = slot & 1;
        if (pp_slot_busy[sl] && ev_pp_consumed[sl]) {
            HIP_CHECK(hipEventSynchronize(ev_pp_consumed[sl]));
            pp_slot_busy[sl] = false;
        }
    }

    // Opt #3: Kick off CPU prefill layer `il` asynchronously on `coord_thread_` IMMEDIATELY after
    // ev_pp_ready[slot] is recorded (BEFORE host queues GPU Shared+Routed WMMA kernels -> true overlap!).
    void start_prefill_layer_async(int il, int N, int slot) {
        if (!initialized_ || il < 0 || il >= n_layer || coord_stop_.load(std::memory_order_acquire)) {
            mark_prefill_error();
            return;
        }
        (void)wait_prefill_layer_async();
        pp_req_il_   = il;
        pp_req_N_    = N;
        pp_req_slot_ = slot & 1;
        {
            std::lock_guard<std::mutex> lk(pp_done_mtx_);
            pp_async_done_.store(false, std::memory_order_relaxed);
            pp_async_failed_.store(false, std::memory_order_relaxed);
        }
        pp_async_pending_.store(true, std::memory_order_release);
        wake();
    }

    // Returns true ONLY if the async CPU prefill layer completed cleanly; returns false on cancel/HIP error!
    bool wait_prefill_layer_async() {
        if (!initialized_) return false;
        int spins = 0;
        while (!pp_async_done_.load(std::memory_order_acquire)) {
            if (coord_stop_.load(std::memory_order_acquire)) {
                pp_async_failed_.store(false, std::memory_order_release);
                mark_prefill_error();
                return false;
            }
            if (++spins < 200000) {
                cpu_pause_hint();
            } else {
                std::unique_lock<std::mutex> lk(pp_done_mtx_);
                pp_done_cv_.wait_for(lk, std::chrono::milliseconds(1), [&]() {
                    return pp_async_done_.load(std::memory_order_acquire) ||
                           coord_stop_.load(std::memory_order_acquire);
                });
                spins = 0;
            }
        }
        // Consume pp_async_failed_ once so a cleared failure cannot leak into the next request!
        if (pp_async_failed_.exchange(false, std::memory_order_acq_rel)) {
            mark_prefill_error();
            return false;
        }
        return true;
    }

    void mark_prefill_slot_consumed(int slot, hipStream_t s) {
        int sl = slot & 1;
        if (ev_pp_consumed[sl]) {
            HIP_CHECK(hipEventRecord(ev_pp_consumed[sl], s));
            pp_slot_busy[sl] = true;
        }
    }

    bool compute_prefill_layer(int il, int N, int slot = 0) {
        if (!initialized_ || il < 0 || il >= n_layer || coord_stop_.load(std::memory_order_acquire)) return false;
        int sl = slot & 1;
        const MoECpuLayerRef & lr = layers[il];
        if (lr.n_cpu_experts <= 0) {
            std::memset(h_pp_out[sl], 0, (size_t)N * (size_t)n_embd * sizeof(float));
            return true;
        }
        hipError_t ev_rc = hipEventSynchronize(ev_pp_ready[sl]);
        if (ev_rc != hipSuccess) {
            fprintf(stderr, "[RDNA-MOE-CPU] ERROR: hipEventSynchronize(ev_pp_ready) failed (%s)\n", hipGetErrorString(ev_rc));
            return false;
        }
        if (coord_stop_.load(std::memory_order_acquire)) return false;

        wake();
        std::lock_guard<std::mutex> plk(pool_mtx_);

        LayerCacheState & ls = cache_[il];
        pp_buckets_.assign(n_expert, {});
        int active_exps_cnt = 0;
        uint64_t gpu_hits = 0, cpu_misses = 0;
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < n_used; ++k) {
                int e = h_pp_idx[sl][(size_t)t * n_used + k];
                if (e >= 0 && e < n_expert) {
                    if (dynamic_cache && ls.n_gpu > 0) {
                        ls.pp_counts[e]++;
                        ls.pp_dirty = true;
                    }
                    if (ls.h_exp_slot[e] >= 0) {
                        gpu_hits++;
                    } else {
                        cpu_misses++;
                        if (pp_buckets_[e].empty()) active_exps_cnt++;
                        pp_buckets_[e].push_back({t, h_pp_w[sl][(size_t)t * n_used + k]});
                    }
                }
            }
        }
        stat_pp_gpu_hits.fetch_add(gpu_hits, std::memory_order_relaxed);
        stat_pp_cpu_misses.fetch_add(cpu_misses, std::memory_order_relaxed);
        if (ls.pp_dirty) pending_pp_flag_.store(true, std::memory_order_release);

        if (active_exps_cnt == 0) {
            std::memset(h_pp_out[sl], 0, (size_t)N * (size_t)n_embd * sizeof(float));
            return true;
        }

        // Single streaming copy of Q8Blk128 from coherent/WC host memory -> cacheable L2/L3 RAM!
        size_t n_q8 = (size_t)N * (size_t)(n_embd >> 7);
        std::memcpy(pp_q8_cache_.data(), h_pp_q8[sl], n_q8 * sizeof(Q8Blk128));

        pp_active_exps_.clear();
        pp_active_exps_.reserve(active_exps_cnt);
        for (int e = 0; e < n_expert; ++e) {
            if (!pp_buckets_[e].empty()) pp_active_exps_.push_back(e);
        }

        pp_job_il_   = il;
        pp_job_N_    = N;
        pp_job_slot_ = sl;
        pp_next_item_.store(0, std::memory_order_relaxed);
        dispatch_helpers(JOB_PP_PACK);
        run_pp_pack_worker();
        wait_helpers();

        size_t out_floats = (size_t)N * (size_t)n_embd;
        if (pp_tls_out_.size() < (size_t)n_threads * out_floats) {
            pp_tls_out_.resize((size_t)n_threads * out_floats);
        }
        pp_next_item_.store(0, std::memory_order_relaxed);
        dispatch_helpers(JOB_PP_EXPERTS);
        run_pp_experts_worker(0);
        wait_helpers();

        dispatch_helpers(JOB_PP_REDUCE);
        run_pp_reduce_worker(0);
        wait_helpers();
        return !coord_stop_.load(std::memory_order_acquire);
    }

    // Plan bulk Top-G hot-expert promotions right after Prefill (byte-budgeted for 15B..80B+ MoE!).
    // Caller MUST synchronize GPU stream before calling and MUST upload returned tasks to GPU before next forward pass!
    std::vector<PromoTask> plan_prefill_promotions(size_t max_total_bytes = 2048ULL * 1024 * 1024) {
        std::vector<PromoTask> out;
        if (!initialized_ || !dynamic_cache) return out;
        std::lock_guard<std::mutex> plk(pool_mtx_);
        pending_pp_flag_.store(false, std::memory_order_release);

        struct ScoredPair { int il; int e_hot; int e_cold; int score; size_t bytes; };
        std::vector<ScoredPair> all_cands;
        std::vector<int> cpu_list, gpu_list;

        for (int il = 0; il < n_layer; ++il) {
            LayerCacheState & ls = cache_[il];
            if (!ls.pp_dirty || ls.n_gpu <= 0 || ls.n_gpu >= n_expert) continue;
            ls.pp_dirty = false;
            ls.step_clock++;
            if (ls.step_clock > 1) {
                for (int e = 0; e < n_expert; ++e) ls.hotness[e] >>= 1;
            }
            for (int e = 0; e < n_expert; ++e) {
                uint32_t c = ls.pp_counts[e];
                if (c > 0) {
                    uint32_t nh = (uint32_t)ls.hotness[e] + std::min<uint32_t>(c, 2048u);
                    ls.hotness[e] = (uint16_t)std::min<uint32_t>(nh, 4095u);
                    ls.last_seen[e] = ls.step_clock;
                    ls.pp_counts[e] = 0;
                }
            }

            cpu_list.clear();
            gpu_list.clear();
            for (int e = 0; e < n_expert; ++e) {
                if (ls.h_exp_slot[e] < 0) {
                    if (ls.hotness[e] >= 1) cpu_list.push_back(e);
                } else {
                    gpu_list.push_back(e);
                }
            }
            if (cpu_list.empty() || gpu_list.empty()) continue;

            std::sort(cpu_list.begin(), cpu_list.end(), [&](int a, int b) {
                if (ls.hotness[a] != ls.hotness[b]) return ls.hotness[a] > ls.hotness[b];
                return ls.last_seen[a] > ls.last_seen[b];
            });
            std::sort(gpu_list.begin(), gpu_list.end(), [&](int a, int b) {
                if (ls.hotness[a] != ls.hotness[b]) return ls.hotness[a] < ls.hotness[b];
                return ls.last_seen[a] < ls.last_seen[b];
            });

            const MoECpuLayerRef & lr = layers[il];
            size_t exp_bytes = lr.gate_exp_bytes + lr.up_exp_bytes + lr.down_exp_bytes;
            size_t lim = std::min(cpu_list.size(), gpu_list.size());
            // For prompts with >= 16 tokens (256+ total hits), skip 1-hit prompt noise to halve warmup latency!
            uint32_t sum_h = 0;
            for (int e = 0; e < n_expert; ++e) sum_h += ls.hotness[e];
            uint16_t min_cold_fill = (sum_h >= 256u) ? 2u : 1u;
            for (size_t i = 0; i < lim; ++i) {
                int eh = cpu_list[i], ec = gpu_list[i];
                uint16_t hh = ls.hotness[eh], hc = ls.hotness[ec];
                bool admit = (hc == 0 && hh >= min_cold_fill) || (hh >= 2 && hh > hc);
                if (!admit) break;
                all_cands.push_back({il, eh, ec, (int)hh - (int)hc, exp_bytes});
            }
        }

        if (all_cands.empty()) return out;
        std::sort(all_cands.begin(), all_cands.end(), [](const ScoredPair & a, const ScoredPair & b) {
            return a.score > b.score;
        });

        size_t used_bytes = 0;
        for (const auto & c : all_cands) {
            if (!out.empty() && used_bytes + c.bytes > max_total_bytes) break;
            LayerCacheState & ls = cache_[c.il];
            int slot = (int)ls.h_exp_slot[c.e_cold];
            if (slot >= 0 && slot < ls.n_gpu && ls.h_exp_slot[c.e_hot] < 0 && ls.slot_owner[slot] == c.e_cold) {
                ls.h_exp_slot[c.e_cold] = -1;
                ls.h_exp_slot[c.e_hot]  = (int16_t)slot;
                ls.slot_owner[slot]     = (int16_t)c.e_hot;
                out.push_back({c.il, c.e_hot, c.e_cold, slot});
                used_bytes += c.bytes;
            }
        }
        return out;
    }

    // Plan rate-limited ROI-gated LFU-LRU decode promotions between tokens (thrash-free hysteresis!).
    // Caller MUST synchronize GPU stream before calling and MUST upload returned tasks to GPU before next forward pass!
    std::vector<PromoTask> plan_decode_promotions(int max_promos = 4, size_t max_total_bytes = 16ULL * 1024 * 1024) {
        std::vector<PromoTask> out;
        if (!initialized_ || !dynamic_cache) return out;
        std::lock_guard<std::mutex> plk(pool_mtx_);
        pending_dec_flag_.store(false, std::memory_order_release);

        struct ScoredCand { int il; int e_hot; int e_cold; int score; size_t bytes; };
        std::vector<ScoredCand> cands;

        for (int il = 0; il < n_layer; ++il) {
            LayerCacheState & ls = cache_[il];
            if (!ls.dec_dirty || ls.n_gpu <= 0 || ls.n_gpu >= n_expert) continue;
            ls.dec_dirty = false;

            int best_h = -1;
            uint16_t best_hh = 0;
            for (int e = 0; e < n_expert; ++e) {
                if (ls.h_exp_slot[e] < 0 && ls.hotness[e] >= 3u) {
                    if (best_h < 0 || ls.hotness[e] > best_hh ||
                        (ls.hotness[e] == best_hh && ls.last_seen[e] > ls.last_seen[best_h])) {
                        best_h = e;
                        best_hh = ls.hotness[e];
                    }
                }
            }
            if (best_h < 0) continue;

            // Find coldest GPU resident in this layer (min hotness, tie-break oldest last_seen)
            int cold_e = (int)ls.slot_owner[0];
            uint16_t cold_h = ls.hotness[cold_e];
            uint32_t cold_ts = ls.last_seen[cold_e];
            for (int s = 1; s < ls.n_gpu; ++s) {
                int e = (int)ls.slot_owner[s];
                uint16_t h = ls.hotness[e];
                uint32_t ts = ls.last_seen[e];
                if (h < cold_h || (h == cold_h && ts < cold_ts)) {
                    cold_e = e; cold_h = h; cold_ts = ts;
                }
            }

            uint32_t age_cold = (ls.step_clock >= cold_ts) ? (ls.step_clock - cold_ts) : 0u;
            // ROI-gated LFU-LRU hysteresis gate (ensures PCIe transfer cost pays back in future GPU hits!):
            //   1) Coldest GPU slot has never been hit (cold_h == 0) & candidate has >= 3 hits; OR
            //   2) Candidate beats coldest GPU slot by margin >= 4 AND >= 1.25x hotter; OR
            //   3) Candidate has >= 4 hits, strictly beats coldest GPU slot, AND coldest slot has been stale >= 64 tokens.
            bool admit = (cold_h == 0 && best_hh >= 3u) ||
                         (best_hh >= (uint16_t)(cold_h + 4u) && (uint32_t)best_hh * 4u >= (uint32_t)cold_h * 5u) ||
                         (best_hh >= 4u && best_hh > cold_h && age_cold >= 64u);
            if (!admit) continue;

            const MoECpuLayerRef & lr = layers[il];
            size_t exp_bytes = lr.gate_exp_bytes + lr.up_exp_bytes + lr.down_exp_bytes;
            cands.push_back({il, best_h, cold_e, (int)best_hh - (int)cold_h, exp_bytes});
        }

        if (cands.empty()) return out;
        std::sort(cands.begin(), cands.end(), [](const ScoredCand & a, const ScoredCand & b) {
            return a.score > b.score;
        });

        size_t used_bytes = 0;
        for (const auto & c : cands) {
            if ((int)out.size() >= max_promos) break;
            if (!out.empty() && used_bytes + c.bytes > max_total_bytes) break;
            LayerCacheState & ls = cache_[c.il];
            int slot = (int)ls.h_exp_slot[c.e_cold];
            if (slot >= 0 && slot < ls.n_gpu && ls.h_exp_slot[c.e_hot] < 0 && ls.slot_owner[slot] == c.e_cold) {
                ls.h_exp_slot[c.e_cold] = -1;
                ls.h_exp_slot[c.e_hot]  = (int16_t)slot;
                ls.slot_owner[slot]     = (int16_t)c.e_hot;
                out.push_back({c.il, c.e_hot, c.e_cold, slot});
                used_bytes += c.bytes;
            }
        }
        return out;
    }

    // Unit-test invariant verifier for 2-Hit LFU-LRU hysteresis, Prefill warmup & bijection!
    static bool verify_cache_policy_invariants() {
        MoECpuEngine eng;
        eng.n_layer = 1; eng.n_expert = 8; eng.n_used = 2; eng.initialized_ = true; eng.dynamic_cache = true;
        MoECpuLayerRef lr;
        lr.n_gpu_experts = 4; lr.n_cpu_experts = 4;
        lr.gate_exp_bytes = 1024; lr.up_exp_bytes = 1024; lr.down_exp_bytes = 1024;
        eng.layers = {lr};
        LayerCacheState ls;
        ls.n_gpu = 4;
        ls.h_exp_slot = {0, 1, 2, 3, -1, -1, -1, -1};
        ls.slot_owner = {0, 1, 2, 3};
        ls.hotness.assign(8, 0u);
        ls.last_seen.assign(8, 0u);
        ls.pp_counts.assign(8, 0u);
        eng.cache_ = {ls};
        if (!eng.verify_bijection()) return false;

        auto sim_dec = [&](int e0, int e1) {
            auto & c = eng.cache_[0];
            c.step_clock++;
            int exps[2] = {e0, e1};
            for (int e : exps) {
                if (c.hotness[e] < 4095u) c.hotness[e]++;
                c.last_seen[e] = c.step_clock;
                if (c.h_exp_slot[e] < 0 && c.hotness[e] >= 3u) {
                    c.dec_dirty = true;
                    eng.pending_dec_flag_.store(true, std::memory_order_release);
                }
            }
        };

        // 1) Counterexample: 1-hit & 2-hit CPU misses MUST NOT trigger negative-ROI promotion!
        sim_dec(0, 4);
        sim_dec(1, 4);
        auto p1 = eng.plan_decode_promotions();
        if (!p1.empty() || !eng.verify_bijection()) return false;

        // 2) 3-hit CPU miss (expert 4, hot=3) beats cold GPU slot (hot=0) -> MUST promote & maintain bijection!
        sim_dec(2, 4);
        auto p2 = eng.plan_decode_promotions();
        if (p2.size() != 1 || p2[0].e_hot != 4 || eng.cache_[0].h_exp_slot[4] < 0 || !eng.verify_bijection()) return false;

        // 3) Counterexample: ROI hysteresis anti-thrash — give all 4 GPU residents hotness=4,
        //    then CPU miss expert 5 reaches hotness=7 (diff=3 < 4, age<64) -> MUST NOT ping-pong!
        for (int s = 0; s < 4; ++s) {
            int e = eng.cache_[0].slot_owner[s];
            eng.cache_[0].hotness[e] = 4;
            eng.cache_[0].last_seen[e] = eng.cache_[0].step_clock;
        }
        eng.cache_[0].hotness[5] = 6;
        sim_dec(eng.cache_[0].slot_owner[0], 5); // expert 5 -> hot=7, diff vs min(4)=3 < 4, age=1 < 64
        auto p3 = eng.plan_decode_promotions();
        if (!p3.empty() || !eng.verify_bijection()) return false;

        // 4) Margin >= 4 AND >= 1.25x -> MUST promote expert 5!
        sim_dec(eng.cache_[0].slot_owner[0], 5); // expert 5 -> hot=8 >= 4+4 and 8*4 >= 4*5!
        auto p4 = eng.plan_decode_promotions();
        if (p4.size() != 1 || p4[0].e_hot != 5 || eng.cache_[0].h_exp_slot[5] < 0 || !eng.verify_bijection()) return false;

        // 5) Prefill bulk warmup: experts {6, 7} get 50 hits each -> MUST both be promoted into GPU!
        eng.cache_[0].pp_counts[6] = 50;
        eng.cache_[0].pp_counts[7] = 50;
        eng.cache_[0].pp_dirty = true;
        auto p5 = eng.plan_prefill_promotions();
        if (p5.size() != 2 || eng.cache_[0].h_exp_slot[6] < 0 || eng.cache_[0].h_exp_slot[7] < 0 || !eng.verify_bijection()) {
            return false;
        }
        eng.initialized_ = false; // no threads spawned
        return true;
    }

    void shutdown() {
        if (initialized_) {
            if (h_mb) {
                std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).store(1u, std::memory_order_release);
            }
            // [Slice B P1]: Deadlock-free 2-phase shutdown!
            // Phase 1: Stop & join coord_thread_ FIRST while helper threads remain alive to satisfy any
            // in-flight wait_helpers(), and mark any cancelled prefill as failed (never publish success!).
            {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
                coord_stop_.store(true, std::memory_order_release);
                active_flag_.store(true, std::memory_order_release);
                sleep_cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(pp_done_mtx_);
                if (!pp_async_done_.load(std::memory_order_acquire)) {
                    pp_async_failed_.store(true, std::memory_order_release);
                    pp_async_err_.store(true, std::memory_order_release);
                }
                pp_done_cv_.notify_all();
            }
            if (coord_thread_.joinable()) coord_thread_.join();

            // Phase 2: coord_thread_ is fully joined -> safe to stop & join all helper threads!
            helper_stop_.store(true, std::memory_order_release);
            helper_job_.store(JOB_STOP, std::memory_order_release);
            helper_gen_.fetch_add(1, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(helper_mtx_);
                helper_cv_.notify_all();
            }
            for (auto & th : helpers_) {
                if (th.joinable()) th.join();
            }
            helpers_.clear();
            initialized_ = false;
        }
        free_prefill_buffers();
        if (h_mb) {
            (void)hipHostFree(h_mb);
            h_mb = nullptr;
            d_mb = nullptr;
        }
    }

private:
    enum HelperJobKind : int {
        JOB_NONE       = 0,
        JOB_DEC_GU     = 1,
        JOB_DEC_DOWN   = 2,
        JOB_PP_PACK    = 3,
        JOB_PP_EXPERTS = 4,
        JOB_PP_REDUCE  = 5,
        JOB_STOP       = 99,
    };

    struct DecGroup {
        int ce = 0;
        int n_tok = 0;
        int toks[3] = {0, 0, 0};
        float ws[3] = {0.0f, 0.0f, 0.0f};
        int mid_idx[3] = {0, 0, 0};
    };

    struct LayerCacheState {
        int n_gpu = 0;
        std::vector<int16_t>  h_exp_slot;
        std::vector<int16_t>  slot_owner;
        std::vector<uint16_t> hotness;
        std::vector<uint32_t> last_seen;
        std::vector<uint32_t> pp_counts;
        uint32_t step_clock = 0;
        bool pp_dirty = false;
        bool dec_dirty = false;
    };

    bool initialized_ = false;
    std::atomic<bool> coord_stop_{false};
    std::atomic<bool> helper_stop_{false};
    std::atomic<bool> active_flag_{true};
    std::atomic<bool> pending_dec_flag_{false};
    std::atomic<bool> pending_pp_flag_{false};
    std::vector<LayerCacheState> cache_;
    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
    std::mutex pool_mtx_;

    std::thread coord_thread_;
    std::vector<std::thread> helpers_;
    std::atomic<uint32_t> seen_seq_{0u};

    // Async prefill overlap state (Opt #3)
    std::atomic<bool> pp_async_pending_{false};
    std::atomic<bool> pp_async_done_{true};
    std::atomic<bool> pp_async_failed_{false};
    std::atomic<bool> pp_async_err_{false};
    int pp_req_il_ = 0, pp_req_N_ = 0, pp_req_slot_ = 0;
    std::mutex pp_done_mtx_;
    std::condition_variable pp_done_cv_;

    std::atomic<int> helper_job_{JOB_NONE};
    std::atomic<uint64_t> helper_gen_{0};
    std::atomic<int> helper_done_cnt_{0};
    std::atomic<int> helpers_sleeping_{0};
    std::mutex helper_mtx_;
    std::condition_variable helper_cv_;

    // Cacheable decode scratch (eliminates ALL uncached WC/UC reads & RMWs!)
    int dec_il_ = 0, dec_B_ = 1, dec_n_groups_ = 0, dec_n_mids_ = 0;
    alignas(64) int32_t  dec_idx_cache_[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_USED];
    alignas(64) float    dec_w_cache_[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_USED];
    alignas(64) Q8Blk128 dec_q8_cache_[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_BLK128];
    CpuPackedX dec_x_[MCPM_CPU_MAX_BATCH];
    DecGroup   dec_groups_[MCPM_CPU_MAX_BATCH * MCPM_CPU_MAX_USED];
    std::vector<CpuPackedX> dec_mid_x_;
    std::vector<float>      dec_out_cache_;
    std::atomic<int>        dec_next_task_{0};

    // Prefill per-layer scratch
    struct PpAssign { int tok; float w; };
    int pp_job_il_ = 0, pp_job_N_ = 0, pp_job_slot_ = 0;
    std::vector<Q8Blk128>   pp_q8_cache_;
    std::vector<CpuPackedX> pp_xs_;
    std::vector<std::vector<PpAssign>> pp_buckets_;
    std::vector<int> pp_active_exps_;
    std::vector<float> pp_tls_out_;
    std::atomic<int> pp_next_item_{0};

    void free_prefill_buffers() {
        for (int sl = 0; sl < 2; ++sl) {
            if (ev_pp_ready[sl])    { (void)hipEventDestroy(ev_pp_ready[sl]);    ev_pp_ready[sl] = nullptr; }
            if (ev_pp_consumed[sl]) { (void)hipEventDestroy(ev_pp_consumed[sl]); ev_pp_consumed[sl] = nullptr; }
            if (h_pp_idx[sl]) { (void)hipHostFree(h_pp_idx[sl]); h_pp_idx[sl] = nullptr; }
            if (h_pp_w[sl])   { (void)hipHostFree(h_pp_w[sl]);   h_pp_w[sl]   = nullptr; }
            if (h_pp_q8[sl])  { (void)hipHostFree(h_pp_q8[sl]);  h_pp_q8[sl]  = nullptr; d_pp_q8[sl]  = nullptr; }
            if (h_pp_out[sl]) { (void)hipHostFree(h_pp_out[sl]); h_pp_out[sl] = nullptr; d_pp_out[sl] = nullptr; }
            pp_slot_busy[sl] = false;
        }
        pp_max_chunk = 0;
    }

    inline void dispatch_helpers(HelperJobKind kind) {
        if (n_threads <= 1) return;
        helper_done_cnt_.store(0, std::memory_order_relaxed);
        helper_job_.store(kind, std::memory_order_relaxed);
        helper_gen_.fetch_add(1, std::memory_order_release);
        if (helpers_sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(helper_mtx_);
            helper_cv_.notify_all();
        }
    }

    inline void wait_helpers() {
        if (n_threads <= 1) return;
        int target = n_threads - 1;
        while (helper_done_cnt_.load(std::memory_order_acquire) < target) {
            cpu_pause_hint();
        }
    }

    void helper_loop(int tid) {
        uint64_t my_gen = 0;
        while (!helper_stop_.load(std::memory_order_acquire)) {
            int spins = 0;
            while (helper_gen_.load(std::memory_order_acquire) == my_gen) {
                if (helper_stop_.load(std::memory_order_acquire)) return;
                if (++spins < 120000) {
                    cpu_pause_hint();
                } else {
                    std::unique_lock<std::mutex> lk(helper_mtx_);
                    helpers_sleeping_.fetch_add(1, std::memory_order_release);
                    helper_cv_.wait_for(lk, std::chrono::milliseconds(1), [&]() {
                        return helper_gen_.load(std::memory_order_acquire) != my_gen ||
                               helper_stop_.load(std::memory_order_acquire);
                    });
                    helpers_sleeping_.fetch_sub(1, std::memory_order_release);
                    spins = 0;
                }
            }
            my_gen = helper_gen_.load(std::memory_order_acquire);
            int job = helper_job_.load(std::memory_order_acquire);
            if (job == JOB_STOP || helper_stop_.load(std::memory_order_acquire)) return;
            if      (job == JOB_DEC_GU)     run_dec_gu_worker();
            else if (job == JOB_DEC_DOWN)   run_dec_down_worker(tid);
            else if (job == JOB_PP_PACK)    run_pp_pack_worker();
            else if (job == JOB_PP_EXPERTS) run_pp_experts_worker(tid);
            else if (job == JOB_PP_REDUCE)  run_pp_reduce_worker(tid);
            helper_done_cnt_.fetch_add(1, std::memory_order_release);
        }
    }

    void coord_loop() {
        auto last_work = std::chrono::steady_clock::now();
        while (!coord_stop_.load(std::memory_order_acquire)) {
            if (pp_async_pending_.exchange(false, std::memory_order_acq_rel)) {
                bool ok_pp = compute_prefill_layer(pp_req_il_, pp_req_N_, pp_req_slot_);
                {
                    std::lock_guard<std::mutex> lk(pp_done_mtx_);
                    if (!ok_pp) {
                        pp_async_failed_.store(true, std::memory_order_release);
                        pp_async_err_.store(true, std::memory_order_release);
                    }
                    pp_async_done_.store(true, std::memory_order_release);
                }
                pp_done_cv_.notify_all();
                last_work = std::chrono::steady_clock::now();
                continue;
            }
            uint32_t cur_ready = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->gpu_ready).load(std::memory_order_acquire);
            uint32_t cur_err   = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
            uint32_t cur_abort = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).load(std::memory_order_acquire);
            uint32_t cur_seen  = seen_seq_.load(std::memory_order_acquire);
            if (cur_err != 0u || cur_abort != 0u || (int32_t)(cur_ready - cur_seen) <= 0) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_work).count() >= 4) {
                    std::unique_lock<std::mutex> lk(sleep_mtx_);
                    active_flag_.store(false, std::memory_order_release);
                    uint32_t cur_chk  = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->gpu_ready).load(std::memory_order_acquire);
                    uint32_t err_chk  = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
                    uint32_t ab_chk   = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).load(std::memory_order_acquire);
                    uint32_t seen_chk = seen_seq_.load(std::memory_order_acquire);
                    if ((err_chk != 0u || ab_chk != 0u || (int32_t)(cur_chk - seen_chk) <= 0) &&
                        !pp_async_pending_.load(std::memory_order_acquire) &&
                        !coord_stop_.load(std::memory_order_acquire)) {
                        sleep_cv_.wait_for(lk, std::chrono::milliseconds(2), [&]() {
                            uint32_t r  = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->gpu_ready).load(std::memory_order_acquire);
                            uint32_t er = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
                            uint32_t ab = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).load(std::memory_order_acquire);
                            uint32_t sn = seen_seq_.load(std::memory_order_acquire);
                            return active_flag_.load(std::memory_order_acquire) ||
                                   pp_async_pending_.load(std::memory_order_acquire) ||
                                   coord_stop_.load(std::memory_order_acquire) ||
                                   (er == 0u && ab == 0u && (int32_t)(r - sn) > 0);
                        });
                    }
                    active_flag_.store(true, std::memory_order_release);
                    last_work = std::chrono::steady_clock::now();
                } else {
                    cpu_pause_hint();
                }
                continue;
            }
            // [Slice B P1]: Serialize request validation, decode execution, seen_seq_++, and cpu_done
            // publication under pool_mtx_ so check_and_reset_error() can NEVER race a stale completion!
            {
                std::lock_guard<std::mutex> plk(pool_mtx_);
                uint32_t r_chk  = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->gpu_ready).load(std::memory_order_acquire);
                uint32_t er_chk = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire);
                uint32_t ab_chk = std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).load(std::memory_order_acquire);
                uint32_t s_chk  = seen_seq_.load(std::memory_order_acquire);
                if (!coord_stop_.load(std::memory_order_acquire) &&
                    er_chk == 0u && ab_chk == 0u && (int32_t)(r_chk - s_chk) > 0) {
                    process_decode_layer_locked();
                    if (!coord_stop_.load(std::memory_order_acquire) &&
                        std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->status_err).load(std::memory_order_acquire) == 0u &&
                        std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->abort_flag).load(std::memory_order_acquire) == 0u) {
                        uint32_t next_seq = s_chk + 1u;
                        seen_seq_.store(next_seq, std::memory_order_release);
                        std::atomic_ref<uint32_t>(*(uint32_t *)&h_mb->cpu_done).store(next_seq, std::memory_order_release);
                    }
                }
            }
            last_work = std::chrono::steady_clock::now();
        }
    }

    void process_decode_layer_locked() {
        int il = h_mb->layer_idx;
        int B  = h_mb->batch_size;
        if (il < 0 || il >= n_layer || B <= 0 || B > MCPM_CPU_MAX_BATCH) return;
        const MoECpuLayerRef & lr = layers[il];

        // Single streaming read from coherent/WC mailbox into L1-cacheable buffers!
        int n_r = B * n_used;
        std::memcpy(dec_idx_cache_, (const void *)h_mb->moe_idx, (size_t)n_r * sizeof(int32_t));
        std::memcpy(dec_w_cache_,   (const void *)h_mb->moe_w,   (size_t)n_r * sizeof(float));

        dec_il_ = il;
        dec_B_  = B;
        dec_n_groups_ = 0;
        dec_n_mids_   = 0;

        LayerCacheState & ls = cache_[il];
        if (ls.h_exp_slot.empty()) return;
        ls.step_clock++;
        if (dynamic_cache && ls.n_gpu > 0 && (ls.step_clock & 255u) == 0u) {
            for (int e = 0; e < n_expert; ++e) ls.hotness[e] >>= 1;
        }
        uint64_t gpu_hits = 0, cpu_misses = 0;

        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < n_used; ++k) {
                int e = dec_idx_cache_[b * n_used + k];
                if (e < 0 || e >= n_expert) continue;
                if (dynamic_cache && ls.n_gpu > 0) {
                    if (ls.hotness[e] < 4095u) ls.hotness[e]++;
                    ls.last_seen[e] = ls.step_clock;
                }
                if (ls.h_exp_slot[e] >= 0) {
                    gpu_hits++;
                } else {
                    cpu_misses++;
                    if (dynamic_cache && ls.n_gpu > 0 && ls.hotness[e] >= 3u) {
                        ls.dec_dirty = true;
                        pending_dec_flag_.store(true, std::memory_order_release);
                    }
                    float w = dec_w_cache_[b * n_used + k];
                    int g_idx = -1;
                    for (int g = 0; g < dec_n_groups_; ++g) {
                        if (dec_groups_[g].ce == e && dec_groups_[g].n_tok < 3) {
                            g_idx = g; break;
                        }
                    }
                    if (g_idx < 0) {
                        g_idx = dec_n_groups_++;
                        dec_groups_[g_idx].ce = e;
                        dec_groups_[g_idx].n_tok = 0;
                    }
                    DecGroup & grp = dec_groups_[g_idx];
                    int t_slot = grp.n_tok++;
                    grp.toks[t_slot] = b;
                    grp.ws[t_slot]   = w;
                    grp.mid_idx[t_slot] = dec_n_mids_++;
                }
            }
        }

        stat_decode_layers.fetch_add(1, std::memory_order_relaxed);
        stat_decode_cpu_exps.fetch_add((uint64_t)dec_n_mids_, std::memory_order_relaxed);
        stat_dec_gpu_hits.fetch_add(gpu_hits, std::memory_order_relaxed);
        stat_dec_cpu_misses.fetch_add(cpu_misses, std::memory_order_relaxed);

        if (dec_n_groups_ == 0) {
            std::memset((void *)h_mb->cpu_out, 0, (size_t)B * (size_t)n_embd * sizeof(float));
            return;
        }

        int q8_stride = n_embd >> 7;
        std::memcpy(dec_q8_cache_, (const void *)h_mb->q8_embd, (size_t)B * (size_t)q8_stride * sizeof(Q8Blk128));
        for (int b = 0; b < B; ++b) {
            dec_x_[b].pack_from_q8(dec_q8_cache_ + (size_t)b * q8_stride, n_embd);
        }

        // Phase 1: Parallel Gate + Up + SwiGLU + DIRECT parallel quant_pack_sub32 -> dec_mid_x_!
        // (Zero serial quantization step between barriers!)
        dec_next_task_.store(0, std::memory_order_relaxed);
        dispatch_helpers(JOB_DEC_GU);
        run_dec_gu_worker();
        wait_helpers();

        // Phase 2: Parallel 4-row Weighted Down into cacheable dec_out_cache_ + single streaming write to h_mb->cpu_out!
        dispatch_helpers(JOB_DEC_DOWN);
        run_dec_down_worker(0);
        wait_helpers();
    }

    void run_dec_gu_worker() {
        const MoECpuLayerRef & lr = layers[dec_il_];
        // Tile of 64 rows = 2 sub32 blocks -> 8 tasks/expert (64 tasks for 8 experts -> crisp load balance, low atomic overhead!)
        constexpr int ROW_TILE = 64;
        int tiles_per_grp = n_ff_exp / ROW_TILE;
        int total_tasks   = dec_n_groups_ * tiles_per_grp;

        float mid_tile[3][ROW_TILE];
        while (true) {
            int task = dec_next_task_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_tasks) break;
            int g  = task / tiles_per_grp;
            int r0 = (task % tiles_per_grp) * ROW_TILE;
            const DecGroup & grp = dec_groups_[g];
            const uint8_t * g_exp = lr.gate_base + (size_t)grp.ce * lr.gate_exp_bytes;
            const uint8_t * u_exp = lr.up_base   + (size_t)grp.ce * lr.up_exp_bytes;

            const CpuPackedX * xs[3];
            for (int ts = 0; ts < grp.n_tok; ++ts) xs[ts] = &dec_x_[grp.toks[ts]];

#if defined(__x86_64__) || defined(_M_X64)
            if (isa == CPU_ISA_AVX512_VNNI && grp.n_tok == 1 &&
                lr.gate_type == RDNA_TYPE_Q4_K && lr.up_type == RDNA_TYPE_Q4_K) {
                for (int r = 0; r < ROW_TILE; r += 2) {
                    float gv[2], uv[2];
                    dot_q4k_pair_2rows_1tok_avx512(
                        g_exp + (size_t)(r0 + r) * lr.gate_row_bytes,
                        u_exp + (size_t)(r0 + r) * lr.up_row_bytes,
                        lr.gate_row_bytes, *xs[0], gv, uv);
                    mid_tile[0][r + 0] = (gv[0] / (1.0f + std::exp(-gv[0]))) * uv[0];
                    mid_tile[0][r + 1] = (gv[1] / (1.0f + std::exp(-gv[1]))) * uv[1];
                }
                CpuPackedX & dst_mid = dec_mid_x_[grp.mid_idx[0]];
                dst_mid.quant_pack_sub32(r0 +  0, mid_tile[0] +  0);
                dst_mid.quant_pack_sub32(r0 + 32, mid_tile[0] + 32);
                continue;
            }
#endif
            float gv[4], uv[4];
            for (int r = 0; r < ROW_TILE; ++r) {
                cpu_dot_row_batch(isa, lr.gate_type, g_exp + (size_t)(r0 + r) * lr.gate_row_bytes, xs, grp.n_tok, gv);
                cpu_dot_row_batch(isa, lr.up_type,   u_exp + (size_t)(r0 + r) * lr.up_row_bytes,   xs, grp.n_tok, uv);
                for (int ts = 0; ts < grp.n_tok; ++ts) {
                    mid_tile[ts][r] = (gv[ts] / (1.0f + std::exp(-gv[ts]))) * uv[ts];
                }
            }
            for (int ts = 0; ts < grp.n_tok; ++ts) {
                CpuPackedX & dst_mid = dec_mid_x_[grp.mid_idx[ts]];
                dst_mid.quant_pack_sub32(r0 +  0, mid_tile[ts] +  0);
                dst_mid.quant_pack_sub32(r0 + 32, mid_tile[ts] + 32);
            }
        }
    }

    void run_dec_down_worker(int tid) {
        const MoECpuLayerRef & lr = layers[dec_il_];
        // Align chunk boundaries to multiples of 4 rows for 4-row unrolled AVX-512!
        int n_row4 = n_embd >> 2;
        int r_start = ((tid * n_row4) / n_threads) << 2;
        int r_end   = (((tid + 1) * n_row4) / n_threads) << 2;
        int cnt     = r_end - r_start;
        if (cnt <= 0) return;

        // Accumulate in L1/L2-cacheable dec_out_cache_ (ZERO WC reads during accumulation!)
        for (int b = 0; b < dec_B_; ++b) {
            std::memset(dec_out_cache_.data() + (size_t)b * n_embd + r_start, 0, (size_t)cnt * sizeof(float));
        }

        for (int g = 0; g < dec_n_groups_; ++g) {
            const DecGroup & grp = dec_groups_[g];
            const uint8_t * d_exp = lr.down_base + (size_t)grp.ce * lr.down_exp_bytes;
            const CpuPackedX * xs[3];
            for (int ts = 0; ts < grp.n_tok; ++ts) xs[ts] = &dec_mid_x_[grp.mid_idx[ts]];

#if defined(__x86_64__) || defined(_M_X64)
            if (isa == CPU_ISA_AVX512_VNNI && grp.n_tok == 1) {
                float * dst = dec_out_cache_.data() + (size_t)grp.toks[0] * n_embd;
                float w = grp.ws[0];
                float v4[4];
                if (lr.down_type == RDNA_TYPE_Q4_K) {
                    for (int r = r_start; r < r_end; r += 4) {
                        dot_q4k_4rows_1tok_avx512(d_exp + (size_t)r * lr.down_row_bytes, lr.down_row_bytes, *xs[0], v4);
                        dst[r + 0] += w * v4[0]; dst[r + 1] += w * v4[1];
                        dst[r + 2] += w * v4[2]; dst[r + 3] += w * v4[3];
                    }
                    continue;
                } else if (lr.down_type == RDNA_TYPE_Q6_K) {
                    for (int r = r_start; r < r_end; r += 4) {
                        dot_q6k_4rows_1tok_avx512(d_exp + (size_t)r * lr.down_row_bytes, lr.down_row_bytes, *xs[0], v4);
                        dst[r + 0] += w * v4[0]; dst[r + 1] += w * v4[1];
                        dst[r + 2] += w * v4[2]; dst[r + 3] += w * v4[3];
                    }
                    continue;
                }
            }
#endif
            float vals[4];
            for (int r = r_start; r < r_end; ++r) {
                cpu_dot_row_batch(isa, lr.down_type, d_exp + (size_t)r * lr.down_row_bytes, xs, grp.n_tok, vals);
                for (int ts = 0; ts < grp.n_tok; ++ts) {
                    dec_out_cache_[(size_t)grp.toks[ts] * n_embd + r] += grp.ws[ts] * vals[ts];
                }
            }
        }

        // Single pure-write streaming burst to coherent pinned mailbox h_mb->cpu_out!
        for (int b = 0; b < dec_B_; ++b) {
            std::memcpy((void *)(h_mb->cpu_out + (size_t)b * n_embd + r_start),
                        dec_out_cache_.data() + (size_t)b * n_embd + r_start,
                        (size_t)cnt * sizeof(float));
        }
    }

    // ---- Prefill Worker Phases ----
    void run_pp_pack_worker() {
        int q8_stride = n_embd >> 7;
        while (true) {
            int t = pp_next_item_.fetch_add(1, std::memory_order_relaxed);
            if (t >= pp_job_N_) break;
            pp_xs_[t].pack_from_q8(pp_q8_cache_.data() + (size_t)t * q8_stride, n_embd);
        }
    }

    void run_pp_experts_worker(int tid) {
        const MoECpuLayerRef & lr = layers[pp_job_il_];
        size_t out_floats = (size_t)pp_job_N_ * (size_t)n_embd;
        float * my_out = pp_tls_out_.data() + (size_t)tid * out_floats;
        std::memset(my_out, 0, out_floats * sizeof(float));

        int n_act = (int)pp_active_exps_.size();
        constexpr int PP_BLK_T = 16;
        std::vector<float> mid_buf((size_t)PP_BLK_T * n_ff_exp);
        CpuPackedX mid_x[PP_BLK_T];
        for (int i = 0; i < PP_BLK_T; ++i) mid_x[i].resize_for(n_ff_exp);

        while (true) {
            int idx = pp_next_item_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_act) break;
            int ce = pp_active_exps_[idx];
            const auto & assigns = pp_buckets_[ce];
            const uint8_t * g_exp = lr.gate_base + (size_t)ce * lr.gate_exp_bytes;
            const uint8_t * u_exp = lr.up_base   + (size_t)ce * lr.up_exp_bytes;
            const uint8_t * d_exp = lr.down_base + (size_t)ce * lr.down_exp_bytes;

            int cnt = (int)assigns.size();
            for (int base = 0; base < cnt; base += PP_BLK_T) {
                int bt = std::min(PP_BLK_T, cnt - base);
                const CpuPackedX * xs[PP_BLK_T];
                for (int j = 0; j < bt; ++j) xs[j] = &pp_xs_[assigns[base + j].tok];

                float gv[PP_BLK_T], uv[PP_BLK_T];
                for (int r = 0; r < n_ff_exp; ++r) {
                    cpu_dot_row_batch(isa, lr.gate_type, g_exp + (size_t)r * lr.gate_row_bytes, xs, bt, gv);
                    cpu_dot_row_batch(isa, lr.up_type,   u_exp + (size_t)r * lr.up_row_bytes,   xs, bt, uv);
                    for (int j = 0; j < bt; ++j) {
                        mid_buf[(size_t)j * n_ff_exp + r] = (gv[j] / (1.0f + std::exp(-gv[j]))) * uv[j];
                    }
                }
                const CpuPackedX * mxs[PP_BLK_T];
                for (int j = 0; j < bt; ++j) {
                    mid_x[j].quant_pack_from_f32(mid_buf.data() + (size_t)j * n_ff_exp, n_ff_exp);
                    mxs[j] = &mid_x[j];
                }
                float dv[PP_BLK_T];
                for (int r = 0; r < n_embd; ++r) {
                    cpu_dot_row_batch(isa, lr.down_type, d_exp + (size_t)r * lr.down_row_bytes, mxs, bt, dv);
                    for (int j = 0; j < bt; ++j) {
                        my_out[(size_t)assigns[base + j].tok * n_embd + r] += assigns[base + j].w * dv[j];
                    }
                }
            }
        }
    }

    void run_pp_reduce_worker(int tid) {
        size_t total = (size_t)pp_job_N_ * (size_t)n_embd;
        size_t s0 = ((size_t)tid * total) / (size_t)n_threads;
        size_t s1 = ((size_t)(tid + 1) * total) / (size_t)n_threads;
        float * dst = h_pp_out[pp_job_slot_];
        // Write sequentially into coherent h_pp_out[slot] (single pure write, 0 WC reads!)
        for (size_t i = s0; i < s1; ++i) {
            float sum = 0.0f;
            for (int t = 0; t < n_threads; ++t) sum += pp_tls_out_[(size_t)t * total + i];
            dst[i] = sum;
        }
    }
};

// Built-in CPU SIMD Self-Test (verifies AVX-512-VNNI 4-row/2-row/batch=3 + AVX2 vs exact Scalar on Q4_K + Q6_K)
static inline bool verify_moe_cpu_simd_parity(CpuSimdIsa & out_isa, float & out_max_rel) {
    out_isa = detect_cpu_simd_isa();
    out_max_rel = 0.0f;
    constexpr int K = 512;
    constexpr int NB = K / 256;

    uint32_t seed = 0x12345678u;
    auto rng_f = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return ((int32_t)(seed >> 8) / 8388608.0f) * 2.0f;
    };
    CpuPackedX px[3];
    const CpuPackedX * xs[3];
    for (int t = 0; t < 3; ++t) {
        std::vector<float> xf(K);
        for (int i = 0; i < K; ++i) xf[i] = rng_f();
        px[t].quant_pack_from_f32(xf.data(), K);
        xs[t] = &px[t];
    }

    auto chk_rel = [&](float ref, float got) {
        float denom = std::max(1.0f, std::fabs(ref));
        out_max_rel = std::max(out_max_rel, std::fabs(ref - got) / denom);
    };

    // 4 rows of Q4_K + 4 rows of Q4_K (for 4-row & 2-row pair tests!)
    std::vector<uint8_t> q4a(4 * NB * 144), q4b(4 * NB * 144);
    for (size_t i = 0; i < q4a.size(); ++i) { seed = seed * 1664525u + 1013904223u; q4a[i] = (uint8_t)(seed >> 24); }
    for (size_t i = 0; i < q4b.size(); ++i) { seed = seed * 1664525u + 1013904223u; q4b[i] = (uint8_t)(seed >> 24); }
    for (int r = 0; r < 4; ++r) {
        for (int kb = 0; kb < NB; ++kb) {
            uint16_t d = moe_f32_to_f16(0.03125f), dm = moe_f32_to_f16(0.015625f);
            size_t off = ((size_t)r * NB + kb) * 144;
            std::memcpy(q4a.data() + off + 0, &d, 2); std::memcpy(q4a.data() + off + 2, &dm, 2);
            std::memcpy(q4b.data() + off + 0, &d, 2); std::memcpy(q4b.data() + off + 2, &dm, 2);
        }
    }
    float ref_q4[3], simd_q4[3];
    for (int t = 0; t < 3; ++t) ref_q4[t] = dot_q4k_row_scalar(q4a.data(), px[t]);
    cpu_dot_row_batch(out_isa, RDNA_TYPE_Q4_K, q4a.data(), xs, 3, simd_q4);
    for (int t = 0; t < 3; ++t) chk_rel(ref_q4[t], simd_q4[t]);

#if defined(__x86_64__) || defined(_M_X64)
    if (out_isa == CPU_ISA_AVX512_VNNI) {
        float avx2_q4[3];
        cpu_dot_row_batch(CPU_ISA_AVX2_FMA, RDNA_TYPE_Q4_K, q4a.data(), xs, 3, avx2_q4);
        for (int t = 0; t < 3; ++t) chk_rel(ref_q4[t], avx2_q4[t]);

        float o4[4];
        dot_q4k_4rows_1tok_avx512(q4a.data(), (size_t)NB * 144, px[0], o4);
        for (int r = 0; r < 4; ++r) chk_rel(dot_q4k_row_scalar(q4a.data() + (size_t)r * NB * 144, px[0]), o4[r]);

        float pg[2], pu[2];
        dot_q4k_pair_2rows_1tok_avx512(q4a.data(), q4b.data(), (size_t)NB * 144, px[0], pg, pu);
        for (int r = 0; r < 2; ++r) {
            chk_rel(dot_q4k_row_scalar(q4a.data() + (size_t)r * NB * 144, px[0]), pg[r]);
            chk_rel(dot_q4k_row_scalar(q4b.data() + (size_t)r * NB * 144, px[0]), pu[r]);
        }
    }
#endif

    // 4 rows of Q6_K
    std::vector<uint8_t> q6(4 * NB * 210);
    for (size_t i = 0; i < q6.size(); ++i) { seed = seed * 1664525u + 1013904223u; q6[i] = (uint8_t)(seed >> 24); }
    for (int r = 0; r < 4; ++r) {
        for (int kb = 0; kb < NB; ++kb) {
            uint16_t d = moe_f32_to_f16(0.025f);
            std::memcpy(q6.data() + ((size_t)r * NB + kb) * 210 + 208, &d, 2);
        }
    }
    float ref_q6[3], simd_q6[3];
    for (int t = 0; t < 3; ++t) ref_q6[t] = dot_q6k_row_scalar(q6.data(), px[t]);
    cpu_dot_row_batch(out_isa, RDNA_TYPE_Q6_K, q6.data(), xs, 3, simd_q6);
    for (int t = 0; t < 3; ++t) chk_rel(ref_q6[t], simd_q6[t]);

#if defined(__x86_64__) || defined(_M_X64)
    if (out_isa == CPU_ISA_AVX512_VNNI) {
        float avx2_q6[3];
        cpu_dot_row_batch(CPU_ISA_AVX2_FMA, RDNA_TYPE_Q6_K, q6.data(), xs, 3, avx2_q6);
        for (int t = 0; t < 3; ++t) chk_rel(ref_q6[t], avx2_q6[t]);

        float o6[4];
        dot_q6k_4rows_1tok_avx512(q6.data(), (size_t)NB * 210, px[0], o6);
        for (int r = 0; r < 4; ++r) chk_rel(dot_q6k_row_scalar(q6.data() + (size_t)r * NB * 210, px[0]), o6[r]);
    }
#endif

    return std::isfinite(out_max_rel) && out_max_rel < 1e-5f;
}

#else // defined(__HIP_DEVICE_COMPILE__) — lightweight host-type stubs for device pass

struct MoECpuLayerRef {
    int n_gpu_experts = 0, n_cpu_experts = 0;
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    size_t gate_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    const uint8_t * gate_base = nullptr, * up_base = nullptr, * down_base = nullptr;
};

class MoECpuEngine {
public:
    struct PromoTask { int il = 0, e_hot = 0, e_cold = 0, slot = 0; };
    CpuSimdIsa isa = CPU_ISA_SCALAR;
    int n_threads = 0;
    bool dynamic_cache = false;
    MoECpuMailbox * h_mb = nullptr, * d_mb = nullptr;
    int32_t * h_pp_idx[2] = {nullptr, nullptr};
    float * h_pp_w[2] = {nullptr, nullptr}, * h_pp_out[2] = {nullptr, nullptr}, * d_pp_out[2] = {nullptr, nullptr};
    Q8Blk128 * h_pp_q8[2] = {nullptr, nullptr}, * d_pp_q8[2] = {nullptr, nullptr};
    hipEvent_t ev_pp_ready[2] = {nullptr, nullptr}, ev_pp_consumed[2] = {nullptr, nullptr};
    bool pp_slot_busy[2] = {false, false};
    std::atomic<uint64_t> stat_dec_gpu_hits{0}, stat_dec_cpu_misses{0}, stat_pp_gpu_hits{0}, stat_pp_cpu_misses{0};
    uint64_t stat_promos_pp = 0, stat_promos_dec = 0;
    double stat_promo_ms = 0.0;
    bool dynamic_cache_active() const { return false; }
    bool has_pending_decode_promos() const { return false; }
    bool has_pending_prefill_promos() const { return false; }
    const int16_t * layer_slot_table(int) const { return nullptr; }
    void reset_stats() {}
    bool verify_bijection() const { return true; }
    bool init(const std::vector<MoECpuLayerRef> &, int, int, int, int, int, int = 0, bool = true) { return false; }
    bool check_and_reset_error() { return false; }
    void mark_prefill_error() {}
    void ensure_prefill_buffers(int) {}
    void wake() {}
    void wait_prefill_slot_free(int) {}
    void start_prefill_layer_async(int, int, int) {}
    bool wait_prefill_layer_async() { return true; }
    void mark_prefill_slot_consumed(int, hipStream_t) {}
    bool compute_prefill_layer(int, int, int = 0) { return true; }
    std::vector<PromoTask> plan_prefill_promotions(size_t = 0) { return {}; }
    std::vector<PromoTask> plan_decode_promotions(int = 8, size_t = 0) { return {}; }
    static bool verify_cache_policy_invariants() { return true; }
    void shutdown() {}
};

static inline bool verify_moe_cpu_simd_parity(CpuSimdIsa &, float &) { return true; }

#endif // !defined(__HIP_DEVICE_COMPILE__)
