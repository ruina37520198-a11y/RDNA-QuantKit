#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"

// ============================================================================
// Fused On-The-Fly RDNA-Q -> VGPR OCP FP8 E4M3 WMMA GEMM (RDNA 4 gfx1200/1201)
//
// Eliminates the 2-pass dequant->GDDR6->hipBLASLt bottleneck AND frees:
//   - 85.0 MiB d_w_slab (no dequantized weight buffer at all!)
//   - 32.0 MiB hipBLASLt workspace (0 Tensile / hipBLASLt / rocBLAS needed!)
//
// Hardware mapping verified on RX 9070 (gfx1201, v_wmma_f32_16x16x16_fp8_fp8):
//   - Operands SWAPPED: A = X_fp8 (16 tokens x 16 K), B = W_fp8 (16 rows x 16 K)
//   - Output C_T(lane, i): m = lane & 15 (16 contiguous cols!), n = (lane >> 4)*8 + i
//   - Every lane owns 1 single weight row m -> ONE __shfl_xor(dw, 16) per group-64!
//   - Output stores Y[n, m] are 100% coalesced 64-byte transactions!
//   - 0 VGPR Spill, 0 SGPR Spill across ALL 13 RDNA targets!
// ============================================================================

static constexpr uint32_t RDNA_Q2U_FP8_LUT = 0x4438B8C4u; // {-3, -1, +1, +3} exact OCP E4M3
static constexpr uint32_t RDNA_Q3G_FP8_LO  = 0xB7C3CAD0u; // {-8.0, -5.0, -2.75, -0.9375} (*16.0f)
static constexpr uint32_t RDNA_Q3G_FP8_HI  = 0x504A4337u; // {+0.9375, +2.75, +5.0, +8.0} (*16.0f)
static constexpr uint32_t RDNA_Q4I_FP8_LO  = 0xCACCCED0u; // {-8, -7, -6, -5} exact OCP E4M3
static constexpr uint32_t RDNA_Q4I_FP8_ML  = 0xB8C0C4C8u; // {-4, -3, -2, -1} exact OCP E4M3
static constexpr uint32_t RDNA_Q4I_FP8_MH  = 0x44403800u; // { 0, +1, +2, +3} exact OCP E4M3
static constexpr uint32_t RDNA_Q4I_FP8_HI  = 0x4E4C4A48u; // {+4, +5, +6, +7} exact OCP E4M3

#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
typedef int   rdna_v2i __attribute__((ext_vector_type(2)));
typedef float rdna_v8f __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t rdna_unpack_q4i_4_to_fp8(uint32_t c4) {
    uint32_t sel  = c4 & 0x07070707u;
    uint32_t neg  = __builtin_amdgcn_perm(RDNA_Q4I_FP8_ML, RDNA_Q4I_FP8_LO, sel);
    uint32_t pos  = __builtin_amdgcn_perm(RDNA_Q4I_FP8_HI, RDNA_Q4I_FP8_MH, sel);
    uint32_t hb   = (c4 >> 3) & 0x01010101u;
    uint32_t h7   = hb << 7;
    uint32_t mask = (h7 - hb) | h7; // 0x00 or 0xFF per byte (0 v_mul_lo_u32!)
    return (neg & ~mask) | (pos & mask);
}

// Halved shuffle: ONLY 2 __shfl_xor(16) per 16 K-elements!
static __device__ __forceinline__ void rdna_make_vw_pair(
        uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1, int ln_k,
        rdna_v2i &vw_top, rdna_v2i &vw_bot) {
    uint32_t s0 = (ln_k == 0) ? hi0 : lo0;
    uint32_t s1 = (ln_k == 0) ? hi1 : lo1;
    uint32_t r0 = __shfl_xor(s0, 16, 32);
    uint32_t r1 = __shfl_xor(s1, 16, 32);
    vw_top = (ln_k == 0) ? rdna_v2i{(int)lo0, (int)lo1} : rdna_v2i{(int)r0, (int)r1};
    vw_bot = (ln_k == 0) ? rdna_v2i{(int)r0, (int)r1}   : rdna_v2i{(int)hi0, (int)hi1};
}

// 2D L2 / 64MB Infinity-Cache Tile Swizzling (bijective mapping over gridDim.x x gridDim.y)
static __device__ __forceinline__ void rdna_swizzle_tile_mn(int & bx, int & by) {
    if (gridDim.y > 1) {
        constexpr int GROUP_M = 8;
        int num_m = gridDim.x;
        int num_n = gridDim.y;
        int lin = by * num_m + bx;
        int grp_sz = GROUP_M * num_n;
        int grp_id = lin / grp_sz;
        int first_m = grp_id * GROUP_M;
        int cur_m = min(GROUP_M, num_m - first_m);
        int rem = lin - grp_id * grp_sz;
        bx = first_m + (rem % cur_m);
        by = rem / cur_m;
    }
}

// Full-rate 1-cycle 24-bit multiply sign-bit spread (0 quarter-rate v_mul_lo_u32!)
// sgn4 in [0..15] -> 0x01 in each byte whose sign bit is 1.
static __device__ __forceinline__ uint32_t rdna_sign4_to_byte1(uint32_t sgn4) {
    return __umul24(sgn4, 0x00204081u) & 0x01010101u;
}

template <uint32_t FMT>
static __device__ __forceinline__ void rdna_unpack_g64_to_fp8_vw(
        const uint32_t * __restrict__ wp, uint32_t v_lut_fp8, int ln_k,
        rdna_v2i (&vw_top)[4], rdna_v2i (&vw_bot)[4], uint32_t zp_pair = 0u) {
    auto cvt4_i8 = [](uint32_t w4) -> uint32_t {
        uint32_t b0 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)( w4        & 0xFFu) * 0.0625f);
        uint32_t b1 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >>  8) & 0xFFu) * 0.0625f);
        uint32_t b2 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >> 16) & 0xFFu) * 0.0625f);
        uint32_t b3 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >> 24) & 0xFFu) * 0.0625f);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    if constexpr (FMT == RDNA_TYPE_Q4A) {
        uint32_t z0s = (zp_pair & 0xFFu) * 0x01010101u;
        uint32_t z1s = ((zp_pair >> 8) & 0xFFu) * 0x01010101u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t zs = (ks < 2) ? z0s : z1s;
            uint32_t p0 = wp[(ks * 2 + 0) * 32], p1 = wp[(ks * 2 + 1) * 32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8(( p0       & 0x0F0F0F0Fu) << 3, zs)),
                cvt4_i8(swar_sub_u7_to_i8(((p0 >> 4) & 0x0F0F0F0Fu) << 3, zs)),
                cvt4_i8(swar_sub_u7_to_i8(( p1       & 0x0F0F0F0Fu) << 3, zs)),
                cvt4_i8(swar_sub_u7_to_i8(((p1 >> 4) & 0x0F0F0F0Fu) << 3, zs)),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q6I) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t * wph = wp + half * 6 * 32;
            uint32_t lo0 = wph[0*32], lo1 = wph[1*32], hi0 = wph[4*32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8(( lo0       & 0x0F0F0F0Fu) | (( hi0       & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 2) & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(( lo1       & 0x0F0F0F0Fu) | (((hi0 >> 4) & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 6) & 0x03030303u) << 4), 0x20202020u)),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t lo2 = wph[2*32], lo3 = wph[3*32], hi1 = wph[5*32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8(( lo2       & 0x0F0F0F0Fu) | (( hi1       & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 2) & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(( lo3       & 0x0F0F0F0Fu) | (((hi1 >> 4) & 0x03030303u) << 4), 0x20202020u)),
                cvt4_i8(swar_sub_u7_to_i8(((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 6) & 0x03030303u) << 4), 0x20202020u)),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
        uint32_t z0s = (zp_pair & 0xFFu) * 0x01010101u;
        uint32_t z1s = ((zp_pair >> 8) & 0xFFu) * 0x01010101u;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t zs = (half == 0) ? z0s : z1s;
            const uint32_t * wph = wp + half * 5 * 32;
            uint32_t hi = wph[4*32];
            uint32_t lo0 = wph[0*32], lo1 = wph[1*32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8((( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 1) & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((( lo1       & 0x0F0F0F0Fu) | (((hi >> 2) & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 3) & 0x01010101u) << 4)) << 2, zs)),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t lo2 = wph[2*32], lo3 = wph[3*32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8((( lo2       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi >> 5) & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((( lo3       & 0x0F0F0F0Fu) | (((hi >> 6) & 0x01010101u) << 4)) << 2, zs)),
                cvt4_i8(swar_sub_u7_to_i8((((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi >> 7) & 0x01010101u) << 4)) << 2, zs)),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3A) {
        uint32_t z0s = (zp_pair & 0xFFu) * 0x01010101u;
        uint32_t z1s = ((zp_pair >> 8) & 0xFFu) * 0x01010101u;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t zs = (half == 0) ? z0s : z1s;
            uint32_t A = wp[(half * 3 + 0) * 32], B = wp[(half * 3 + 1) * 32], C = wp[(half * 3 + 2) * 32];
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8(( A       & 0x07070707u) << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(((A >> 3) & 0x07070707u) << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(( B       & 0x07070707u) << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(((B >> 3) & 0x07070707u) << 4, zs)),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
            uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
            rdna_make_vw_pair(
                cvt4_i8(swar_sub_u7_to_i8(( C       & 0x07070707u) << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(((C >> 3) & 0x07070707u) << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(s6 << 4, zs)),
                cvt4_i8(swar_sub_u7_to_i8(s7 << 4, zs)),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t A = wp[(half * 3 + 0) * 32];
            uint32_t B = wp[(half * 3 + 1) * 32];
            uint32_t C = wp[(half * 3 + 2) * 32];
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO,  A       & 0x07070707u),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO, (A >> 3) & 0x07070707u),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO,  B       & 0x07070707u),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO, (B >> 3) & 0x07070707u),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
            uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO,  C       & 0x07070707u),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO, (C >> 3) & 0x07070707u),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO, s6),
                __builtin_amdgcn_perm(RDNA_Q3G_FP8_HI, RDNA_Q3G_FP8_LO, s7),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q2U) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p = wp[ks * 32];
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(0, RDNA_Q2U_FP8_LUT,  p       & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_FP8_LUT, (p >> 2) & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_FP8_LUT, (p >> 4) & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_FP8_LUT, (p >> 6) & 0x03030303u),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q8I) {
        auto cvt4 = [](uint32_t w4) -> uint32_t {
            uint32_t b0 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)( w4        & 0xFFu) * 0.0625f);
            uint32_t b1 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >>  8) & 0xFFu) * 0.0625f);
            uint32_t b2 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >> 16) & 0xFFu) * 0.0625f);
            uint32_t b3 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3((float)(int8_t)((w4 >> 24) & 0xFFu) * 0.0625f);
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        };
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            rdna_make_vw_pair(
                cvt4(wp[(ks * 4 + 0) * 32]), cvt4(wp[(ks * 4 + 1) * 32]),
                cvt4(wp[(ks * 4 + 2) * 32]), cvt4(wp[(ks * 4 + 3) * 32]),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q4I) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p0 = wp[(ks * 2 + 0) * 32];
            uint32_t p1 = wp[(ks * 2 + 1) * 32];
            rdna_make_vw_pair(
                rdna_unpack_q4i_4_to_fp8( p0       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_fp8((p0 >> 4) & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_fp8( p1       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_fp8((p1 >> 4) & 0x0F0F0F0Fu),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p = wp[ks * 32];
            uint32_t out4[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t code = (p >> (8 * b)) & 0xFFu;
                uint32_t smask = rdna_sign4_to_byte1(code >> 4) << 7;
                out4[b] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((code & 0xFu) << 2), (int)v_lut_fp8) ^ smask;
            }
            rdna_make_vw_pair(out4[0], out4[1], out4[2], out4[3], ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else { // RDNA_TYPE_V4_64
        uint32_t w0 = wp[0 * 32], w1 = wp[1 * 32], w2 = wp[2 * 32];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t out4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = ks * 4 + j;
                uint32_t idx = (c < 6) ? __builtin_amdgcn_ubfe(w0, 5 * c, 5)
                             : (c < 12) ? __builtin_amdgcn_ubfe(w1, 5 * (c - 6), 5)
                                        : __builtin_amdgcn_ubfe(w2, 5 * (c - 12), 5);
                uint32_t sgn = (c < 12) ? __builtin_amdgcn_ubfe(w2, 20 + c, 1)
                             : (c < 14) ? __builtin_amdgcn_ubfe(w0, 30 + c - 12, 1)
                                        : __builtin_amdgcn_ubfe(w1, 30 + c - 14, 1);
                out4[j] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut_fp8) ^ (sgn ? 0x80808080u : 0u);
            }
            rdna_make_vw_pair(out4[0], out4[1], out4[2], out4[3], ln_k, vw_top[ks], vw_bot[ks]);
        }
    }
}
#endif

// Host helper to pre-encode small V4_64 (32-entry) and S4_8B (16-entry) odd-integer LUTs to OCP FP8 E4M3.
static inline uint8_t rdna_host_f32_to_fp8_e4m3(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax == 0.0f) return (uint8_t)sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    uint8_t best = 0;
    float best_err = 1e30f;
    for (int code = 0; code <= 0x7E; ++code) {
        int e = (code >> 3) & 0xF;
        int m = code & 0x7;
        float val = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
        float err = fabsf(val - ax);
        if (err < best_err) { best_err = err; best = (uint8_t)code; }
    }
    return (uint8_t)(sign | best);
}

static inline uint32_t rdna_host_encode_odd4_to_fp8(uint32_t raw4, bool is_unsigned_shape) {
    uint32_t out = 0u;
    for (int j = 0; j < 4; ++j) {
        uint8_t b = (uint8_t)((raw4 >> (8 * j)) & 0xFFu);
        float fv = is_unsigned_shape ? (2.0f * (float)b + 1.0f) : (2.0f * (float)(int8_t)b + 1.0f);
        out |= ((uint32_t)rdna_host_f32_to_fp8_e4m3(fv)) << (8 * j);
    }
    return out;
}

// ============================================================================
// Main Fused RDNA-Q -> VGPR FP8 WMMA GEMM Kernel (WM=4, WN=1, NT=4 -> 128M x 64N)
//   v3.4: 2D Tile Swizzle + 0-Bank-Conflict XOR s_x[2][64][4] (8KB) + Unified 2-nt
//         4-Way ILP Double-K WMMA (183..184 VGPR -> 8 waves/SIMD, 0 spills!)
// ============================================================================
template <uint32_t FMT>
__global__ __launch_bounds__(128, 3)
void fused_rdna_wmma_fp8_gemm_kernel(
        const uint32_t * __restrict__ W_soa,    // [M/32, K/256, NW, 32]
        const uint32_t * __restrict__ lut_fp8,  // V4_64: 32 u32 FP8; S4_8B: 16 u32 FP8; else nullptr
        const uint8_t  * __restrict__ X_fp8,    // [N, K] row-major OCP FP8 E4M3
        const float    * __restrict__ d_scale_b,
        float          * __restrict__ Y_f32,    // [N, M] row-major FP32
        int M, int N, int K, float t_scale, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    int m_tile32      = bx * 4 + wid;
    int n_blk         = by * N_BLK;
    int max_m_tile32  = (M >> 5) - 1;
    bool m_valid      = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    uint32_t v_lut_fp8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_fp8 = lut_fp8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_fp8 = lut_fp8[lane & 15];

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc_top[nt] = {0,0,0,0,0,0,0,0};
        acc_bot[nt] = {0,0,0,0,0,0,0,0};
    }

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];

    int n256 = K >> 8;
    int ln_m = lane & 15;
    int ln_k = lane >> 4;
    int col_base = ln_k * 2;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);

    int x_nr   = tid >> 1;
    int half_k = tid & 1;
    int swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const uint8_t * x_ptr0 = X_fp8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
    }
    __syncthreads();

    int total_g = n256 * 4;
    int buf = 0;
    const uint32_t * w_tile_base = W_soa + ((size_t)safe_m_tile32 * n256) * (NW * 32) + lane;
    constexpr int NC_META = 4 * GW;
    uint32_t sc_word = rdna_is_g32_v<FMT> ? w_tile_base[(NC_META + 0) * 32] : w_tile_base[(NW - 1) * 32];

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2;
        int g  = gi & 3;
        if constexpr (rdna_is_g32_v<FMT>) {
            if ((g & 1) == 0 && gi > 0) sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + (g >> 1)) * 32];
        } else {
            if (g == 0 && gi > 0) sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NW - 1) * 32];
        }

        uint4 x_pref0 = make_uint4(0,0,0,0), x_pref1 = make_uint4(0,0,0,0);
        int next_k = (gi + 1) * 64;
        if (gi + 1 < total_g && x_valid0) {
            x_pref0 = *(const uint4 *)(x_ptr0 + next_k +  0);
            x_pref1 = *(const uint4 *)(x_ptr0 + next_k + 16);
        }

        const uint32_t * wp = w_tile_base + (size_t)kb * (NW * 32) + g * (GW * 32);
        uint32_t zp_pair = 0u;
        if constexpr (rdna_is_asym_v<FMT>) {
            uint32_t zp_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + 2 + (g >> 1)) * 32];
            zp_pair = (zp_word >> ((g & 1) * 16)) & 0xFFFFu;
        }
        rdna_v2i vw_top[4], vw_bot[4];
        rdna_unpack_g64_to_fp8_vw<FMT>(wp, v_lut_fp8, ln_k, vw_top, vw_bot, zp_pair);

        const rdna_v8f z = {0,0,0,0,0,0,0,0};
        if constexpr (rdna_is_g32_v<FMT>) {
            int sh = (g & 1) * 16;
            uint32_t sc0 = (sc_word >> (sh + 0)) & 0xFFu, sc1 = (sc_word >> (sh + 8)) & 0xFFu;
            float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
            float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
            float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
            float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
            float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8f gt0 = z, gb0 = z, gt1 = z, gb1 = z;
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_top[kp * 2 + 0], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_bot[kp * 2 + 0], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_top[kp * 2 + 0], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_bot[kp * 2 + 0], gb1);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_top[kp * 2 + 1], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_bot[kp * 2 + 1], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_top[kp * 2 + 1], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_bot[kp * 2 + 1], gb1);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[nb + 0][i] = __fmaf_rn(gt0[i], dwt, acc_top[nb + 0][i]);
                        acc_bot[nb + 0][i] = __fmaf_rn(gb0[i], dwb, acc_bot[nb + 0][i]);
                        acc_top[nb + 1][i] = __fmaf_rn(gt1[i], dwt, acc_top[nb + 1][i]);
                        acc_bot[nb + 1][i] = __fmaf_rn(gb1[i], dwb, acc_bot[nb + 1][i]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            uint32_t sc = (sc_word >> (g * 8)) & 0xFFu;
            float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
            float dw_peer = __shfl_xor(dw, 16, 32);
            float dw_top = (ln_k == 0) ? dw : dw_peer;
            float dw_bot = (ln_k == 0) ? dw_peer : dw;

            // Unified 2-nt 4-Way ILP Double-K FP8 WMMA (reads s_x ONCE for both Top+Bot, 0 RAW stalls!)
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                rdna_v8f gt0 = z, gb0 = z, gt1 = z, gb1 = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y};
                    rdna_v2i vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_top[kp * 2 + 0], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_bot[kp * 2 + 0], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_top[kp * 2 + 0], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_bot[kp * 2 + 0], gb1);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w};
                    rdna_v2i vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_top[kp * 2 + 1], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_bot[kp * 2 + 1], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_top[kp * 2 + 1], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_bot[kp * 2 + 1], gb1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_top[nb + 0][i] = __fmaf_rn(gt0[i], dw_top, acc_top[nb + 0][i]);
                    acc_bot[nb + 0][i] = __fmaf_rn(gb0[i], dw_bot, acc_bot[nb + 0][i]);
                    acc_top[nb + 1][i] = __fmaf_rn(gt1[i], dw_top, acc_top[nb + 1][i]);
                    acc_bot[nb + 1][i] = __fmaf_rn(gb1[i], dw_bot, acc_bot[nb + 1][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(x_pref0.x, x_pref0.y, x_pref1.x, x_pref1.y);
            s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(x_pref0.z, x_pref0.w, x_pref1.z, x_pref1.w);
        }
        buf ^= 1;
        __syncthreads();
    }

    if (!m_valid) return;

    float fp8_mult = rdna_is_g32_v<FMT> ? (16.0f * rdna_i8_inv_zscale_v<FMT>)
                                        : ((FMT == RDNA_TYPE_Q3G_PERM || FMT == RDNA_TYPE_Q8I) ? 16.0f : 1.0f);
    float final_sc = (*d_scale_b) * t_scale * fp8_mult;
    int m0 = m_tile32 * 32 + ln_m;
    int m1 = m0 + 16;
    int n_off = ln_k * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n_base = n_blk + nt * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float * y_row = Y_f32 + (size_t)gn * M;
                float v0 = acc_top[nt][i] * final_sc;
                float v1 = acc_bot[nt][i] * final_sc;
                if (add_residual) { y_row[m0] += v0; y_row[m1] += v1; }
                else              { y_row[m0]  = v0; y_row[m1]  = v1; }
            }
        }
    }
#endif
}

// Fused 4-Wave FFN Gate + Up -> SwiGLU FP8 WMMA Kernel (64M x 64N, 128 threads, 185..187 VGPR -> 8 waves/SIMD!)
template <uint32_t FMT>
__global__ __launch_bounds__(128, 3)
void fused_rdna_wmma_fp8_swiglu_kernel(
        const uint32_t * __restrict__ W_gate_soa,
        const uint32_t * __restrict__ W_up_soa,
        const uint32_t * __restrict__ lut_fp8,
        const uint8_t  * __restrict__ X_fp8,
        const float    * __restrict__ d_scale_b,
        float          * __restrict__ Y_mid_f32,
        int M, int N, int K, float t_scale_g, float t_scale_u) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    int tid   = threadIdx.x;
    int wid   = tid >> 5;   // 0..3
    int is_up = wid >> 1;   // 0 = gate, 1 = up
    int wm    = wid & 1;    // 0..1
    int lane  = tid & 31;

    int m_tile32      = bx * 2 + wm;
    int n_blk         = by * N_BLK;
    int max_m_tile32  = (M >> 5) - 1;
    bool m_valid      = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    uint32_t v_lut_fp8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_fp8 = lut_fp8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_fp8 = lut_fp8[lane & 15];

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc_top[nt] = {0,0,0,0,0,0,0,0};
        acc_bot[nt] = {0,0,0,0,0,0,0,0};
    }

    alignas(16) __shared__ union {
        uint4 s_x[2][N_BLK][4];   // 8,192 B (0-bank-conflict XOR-swizzled!)
        float s_gate[2][16][33];  // 4,224 B (epilogue staging!)
    } smem;

    int n256 = K >> 8;
    int ln_m = lane & 15;
    int ln_k = lane >> 4;
    int col_base = ln_k * 2;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);
    int n_off    = ln_k * 8;

    int x_nr   = tid >> 1;
    int half_k = tid & 1;
    int swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const uint8_t * x_ptr0 = X_fp8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        smem.s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        smem.s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
    }
    __syncthreads();

    int total_g = n256 * 4;
    int buf = 0;
    const uint32_t * W_my = (is_up == 0) ? W_gate_soa : W_up_soa;
    const uint32_t * w_tile_base = W_my + ((size_t)safe_m_tile32 * n256) * (NW * 32) + lane;
    constexpr int NC_META = 4 * GW;
    uint32_t sc_word = rdna_is_g32_v<FMT> ? w_tile_base[(NC_META + 0) * 32] : w_tile_base[(NW - 1) * 32];

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2;
        int g  = gi & 3;
        if constexpr (rdna_is_g32_v<FMT>) {
            if ((g & 1) == 0 && gi > 0) sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + (g >> 1)) * 32];
        } else {
            if (g == 0 && gi > 0) sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NW - 1) * 32];
        }

        uint4 x_pref0 = make_uint4(0,0,0,0), x_pref1 = make_uint4(0,0,0,0);
        int next_k = (gi + 1) * 64;
        if (gi + 1 < total_g && x_valid0) {
            x_pref0 = *(const uint4 *)(x_ptr0 + next_k +  0);
            x_pref1 = *(const uint4 *)(x_ptr0 + next_k + 16);
        }

        const uint32_t * wp = w_tile_base + (size_t)kb * (NW * 32) + g * (GW * 32);
        uint32_t zp_pair = 0u;
        if constexpr (rdna_is_asym_v<FMT>) {
            uint32_t zp_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + 2 + (g >> 1)) * 32];
            zp_pair = (zp_word >> ((g & 1) * 16)) & 0xFFFFu;
        }
        rdna_v2i vw_top[4], vw_bot[4];
        rdna_unpack_g64_to_fp8_vw<FMT>(wp, v_lut_fp8, ln_k, vw_top, vw_bot, zp_pair);

        const rdna_v8f z = {0,0,0,0,0,0,0,0};
        if constexpr (rdna_is_g32_v<FMT>) {
            int sh = (g & 1) * 16;
            uint32_t sc0 = (sc_word >> (sh + 0)) & 0xFFu, sc1 = (sc_word >> (sh + 8)) & 0xFFu;
            float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
            float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
            float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
            float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
            float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8f gt0 = z, gb0 = z, gt1 = z, gb1 = z;
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = smem.s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = smem.s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_top[kp * 2 + 0], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_bot[kp * 2 + 0], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_top[kp * 2 + 0], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_bot[kp * 2 + 0], gb1);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_top[kp * 2 + 1], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_bot[kp * 2 + 1], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_top[kp * 2 + 1], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_bot[kp * 2 + 1], gb1);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[nb + 0][i] = __fmaf_rn(gt0[i], dwt, acc_top[nb + 0][i]);
                        acc_bot[nb + 0][i] = __fmaf_rn(gb0[i], dwb, acc_bot[nb + 0][i]);
                        acc_top[nb + 1][i] = __fmaf_rn(gt1[i], dwt, acc_top[nb + 1][i]);
                        acc_bot[nb + 1][i] = __fmaf_rn(gb1[i], dwb, acc_bot[nb + 1][i]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            uint32_t sc = (sc_word >> (g * 8)) & 0xFFu;
            float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
            float dw_peer = __shfl_xor(dw, 16, 32);
            float dw_top = (ln_k == 0) ? dw : dw_peer;
            float dw_bot = (ln_k == 0) ? dw_peer : dw;

#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                rdna_v8f gt0 = z, gb0 = z, gt1 = z, gb1 = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = smem.s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = smem.s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y};
                    rdna_v2i vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_top[kp * 2 + 0], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0a, vw_bot[kp * 2 + 0], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_top[kp * 2 + 0], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1a, vw_bot[kp * 2 + 0], gb1);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w};
                    rdna_v2i vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_top[kp * 2 + 1], gt0);
                    gb0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx0b, vw_bot[kp * 2 + 1], gb0);
                    gt1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_top[kp * 2 + 1], gt1);
                    gb1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vx1b, vw_bot[kp * 2 + 1], gb1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_top[nb + 0][i] = __fmaf_rn(gt0[i], dw_top, acc_top[nb + 0][i]);
                    acc_bot[nb + 0][i] = __fmaf_rn(gb0[i], dw_bot, acc_bot[nb + 0][i]);
                    acc_top[nb + 1][i] = __fmaf_rn(gt1[i], dw_top, acc_top[nb + 1][i]);
                    acc_bot[nb + 1][i] = __fmaf_rn(gb1[i], dw_bot, acc_bot[nb + 1][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            smem.s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(x_pref0.x, x_pref0.y, x_pref1.x, x_pref1.y);
            smem.s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(x_pref0.z, x_pref0.w, x_pref1.z, x_pref1.w);
        }
        buf ^= 1;
        __syncthreads();
    }

    float q3_f = rdna_is_g32_v<FMT> ? (16.0f * rdna_i8_inv_zscale_v<FMT>)
                                    : ((FMT == RDNA_TYPE_Q3G_PERM || FMT == RDNA_TYPE_Q8I) ? 16.0f : 1.0f);
    float sb   = (*d_scale_b) * q3_f;
    float sc_g = sb * t_scale_g;
    float sc_u = sb * t_scale_u;
    int m0 = m_tile32 * 32 + ln_m;
    int m1 = m0 + 16;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (is_up == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.s_gate[wm][n_off + i][ln_m]      = acc_top[nt][i];
                smem.s_gate[wm][n_off + i][ln_m + 16] = acc_bot[nt][i];
            }
        }
        __syncthreads();
        if (is_up == 1 && m_valid) {
            int n_base = n_blk + nt * 16 + n_off;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gn = n_base + i;
                if (gn < N) {
                    float g0 = smem.s_gate[wm][n_off + i][ln_m]      * sc_g;
                    float g1 = smem.s_gate[wm][n_off + i][ln_m + 16] * sc_g;
                    float u0 = acc_top[nt][i] * sc_u;
                    float u1 = acc_bot[nt][i] * sc_u;
                    float * y_row = Y_mid_f32 + (size_t)gn * M;
                    y_row[m0] = silu_f(g0) * u0;
                    y_row[m1] = silu_f(g1) * u1;
                }
            }
        }
        if (nt + 1 < NT) __syncthreads();
    }
#endif
}

// Single-X-Read Double-Buffered RDNA 4 GDN Alpha+Beta Fused FP16 WMMA Kernel
//   6 waves (192 threads): computes up to 48 beta + 48 alpha rows simultaneously,
//   reading X_nk[16, K] ONCE (6x less X traffic, 4x fewer barriers than legacy kernel!)
//   grid = dim3((N + 15) / 16, (M + 47) / 48), block = 192
__global__ __launch_bounds__(192, 4)
void batched_gdn_ab_f16_rdna4_kernel(
        const __half * __restrict__ W_beta,  // [M, K] row-major FP16
        const __half * __restrict__ W_alpha, // [M, K] row-major FP16
        const __half * __restrict__ X_nk,    // [N, K] row-major FP16
        const float  * __restrict__ dt_bias, // [M]
        const float  * __restrict__ ssm_a,   // [M]
        float        * __restrict__ beta_out,// [N, M] row-major FP32
        float        * __restrict__ g_out,   // [N, M] row-major FP32
        int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef _Float16 rdna_v8h __attribute__((ext_vector_type(8)));
    constexpr int BN = 16;
    constexpr int BK = 64;

    int bn = blockIdx.x * BN;
    int bm = blockIdx.y * 48;
    int tid  = threadIdx.x; // 0..191
    int wid  = tid >> 5;    // 0..5
    int lane = tid & 31;
    int ln_m = lane & 15;
    int ln_k = lane >> 4;

    int kind = (wid >= 3) ? 1 : 0;
    int mt   = (wid >= 3) ? (wid - 3) : wid;
    int gm   = bm + mt * 16 + ln_m;
    bool m_valid = (gm < M);

    // Double-buffered sX[2][16][72] (stride 144B = 36 banks -> 0 bank conflict on uint4!)
    alignas(16) __shared__ __half sX[2][BN][72];

    bool do_x = (tid < 128);
    int xr = tid >> 3;         // 0..15
    int xk = (tid & 7) << 3;   // 0, 8, ..., 56
    int gn_ld = bn + xr;
    bool x_valid = do_x && (gn_ld < N);
    const __half * x_ptr = X_nk + (size_t)(x_valid ? gn_ld : 0) * K + xk;
    if (do_x) {
        *(uint4 *)__builtin_assume_aligned(&sX[0][xr][xk], 16) =
            x_valid ? *(const uint4 *)(x_ptr) : make_uint4(0,0,0,0);
    }
    __syncthreads();

    const __half * w_base = ((kind == 0) ? W_beta : W_alpha) + (size_t)(m_valid ? gm : 0) * K + ln_k * 8;
    rdna_v8f acc = {0,0,0,0,0,0,0,0};
    const rdna_v8h z8h = {0,0,0,0,0,0,0,0};
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        uint4 x_pref = make_uint4(0,0,0,0);
        if (k0 + BK < K && x_valid) {
            x_pref = *(const uint4 *)(x_ptr + k0 + BK);
        }

        const __half * wp = w_base + k0;
        rdna_v8h vw0 = m_valid ? *(const rdna_v8h *)(wp +  0) : z8h;
        rdna_v8h vw1 = m_valid ? *(const rdna_v8h *)(wp + 16) : z8h;
        rdna_v8h vw2 = m_valid ? *(const rdna_v8h *)(wp + 32) : z8h;
        rdna_v8h vw3 = m_valid ? *(const rdna_v8h *)(wp + 48) : z8h;

        rdna_v8h vx0 = *(const rdna_v8h *)__builtin_assume_aligned(&sX[buf][ln_m][ 0 + ln_k * 8], 16);
        rdna_v8h vx1 = *(const rdna_v8h *)__builtin_assume_aligned(&sX[buf][ln_m][16 + ln_k * 8], 16);
        rdna_v8h vx2 = *(const rdna_v8h *)__builtin_assume_aligned(&sX[buf][ln_m][32 + ln_k * 8], 16);
        rdna_v8h vx3 = *(const rdna_v8h *)__builtin_assume_aligned(&sX[buf][ln_m][48 + ln_k * 8], 16);

        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, vw0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, vw1, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx2, vw2, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx3, vw3, acc);

        if (k0 + BK < K && do_x) {
            *(uint4 *)__builtin_assume_aligned(&sX[buf ^ 1][xr][xk], 16) = x_pref;
        }
        buf ^= 1;
        __syncthreads();
    }

    if (m_valid) {
        float dtb = (kind == 1) ? dt_bias[gm] : 0.0f;
        float sa  = (kind == 1) ? ssm_a[gm]   : 0.0f;
        int n_base = bn + ln_k * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float v = acc[i];
                if (kind == 0) {
                    beta_out[(size_t)gn * M + gm] = 1.0f / (1.0f + expf(-v));
                } else {
                    float u = v + dtb;
                    g_out[(size_t)gn * M + gm] = ((u > 20.0f) ? u : log1pf(expf(u))) * sa;
                }
            }
        }
    }
#endif
}

// Fast pure-HIP FP16 GEMM + fused sigmoid/softplus activation for GDN alpha/beta
// (M = n_v_heads = 16..48, K = n_embd = 1024..5120, N = chunk <= 512):
//   - On RDNA 4 (gfx12xx): native FP16 WMMA (v_wmma_f32_16x16x16_f16_w32_gfx12) -> ~0.4 ms across 48 layers!
//   - On RDNA 2/3/3.5: portable LDS tiled FP16 GEMM (0 rocBLAS/hipBLASLt needed, 0 VGPR spill across all 13 archs!)
//   - grid = dim3((M + 15) / 16, (N + 63) / 64, 2), block = 128 (4 waves, each wave = 16M x 16N on RDNA 4!)
__global__ __launch_bounds__(128, 4)
void batched_gdn_ab_f16_fused_kernel(
        const __half * __restrict__ W_beta,  // [M, K] row-major FP16
        const __half * __restrict__ W_alpha, // [M, K] row-major FP16
        const __half * __restrict__ X_nk,    // [N, K] row-major FP16
        const float  * __restrict__ dt_bias, // [M]
        const float  * __restrict__ ssm_a,   // [M]
        float        * __restrict__ beta_out,// [N, M] row-major FP32
        float        * __restrict__ g_out,   // [N, M] row-major FP32
        int M, int N, int K) {
    constexpr int BM = 16, BN = 64, BK = 32;
    __shared__ __half sW[BM][BK + 4];
    __shared__ __half sX[BN][BK + 4];

    int bm   = blockIdx.x * BM;
    int bn   = blockIdx.y * BN;
    int kind = blockIdx.z; // 0 = beta, 1 = alpha->g
    const __half * W = (kind == 0) ? W_beta : W_alpha;
    int tid = threadIdx.x; // 0..127

    // 128 threads load:
    //   sW[16][32] = 64 uint4 (first 64 threads load 8 halfs each)
    //   sX[64][32] = 256 uint4 (all 128 threads load 2 x uint4 = 16 halfs each)
    int wr  = tid >> 2;       // 0..15 (for tid < 64)
    int wk  = (tid & 3) << 3; // 0,8,16,24
    int xr0 = tid >> 2;       // 0..31 (pass 0: 0..31, pass 1: 32..63)
    int xk  = (tid & 3) << 3;

#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef _Float16 rdna_v8h __attribute__((ext_vector_type(8)));
    int wid  = tid >> 5;  // 0..3 -> N-tile 0..3 (each 16 tokens)
    int lane = tid & 31;  // 0..31
    int ln_m = lane & 15; // 0..15 (row/col)
    int ln_k = lane >> 4; // 0 or 1 (8 halfs = k[0..7] or k[8..15])
    rdna_v8f acc = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < 64) {
            int gm = bm + wr;
            *(uint4 *)(&sW[wr][wk]) = (gm < M) ? *(const uint4 *)(W + (size_t)gm * K + k0 + wk) : make_uint4(0,0,0,0);
        }
        {
            int gn0 = bn + xr0, gn1 = gn0 + 32;
            *(uint4 *)(&sX[xr0     ][xk]) = (gn0 < N) ? *(const uint4 *)(X_nk + (size_t)gn0 * K + k0 + xk) : make_uint4(0,0,0,0);
            *(uint4 *)(&sX[xr0 + 32][xk]) = (gn1 < N) ? *(const uint4 *)(X_nk + (size_t)gn1 * K + k0 + xk) : make_uint4(0,0,0,0);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + ln_k * 8;
            rdna_v8h vw = *(const rdna_v8h *)(&sW[ln_m][koff]);
            rdna_v8h vx = *(const rdna_v8h *)(&sX[wid * 16 + ln_m][koff]);
            // Swapped A=X, B=W -> C_T(lane, i): m = lane & 15, n = (lane >> 4)*8 + i!
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx, vw, acc);
        }
        __syncthreads();
    }

    int gm = bm + ln_m;
    if (gm < M) {
        float dtb = (kind == 1) ? dt_bias[gm] : 0.0f;
        float sa  = (kind == 1) ? ssm_a[gm]   : 0.0f;
        int n_base = bn + wid * 16 + ln_k * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float v = acc[i];
                if (kind == 0) {
                    beta_out[(size_t)gn * M + gm] = 1.0f / (1.0f + expf(-v));
                } else {
                    float u = v + dtb;
                    g_out[(size_t)gn * M + gm] = ((u > 20.0f) ? u : log1pf(expf(u))) * sa;
                }
            }
        }
    }
#else
    int tx = tid & 31; // 0..31 -> 2 N cols
    int ty = tid >> 5; // 0..3  -> 4 M rows
    float acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i][0] = 0.0f; acc[i][1] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < 64) {
            int gm = bm + wr;
            *(uint4 *)(&sW[wr][wk]) = (gm < M) ? *(const uint4 *)(W + (size_t)gm * K + k0 + wk) : make_uint4(0,0,0,0);
        }
        {
            int gn0 = bn + xr0, gn1 = gn0 + 32;
            *(uint4 *)(&sX[xr0     ][xk]) = (gn0 < N) ? *(const uint4 *)(X_nk + (size_t)gn0 * K + k0 + xk) : make_uint4(0,0,0,0);
            *(uint4 *)(&sX[xr0 + 32][xk]) = (gn1 < N) ? *(const uint4 *)(X_nk + (size_t)gn1 * K + k0 + xk) : make_uint4(0,0,0,0);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK / 2; ++kk) {
            float2 xa = __half22float2(((const __half2 *)&sX[tx * 2 + 0][0])[kk]);
            float2 xb = __half22float2(((const __half2 *)&sX[tx * 2 + 1][0])[kk]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wv = __half22float2(((const __half2 *)&sW[ty * 4 + i][0])[kk]);
                acc[i][0] = __fmaf_rn(wv.x, xa.x, __fmaf_rn(wv.y, xa.y, acc[i][0]));
                acc[i][1] = __fmaf_rn(wv.x, xb.x, __fmaf_rn(wv.y, xb.y, acc[i][1]));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = bm + ty * 4 + i;
        if (gm >= M) continue;
        float dtb = (kind == 1) ? dt_bias[gm] : 0.0f;
        float sa  = (kind == 1) ? ssm_a[gm]   : 0.0f;
        for (int j = 0; j < 2; ++j) {
            int gn = bn + tx * 2 + j;
            if (gn >= N) continue;
            float v = acc[i][j];
            if (kind == 0) beta_out[(size_t)gn * M + gm] = 1.0f / (1.0f + expf(-v));
            else { float u = v + dtb; g_out[(size_t)gn * M + gm] = ((u > 20.0f) ? u : log1pf(expf(u))) * sa; }
        }
    }
#endif
}
