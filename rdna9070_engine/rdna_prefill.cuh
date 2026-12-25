#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_wmma_fp8.cuh"
#include "rdna_wmma_i8.cuh"
#include "rdna_ptq1.cuh"
#include "rdna_minicpm5.cuh"

enum PrefillBackend {
    PP_BACKEND_NATIVE    = 0, // Pure-HIP Wave32 tiled FP16 GEMM (0 external Tensile/rocBLAS/hipBLASLt needed; works on ALL RDNA 1/2/3/3.5/4!)
    PP_BACKEND_FP16      = 1, // rocBLAS FP16 GEMM (WMMA on RDNA 3/3.5/4, packed FP16 on RDNA 2)
    PP_BACKEND_FP8       = 2, // Legacy 2-pass dequant + hipBLASLt OCP FP8 E4M3 WMMA (kept for A/B via --pp-mode fp8-lt)
    PP_BACKEND_FP8_FUSED = 3, // Fused On-The-Fly RDNA-Q -> VGPR FP8 WMMA (RDNA 4 gfx12xx; 0 d_w_slab, 0 hipBLASLt, -117 MiB VRAM!)
    PP_BACKEND_I8_FUSED  = 4, // Fused On-The-Fly RDNA-Q -> VGPR Exact INT8 WMMA (RDNA 4 gfx12xx; 0 d_w_slab, 0 hipBLASLt, 0 LUT error!)
};

inline const char * prefill_backend_name(PrefillBackend b) {
    if (b == PP_BACKEND_I8_FUSED)  return "i8-fused(WMMA)";
    if (b == PP_BACKEND_FP8_FUSED) return "fp8-fused(WMMA)";
    if (b == PP_BACKEND_FP8)       return "fp8-lt(hipBLASLt)";
    if (b == PP_BACKEND_FP16)      return "fp16(rocBLAS)";
    return "native(HIP-tiled)";
}

inline bool is_valid_pp_mode(const std::string & m) {
    return (m == "auto" || m == "i8" || m == "i8-fused" || m == "fp8" || m == "fused" || m == "fp8-fused" ||
            m == "fp8-lt" || m == "hipblaslt" || m == "fp16" || m == "native");
}

#define ROCBLAS_CHECK(call) do { \
    rocblas_status _s = (call); \
    if (_s != rocblas_status_success) { \
        fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

#define HIPBLASLT_CHECK(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "hipBLASLt error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

static inline float rdna_fp8_w_div(uint32_t fmt) {
    switch (fmt) {
        case RDNA_TYPE_Q2U:      return 1.0f;
        case RDNA_TYPE_Q4I:      return 2.0f;
        case RDNA_TYPE_Q4A:      return 2.0f;
        case RDNA_TYPE_Q3A:      return 2.0f;
        case RDNA_TYPE_Q5A:      return 4.0f;
        case RDNA_TYPE_Q6I:      return 8.0f;
        case RDNA_TYPE_V4_64:    return 8.0f;
        case RDNA_TYPE_S4_8B:    return 8.0f;
        case RDNA_TYPE_Q3G_PERM: return 32.0f;
        case RDNA_TYPE_Q8I:      return 32.0f;
        default:                 return 1.0f;
    }
}

__device__ __forceinline__ uint32_t pack4_f32_to_fp8_e4m3(float f0, float f1, float f2, float f3) {
    uint32_t b0 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3(f0);
    uint32_t b1 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3(f1);
    uint32_t b2 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3(f2);
    uint32_t b3 = (uint32_t)rdna_cvt_f32_to_fp8_e4m3(f3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// ============================================================================
// 0. Universal Pure-HIP Wave32 Tiled FP16 GEMM (C[M,N] = A[M,K] * B[N,K]^T + beta*C)
//    Column-major view: A_col is [K, M] (row-major [M, K]), B_col is [K, N] (row-major [N, K]),
//    C_col is [M, N] (row-major [N, M], stride M per token).
//    Works on ALL RDNA 1/2/3/3.5/4 GPUs with ZERO external Tensile/rocBLAS dependency!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void native_f16_gemm_tn_kernel(
        const __half * __restrict__ A, // [M, K] row-major
        const __half * __restrict__ B, // [N, K] row-major
        float * __restrict__ C,        // [N, ldc] row-major (C[n * ldc + m])
        int M, int N, int K, bool add_residual, int ldc) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ __half sA[BM][BK + 2]; // +2 halves padding avoids LDS bank conflicts
    __shared__ __half sB[BN][BK + 2];

    int bm = blockIdx.x * BM;
    int bn = blockIdx.y * BN;
    int tx = threadIdx.x; // 0..15 -> 4 cols of M (m0..m3)
    int ty = threadIdx.y; // 0..15 -> 4 rows of N (n0..n3)
    int tid = ty * 16 + tx; // 0..255

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    int load_row = tid >> 2;        // 0..63
    int load_k   = (tid & 3) << 2;  // 0, 4, 8, 12

    for (int k0 = 0; k0 < K; k0 += BK) {
        int gm = bm + load_row;
        int gn = bn + load_row;
        int gk = k0 + load_k;
        if (gm < M && gk + 3 < K) {
            uint2 v = *(const uint2 *)(A + (size_t)gm * K + gk);
            *(uint2 *)(&sA[load_row][load_k]) = v;
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
                sA[load_row][load_k + kk] = (gm < M && gk + kk < K) ? A[(size_t)gm * K + gk + kk] : __float2half(0.0f);
        }
        if (gn < N && gk + 3 < K) {
            uint2 v = *(const uint2 *)(B + (size_t)gn * K + gk);
            *(uint2 *)(&sB[load_row][load_k]) = v;
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
                sB[load_row][load_k + kk] = (gn < N && gk + kk < K) ? B[(size_t)gn * K + gk + kk] : __float2half(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = __half2float(sA[tx * 4 + i][k]);
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = __half2float(sB[ty * 4 + j][k]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[j][i] = __fmaf_rn(a[i], b[j], acc[j][i]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int gn = bn + ty * 4 + j;
        if (gn < N) {
            float * dst_row = C + (size_t)gn * ldc;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gm = bm + tx * 4 + i;
                if (gm < M) {
                    if (add_residual) dst_row[gm] += acc[j][i];
                    else              dst_row[gm]  = acc[j][i];
                }
            }
        }
    }
}

// ============================================================================
// 1. Dequantize Wave32 SoA RDNA Weight Matrix -> Row-Major FP16 or FP8 E4M3 [M, K]
//    grid = dim3(M / 32, K / 256), block = dim3(32, 4) (lane=row%32, g=group64)
// ============================================================================
template <uint32_t FMT>
__global__ __launch_bounds__(128, 8)
void dequant_rdna_soa_to_f16_kernel(
        const uint32_t * __restrict__ w_soa,
        const uint32_t * __restrict__ lut,
        __half * __restrict__ dst_f16,
        int M, int K, float t_scale, int tile0 = 0) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    int tile = blockIdx.x, kb = blockIdx.y, lane = threadIdx.x, g = threadIdx.y;
    int row = (tile << 5) + lane;
    int n256 = K >> 8;
    const uint32_t * wp = w_soa + ((size_t)(tile0 + tile) * n256 + kb) * (NW * 32) + lane;
    __half2 * out2 = (__half2 *)(dst_f16 + (size_t)row * K + kb * 256 + g * 64);

    if constexpr (rdna_is_g32_v<FMT>) {
        constexpr int NC = 4 * GW;
        uint32_t scw = wp[(NC + (g >> 1)) * 32];
        int sh = (g & 1) * 16;
        float dw0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu) * t_scale;
        float dw1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu) * t_scale;
        uint32_t z0 = 0u, z1 = 0u;
        if constexpr (rdna_is_asym_v<FMT>) {
            uint32_t zpw = wp[(NC + 2 + (g >> 1)) * 32];
            z0 = (zpw >> (sh + 0)) & 0xFFu;
            z1 = (zpw >> (sh + 8)) & 0xFFu;
        }
        auto emit4 = [&](int q_idx, uint32_t u4, float zf, float dw) {
            float f0 = ((float)( u4        & 0xFFu) - zf) * dw;
            float f1 = ((float)((u4 >>  8) & 0xFFu) - zf) * dw;
            float f2 = ((float)((u4 >> 16) & 0xFFu) - zf) * dw;
            float f3 = ((float)((u4 >> 24) & 0xFFu) - zf) * dw;
            out2[q_idx * 2 + 0] = __floats2half2_rn(f0, f1);
            out2[q_idx * 2 + 1] = __floats2half2_rn(f2, f3);
        };
        if constexpr (FMT == RDNA_TYPE_Q4A) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.125f;
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    uint32_t p = wp[(g * GW + h * 4 + ww) * 32];
                    emit4(h * 8 + ww * 2 + 0,  p       & 0x0F0F0F0Fu, zf, dw);
                    emit4(h * 8 + ww * 2 + 1, (p >> 4) & 0x0F0F0F0Fu, zf, dw);
                }
            }
        } else if constexpr (FMT == RDNA_TYPE_Q6I) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1;
                const uint32_t * wph = wp + (g * GW + h * 6) * 32;
                uint32_t hi0 = wph[4*32], hi1 = wph[5*32];
                uint32_t lo0 = wph[0*32], lo1 = wph[1*32], lo2 = wph[2*32], lo3 = wph[3*32];
                emit4(h*8+0, ( lo0       & 0x0F0F0F0Fu) | (( hi0       & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+1, ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 2) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+2, ( lo1       & 0x0F0F0F0Fu) | (((hi0 >> 4) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+3, ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 6) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+4, ( lo2       & 0x0F0F0F0Fu) | (( hi1       & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+5, ((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 2) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+6, ( lo3       & 0x0F0F0F0Fu) | (((hi1 >> 4) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+7, ((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 6) & 0x03030303u) << 4), 32.0f, dw);
            }
        } else if constexpr (FMT == RDNA_TYPE_Q5A) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.25f;
                const uint32_t * wph = wp + (g * GW + h * 5) * 32;
                uint32_t hi = wph[4*32];
                uint32_t lo0 = wph[0*32], lo1 = wph[1*32], lo2 = wph[2*32], lo3 = wph[3*32];
                emit4(h*8+0, ( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x01010101u) << 4), zf, dw);
                emit4(h*8+1, ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 1) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+2, ( lo1       & 0x0F0F0F0Fu) | (((hi >> 2) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+3, ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 3) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+4, ( lo2       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+5, ((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi >> 5) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+6, ( lo3       & 0x0F0F0F0Fu) | (((hi >> 6) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+7, ((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi >> 7) & 0x01010101u) << 4), zf, dw);
            }
        } else { // RDNA_TYPE_Q3A
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.0625f;
                uint32_t A = wp[(g*GW + h*3 + 0)*32], B = wp[(g*GW + h*3 + 1)*32], C = wp[(g*GW + h*3 + 2)*32];
                emit4(h*8+0,  A       & 0x07070707u, zf, dw);
                emit4(h*8+1, (A >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+2,  B       & 0x07070707u, zf, dw);
                emit4(h*8+3, (B >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+4,  C       & 0x07070707u, zf, dw);
                emit4(h*8+5, (C >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+6, ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2), zf, dw);
                emit4(h*8+7, ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1), zf, dw);
            }
        }
        return;
    }

    uint32_t sc4 = wp[(NW - 1) * 32];
    float dw = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu) * t_scale;

    if constexpr (FMT == RDNA_TYPE_V4_64) {
        uint32_t v_lut = lut[lane];
        uint32_t w0 = wp[(g * GW + 0) * 32];
        uint32_t w1 = wp[(g * GW + 1) * 32];
        uint32_t w2 = wp[(g * GW + 2) * 32];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            uint32_t idx = (c < 6) ? __builtin_amdgcn_ubfe(w0, 5 * c, 5)
                         : (c < 12) ? __builtin_amdgcn_ubfe(w1, 5 * (c - 6), 5)
                                    : __builtin_amdgcn_ubfe(w2, 5 * (c - 12), 5);
            uint32_t sgn = (c < 12) ? __builtin_amdgcn_ubfe(w2, 20 + c, 1)
                         : (c < 14) ? __builtin_amdgcn_ubfe(w0, 30 + c - 12, 1)
                                    : __builtin_amdgcn_ubfe(w1, 30 + c - 14, 1);
            uint32_t b4 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut) ^ (sgn ? 0xFFFFFFFFu : 0u);
            float f0 = (2.0f * (float)(int8_t)( b4        & 0xFFu) + 1.0f) * dw;
            float f1 = (2.0f * (float)(int8_t)((b4 >>  8) & 0xFFu) + 1.0f) * dw;
            float f2 = (2.0f * (float)(int8_t)((b4 >> 16) & 0xFFu) + 1.0f) * dw;
            float f3 = (2.0f * (float)(int8_t)((b4 >> 24) & 0xFFu) + 1.0f) * dw;
            out2[c * 2 + 0] = __floats2half2_rn(f0, f1);
            out2[c * 2 + 1] = __floats2half2_rn(f2, f3);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q2U) {
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                uint32_t s = p >> (qi * 2);
                float f0 = (2.0f * (float)( s        & 3u) - 3.0f) * dw;
                float f1 = (2.0f * (float)((s >>  8) & 3u) - 3.0f) * dw;
                float f2 = (2.0f * (float)((s >> 16) & 3u) - 3.0f) * dw;
                float f3 = (2.0f * (float)((s >> 24) & 3u) - 3.0f) * dw;
                out2[(ww * 4 + qi) * 2 + 0] = __floats2half2_rn(f0, f1);
                out2[(ww * 4 + qi) * 2 + 1] = __floats2half2_rn(f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
        uint32_t v_sh = lut[lane & 15];
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t code = (p >> (8 * b)) & 0xFFu;
                uint32_t b4 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((code & 0xFu) << 2), (int)v_sh) ^ sign4_to_xormask(code >> 4);
                float f0 = (2.0f * (float)(int8_t)( b4        & 0xFFu) + 1.0f) * dw;
                float f1 = (2.0f * (float)(int8_t)((b4 >>  8) & 0xFFu) + 1.0f) * dw;
                float f2 = (2.0f * (float)(int8_t)((b4 >> 16) & 0xFFu) + 1.0f) * dw;
                float f3 = (2.0f * (float)(int8_t)((b4 >> 24) & 0xFFu) + 1.0f) * dw;
                out2[(ww * 4 + b) * 2 + 0] = __floats2half2_rn(f0, f1);
                out2[(ww * 4 + b) * 2 + 1] = __floats2half2_rn(f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t A = wp[(g * GW + h * 3 + 0) * 32];
            uint32_t B = wp[(g * GW + h * 3 + 1) * 32];
            uint32_t C = wp[(g * GW + h * 3 + 2) * 32];
            uint32_t sels[8] = {
                 A       & 0x07070707u,
                (A >> 3) & 0x07070707u,
                 B       & 0x07070707u,
                (B >> 3) & 0x07070707u,
                 C       & 0x07070707u,
                (C >> 3) & 0x07070707u,
                ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2),
                ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1)
            };
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t w4 = __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, sels[q]);
                float f0 = (float)(int8_t)( w4        & 0xFFu) * dw;
                float f1 = (float)(int8_t)((w4 >>  8) & 0xFFu) * dw;
                float f2 = (float)(int8_t)((w4 >> 16) & 0xFFu) * dw;
                float f3 = (float)(int8_t)((w4 >> 24) & 0xFFu) * dw;
                out2[(h * 8 + q) * 2 + 0] = __floats2half2_rn(f0, f1);
                out2[(h * 8 + q) * 2 + 1] = __floats2half2_rn(f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_Q8I) {
#pragma unroll
        for (int ww = 0; ww < 16; ++ww) {
            uint32_t w4 = wp[(g * GW + ww) * 32];
            float f0 = (float)(int8_t)( w4        & 0xFFu) * dw;
            float f1 = (float)(int8_t)((w4 >>  8) & 0xFFu) * dw;
            float f2 = (float)(int8_t)((w4 >> 16) & 0xFFu) * dw;
            float f3 = (float)(int8_t)((w4 >> 24) & 0xFFu) * dw;
            out2[ww * 2 + 0] = __floats2half2_rn(f0, f1);
            out2[ww * 2 + 1] = __floats2half2_rn(f2, f3);
        }
    } else { // RDNA_TYPE_Q4I
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                uint32_t s = p >> (qi * 4);
                float f0 = ((float)( s        & 0xFu) - 8.0f) * dw;
                float f1 = ((float)((s >>  8) & 0xFu) - 8.0f) * dw;
                float f2 = ((float)((s >> 16) & 0xFu) - 8.0f) * dw;
                float f3 = ((float)((s >> 24) & 0xFu) - 8.0f) * dw;
                out2[(ww * 2 + qi) * 2 + 0] = __floats2half2_rn(f0, f1);
                out2[(ww * 2 + qi) * 2 + 1] = __floats2half2_rn(f2, f3);
            }
        }
    }
}

// Native RDNA4 (gfx1201) SoA -> FP8 E4M3 dequantizer (1 byte/elem, 2x smaller scratch, 0 extra passes!)
// Writes W / (t_scale * inv_w_div_denom) into OCP E4M3 [-448, +448]; caller passes alpha = t_scale * w_div!
template <uint32_t FMT>
__global__ __launch_bounds__(128, 8)
void dequant_rdna_soa_to_fp8_kernel(
        const uint32_t * __restrict__ w_soa,
        const uint32_t * __restrict__ lut,
        uint8_t * __restrict__ dst_fp8,
        int M, int K, float inv_w_div) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    int tile = blockIdx.x, kb = blockIdx.y, lane = threadIdx.x, g = threadIdx.y;
    int row = (tile << 5) + lane;
    int n256 = K >> 8;
    const uint32_t * wp = w_soa + ((size_t)tile * n256 + kb) * (NW * 32) + lane;
    uint32_t * out4 = (uint32_t *)(dst_fp8 + (size_t)row * K + kb * 256 + g * 64);

    if constexpr (rdna_is_g32_v<FMT>) {
        constexpr int NC = 4 * GW;
        uint32_t scw = wp[(NC + (g >> 1)) * 32];
        int sh = (g & 1) * 16;
        float dw0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu) * inv_w_div;
        float dw1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu) * inv_w_div;
        uint32_t z0 = 0u, z1 = 0u;
        if constexpr (rdna_is_asym_v<FMT>) {
            uint32_t zpw = wp[(NC + 2 + (g >> 1)) * 32];
            z0 = (zpw >> (sh + 0)) & 0xFFu;
            z1 = (zpw >> (sh + 8)) & 0xFFu;
        }
        auto emit4 = [&](int q_idx, uint32_t u4, float zf, float dw) {
            float f0 = ((float)( u4        & 0xFFu) - zf) * dw;
            float f1 = ((float)((u4 >>  8) & 0xFFu) - zf) * dw;
            float f2 = ((float)((u4 >> 16) & 0xFFu) - zf) * dw;
            float f3 = ((float)((u4 >> 24) & 0xFFu) - zf) * dw;
            out4[q_idx] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
        };
        if constexpr (FMT == RDNA_TYPE_Q4A) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.125f;
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    uint32_t p = wp[(g * GW + h * 4 + ww) * 32];
                    emit4(h * 8 + ww * 2 + 0,  p       & 0x0F0F0F0Fu, zf, dw);
                    emit4(h * 8 + ww * 2 + 1, (p >> 4) & 0x0F0F0F0Fu, zf, dw);
                }
            }
        } else if constexpr (FMT == RDNA_TYPE_Q6I) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1;
                const uint32_t * wph = wp + (g * GW + h * 6) * 32;
                uint32_t hi0 = wph[4*32], hi1 = wph[5*32];
                uint32_t lo0 = wph[0*32], lo1 = wph[1*32], lo2 = wph[2*32], lo3 = wph[3*32];
                emit4(h*8+0, ( lo0       & 0x0F0F0F0Fu) | (( hi0       & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+1, ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 2) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+2, ( lo1       & 0x0F0F0F0Fu) | (((hi0 >> 4) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+3, ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 6) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+4, ( lo2       & 0x0F0F0F0Fu) | (( hi1       & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+5, ((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 2) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+6, ( lo3       & 0x0F0F0F0Fu) | (((hi1 >> 4) & 0x03030303u) << 4), 32.0f, dw);
                emit4(h*8+7, ((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 6) & 0x03030303u) << 4), 32.0f, dw);
            }
        } else if constexpr (FMT == RDNA_TYPE_Q5A) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.25f;
                const uint32_t * wph = wp + (g * GW + h * 5) * 32;
                uint32_t hi = wph[4*32];
                uint32_t lo0 = wph[0*32], lo1 = wph[1*32], lo2 = wph[2*32], lo3 = wph[3*32];
                emit4(h*8+0, ( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x01010101u) << 4), zf, dw);
                emit4(h*8+1, ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 1) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+2, ( lo1       & 0x0F0F0F0Fu) | (((hi >> 2) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+3, ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 3) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+4, ( lo2       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+5, ((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi >> 5) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+6, ( lo3       & 0x0F0F0F0Fu) | (((hi >> 6) & 0x01010101u) << 4), zf, dw);
                emit4(h*8+7, ((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi >> 7) & 0x01010101u) << 4), zf, dw);
            }
        } else { // RDNA_TYPE_Q3A
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dw = (h == 0) ? dw0 : dw1, zf = (float)((h == 0) ? z0 : z1) * 0.0625f;
                uint32_t A = wp[(g*GW + h*3 + 0)*32], B = wp[(g*GW + h*3 + 1)*32], C = wp[(g*GW + h*3 + 2)*32];
                emit4(h*8+0,  A       & 0x07070707u, zf, dw);
                emit4(h*8+1, (A >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+2,  B       & 0x07070707u, zf, dw);
                emit4(h*8+3, (B >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+4,  C       & 0x07070707u, zf, dw);
                emit4(h*8+5, (C >> 3) & 0x07070707u, zf, dw);
                emit4(h*8+6, ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2), zf, dw);
                emit4(h*8+7, ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1), zf, dw);
            }
        }
        return;
    }

    uint32_t sc4 = wp[(NW - 1) * 32];
    float dw = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu) * inv_w_div;

    if constexpr (FMT == RDNA_TYPE_V4_64) {
        uint32_t v_lut = lut[lane];
        uint32_t w0 = wp[(g * GW + 0) * 32];
        uint32_t w1 = wp[(g * GW + 1) * 32];
        uint32_t w2 = wp[(g * GW + 2) * 32];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            uint32_t idx = (c < 6) ? __builtin_amdgcn_ubfe(w0, 5 * c, 5)
                         : (c < 12) ? __builtin_amdgcn_ubfe(w1, 5 * (c - 6), 5)
                                    : __builtin_amdgcn_ubfe(w2, 5 * (c - 12), 5);
            uint32_t sgn = (c < 12) ? __builtin_amdgcn_ubfe(w2, 20 + c, 1)
                         : (c < 14) ? __builtin_amdgcn_ubfe(w0, 30 + c - 12, 1)
                                    : __builtin_amdgcn_ubfe(w1, 30 + c - 14, 1);
            uint32_t b4 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut) ^ (sgn ? 0xFFFFFFFFu : 0u);
            float f0 = (2.0f * (float)(int8_t)( b4        & 0xFFu) + 1.0f) * dw;
            float f1 = (2.0f * (float)(int8_t)((b4 >>  8) & 0xFFu) + 1.0f) * dw;
            float f2 = (2.0f * (float)(int8_t)((b4 >> 16) & 0xFFu) + 1.0f) * dw;
            float f3 = (2.0f * (float)(int8_t)((b4 >> 24) & 0xFFu) + 1.0f) * dw;
            out4[c] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q2U) {
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                uint32_t s = p >> (qi * 2);
                float f0 = (2.0f * (float)( s        & 3u) - 3.0f) * dw;
                float f1 = (2.0f * (float)((s >>  8) & 3u) - 3.0f) * dw;
                float f2 = (2.0f * (float)((s >> 16) & 3u) - 3.0f) * dw;
                float f3 = (2.0f * (float)((s >> 24) & 3u) - 3.0f) * dw;
                out4[ww * 4 + qi] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
        uint32_t v_sh = lut[lane & 15];
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t code = (p >> (8 * b)) & 0xFFu;
                uint32_t b4 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((code & 0xFu) << 2), (int)v_sh) ^ sign4_to_xormask(code >> 4);
                float f0 = (2.0f * (float)(int8_t)( b4        & 0xFFu) + 1.0f) * dw;
                float f1 = (2.0f * (float)(int8_t)((b4 >>  8) & 0xFFu) + 1.0f) * dw;
                float f2 = (2.0f * (float)(int8_t)((b4 >> 16) & 0xFFu) + 1.0f) * dw;
                float f3 = (2.0f * (float)(int8_t)((b4 >> 24) & 0xFFu) + 1.0f) * dw;
                out4[ww * 4 + b] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t A = wp[(g * GW + h * 3 + 0) * 32];
            uint32_t B = wp[(g * GW + h * 3 + 1) * 32];
            uint32_t C = wp[(g * GW + h * 3 + 2) * 32];
            uint32_t sels[8] = {
                 A       & 0x07070707u,
                (A >> 3) & 0x07070707u,
                 B       & 0x07070707u,
                (B >> 3) & 0x07070707u,
                 C       & 0x07070707u,
                (C >> 3) & 0x07070707u,
                ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2),
                ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1)
            };
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t w4 = __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, sels[q]);
                float f0 = (float)(int8_t)( w4        & 0xFFu) * dw;
                float f1 = (float)(int8_t)((w4 >>  8) & 0xFFu) * dw;
                float f2 = (float)(int8_t)((w4 >> 16) & 0xFFu) * dw;
                float f3 = (float)(int8_t)((w4 >> 24) & 0xFFu) * dw;
                out4[h * 8 + q] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
            }
        }
    } else if constexpr (FMT == RDNA_TYPE_Q8I) {
#pragma unroll
        for (int ww = 0; ww < 16; ++ww) {
            uint32_t w4 = wp[(g * GW + ww) * 32];
            float f0 = (float)(int8_t)( w4        & 0xFFu) * dw;
            float f1 = (float)(int8_t)((w4 >>  8) & 0xFFu) * dw;
            float f2 = (float)(int8_t)((w4 >> 16) & 0xFFu) * dw;
            float f3 = (float)(int8_t)((w4 >> 24) & 0xFFu) * dw;
            out4[ww] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
        }
    } else { // RDNA_TYPE_Q4I
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            uint32_t p = wp[(g * GW + ww) * 32];
#pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                uint32_t s = p >> (qi * 4);
                float f0 = ((float)( s        & 0xFu) - 8.0f) * dw;
                float f1 = ((float)((s >>  8) & 0xFu) - 8.0f) * dw;
                float f2 = ((float)((s >> 16) & 0xFu) - 8.0f) * dw;
                float f3 = ((float)((s >> 24) & 0xFu) - 8.0f) * dw;
                out4[ww * 2 + qi] = pack4_f32_to_fp8_e4m3(f0, f1, f2, f3);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void f16_to_fp8_scaled_kernel(
        const __half * __restrict__ src_f16,
        uint8_t * __restrict__ dst_fp8,
        const uint32_t * __restrict__ d_amax_u32,
        float * __restrict__ d_scale_out,
        size_t n4) {
    float amax = __uint_as_float(*d_amax_u32);
    float scale = fmaxf(amax * (1.0f / 400.0f), 1e-6f);
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale_out = scale;
    float inv_s = 1.0f / scale;
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n4) {
        const __half2 * h2 = (const __half2 *)src_f16;
        float2 a = __half22float2(h2[2 * i + 0]);
        float2 b = __half22float2(h2[2 * i + 1]);
        ((uint32_t *)dst_fp8)[i] = pack4_f32_to_fp8_e4m3(a.x * inv_s, a.y * inv_s, b.x * inv_s, b.y * inv_s);
    }
}

// ============================================================================
// 2. Batched Embed + Inv-FWHT-512, Batched RMSNorm + FWHT-512 -> FP16
// ============================================================================
__global__ __launch_bounds__(128, 8)
void batched_embed_rdna_inv_fwht512_kernel(
        const uint32_t * __restrict__ emb_raw, uint32_t emb_type, float t_scale, int n_embd,
        const int32_t * __restrict__ d_toks, const float * __restrict__ signs,
        const uint32_t * __restrict__ lut32, const uint32_t * __restrict__ shape16,
        float * __restrict__ x_out) {
    int blk512 = blockIdx.x, t = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int tok = d_toks[t];
    int nw = rdna_words_per_256(emb_type);
    int n256_row = n_embd / 256;
    const uint32_t * row_base = emb_raw + ((size_t)tok * n256_row + blk512 * 2) * nw;

    __shared__ float s[512];
    int b256 = warp_id >> 1, grp64 = (warp_id & 1) * 2 + (lane >> 4), c16 = lane & 15;
    const uint32_t * blk = row_base + (size_t)b256 * nw;
    int out_off = b256 * 256 + grp64 * 64 + c16 * 4;

    if (emb_type >= RDNA_TYPE_Q4A && emb_type <= RDNA_TYPE_Q3A) {
        int half32 = c16 >> 3, q8 = c16 & 7, h8 = grp64 * 2 + half32;
        int nc = (emb_type == RDNA_TYPE_Q4A) ? 32 : (emb_type == RDNA_TYPE_Q6I ? 48 : (emb_type == RDNA_TYPE_Q5A ? 40 : 24));
        uint32_t sc_w = blk[nc + (h8 >> 2)];
        float dw32 = decode_e4m4_rel((sc_w >> ((h8 & 3) * 8)) & 0xFFu) * t_scale;
        if (emb_type == RDNA_TYPE_Q6I) {
            int base = grp64 * 12 + half32 * 6;
            uint32_t lo = blk[base + (q8 >> 1)], hi = blk[base + 4 + (q8 >> 2)];
            int lo_sh = (q8 & 1) * 4, hi_sh = (q8 & 3) * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t u6 = ((lo >> (j * 8 + lo_sh)) & 0xFu) | (((hi >> (j * 8 + hi_sh)) & 0x3u) << 4);
                s[out_off + j] = ((float)u6 - 32.0f) * dw32;
            }
        } else {
            uint32_t zp_w = blk[nc + 2 + (h8 >> 2)];
            uint32_t z_u8 = (zp_w >> ((h8 & 3) * 8)) & 0xFFu;
            if (emb_type == RDNA_TYPE_Q4A) {
                uint32_t p = blk[grp64 * 8 + (c16 >> 1)]; int qi = c16 & 1; float zf = (float)z_u8 * 0.125f;
#pragma unroll
                for (int j = 0; j < 4; ++j) s[out_off + j] = ((float)((p >> (j * 8 + qi * 4)) & 0xFu) - zf) * dw32;
            } else if (emb_type == RDNA_TYPE_Q5A) {
                int base = grp64 * 10 + half32 * 5;
                uint32_t lo = blk[base + (q8 >> 1)], hi = blk[base + 4]; int lo_sh = (q8 & 1) * 4; float zf = (float)z_u8 * 0.25f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u5 = ((lo >> (j * 8 + lo_sh)) & 0xFu) | (((hi >> (j * 8 + q8)) & 0x1u) << 4);
                    s[out_off + j] = ((float)u5 - zf) * dw32;
                }
            } else {
                int base = grp64 * 6 + half32 * 3;
                uint32_t A = blk[base + 0], B = blk[base + 1], C = blk[base + 2], sel;
                if      (q8 == 0) sel =  A       & 0x07070707u;
                else if (q8 == 1) sel = (A >> 3) & 0x07070707u;
                else if (q8 == 2) sel =  B       & 0x07070707u;
                else if (q8 == 3) sel = (B >> 3) & 0x07070707u;
                else if (q8 == 4) sel =  C       & 0x07070707u;
                else if (q8 == 5) sel = (C >> 3) & 0x07070707u;
                else if (q8 == 6) sel = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
                else              sel = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
                float zf = (float)z_u8 * 0.0625f;
#pragma unroll
                for (int j = 0; j < 4; ++j) s[out_off + j] = ((float)((sel >> (j * 8)) & 0x7u) - zf) * dw32;
            }
        }
    } else {
    float dw = decode_e4m4_rel((blk[nw - 1] >> (grp64 * 8)) & 0xFFu) * t_scale;

    if (emb_type == RDNA_TYPE_V4_64) {
        uint32_t w0 = blk[grp64*3+0], w1 = blk[grp64*3+1], w2 = blk[grp64*3+2];
        uint32_t idx = (c16<6) ? ((w0>>(5*c16))&31u) : (c16<12) ? ((w1>>(5*(c16-6)))&31u) : ((w2>>(5*(c16-12)))&31u);
        uint32_t sgn = (c16<12) ? ((w2>>(20+c16))&1u) : (c16<14) ? ((w0>>(30+c16-12))&1u) : ((w1>>(30+c16-14))&1u);
        uint32_t b4 = lut32[idx]; float sf = sgn ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = sf * (2.0f * (float)(int8_t)((b4>>(8*j))&0xFFu) + 1.0f) * dw;
    } else if (emb_type == RDNA_TYPE_Q2U) {
        uint32_t p = blk[grp64*4 + (c16>>2)]; int qi = c16 & 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = (2.0f * (float)((p>>(j*8+qi*2))&3u) - 3.0f) * dw;
    } else if (emb_type == RDNA_TYPE_S4_8B) {
        uint32_t p = blk[grp64*4 + (c16>>2)]; uint32_t code = (p>>((c16&3)*8))&0xFFu;
        uint32_t sh4 = shape16[code & 0xFu], sgn4 = code >> 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = (((sgn4>>j)&1u) ? -1.0f : 1.0f) * (2.0f * (float)(uint8_t)((sh4>>(8*j))&0xFFu) + 1.0f) * dw;
    } else if (emb_type == RDNA_TYPE_Q3G_PERM) {
        int half = c16 >> 3, q8 = c16 & 7;
        uint32_t A = blk[grp64*6 + half*3 + 0], B = blk[grp64*6 + half*3 + 1], C = blk[grp64*6 + half*3 + 2];
        uint32_t sel;
        if      (q8 == 0) sel =  A       & 0x07070707u;
        else if (q8 == 1) sel = (A >> 3) & 0x07070707u;
        else if (q8 == 2) sel =  B       & 0x07070707u;
        else if (q8 == 3) sel = (B >> 3) & 0x07070707u;
        else if (q8 == 4) sel =  C       & 0x07070707u;
        else if (q8 == 5) sel = (C >> 3) & 0x07070707u;
        else if (q8 == 6) sel = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
        else              sel = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
        uint32_t w4 = __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, sel);
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = (float)(int8_t)((w4 >> (8 * j)) & 0xFFu) * dw;
    } else if (emb_type == RDNA_TYPE_Q8I) {
        uint32_t w4 = blk[grp64 * 16 + c16];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = (float)(int8_t)((w4 >> (8 * j)) & 0xFFu) * dw;
    } else {
        uint32_t p = blk[grp64*8 + (c16>>1)]; int qi = c16 & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[out_off + j] = ((float)((p>>(j*8+qi*4))&0xFu) - 8.0f) * dw;
    }
    }
    __syncthreads();
    float v0 = s[0*128+tid], v1 = s[1*128+tid], v2 = s[2*128+tid], v3 = s[3*128+tid];
    float x0 = v0+v2, x2 = v0-v2, x1 = v1+v3, x3 = v1-v3;
    s[0*128+tid] = x0+x1; s[1*128+tid] = x0-x1; s[2*128+tid] = x2+x3; s[3*128+tid] = x2-x3;
    __syncthreads();
    float u0 = s[warp_id*128+0*32+lane], u1 = s[warp_id*128+1*32+lane];
    float u2 = s[warp_id*128+2*32+lane], u3 = s[warp_id*128+3*32+lane];
    float t0 = u0+u2, t2 = u0-u2, t1 = u1+u3, t3 = u1-u3;
    float sub[4] = { t0+t1, t0-t1, t2+t3, t2-t3 };
    float * row_out = x_out + (size_t)t * n_embd;
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        int gidx = blk512 * 512 + warp_id * 128 + sk * 32 + lane;
        row_out[gidx] = val * 0.044194173824159216f * signs[gidx];
    }
}

template <bool SAVE_F16_NORM>
__global__ __launch_bounds__(256, 4)
void batched_rmsnorm_scale_kernel(
        const float * __restrict__ x, const float * __restrict__ norm_w,
        __half * __restrict__ x_norm_f16, float * __restrict__ d_rms_scales, int n_embd, float eps) {
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n4 = n_embd >> 2;
    const float4 * x4 = (const float4 *)(x + (size_t)t * n_embd);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss = __fmaf_rn(v.x, v.x, __fmaf_rn(v.y, v.y, __fmaf_rn(v.z, v.z, __fmaf_rn(v.w, v.w, ss))));
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float wr[8];
    if (lane == 0) wr[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += wr[w];
        float sc = rsqrtf(tot / (float)n_embd + eps);
        wr[0] = sc; d_rms_scales[t] = sc;
    }
    if constexpr (SAVE_F16_NORM) {
        __syncthreads();
        float sc = wr[0];
        const float4 * nw4 = (const float4 *)norm_w;
        __half2 * out2 = (__half2 *)(x_norm_f16 + (size_t)t * n_embd);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], w = nw4[i];
            out2[2 * i + 0] = __floats2half2_rn(v.x * sc * w.x, v.y * sc * w.y);
            out2[2 * i + 1] = __floats2half2_rn(v.z * sc * w.z, v.w * sc * w.w);
        }
    }
}

template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void batched_fwht512_to_f16_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scales,
        __half * __restrict__ dst_f16, int width, uint32_t * __restrict__ d_amax_u32 = nullptr) {
    int blk512 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float * xr = src_x + (size_t)t * width;
    float sc = APPLY_NORM ? d_rms_scales[t] : 1.0f;
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = APPLY_NORM ? (xr[idx] * sc * norm_w[idx] * signs[idx]) : (xr[idx] * signs[idx]);
    }
    __shared__ float s[512];
    float x0 = v[0]+v[2], x2 = v[0]-v[2], x1 = v[1]+v[3], x3 = v[1]-v[3];
    s[0*128+tid] = x0+x1; s[1*128+tid] = x0-x1; s[2*128+tid] = x2+x3; s[3*128+tid] = x2-x3;
    __syncthreads();
    float u0 = s[warp_id*128+0*32+lane], u1 = s[warp_id*128+1*32+lane];
    float u2 = s[warp_id*128+2*32+lane], u3 = s[warp_id*128+3*32+lane];
    float t0 = u0+u2, t2 = u0-u2, t1 = u1+u3, t3 = u1-u3;
    float sub[4] = { t0+t1, t0-t1, t2+t3, t2-t3 };
    __half * yr = dst_f16 + (size_t)t * width;
    float w_amax = 0.0f;
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        float vf = val * 0.044194173824159216f;
        if (d_amax_u32) w_amax = fmaxf(w_amax, fabsf(vf));
        yr[blk512 * 512 + warp_id * 128 + sk * 32 + lane] = __float2half(vf);
    }
    if (d_amax_u32) {
        w_amax = warp_reduce_max32(w_amax);
        if (lane == 0) atomicMax(d_amax_u32, __float_as_uint(w_amax));
    }
}

// Fused SwiGLU(gate, up) + FWHT-512 -> FP16 (+ amax): eliminates swiglu_mul_kernel & 4.56 GB GDDR6 traffic on 27B pp512!
__global__ __launch_bounds__(128, 8)
void batched_swiglu_fwht512_to_f16_kernel(
        const float * __restrict__ src_gate, const float * __restrict__ src_up,
        const float * __restrict__ signs, __half * __restrict__ dst_f16,
        int width, uint32_t * __restrict__ d_amax_u32 = nullptr) {
    int blk512 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float * gr = src_gate + (size_t)t * width;
    const float * ur = src_up   + (size_t)t * width;
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = silu_f(gr[idx]) * ur[idx] * signs[idx];
    }
    __shared__ float s[512];
    float x0 = v[0]+v[2], x2 = v[0]-v[2], x1 = v[1]+v[3], x3 = v[1]-v[3];
    s[0*128+tid] = x0+x1; s[1*128+tid] = x0-x1; s[2*128+tid] = x2+x3; s[3*128+tid] = x2-x3;
    __syncthreads();
    float u0 = s[warp_id*128+0*32+lane], u1 = s[warp_id*128+1*32+lane];
    float u2 = s[warp_id*128+2*32+lane], u3 = s[warp_id*128+3*32+lane];
    float t0 = u0+u2, t2 = u0-u2, t1 = u1+u3, t3 = u1-u3;
    float sub[4] = { t0+t1, t0-t1, t2+t3, t2-t3 };
    __half * yr = dst_f16 + (size_t)t * width;
    float w_amax = 0.0f;
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        float vf = val * 0.044194173824159216f;
        if (d_amax_u32) w_amax = fmaxf(w_amax, fabsf(vf));
        yr[blk512 * 512 + warp_id * 128 + sk * 32 + lane] = __float2half(vf);
    }
    if (d_amax_u32) {
        w_amax = warp_reduce_max32(w_amax);
        if (lane == 0) atomicMax(d_amax_u32, __float_as_uint(w_amax));
    }
}

// ============================================================================
// 3. Batched GDN Kernels (Register-Resident Multi-Token S-State!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void batched_gdn_beta_g_act_kernel(
        float * __restrict__ beta_buf, float * __restrict__ g_buf,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, int n_v_heads, int N) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N * n_v_heads) return;
    int h = i % n_v_heads;
    beta_buf[i] = 1.0f / (1.0f + expf(-beta_buf[i]));
    float u = g_buf[i] + dt_bias[h];
    g_buf[i] = ((u > 20.0f) ? u : log1pf(expf(u))) * ssm_a[h];
}

__global__ __launch_bounds__(128, 4)
void batched_gdn_conv1d_silu_qk_l2_kernel(
        const float * __restrict__ qkv_in, const float * __restrict__ w_conv,
        const float * __restrict__ conv_state_in, float * __restrict__ qkv_out,
        int conv_ch, int n_qk_heads, int N, float eps) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int c = h * 128 + tid;
    const float * wc = w_conv + (size_t)c * 4;
    const float * st = conv_state_in + (size_t)c * 3;
    float x0 = (t >= 3) ? qkv_in[(size_t)(t - 3) * conv_ch + c] : st[t];
    float x1 = (t >= 2) ? qkv_in[(size_t)(t - 2) * conv_ch + c] : st[t + 1];
    float x2 = (t >= 1) ? qkv_in[(size_t)(t - 1) * conv_ch + c] : st[t + 2];
    float x3 = qkv_in[(size_t)t * conv_ch + c];
    float y = silu_f(x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3]);
    if (h < n_qk_heads) {
        int wid = tid >> 5, lane = tid & 31;
        float ss = warp_reduce_sum32(y * y);
        __shared__ float wr[4];
        if (lane == 0) wr[wid] = ss;
        __syncthreads();
        if (tid == 0) wr[0] = rsqrtf(wr[0] + wr[1] + wr[2] + wr[3] + eps);
        __syncthreads();
        y *= wr[0];
    }
    qkv_out[(size_t)t * conv_ch + c] = y;
}

__global__ __launch_bounds__(256, 4)
void batched_gdn_update_conv_state_kernel(
        const float * __restrict__ qkv_in, float * __restrict__ conv_state, int conv_ch, int N) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_ch) return;
    float * st = conv_state + (size_t)c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    if (N >= 3) {
        st[0] = qkv_in[(size_t)(N - 3) * conv_ch + c];
        st[1] = qkv_in[(size_t)(N - 2) * conv_ch + c];
        st[2] = qkv_in[(size_t)(N - 1) * conv_ch + c];
    } else if (N == 2) {
        st[0] = s2;
        st[1] = qkv_in[(size_t)0 * conv_ch + c];
        st[2] = qkv_in[(size_t)1 * conv_ch + c];
    } else if (N == 1) {
        st[0] = s1; st[1] = s2; st[2] = qkv_in[c];
    }
}

// Register-resident multi-token GDN recurrence (0 LDS -> max occupancy, 1-cycle exp2f!):
__global__ __launch_bounds__(128, 4)
void batched_gdn_recurrence_kernel(
        const float * __restrict__ qkv_conv, const float * __restrict__ g_vec, const float * __restrict__ beta_vec,
        float * __restrict__ s_state, float * __restrict__ s_out_raw,
        int conv_ch, int n_k_heads, int n_v_heads, bool grouped_heads, int N) {
    int h = blockIdx.x, warp_id = threadIdx.y, lane = threadIdx.x;
    int col = (blockIdx.y * 4 + warp_id) * 4 + (lane >> 3);
    int lane_in_col = lane & 7;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int d_inner = n_v_heads * 128;

    float4 * S_col = (float4 *)(s_state + ((size_t)h * 128 + col) * 128);
    float4 sr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) sr[r] = S_col[r * 8 + lane_in_col];

    constexpr float LOG2E = 1.4426950408889634f;
    for (int t = 0; t < N; ++t) {
        const float * qt = qkv_conv + (size_t)t * conv_ch;
        const float4 * q4 = (const float4 *)(qt + k_head * 128);
        const float4 * k4 = (const float4 *)(qt + key_dim + k_head * 128);
        float4 qr[4], kr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { int i4 = r * 8 + lane_in_col; qr[r] = q4[i4]; kr[r] = k4[i4]; }
        float ge = exp2f(g_vec[(size_t)t * n_v_heads + h] * LOG2E);
        float beta = beta_vec[(size_t)t * n_v_heads + h];
        float v_col = qt[2 * key_dim + h * 128 + col];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) kv += sr[r].x*kr[r].x + sr[r].y*kr[r].y + sr[r].z*kr[r].z + sr[r].w*kr[r].w;
        kv += __shfl_xor(kv, 4, 32); kv += __shfl_xor(kv, 2, 32); kv += __shfl_xor(kv, 1, 32);
        float delta = (v_col - ge * kv) * beta;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sr[r].x = __fmaf_rn(ge, sr[r].x, delta * kr[r].x);
            sr[r].y = __fmaf_rn(ge, sr[r].y, delta * kr[r].y);
            sr[r].z = __fmaf_rn(ge, sr[r].z, delta * kr[r].z);
            sr[r].w = __fmaf_rn(ge, sr[r].w, delta * kr[r].w);
            o += sr[r].x*qr[r].x + sr[r].y*qr[r].y + sr[r].z*qr[r].z + sr[r].w*qr[r].w;
        }
        o += __shfl_xor(o, 4, 32); o += __shfl_xor(o, 2, 32); o += __shfl_xor(o, 1, 32);
        if (lane_in_col == 0) s_out_raw[(size_t)t * d_inner + h * 128 + col] = o * 0.08838834764831843f;
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r];
}

// ============================================================================
// 3b. RDNA 4 (gfx12xx) GDN Chunkwise WY Recurrence (C=64, FP16 WMMA + FP32 Diag Inv)
//     3-kernel pipeline:
//       (1) gdn_wy_gram_rdna4_kernel : K@K^T & Q@K^T computed ONCE per k_head (3x dedup on 27B!)
//       (2) gdn_wy_prep_rdna4_kernel : parallel 4x16 FP32 diag inv + WMMA block merge -> G, W, U(tile-packed), T
//       (3) gdn_wy_state_rdna4_kernel: 1 CTA/head (8 waves) register-resident S_reg[8], coalesced b128 U/O
//     0 VGPR/SGPR Spill, 0 ScratchSize, 0.00 MiB extra VRAM on 27B (aliases dead d_gdn_qkv + d_stage_slab tail)!
// ============================================================================
#define RDNA_LD_V8H_16(ptr) (*(const rdna_gdn_v8h *)__builtin_assume_aligned((ptr), 16))

__global__ __launch_bounds__(128, 4)
void gdn_wy_gram_rdna4_kernel(
        const float * __restrict__ qkv_conv,
        __half * __restrict__ KK_out,         // [n_k_heads, n_chunks, 64, 64]
        __half * __restrict__ QK_out,         // [n_k_heads, n_chunks, 64, 64]
        int conv_ch, int n_k_heads, int N) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef float    rdna_gdn_v8f __attribute__((ext_vector_type(8)));
    typedef _Float16 rdna_gdn_v8h __attribute__((ext_vector_type(8)));
    int kh = blockIdx.x, ch = blockIdx.y;
    int t0 = ch * 64, clen = min(64, N - t0);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int ln_r = lane & 15, ln_h = lane >> 4;
    int key_dim = n_k_heads * 128;
    int ti0 = wid * 16;
    size_t kc = (size_t)kh * gridDim.y + ch;

    alignas(16) __shared__ __half sK[64][136]; // 17,408 B (stride 272 B -> 0 conflict!)
    alignas(16) __shared__ union {
        __half sQ[64][72];                     //  9,216 B (stride 144 B -> 0 conflict!)
        __half sOut[64][72];                   //  9,216 B (total 26,624 B <= 32 KB -> 2 CTAs/CU!)
    } aux;

    // 1. Load K[t0..t0+63, 0..127]
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        int ti = idx >> 5, d4 = idx & 31;
        __half2 * dst2 = (__half2 *)&sK[ti][d4 * 4];
        if (ti < clen) {
            float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + ti) * conv_ch + key_dim + kh * 128 + d4 * 4);
            dst2[0] = __floats2half2_rn(v.x, v.y); dst2[1] = __floats2half2_rn(v.z, v.w);
        } else {
            dst2[0] = __floats2half2_rn(0.0f, 0.0f); dst2[1] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    __syncthreads();

    // 2. Lower-triangular KK = K @ K^T -> stage in aux.sOut -> 128-bit coalesced store to KK_out
#pragma unroll
    for (int tj_blk = 0; tj_blk < 4; ++tj_blk) {
        int tj0 = tj_blk * 16;
        if (tj_blk <= wid) {
            rdna_gdn_v8f acc = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                rdna_gdn_v8h va = RDNA_LD_V8H_16(&sK[ti0 + ln_r][kt * 16 + ln_h * 8]);
                rdna_gdn_v8h vb = RDNA_LD_V8H_16(&sK[tj0 + ln_r][kt * 16 + ln_h * 8]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) aux.sOut[ti0 + ln_h * 8 + i][tj0 + ln_r] = __float2half_rn(acc[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) aux.sOut[ti0 + ln_h * 8 + i][tj0 + ln_r] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();
    {
        uint4 * dst4 = (uint4 *)(KK_out + kc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, c8 = idx & 7;
            dst4[idx] = *(const uint4 *)__builtin_assume_aligned(&aux.sOut[r][c8 * 8], 16);
        }
    }
    __syncthreads();

    // 3. Lower-triangular QK = Q @ K^T in 2 passes (k_blk = 0, 64) -> stage in aux.sOut -> 128-bit coalesced store
    rdna_gdn_v8f QK_acc[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) QK_acc[b] = {0,0,0,0,0,0,0,0};
    for (int k_blk = 0; k_blk < 128; k_blk += 64) {
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int ti = idx >> 4, d4 = idx & 15;
            __half2 * dst2 = (__half2 *)&aux.sQ[ti][d4 * 4];
            if (ti < clen) {
                float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + ti) * conv_ch + kh * 128 + k_blk + d4 * 4);
                dst2[0] = __floats2half2_rn(v.x, v.y); dst2[1] = __floats2half2_rn(v.z, v.w);
            } else {
                dst2[0] = __floats2half2_rn(0.0f, 0.0f); dst2[1] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int tj_blk = 0; tj_blk < 4; ++tj_blk) {
            if (tj_blk <= wid) {
                int tj0 = tj_blk * 16;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    rdna_gdn_v8h vq = RDNA_LD_V8H_16(&aux.sQ[ti0 + ln_r][ks * 16 + ln_h * 8]);
                    rdna_gdn_v8h vk = RDNA_LD_V8H_16(&sK[tj0 + ln_r][k_blk + ks * 16 + ln_h * 8]);
                    QK_acc[tj_blk] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vq, vk, QK_acc[tj_blk]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tj_blk = 0; tj_blk < 4; ++tj_blk) {
        int tj0 = tj_blk * 16;
        if (tj_blk <= wid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) aux.sOut[ti0 + ln_h * 8 + i][tj0 + ln_r] = __float2half_rn(QK_acc[tj_blk][i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) aux.sOut[ti0 + ln_h * 8 + i][tj0 + ln_r] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();
    {
        uint4 * dst4 = (uint4 *)(QK_out + kc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, c8 = idx & 7;
            dst4[idx] = *(const uint4 *)__builtin_assume_aligned(&aux.sOut[r][c8 * 8], 16);
        }
    }
#endif
}

__global__ __launch_bounds__(128, 4)
void gdn_wy_prep_rdna4_kernel(
        const float  * __restrict__ qkv_conv,
        const float  * __restrict__ g_vec,
        const float  * __restrict__ beta_vec,
        const __half * __restrict__ KK_in,    // [n_k_heads, n_chunks, 64, 64]
        const __half * __restrict__ QK_in,    // [n_k_heads, n_chunks, 64, 64]
        float  * __restrict__ G_out,          // [n_v_heads, n_chunks, 64]
        __half * __restrict__ W_out,          // [n_v_heads, n_chunks, 64, 128]
        __half * __restrict__ U_out,          // [n_v_heads, n_chunks, 8, 4, 32, 8] (tile-packed v8h)
        __half * __restrict__ T_out,          // [n_v_heads, n_chunks, 64, 64]
        int conv_ch, int n_k_heads, int n_v_heads, bool grouped_heads, int N) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef float    rdna_gdn_v8f __attribute__((ext_vector_type(8)));
    typedef _Float16 rdna_gdn_v8h __attribute__((ext_vector_type(8)));
    int h = blockIdx.x, ch = blockIdx.y;
    int t0 = ch * 64, clen = min(64, N - t0);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int ln_r = lane & 15, ln_h = lane >> 4;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int ti0 = wid * 16;
    size_t hc = (size_t)h * gridDim.y + ch;
    size_t kc = (size_t)k_head * gridDim.y + ch;

    alignas(16) __shared__ __half sBuf[64][136]; // 17,408 B (stride 272 B -> 0 conflict!)
    alignas(16) __shared__ __half sA[64][72];    //  9,216 B (stride 144 B -> 0 conflict!)
    alignas(16) __shared__ union {
        float  fdiag[4][16][17];                 //  4,352 B (FP32 16x16 diag inv)
        __half htmp4[4][16][24];                 //  3,072 B
        struct {
            __half a00[32][40];                  //  2,560 B
            __half pcol[32][40];                 //  2,560 B
        } m32;                                   //  5,120 B
        __half bt32[32][72];                     //  4,608 B
        __half w64x32[64][40];                   //  5,120 B (total 32,512 B <= 32,768 B -> 2 CTAs/CU!)
    } aux;
    __shared__ float sG[64];
    __shared__ float sBeta[64];
    __shared__ float sExpG[64];
    constexpr float LOG2E = 1.4426950408889634f;

    if (tid < 64) {
        sG[tid]    = (tid < clen) ? g_vec[(size_t)(t0 + tid) * n_v_heads + h] : 0.0f;
        sBeta[tid] = (tid < clen) ? beta_vec[(size_t)(t0 + tid) * n_v_heads + h] : 0.0f;
    }
    // Load precomputed KK[64, 64] via coalesced 128-bit loads into sA[64][72]
    {
        const uint4 * src4 = (const uint4 *)(KK_in + kc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, c8 = idx & 7;
            *(uint4 *)__builtin_assume_aligned(&sA[r][c8 * 8], 16) = src4[idx];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += sG[i]; sG[i] = acc;
            sExpG[i] = exp2f(acc * LOG2E);
            G_out[hc * 64 + i] = acc;
        }
    }
    __syncthreads();

    // Scale KK into strict lower-triangular L = beta_i * exp(G_i - G_j) * KK_{ij}
    for (int tj_blk = 0; tj_blk <= wid; ++tj_blk) {
        int gc = tj_blk * 16 + ln_r;
        float Gj = sG[gc];
        if (tj_blk == wid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lr = ln_h * 8 + i, gr = ti0 + lr;
                float kk = __half2float(sA[gr][gc]);
                aux.fdiag[wid][lr][ln_r] = (lr > ln_r && gr < clen) ? (sBeta[gr] * exp2f((sG[gr] - Gj) * LOG2E) * kk) : ((lr == ln_r) ? 1.0f : 0.0f);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = ti0 + ln_h * 8 + i;
                float kk = __half2float(sA[gr][gc]);
                sA[gr][gc] = __float2half_rn((gr < clen) ? (sBeta[gr] * exp2f((sG[gr] - Gj) * LOG2E) * kk) : 0.0f);
            }
        }
    }
    for (int tj_blk = wid + 1; tj_blk < 4; ++tj_blk) {
        int gc = tj_blk * 16 + ln_r;
#pragma unroll
        for (int i = 0; i < 8; ++i) sA[ti0 + ln_h * 8 + i][gc] = __float2half_rn(0.0f);
    }

    // Parallel 4x16 exact FP32 unit lower-triangular diagonal inversion (0 CTA barriers!)
    for (int r = 1; r < 16; ++r) {
        float res = 0.0f;
        if (lane < r) {
            float sum = aux.fdiag[wid][r][lane];
            for (int k = lane + 1; k < r; ++k) sum = __fmaf_rn(aux.fdiag[wid][r][k], aux.fdiag[wid][k][lane], sum);
            res = -sum;
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < r) aux.fdiag[wid][r][lane] = res;
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lr = ln_h * 8 + i;
        sA[ti0 + lr][ti0 + ln_r] = __float2half_rn(aux.fdiag[wid][lr][ln_r]);
    }
    __syncthreads();

    // 16->32 block merge via WMMA
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lr = ln_h * 8 + i;
        aux.htmp4[wid][ln_r][lr] = sA[ti0 + lr][ti0 + ln_r];
    }
    __syncthreads();

    if (wid == 0 || wid == 1) {
        int hi = (wid == 0) ? 16 : 48, lo = (wid == 0) ? 0 : 32, d_lo = (wid == 0) ? 0 : 2;
        rdna_gdn_v8h vm  = RDNA_LD_V8H_16(&sA[hi + ln_r][lo + ln_h * 8]);
        rdna_gdn_v8h vd  = RDNA_LD_V8H_16(&aux.htmp4[d_lo][ln_r][ln_h * 8]);
        rdna_gdn_v8f p   = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vm, vd, (rdna_gdn_v8f){0,0,0,0,0,0,0,0});
        rdna_gdn_v8h ph  = { (_Float16)p[0], (_Float16)p[1], (_Float16)p[2], (_Float16)p[3],
                             (_Float16)p[4], (_Float16)p[5], (_Float16)p[6], (_Float16)p[7] };
        rdna_gdn_v8h vdr = RDNA_LD_V8H_16(&sA[hi + ln_r][hi + ln_h * 8]);
        rdna_gdn_v8f b   = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vdr, ph, (rdna_gdn_v8f){0,0,0,0,0,0,0,0});
#pragma unroll
        for (int i = 0; i < 8; ++i) sA[hi + ln_h * 8 + i][lo + ln_r] = __float2half_rn(-b[i]);
    }
    __syncthreads();

    // 32->64 block merge via WMMA -> sA[64][72] holds full A_inv = (I + L)^{-1}!
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        aux.m32.a00[c][r] = sA[r][c];
    }
    __syncthreads();
    {
        int rb = wid >> 1, cb = wid & 1;
        rdna_gdn_v8f p = {0,0,0,0,0,0,0,0};
        for (int kb = cb; kb < 2; ++kb) {
            rdna_gdn_v8h vm = RDNA_LD_V8H_16(&sA[32 + rb * 16 + ln_r][kb * 16 + ln_h * 8]);
            rdna_gdn_v8h va = RDNA_LD_V8H_16(&aux.m32.a00[cb * 16 + ln_r][kb * 16 + ln_h * 8]);
            p = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vm, va, p);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) aux.m32.pcol[cb * 16 + ln_r][rb * 16 + ln_h * 8 + i] = __float2half_rn(p[i]);
    }
    __syncthreads();
    {
        int rb = wid >> 1, cb = wid & 1;
        rdna_gdn_v8f b = {0,0,0,0,0,0,0,0};
        for (int kb = 0; kb <= rb; ++kb) {
            rdna_gdn_v8h va = RDNA_LD_V8H_16(&sA[32 + rb * 16 + ln_r][32 + kb * 16 + ln_h * 8]);
            rdna_gdn_v8h vp = RDNA_LD_V8H_16(&aux.m32.pcol[cb * 16 + ln_r][kb * 16 + ln_h * 8]);
            b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vp, b);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sA[32 + rb * 16 + ln_h * 8 + i][cb * 16 + ln_r] = __float2half_rn(-b[i]);
    }
    __syncthreads();

    // T_out = lower_tri(exp(G_i - G_j) * QK_in) using sBuf as scratch -> 128-bit coalesced load & store!
    {
        const uint4 * qk4 = (const uint4 *)(QK_in + kc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, c8 = idx & 7;
            *(uint4 *)__builtin_assume_aligned(&sBuf[r][c8 * 8], 16) = qk4[idx];
        }
        __syncthreads();
        for (int idx = tid; idx < 64 * 64; idx += 128) {
            int r = idx >> 6, c = idx & 63;
            sBuf[r][c] = __float2half_rn((r >= c && r < clen) ? (exp2f((sG[r] - sG[c]) * LOG2E) * __half2float(sBuf[r][c])) : 0.0f);
        }
        __syncthreads();
        uint4 * t4 = (uint4 *)(T_out + hc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3, c8 = idx & 7;
            t4[idx] = *(const uint4 *)__builtin_assume_aligned(&sBuf[r][c8 * 8], 16);
        }
        __syncthreads();
    }

    // Load K[t0..t0+63, 0..127] into sBuf[64][136] for W = A_inv @ (beta * exp(G) * K)
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        int ti = idx >> 5, d4 = idx & 31;
        __half2 * dst2 = (__half2 *)&sBuf[ti][d4 * 4];
        if (ti < clen) {
            float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + ti) * conv_ch + key_dim + k_head * 128 + d4 * 4);
            dst2[0] = __floats2half2_rn(v.x, v.y); dst2[1] = __floats2half2_rn(v.z, v.w);
        } else {
            dst2[0] = __floats2half2_rn(0.0f, 0.0f); dst2[1] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    __syncthreads();

    // W = A_inv @ (beta * exp(G) * K) -> stage 64x32 in aux.w64x32 -> 128-bit coalesced store!
    {
        __half * W_dst = W_out + hc * 64 * 128;
        for (int d_blk = 0; d_blk < 128; d_blk += 32) {
            for (int idx = tid; idx < 64 * 32; idx += 128) {
                int t = idx >> 5, ld = idx & 31;
                aux.bt32[ld][t] = __float2half_rn(__half2float(sBuf[t][d_blk + ld]) * (sBeta[t] * sExpG[t]));
            }
            __syncthreads();
            rdna_gdn_v8f acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
            for (int tj = 0; tj <= wid; ++tj) {
                rdna_gdn_v8h va  = RDNA_LD_V8H_16(&sA[ti0 + ln_r][tj * 16 + ln_h * 8]);
                rdna_gdn_v8h vb0 = RDNA_LD_V8H_16(&aux.bt32[0  + ln_r][tj * 16 + ln_h * 8]);
                rdna_gdn_v8h vb1 = RDNA_LD_V8H_16(&aux.bt32[16 + ln_r][tj * 16 + ln_h * 8]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb1, acc1);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = ti0 + ln_h * 8 + i;
                aux.w64x32[gr][0  + ln_r] = __float2half_rn(acc0[i]);
                aux.w64x32[gr][16 + ln_r] = __float2half_rn(acc1[i]);
            }
            __syncthreads();
            for (int idx = tid; idx < 64 * 4; idx += 128) {
                int r = idx >> 2, c8 = idx & 3;
                *(uint4 *)(W_dst + r * 128 + d_blk + c8 * 8) =
                    *(const uint4 *)__builtin_assume_aligned(&aux.w64x32[r][c8 * 8], 16);
            }
            __syncthreads();
        }
    }

    // U_raw = A_inv @ (beta * V) -> direct tile-packed 128-bit coalesced v8h store (0 extra LDS!)
    {
        rdna_gdn_v8h * U_tile = (rdna_gdn_v8h *)(U_out + hc * 64 * 128);
        for (int d_blk = 0; d_blk < 128; d_blk += 32) {
            for (int idx = tid; idx < 64 * 8; idx += 128) {
                int t = idx >> 3, ld4 = idx & 7;
                float bt = sBeta[t];
                if (t < clen) {
                    float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + t) * conv_ch + 2 * key_dim + h * 128 + d_blk + ld4 * 4);
                    aux.bt32[ld4 * 4 + 0][t] = __float2half_rn(v.x * bt);
                    aux.bt32[ld4 * 4 + 1][t] = __float2half_rn(v.y * bt);
                    aux.bt32[ld4 * 4 + 2][t] = __float2half_rn(v.z * bt);
                    aux.bt32[ld4 * 4 + 3][t] = __float2half_rn(v.w * bt);
                } else {
                    aux.bt32[ld4 * 4 + 0][t] = aux.bt32[ld4 * 4 + 1][t] = aux.bt32[ld4 * 4 + 2][t] = aux.bt32[ld4 * 4 + 3][t] = __float2half_rn(0.0f);
                }
            }
            __syncthreads();
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                rdna_gdn_v8f acc = {0,0,0,0,0,0,0,0};
                for (int tj = 0; tj <= wid; ++tj) {
                    rdna_gdn_v8h va = RDNA_LD_V8H_16(&sA[ti0 + ln_r][tj * 16 + ln_h * 8]);
                    rdna_gdn_v8h vb = RDNA_LD_V8H_16(&aux.bt32[dt * 16 + ln_r][tj * 16 + ln_h * 8]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
                }
                rdna_gdn_v8h uh = { (_Float16)acc[0], (_Float16)acc[1], (_Float16)acc[2], (_Float16)acc[3],
                                    (_Float16)acc[4], (_Float16)acc[5], (_Float16)acc[6], (_Float16)acc[7] };
                int d_tile = (d_blk >> 4) + dt;
                U_tile[(d_tile * 4 + wid) * 32 + lane] = uh;
            }
            __syncthreads();
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2)
void gdn_wy_state_rdna4_kernel(
        const float  * __restrict__ qkv_conv,
        const float  * __restrict__ G_in,
        const __half * __restrict__ W_in,
        const __half * __restrict__ U_in,     // tile-packed v8h [h, ch, 8, 4, 32, 8]
        const __half * __restrict__ T_in,
        float * __restrict__ s_state,
        float * __restrict__ s_out_raw,
        int conv_ch, int n_k_heads, int n_v_heads, bool grouped_heads, int N, int n_chunks) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef float    rdna_gdn_v8f __attribute__((ext_vector_type(8)));
    typedef _Float16 rdna_gdn_v8h __attribute__((ext_vector_type(8)));
    int h = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; // wid = 0..7 -> ALL 128 V-cols!
    int ln_r = lane & 15, ln_h = lane >> 4;
    int v_col = wid * 16 + ln_r;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int d_inner = n_v_heads * 128;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float GDN_SCALE = 0.08838834764831843f;

    float * S_row = s_state + ((size_t)h * 128 + v_col) * 128;
    rdna_gdn_v8f S_reg[8];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const float4 * sp4 = (const float4 *)(S_row + kt * 16 + ln_h * 8);
        float4 a = sp4[0], b = sp4[1];
        S_reg[kt] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    }

    alignas(16) __shared__ union {
        __half wq[64][136];   // 17,408 B
        __half t64[64][72];   //  9,216 B
        __half kt[128][72];   // 18,432 B
        float  o32[32][132];  // 16,896 B (stride 528 B = 16B aligned, 0 conflict!)
    } sm;
    __shared__ float sG[64];

    for (int ch = 0; ch < n_chunks; ++ch) {
        int t0 = ch * 64, clen = min(64, N - t0);
        size_t hc = (size_t)h * n_chunks + ch;

        if (tid < 64) sG[tid] = G_in[hc * 64 + tid];
        const uint4 * W4 = (const uint4 *)(W_in + hc * 64 * 128);
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int r = idx >> 4, c8 = idx & 15;
            *(uint4 *)__builtin_assume_aligned(&sm.wq[r][c8 * 8], 16) = W4[idx];
        }
        __syncthreads();

        rdna_gdn_v8h S_h[8];
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) S_h[kt][i] = (_Float16)S_reg[kt][i];
        }

        rdna_gdn_v8h U_h[4];
        const rdna_gdn_v8h * U_tile = (const rdna_gdn_v8h *)(U_in + hc * 64 * 128);
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            rdna_gdn_v8f ws = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                rdna_gdn_v8h vw = RDNA_LD_V8H_16(&sm.wq[tt * 16 + ln_r][kt * 16 + ln_h * 8]);
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vw, S_h[kt], ws);
            }
            rdna_gdn_v8h u_raw = U_tile[(wid * 4 + tt) * 32 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) U_h[tt][i] = (_Float16)((float)u_raw[i] - ws[i]);
        }
        __syncthreads();

        for (int idx = tid; idx < 64 * 32; idx += 256) {
            int ti = idx >> 5, d4 = idx & 31;
            __half2 * dst2 = (__half2 *)&sm.wq[ti][d4 * 4];
            if (ti < clen) {
                float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + ti) * conv_ch + k_head * 128 + d4 * 4);
                dst2[0] = __floats2half2_rn(v.x, v.y); dst2[1] = __floats2half2_rn(v.z, v.w);
            } else {
                dst2[0] = __floats2half2_rn(0.0f, 0.0f); dst2[1] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();

        rdna_gdn_v8f O_reg[4];
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            rdna_gdn_v8f qs = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                rdna_gdn_v8h vq = RDNA_LD_V8H_16(&sm.wq[tt * 16 + ln_r][kt * 16 + ln_h * 8]);
                qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vq, S_h[kt], qs);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) O_reg[tt][i] = qs[i] * exp2f(sG[tt * 16 + ln_h * 8 + i] * LOG2E);
        }
        __syncthreads();

        const uint4 * T4 = (const uint4 *)(T_in + hc * 64 * 64);
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int r = idx >> 3, c8 = idx & 7;
            *(uint4 *)__builtin_assume_aligned(&sm.t64[r][c8 * 8], 16) = T4[idx];
        }
        __syncthreads();

#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
#pragma unroll
            for (int tj = 0; tj <= tt; ++tj) {
                rdna_gdn_v8h vt = RDNA_LD_V8H_16(&sm.t64[tt * 16 + ln_r][tj * 16 + ln_h * 8]);
                O_reg[tt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt, U_h[tj], O_reg[tt]);
            }
        }
        __syncthreads();

        // Coalesced float4 (128-bit) store of s_out_raw via sm.o32[32][132] (2 x 32-token passes)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.o32[0  + ln_h * 8 + i][v_col] = O_reg[0][i] * GDN_SCALE;
            sm.o32[16 + ln_h * 8 + i][v_col] = O_reg[1][i] * GDN_SCALE;
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            int r = idx >> 5, c4 = idx & 31, gt = t0 + r;
            if (gt < N) *(float4 *)(s_out_raw + (size_t)gt * d_inner + h * 128 + c4 * 4) =
                *(const float4 *)__builtin_assume_aligned(&sm.o32[r][c4 * 4], 16);
        }
        __syncthreads();
        if (t0 + 32 < N) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm.o32[0  + ln_h * 8 + i][v_col] = O_reg[2][i] * GDN_SCALE;
                sm.o32[16 + ln_h * 8 + i][v_col] = O_reg[3][i] * GDN_SCALE;
            }
            __syncthreads();
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                int r = idx >> 5, c4 = idx & 31, gt = t0 + 32 + r;
                if (gt < N) *(float4 *)(s_out_raw + (size_t)gt * d_inner + h * 128 + c4 * 4) =
                    *(const float4 *)__builtin_assume_aligned(&sm.o32[r][c4 * 4], 16);
            }
            __syncthreads();
        }

        // State update: S_next = exp(G_last) * S + (exp(G_last - G_j) * K)^T @ U_h
        float G_last = sG[clen - 1];
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            int j = idx >> 5, r4 = idx & 31;
            if (j < clen) {
                float sc = exp2f((G_last - sG[j]) * LOG2E);
                float4 v = *(const float4 *)(qkv_conv + (size_t)(t0 + j) * conv_ch + key_dim + k_head * 128 + r4 * 4);
                sm.kt[r4 * 4 + 0][j] = __float2half_rn(v.x * sc);
                sm.kt[r4 * 4 + 1][j] = __float2half_rn(v.y * sc);
                sm.kt[r4 * 4 + 2][j] = __float2half_rn(v.z * sc);
                sm.kt[r4 * 4 + 3][j] = __float2half_rn(v.w * sc);
            } else {
                sm.kt[r4 * 4 + 0][j] = sm.kt[r4 * 4 + 1][j] = sm.kt[r4 * 4 + 2][j] = sm.kt[r4 * 4 + 3][j] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        float g_chunk_decay = exp2f(G_last * LOG2E);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) S_reg[kt][i] *= g_chunk_decay;
#pragma unroll
            for (int tj = 0; tj < 4; ++tj) {
                rdna_gdn_v8h vk = RDNA_LD_V8H_16(&sm.kt[kt * 16 + ln_r][tj * 16 + ln_h * 8]);
                S_reg[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vk, U_h[tj], S_reg[kt]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        float4 * sp4 = (float4 *)(S_row + kt * 16 + ln_h * 8);
        sp4[0] = make_float4(S_reg[kt][0], S_reg[kt][1], S_reg[kt][2], S_reg[kt][3]);
        sp4[1] = make_float4(S_reg[kt][4], S_reg[kt][5], S_reg[kt][6], S_reg[kt][7]);
    }
#endif
}
#undef RDNA_LD_V8H_16

__global__ __launch_bounds__(128, 4)
void batched_gdn_norm_gate_kernel(
        const float * __restrict__ s_out_raw, const float * __restrict__ z_gate,
        const float * __restrict__ ssm_norm, float * __restrict__ out, int d_inner, float eps) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    size_t off = (size_t)t * d_inner + h * 128 + tid;
    float ov = s_out_raw[off];
    float ss = warp_reduce_sum32(ov * ov);
    __shared__ float wr[4];
    if (lane == 0) wr[wid] = ss;
    __syncthreads();
    if (tid == 0) wr[0] = rsqrtf((wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    out[off] = ov * wr[0] * ssm_norm[tid] * silu_f(z_gate[off]);
}

// ============================================================================
// 4. Batched Full Attention (QKNorm + Partial RoPE + Paged KV Store + Causal Attend!)
// ============================================================================
template <int KV_KIND> // 0=q8_0, 1=rdna2, 2=rdna2_k4
__global__ __launch_bounds__(32, 16)
void batched_fa_qknorm_rope_kvstore_kernel(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
        int pos0, float * __restrict__ q_rot_out, uint8_t * const * __restrict__ page_table,
        int n_head, int n_kv, float freq_base, float eps) {
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    int pos = pos0 + t;
    int base_d = lane * 8;
    float inv_freq_step = -log2f(freq_base) * (2.0f / 64.0f);

    auto norm_rope_opt_rht = [&](const float * src, const float * nw, float (&x)[8]) {
        const float4 * s4 = (const float4 *)(src + base_d);
        const float4 * w4 = (const float4 *)(nw + base_d);
        float4 a = s4[0], b = s4[1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = __fmaf_rn(x[j], x[j], ss);
        float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 256.0f) + eps);
        float4 wa = w4[0], wb = w4[1];
        x[0] *= inv_rms * wa.x; x[1] *= inv_rms * wa.y; x[2] *= inv_rms * wa.z; x[3] *= inv_rms * wa.w;
        x[4] *= inv_rms * wb.x; x[5] *= inv_rms * wb.y; x[6] *= inv_rms * wb.z; x[7] *= inv_rms * wb.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float partner = __shfl_xor(x[j], 4, 32);
            if (lane < 8) {
                int pair = ((lane & 3) << 3) + j;
                float th = (float)pos * exp2f((float)pair * inv_freq_step);
                float st, ct;
                sincosf(th, &st, &ct);
                x[j] = (lane < 4) ? (x[j] * ct - partner * st) : (partner * st + x[j] * ct);
            }
        }
        if constexpr (KV_KIND != 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] *= kv_rht_sign(base_d + j);
            warp_fwht256(x, lane);
        }
    };

    if (h < n_head) {
        float q[8];
        norm_rope_opt_rht(q_buf + ((size_t)t * n_head + h) * 512, q_norm_w, q);
        float4 * dst4 = (float4 *)(q_rot_out + ((size_t)t * n_head + h) * 256 + base_d);
        dst4[0] = make_float4(q[0], q[1], q[2], q[3]);
        dst4[1] = make_float4(q[4], q[5], q[6], q[7]);
    } else {
        int kvh = h - n_head;
        float k[8], v[8];
        norm_rope_opt_rht(k_buf + ((size_t)t * n_kv + kvh) * 256, k_norm_w, k);
        const float4 * v4 = (const float4 *)(v_buf + ((size_t)t * n_kv + kvh) * 256 + base_d);
        float4 va = v4[0], vb = v4[1];
        v[0] = va.x; v[1] = va.y; v[2] = va.z; v[3] = va.w;
        v[4] = vb.x; v[5] = vb.y; v[6] = vb.z; v[7] = vb.w;

        int pg_i = pos / KV_PAGE_SIZE, t_pg = pos % KV_PAGE_SIZE;
        uint8_t * pg = page_table[pg_i];
        int slot = kvh * KV_PAGE_SIZE + t_pg;

        if constexpr (KV_KIND == 0) {
            KVQ8HeadTok * pg8 = (KVQ8HeadTok *)pg;
            KVQ8HeadTok & kh = pg8[(0 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
            KVQ8HeadTok & vh = pg8[(1 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
            // Q8_0 uses g=32 (4 consecutive lanes = 32 dims!)
            float ak = 0.0f, av = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) { ak = fmaxf(ak, fabsf(k[j])); av = fmaxf(av, fabsf(v[j])); }
            ak = fmaxf(ak, __shfl_xor(ak, 2, 32)); ak = fmaxf(ak, __shfl_xor(ak, 1, 32));
            av = fmaxf(av, __shfl_xor(av, 2, 32)); av = fmaxf(av, __shfl_xor(av, 1, 32));
            float dk = ak * (1.0f / 127.0f), dv = av * (1.0f / 127.0f);
            float inv_dk = (ak > 0.0f) ? (127.0f / ak) : 0.0f;
            float inv_dv = (av > 0.0f) ? (127.0f / av) : 0.0f;
            uint32_t k0 = (uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[0] * inv_dk))
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[1] * inv_dk)) << 8)
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[2] * inv_dk)) << 16)
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[3] * inv_dk)) << 24);
            uint32_t k1 = (uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[4] * inv_dk))
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[5] * inv_dk)) << 8)
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[6] * inv_dk)) << 16)
                        | ((uint32_t)(uint8_t)(int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[7] * inv_dk)) << 24);
            uint32_t v0 = (uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[0] * inv_dv))
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[1] * inv_dv)) << 8)
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[2] * inv_dv)) << 16)
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[3] * inv_dv)) << 24);
            uint32_t v1 = (uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[4] * inv_dv))
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[5] * inv_dv)) << 8)
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[6] * inv_dv)) << 16)
                        | ((uint32_t)(uint8_t)(int8_t)((av == 0.0f) ? 0 : (int)roundf(v[7] * inv_dv)) << 24);
            *(uint2 *)(kh.qs + base_d) = make_uint2(k0, k1);
            *(uint2 *)(vh.qs + base_d) = make_uint2(v0, v1);
            if ((lane & 3) == 0) { kh.d[lane >> 2] = __float2half(dk); vh.d[lane >> 2] = __float2half(dv); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= kv_rht_sign(base_d + j);
            warp_fwht256(v, lane);
            if constexpr (KV_KIND == 2) {
                KVRDNA4HeadTok * pg_k = (KVRDNA4HeadTok *)pg;
                KVRDNA2HeadTok * pg_v = (KVRDNA2HeadTok *)(pg + (size_t)n_kv * KV_PAGE_SIZE * sizeof(KVRDNA4HeadTok));
                quant_store_rdna4(k, lane, pg_k[slot]);
                quant_store_rdna2(v, lane, pg_v[slot]);
            } else {
                KVRDNA2HeadTok * pg_k = (KVRDNA2HeadTok *)pg;
                KVRDNA2HeadTok * pg_v = (KVRDNA2HeadTok *)(pg + (size_t)n_kv * KV_PAGE_SIZE * sizeof(KVRDNA2HeadTok));
                quant_store_rdna2(k, lane, pg_k[slot]);
                quant_store_rdna2(v, lane, pg_v[slot]);
            }
        }
    }
}

// Shared device helper: K RMSNorm + partial RoPE-64 + optional FWHT-256 + KV cache page store (1 head, 1 wave32)
template <int KV_KIND>
__device__ __forceinline__ void fa_kv_norm_rope_store_head(
        const float * __restrict__ k_src, const float * __restrict__ v_src,
        const float * __restrict__ k_norm_w, int pos,
        uint8_t * const * __restrict__ page_table, int n_kv, int kvh,
        float freq_base, float eps, int lane) {
    int base_d = lane * 8;
    float k[8], v[8];
    const float4 * ks4 = (const float4 *)(k_src + base_d);
    const float4 * kw4 = (const float4 *)(k_norm_w + base_d);
    float4 ka = ks4[0], kb = ks4[1];
    k[0] = ka.x; k[1] = ka.y; k[2] = ka.z; k[3] = ka.w;
    k[4] = kb.x; k[5] = kb.y; k[6] = kb.z; k[7] = kb.w;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = __fmaf_rn(k[j], k[j], ss);
    float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 256.0f) + eps);
    float4 wa = kw4[0], wb = kw4[1];
    k[0] *= inv_rms * wa.x; k[1] *= inv_rms * wa.y; k[2] *= inv_rms * wa.z; k[3] *= inv_rms * wa.w;
    k[4] *= inv_rms * wb.x; k[5] *= inv_rms * wb.y; k[6] *= inv_rms * wb.z; k[7] *= inv_rms * wb.w;
    float inv_freq_step = -log2f(freq_base) * (2.0f / 64.0f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float partner = __shfl_xor(k[j], 4, 32);
        if (lane < 8) {
            int pair = ((lane & 3) << 3) + j;
            float th = (float)pos * exp2f((float)pair * inv_freq_step);
            float st, ct;
            sincosf(th, &st, &ct);
            k[j] = (lane < 4) ? (k[j] * ct - partner * st) : (partner * st + k[j] * ct);
        }
    }
    if constexpr (KV_KIND != 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] *= kv_rht_sign(base_d + j);
        warp_fwht256(k, lane);
    }

    const float4 * vs4 = (const float4 *)(v_src + base_d);
    float4 va = vs4[0], vb = vs4[1];
    v[0] = va.x; v[1] = va.y; v[2] = va.z; v[3] = va.w;
    v[4] = vb.x; v[5] = vb.y; v[6] = vb.z; v[7] = vb.w;

    int pg_i = pos / KV_PAGE_SIZE, t_pg = pos % KV_PAGE_SIZE;
    uint8_t * pg = page_table[pg_i];
    int slot = kvh * KV_PAGE_SIZE + t_pg;

    if constexpr (KV_KIND == 0) {
        KVQ8HeadTok * pg8 = (KVQ8HeadTok *)pg;
        KVQ8HeadTok & kh = pg8[(0 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
        KVQ8HeadTok & vh = pg8[(1 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
        float ak = 0.0f, av = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { ak = fmaxf(ak, fabsf(k[j])); av = fmaxf(av, fabsf(v[j])); }
        ak = fmaxf(ak, __shfl_xor(ak, 2, 32)); ak = fmaxf(ak, __shfl_xor(ak, 1, 32));
        av = fmaxf(av, __shfl_xor(av, 2, 32)); av = fmaxf(av, __shfl_xor(av, 1, 32));
        float dk = ak * (1.0f / 127.0f), dv = av * (1.0f / 127.0f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kh.qs[base_d + j] = (int8_t)((ak == 0.0f) ? 0 : (int)roundf(k[j] / dk));
            vh.qs[base_d + j] = (int8_t)((av == 0.0f) ? 0 : (int)roundf(v[j] / dv));
        }
        if ((lane & 3) == 0) { kh.d[lane >> 2] = __float2half(dk); vh.d[lane >> 2] = __float2half(dv); }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= kv_rht_sign(base_d + j);
        warp_fwht256(v, lane);
        if constexpr (KV_KIND == 2) {
            KVRDNA4HeadTok * pg_k = (KVRDNA4HeadTok *)pg;
            KVRDNA2HeadTok * pg_v = (KVRDNA2HeadTok *)(pg + (size_t)n_kv * KV_PAGE_SIZE * sizeof(KVRDNA4HeadTok));
            quant_store_rdna4(k, lane, pg_k[slot]);
            quant_store_rdna2(v, lane, pg_v[slot]);
        } else {
            KVRDNA2HeadTok * pg_k = (KVRDNA2HeadTok *)pg;
            KVRDNA2HeadTok * pg_v = (KVRDNA2HeadTok *)(pg + (size_t)n_kv * KV_PAGE_SIZE * sizeof(KVRDNA2HeadTok));
            quant_store_rdna2(k, lane, pg_k[slot]);
            quant_store_rdna2(v, lane, pg_v[slot]);
        }
    }
}

// Batched KV-only store for MTP prompt warmup (grid = dim3(n_kv, N), block = 32; 0 Q, 0 FA!)
template <int KV_KIND>
__global__ __launch_bounds__(32, 8)
void batched_fa_kv_only_store_kernel(
        const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ k_norm_w, int pos0,
        uint8_t * const * __restrict__ page_table, int n_kv, float freq_base, float eps) {
    int kvh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    fa_kv_norm_rope_store_head<KV_KIND>(
        k_buf + ((size_t)t * n_kv + kvh) * 256,
        v_buf + ((size_t)t * n_kv + kvh) * 256,
        k_norm_w, pos0 + t, page_table, n_kv, kvh, freq_base, eps, lane);
}

// Single-token KV-only store taking device d_pos (hipGraph-safe! grid = n_kv, block = 32)
template <int KV_KIND>
__global__ __launch_bounds__(32, 8)
void fa_kv_only_store_single_kernel(
        const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ k_norm_w, const int32_t * __restrict__ d_pos,
        uint8_t * const * __restrict__ page_table, int n_kv, float freq_base, float eps) {
    int kvh = blockIdx.x, lane = threadIdx.x;
    fa_kv_norm_rope_store_head<KV_KIND>(
        k_buf + (size_t)kvh * 256,
        v_buf + (size_t)kvh * 256,
        k_norm_w, *d_pos, page_table, n_kv, kvh, freq_base, eps, lane);
}

// GQA-Tiled Batched Causal Prefill Attention over Paged KV Cache
// (grid = dim3(n_head / GQA, N), block = 32 -> 0 LDS, 0 barriers, 6x fewer KV reads on 27B + dp4a Q.K!)
template <int KV_KIND, int GQA> // KV_KIND: 0=q8_0, 1=rdna2, 2=rdna2_k4
__global__ __launch_bounds__(32, RDNA_KV_LAUNCH_MIN_BLOCKS * 2)
void batched_fa_causal_prefill_gqa_kernel(
        const float * __restrict__ q_rot, const float * __restrict__ q_buf,
        uint8_t * const * __restrict__ page_table, int pos0,
        float * __restrict__ out, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int q_pos = pos0 + t;
    int seq_len = q_pos + 1;
    int n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    constexpr uint32_t KV2_LUT = 0x81DA7F26u;
    constexpr float KV2_SCALE = LM2_HI * (1.0f / 127.0f);
    constexpr uint32_t LO_BITS = 0x3EE7D2AFu;
    constexpr uint32_t HI_BITS = 0x3FC15568u;
    int grp_i = lane >> 3;
    int q8_bi = lane >> 2;
    size_t v_byte_off = (size_t)n_kv * KV_PAGE_SIZE * ((KV_KIND == 2) ? sizeof(KVRDNA4HeadTok) : sizeof(KVRDNA2HeadTok));
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    int32_t q_lo[GQA], q_hi[GQA];
    int q_isum8[GQA];
    float dq[GQA], ov[GQA][8], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 * q4 = (const float4 *)(q_rot + ((size_t)t * n_head + qh_base + g) * 256 + lane * 8);
        float d_q;
        quantize_q_lane_i8(q4[0], q4[1], (KV_KIND == 0), q_lo[g], q_hi[g], d_q, q_isum8[g]);
        dq[g] = d_q * ((KV_KIND == 1) ? (LOG2E_OVER_16 * KV2_SCALE) : LOG2E_OVER_16);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[g][j] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    for (int pg_i = 0; pg_i < n_pages; ++pg_i) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_len - pg_pos0);
        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos);
        const uint8_t * pg = page_table[pg_i];
        for (int ti = 0; ti < t_end; ++ti) {
            float dk;
            uint32_t k_lo_u = 0, k_hi_u = 0;
            int k_lo_s = 0, k_hi_s = 0;
            if constexpr (KV_KIND == 0) {
                const KVQ8HeadTok & kh = ((const KVQ8HeadTok *)pg)[(0 * n_kv + kv_h) * KV_PAGE_SIZE + ti];
                dk = __half2float(kh.d[q8_bi]);
                int2 ki2 = *(const int2 *)(kh.qs + lane * 8);
                k_lo_s = ki2.x; k_hi_s = ki2.y;
            } else if constexpr (KV_KIND == 2) {
                const KVRDNA4HeadTok & kh = ((const KVRDNA4HeadTok *)pg)[kv_h * KV_PAGE_SIZE + ti];
                dk = __half2float(kh.d[grp_i]);
                uint32_t kb = kh.qs[lane];
                k_lo_u =  kb       & 0x0F0F0F0Fu;
                k_hi_u = (kb >> 4) & 0x0F0F0F0Fu;
            } else {
                const KVRDNA2HeadTok & kh = ((const KVRDNA2HeadTok *)pg)[kv_h * KV_PAGE_SIZE + ti];
                dk = __half2float(kh.d[grp_i]);
                uint32_t kb = kh.qs[lane];
                uint32_t s_lo = (kb & 0x03u) | ((kb & 0x0Cu) << 6) | ((kb & 0x30u) << 12) | ((kb & 0xC0u) << 18);
                uint32_t kbh  = kb >> 8;
                uint32_t s_hi = (kbh & 0x03u) | ((kbh & 0x0Cu) << 6) | ((kbh & 0x30u) << 12) | ((kbh & 0xC0u) << 18);
                k_lo_s = (int)__builtin_amdgcn_perm(0u, KV2_LUT, s_lo);
                k_hi_s = (int)__builtin_amdgcn_perm(0u, KV2_LUT, s_hi);
            }
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + ti, q_pos) : 0.0f;

            float al_g[GQA], p_g[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int idot;
                if constexpr (KV_KIND == 2) idot = dp4a_us(k_lo_u, q_lo[g], dp4a_us(k_hi_u, q_hi[g], 0)) - q_isum8[g];
                else                        idot = dp4a_ss(k_lo_s, q_lo[g], dp4a_ss(k_hi_s, q_hi[g], 0));
                float sc = warp_reduce_sum32((float)idot * (dk * dq[g]));
                if (f_bias != 0.0f) sc += f_bias;
                bool upd = (sc > m_run[g]);
                float mn = upd ? sc : m_run[g];
                float ev = exp2f(upd ? (m_run[g] - sc) : (sc - m_run[g]));
                al_g[g]  = upd ? ev : 1.0f;
                p_g[g]   = upd ? 1.0f : ev;
                l_run[g] = __fmaf_rn(l_run[g], al_g[g], p_g[g]);
                m_run[g] = mn;
            }

            float vv_f[8];
            if constexpr (KV_KIND == 0) {
                const KVQ8HeadTok & vh = ((const KVQ8HeadTok *)pg)[(1 * n_kv + kv_h) * KV_PAGE_SIZE + ti];
                float dv = __half2float(vh.d[q8_bi]);
                int2 vi2 = *(const int2 *)(vh.qs + lane * 8);
                const int8_t * vs = (const int8_t *)&vi2;
#pragma unroll
                for (int j = 0; j < 8; ++j) vv_f[j] = (float)vs[j] * dv;
            } else {
                const KVRDNA2HeadTok & vh = ((const KVRDNA2HeadTok *)(pg + v_byte_off))[kv_h * KV_PAGE_SIZE + ti];
                float dv = __half2float(vh.d[grp_i]);
                uint32_t vb = vh.qs[lane];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t c = (vb >> (2 * j)) & 3u;
                    vv_f[j] = __uint_as_float(((c & 1u) ? HI_BITS : LO_BITS) | ((c & 2u) << 30)) * dv;
                }
            }

#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float al = al_g[g], p = p_g[g];
#pragma unroll
                for (int j = 0; j < 8; ++j) ov[g][j] = __fmaf_rn(ov[g][j], al, p * vv_f[j]);
            }
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = qh_base + g;
        float inv_l = 1.0f / l_run[g];
        float o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = ov[g][j] * inv_l;
        if constexpr (KV_KIND != 0) {
            warp_fwht256(o, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] *= kv_rht_sign(lane * 8 + j);
        }
        const float4 * g4 = (const float4 *)(q_buf + ((size_t)t * n_head + qh) * 512 + 256 + lane * 8);
        float4 ga = g4[0], gb = g4[1];
        float gv[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
        float4 * dst4 = (float4 *)(out + ((size_t)t * n_head + qh) * 256 + lane * 8);
        dst4[0] = make_float4(o[0]/(1.0f+expf(-gv[0])), o[1]/(1.0f+expf(-gv[1])), o[2]/(1.0f+expf(-gv[2])), o[3]/(1.0f+expf(-gv[3])));
        dst4[1] = make_float4(o[4]/(1.0f+expf(-gv[4])), o[5]/(1.0f+expf(-gv[5])), o[6]/(1.0f+expf(-gv[6])), o[7]/(1.0f+expf(-gv[7])));
    }
}

// ============================================================================
// 4b. RDNA 4 (gfx12xx) FlashAttention-2 Native INT8 QK + FP16 PV WMMA Prefill
//     - ALL 3 KV formats (0=q8_0, 1=rdna2, 2=rdna2_k4) unpack directly into
//       exact signed INT8 in LDS (0 K float/FP16 dequant, 9.85 KB sK vs 16.9 KB,
//       40 VGPRs Q_i8+Q_sc vs 64 VGPRs -> 2x Q*K^T WMMA throughput & 0 spills!)
//     - 8x lower sV_T bank conflicts + wave-uniform PASTA AttnFocusTable!
// ============================================================================
template <int KV_KIND, int GQA_W, int TOK_WAVES>
__global__ __launch_bounds__(32 * GQA_W * TOK_WAVES, 1)
void batched_fa_causal_prefill_wmma_rdna4_kernel(
        const float * __restrict__ q_rot,
        const float * __restrict__ q_buf,
        uint8_t * const * __restrict__ page_table,
        int pos0,
        float * __restrict__ out,
        int n_head, int n_kv, int N,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef float    v8f __attribute__((ext_vector_type(8)));
    typedef _Float16 v8h __attribute__((ext_vector_type(8)));

    constexpr int NWAVES = GQA_W * TOK_WAVES;
    constexpr int BQ_TOK = TOK_WAVES * 16;
    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    constexpr uint32_t KV2_LUT = 0x81DA7F26u; // int8 {+38, +127, -38, -127}
    constexpr float KV2_SCALE = LM2_HI * (1.0f / 127.0f);

    int grp   = blockIdx.x;
    int q_blk = blockIdx.y;
    int tid   = threadIdx.x;
    int wid   = tid >> 5;
    int lane  = tid & 31;
    int ln_r  = lane & 15;
    int ln_h  = lane >> 4;

    int gh_local = wid / TOK_WAVES;
    int tw_local = wid % TOK_WAVES;
    int qh       = grp * GQA_W + gh_local;
    int kv_h     = qh / (n_head / n_kv);

    int t_q_wave0    = q_blk * BQ_TOK + tw_local * 16;
    int t_q          = t_q_wave0 + ln_r;
    bool q_valid     = (t_q < N);
    int g_pos_q      = pos0 + t_q;
    int max_pos_cta  = pos0 + min(N - 1, q_blk * BQ_TOK + BQ_TOK - 1);
    int max_pos_wave = pos0 + min(N - 1, t_q_wave0 + 15);
    int n_pages_cta  = (max_pos_cta / KV_PAGE_SIZE) + 1;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    rdna_v2i Q_i8[16];
    float    Q_sc[8];
    {
        const float * q_ptr = (t_q < N) ? (q_rot + ((size_t)t_q * n_head + qh) * 256) : nullptr;
        auto pack4_i8 = [](float x0, float x1, float x2, float x3, float inv) -> int {
            int q0 = max(-127, min(127, (int)rintf(x0 * inv)));
            int q1 = max(-127, min(127, (int)rintf(x1 * inv)));
            int q2 = max(-127, min(127, (int)rintf(x2 * inv)));
            int q3 = max(-127, min(127, (int)rintf(x3 * inv)));
            return (int)((uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                         ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
        };
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 a0 = make_float4(0,0,0,0), b0 = make_float4(0,0,0,0);
            float4 a1 = make_float4(0,0,0,0), b1 = make_float4(0,0,0,0);
            if (q_ptr) {
                const float4 * p0 = (const float4 *)(q_ptr + (g * 32 +  0 + ln_h * 8));
                const float4 * p1 = (const float4 *)(q_ptr + (g * 32 + 16 + ln_h * 8));
                a0 = p0[0]; b0 = p0[1];
                a1 = p1[0]; b1 = p1[1];
            }
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
            float am1 = fmaxf(
                fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))),
                fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            am = fmaxf(am, am1);
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            float d_q = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            Q_sc[g] = d_q * ((KV_KIND == 1) ? (LOG2E_OVER_16 * KV2_SCALE) : LOG2E_OVER_16);
            Q_i8[g * 2 + 0] = { pack4_i8(a0.x, a0.y, a0.z, a0.w, inv), pack4_i8(b0.x, b0.y, b0.z, b0.w, inv) };
            Q_i8[g * 2 + 1] = { pack4_i8(a1.x, a1.y, a1.z, a1.w, inv), pack4_i8(b1.x, b1.y, b1.z, b1.w, inv) };
        }
    }

    v8f O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f;
    float l_run = 0.0f;

    alignas(16) __shared__ union {
        struct {
            uint4  sK_i8[32][17];   // 8.7 KB: [t32][g*2 + ln_h] -> {dt0_lo, dt0_hi, dt1_lo, dt1_hi}
            float  sK_d[8][36];     // 1.15 KB: [g][t32], 16B aligned broadcast, 0 bank conflict
            __half sV_T[256][40];   // 20.5 KB (stride 80 B = 16B aligned) -> 30.3 KB total!
        } kv;
        float s_out[NWAVES][256];   // <= 12 KB
    } smem;

    constexpr uint32_t LO_BITS = 0x3EE7D2AFu;
    constexpr uint32_t HI_BITS = 0x3FC15568u;
    size_t v_byte_off = (size_t)n_kv * KV_PAGE_SIZE * ((KV_KIND == 2) ? sizeof(KVRDNA4HeadTok) : sizeof(KVRDNA2HeadTok));
    int grp_i  = lane >> 3;
    int q8_bi  = lane >> 2;
    int base_d = lane * 8;
    int col_u4  = q8_bi * 2 + (lane & 1);
    int half_u2 = (lane >> 1) & 1;

    for (int pg0 = 0; pg0 < n_pages_cta; pg0 += 2) {
#pragma unroll 1
        for (int t32 = wid; t32 < 32; t32 += NWAVES) {
            int pg_i = pg0 + (t32 >> 4);
            int t_pg = t32 & 15;
            int g_pos_k = pg_i * KV_PAGE_SIZE + t_pg;
            bool valid_k = (pg_i < n_pages_cta && g_pos_k <= max_pos_cta);
            int2 ki2 = make_int2(0, 0);
            float dk = 0.0f;
            if constexpr (KV_KIND == 0) {
                int2 vi2 = make_int2(0, 0);
                float dv = 0.0f;
                if (valid_k) {
                    const KVQ8HeadTok * pg8 = (const KVQ8HeadTok *)page_table[pg_i];
                    const KVQ8HeadTok & kh = pg8[(0 * n_kv + kv_h) * KV_PAGE_SIZE + t_pg];
                    const KVQ8HeadTok & vh = pg8[(1 * n_kv + kv_h) * KV_PAGE_SIZE + t_pg];
                    dk = __half2float(kh.d[q8_bi]);
                    dv = __half2float(vh.d[q8_bi]);
                    ki2 = *(const int2 *)(kh.qs + base_d);
                    vi2 = *(const int2 *)(vh.qs + base_d);
                }
                ((int2 *)&smem.kv.sK_i8[t32][col_u4])[half_u2] = ki2;
                if ((lane & 3) == 0) smem.kv.sK_d[q8_bi][t32] = dk;
                // Rotated j=(k+lane)&7 cuts 32-way sV_T bank conflict by 8x with 0 register array spill!
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int j = (k + lane) & 7;
                    uint32_t w = (j < 4) ? (uint32_t)vi2.x : (uint32_t)vi2.y;
                    int8_t sb = (int8_t)((w >> ((j & 3) * 8)) & 0xFFu);
                    smem.kv.sV_T[base_d + j][t32] = __float2half_rn((float)sb * dv);
                }
            } else {
                float dv = 0.0f;
                uint32_t vb = 0u;
                if (valid_k) {
                    const uint8_t * pg = page_table[pg_i];
                    int slot = kv_h * KV_PAGE_SIZE + t_pg;
                    if constexpr (KV_KIND == 2) {
                        const KVRDNA4HeadTok & kh = ((const KVRDNA4HeadTok *)pg)[slot];
                        dk = __half2float(kh.d[grp_i]);
                        uint32_t kb = kh.qs[lane];
                        uint32_t k_lo_u =  kb       & 0x0F0F0F0Fu;
                        uint32_t k_hi_u = (kb >> 4) & 0x0F0F0F0Fu;
                        ki2 = make_int2((int)rdna_unpack_q4i_4_to_i8(k_lo_u), (int)rdna_unpack_q4i_4_to_i8(k_hi_u));
                    } else {
                        const KVRDNA2HeadTok & kh = ((const KVRDNA2HeadTok *)pg)[slot];
                        dk = __half2float(kh.d[grp_i]);
                        uint32_t kb = kh.qs[lane];
                        uint32_t s_lo = (kb & 0x03u) | ((kb & 0x0Cu) << 6) | ((kb & 0x30u) << 12) | ((kb & 0xC0u) << 18);
                        uint32_t kbh  = kb >> 8;
                        uint32_t s_hi = (kbh & 0x03u) | ((kbh & 0x0Cu) << 6) | ((kbh & 0x30u) << 12) | ((kbh & 0xC0u) << 18);
                        ki2 = make_int2((int)__builtin_amdgcn_perm(0u, KV2_LUT, s_lo),
                                        (int)__builtin_amdgcn_perm(0u, KV2_LUT, s_hi));
                    }
                    const KVRDNA2HeadTok & vh = ((const KVRDNA2HeadTok *)(pg + v_byte_off))[slot];
                    dv = __half2float(vh.d[grp_i]);
                    vb = vh.qs[lane];
                }
                ((int2 *)&smem.kv.sK_i8[t32][col_u4])[half_u2] = ki2;
                if ((lane & 3) == 0) smem.kv.sK_d[q8_bi][t32] = dk;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int j = (k + lane) & 7;
                    uint32_t c = (vb >> (2 * j)) & 3u;
                    float vv_f = __uint_as_float(((c & 1u) ? HI_BITS : LO_BITS) | ((c & 2u) << 30));
                    smem.kv.sV_T[base_d + j][t32] = __float2half_rn(vv_f * dv);
                }
            }
        }
        __syncthreads();

        if (t_q_wave0 < N) {
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                int pg_i = pg0 + sub;
                int pg_pos0 = pg_i * KV_PAGE_SIZE;
                if (pg_i >= n_pages_cta || pg_pos0 > max_pos_wave) break;
                int kv_off = sub * 16;

                v8f S_acc = {0,0,0,0,0,0,0,0};
                const rdna_v8i z = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    uint4 vk = smem.kv.sK_i8[kv_off + ln_r][g * 2 + ln_h];
                    rdna_v2i vk0 = { (int)vk.x, (int)vk.y };
                    rdna_v2i vk1 = { (int)vk.z, (int)vk.w };
                    rdna_v8i ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vk0, true, Q_i8[g * 2 + 0], z, false);
                    ig          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vk1, true, Q_i8[g * 2 + 1], ig, false);
                    float qs = Q_sc[g];
                    float4 kd0 = *(const float4 *)__builtin_assume_aligned(&smem.kv.sK_d[g][kv_off + ln_h * 8 + 0], 16);
                    float4 kd1 = *(const float4 *)__builtin_assume_aligned(&smem.kv.sK_d[g][kv_off + ln_h * 8 + 4], 16);
                    S_acc[0] = __fmaf_rn((float)ig[0], qs * kd0.x, S_acc[0]);
                    S_acc[1] = __fmaf_rn((float)ig[1], qs * kd0.y, S_acc[1]);
                    S_acc[2] = __fmaf_rn((float)ig[2], qs * kd0.z, S_acc[2]);
                    S_acc[3] = __fmaf_rn((float)ig[3], qs * kd0.w, S_acc[3]);
                    S_acc[4] = __fmaf_rn((float)ig[4], qs * kd1.x, S_acc[4]);
                    S_acc[5] = __fmaf_rn((float)ig[5], qs * kd1.y, S_acc[5]);
                    S_acc[6] = __fmaf_rn((float)ig[6], qs * kd1.z, S_acc[6]);
                    S_acc[7] = __fmaf_rn((float)ig[7], qs * kd1.w, S_acc[7]);
                    __builtin_amdgcn_sched_barrier(0);
                }

                float m_tile = -1e30f;
                int kv_base = pg_pos0 + ln_h * 8;
                bool need_mask = (pg_pos0 + 15 > pos0 + t_q_wave0) || (t_q_wave0 + 15 >= N);
                if (need_mask) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float s = (q_valid && (kv_base + i <= g_pos_q)) ? S_acc[i] : -1e30f;
                        S_acc[i] = s; m_tile = fmaxf(m_tile, s);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        m_tile = fmaxf(m_tile, S_acc[i]);
                    }
                }

                bool sub_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + 16, max_pos_wave);
                if (sub_focus && q_valid) {
                    float q_len_add = 0.0f;
                    float gamma = focus->len_comp_gamma_ln;
                    if (gamma > 0.0f) {
                        float ratio = (float)(g_pos_q + 1) / fmaxf(1.0f, focus->ref_len);
                        if (ratio > 1.0f) q_len_add = gamma * log2f(ratio);
                    }
                    float cap = focus->max_boost_log2;
                    int n_sp = min(focus->n_spans, RDNA_MAX_FOCUS_SPANS);
                    auto add_focus_elem = [&](float s_el, int kp) -> float {
                        if (s_el <= -1e20f) return s_el;
                        float bv = 0.0f;
#pragma unroll 1
                        for (int si = 0; si < n_sp; ++si) {
                            int s0 = focus->spans[si].start;
                            int s1 = focus->spans[si].end;
                            int mq = (focus->spans[si].min_q_pos > s1) ? focus->spans[si].min_q_pos : s1;
                            if (g_pos_q >= mq && kp >= s0 && kp < s1) {
                                bv = fmaxf(bv, focus->spans[si].boost_log2);
                            }
                        }
                        if (bv > 0.0f) {
                            float eff = bv + q_len_add;
                            if (cap > 0.0f && eff > cap) eff = cap;
                            s_el += eff;
                            m_tile = fmaxf(m_tile, s_el);
                        }
                        return s_el;
                    };
#pragma unroll
                    for (int i = 0; i < 8; ++i) S_acc[i] = add_focus_elem(S_acc[i], kv_base + i);
                }
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

                float m_new = fmaxf(m_run, m_tile);
                float alpha = (m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
                v8h P_vec;
                float l_tile = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float p = (S_acc[i] > -1e20f) ? exp2f(S_acc[i] - m_new) : 0.0f;
                    l_tile += p; P_vec[i] = (_Float16)p;
                }
                l_tile += __shfl_xor(l_tile, 16, 32);
                l_run = l_run * alpha + l_tile;
                bool any_rescale = (__ballot(q_valid && (m_new > m_run)) != 0);
                m_run = m_new;

                if (any_rescale) {
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) O_acc[dt][i] *= alpha;
                    }
                }
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    v8h vv = *(const v8h *)__builtin_assume_aligned(&smem.kv.sV_T[dt * 16 + ln_r][kv_off + ln_h * 8], 16);
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, P_vec, O_acc[dt]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) O_acc[dt][i] *= inv_l;
    }

    float * my_out = smem.s_out[wid];
#pragma unroll 1
    for (int ql = 0; ql < 16; ++ql) {
        if (ln_r == ql) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d0 = dt * 16 + ln_h * 8;
                *(float4 *)(my_out + d0 + 0) = make_float4(O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3]);
                *(float4 *)(my_out + d0 + 4) = make_float4(O_acc[dt][4], O_acc[dt][5], O_acc[dt][6], O_acc[dt][7]);
            }
        }
        __builtin_amdgcn_wave_barrier();
        int t_out = t_q_wave0 + ql;
        if (t_out < N) {
            const float4 * s4 = (const float4 *)(my_out + base_d);
            float4 a = s4[0], b = s4[1];
            float o[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
            if constexpr (KV_KIND != 0) {
                warp_fwht256(o, lane);
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] *= kv_rht_sign(base_d + j);
            }
            const float4 * g4 = (const float4 *)(q_buf + ((size_t)t_out * n_head + qh) * 512 + 256 + base_d);
            float4 ga = g4[0], gb = g4[1];
            float4 * dst4 = (float4 *)(out + ((size_t)t_out * n_head + qh) * 256 + base_d);
            dst4[0] = make_float4(o[0]/(1.0f+expf(-ga.x)), o[1]/(1.0f+expf(-ga.y)), o[2]/(1.0f+expf(-ga.z)), o[3]/(1.0f+expf(-ga.w)));
            dst4[1] = make_float4(o[4]/(1.0f+expf(-gb.x)), o[5]/(1.0f+expf(-gb.y)), o[6]/(1.0f+expf(-gb.z)), o[7]/(1.0f+expf(-gb.w)));
        }
        __builtin_amdgcn_wave_barrier();
    }
#endif
}

// ============================================================================
// 5. Prefill Scratch Context & Batched Forward Runner (chunked up to 512 toks)
// ============================================================================
struct FP8Plan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    hipblasLtMatmulHeuristicResult_t algo{};
    bool valid = false;
};

struct PrefillWorkspace {
    rocblas_handle rb = nullptr;
    hipblasLtHandle_t hblt = nullptr;
    hipblasLtMatmulPreference_t lt_pref = nullptr;
    PrefillBackend backend = PP_BACKEND_FP16;
    bool use_fp8 = false;
    bool use_i8 = false;
    int max_chunk = 0;
    size_t total_bytes = 0;
    size_t f16_w_cap_elems = 0;       // Max FP16 dequant elements in d_w_slab (strip-tiled <= 40 MiB!)
    uint8_t * d_w_slab = nullptr;      // Sub-slab A: dequant weight buffer (<=85 MiB FP8; avoids WDDM >200 MiB shared-spill!)
    uint8_t * d_core_slab = nullptr;   // Sub-slab B: core activations + hipBLASLt ws (<=73 MiB)
    uint8_t * d_stage_slab = nullptr;  // Sub-slab C: union-aliased GDN / FA / FFN stage buffer (<=68 MiB)
    size_t stage_slab_bytes = 0;       // Capacity of d_stage_slab (reused for deterministic Split-K=2 when d_y==d_x!)

    __half  * d_w_f16 = nullptr;       // max body weight matrix dequantized to FP16 (FP16 mode)
    uint8_t * d_w_fp8 = nullptr;       // max body weight matrix dequantized to FP8 E4M3 (FP8 mode, 2x smaller!)
    float   * d_x = nullptr;           // [N, n_embd]
    __half  * d_x_norm_f16 = nullptr;  // [N, n_embd] (for GDN alpha/beta)
    __half  * d_x_rot_f16 = nullptr;   // [N, max_k] (rotated FP16 activation staging)
    uint8_t * d_x_rot_fp8 = nullptr;   // [N, max_k] (FP8 mode)
    int8_t  * d_x_rot_i8 = nullptr;    // [N, max_k] (i8-fused mode)
    float   * d_x_rot_i8_sc = nullptr; // [max_k/64, N] (or [max_k/32, N] for MiniCPM5)
    float   * d_x_rot_i8_sum = nullptr;// [max_k/32, N] (MiniCPM5 Q4_K per-group-32 fsum)
    uint32_t * d_x_amax_u32 = nullptr; // [chunk] (or [1] fp8) dynamic amax tracker
    uint32_t * d_x_amax_u32_alt = nullptr; // ping-pong [chunk] amax buffer (eliminates per-layer hipMemsetAsync!)
    int       amax_pp_slot = 0;
    int       amax_dirty[2] = {0, 0};
    float   * d_scale_one = nullptr;   // [1] = 1.0f for hipBLASLt A_SCALE_POINTER
    float   * d_scale_b = nullptr;     // [1] = amax/400 for hipBLASLt B_SCALE_POINTER
    void    * d_lt_ws = nullptr;       // hipBLASLt workspace (32 MiB)
    size_t    lt_ws_bytes = 32ULL * 1024 * 1024;
    std::unordered_map<uint64_t, FP8Plan> fp8_plans;

    float  * d_rms_scales = nullptr;  // [N]
    float  * d_gdn_qkv = nullptr;     // [N, conv_channels]
    float  * d_gdn_qkv_conv = nullptr;// [N, conv_channels]
    float  * d_gdn_gate = nullptr;    // [N, gdn_d_inner]
    float  * d_gdn_beta = nullptr;    // [N, n_v_heads]
    float  * d_gdn_g = nullptr;       // [N, n_v_heads]
    float  * d_gdn_s_out = nullptr;   // [N, gdn_d_inner]
    float  * d_gdn_norm_out = nullptr;// [N, gdn_d_inner]
    float  * d_gdn_wy_G  = nullptr;   // [n_v_heads, n_wy_ch, 64] (RDNA 4 WY tail in d_stage_slab)
    __half * d_gdn_wy_W  = nullptr;   // [n_v_heads, n_wy_ch, 64, 128]
    __half * d_gdn_wy_U  = nullptr;   // [n_v_heads, n_wy_ch, 64, 128] (tile-packed v8h)
    __half * d_gdn_wy_T  = nullptr;   // [n_v_heads, n_wy_ch, 64, 64]
    __half * d_gdn_wy_KK = nullptr;   // [n_k_heads, n_wy_ch, 64, 64] (aliases dead d_gdn_qkv!)
    __half * d_gdn_wy_QK = nullptr;   // [n_k_heads, n_wy_ch, 64, 64] (aliases dead d_gdn_qkv!)
    float  * d_fa_q = nullptr;        // [N, n_head * 2 * head_dim] (or [N, n_head * head_dim] for MiniCPM5)
    float  * d_fa_gate = nullptr;     // [N, n_head * head_dim] (MiniCPM5 separate attn_gate)
    float  * d_fa_k = nullptr;        // [N, n_kv * head_dim]
    float  * d_fa_v = nullptr;        // [N, n_kv * head_dim]
    float  * d_fa_q_rot = nullptr;    // [N, n_head * head_dim]
    float  * d_fa_out = nullptr;      // [N, n_head * head_dim]
    float  * d_ffn_gate = nullptr;    // [N, n_ff]
    float  * d_ffn_up = nullptr;      // [N, n_ff]
    float  * d_ffn_mid = nullptr;     // [N, n_ff]
    // MiniCPM5 MoE prefill buffers (union-aliased inside d_stage_slab; 0 VRAM overhead for non-MoE!)
    float    * d_pp_router_logits = nullptr; // [N, n_expert]
    int32_t  * d_pp_moe_idx       = nullptr; // [N, n_expert_used]
    float    * d_pp_moe_w         = nullptr; // [N, n_expert_used]
    int32_t  * d_pp_exp_counts    = nullptr; // [n_expert]
    int32_t  * d_pp_exp_offsets   = nullptr; // [n_expert + 1]
    int32_t  * d_pp_exp_cursors   = nullptr; // [n_expert]
    int32_t  * d_pp_total_tiles   = nullptr; // [1]
    int32_t  * d_pp_sorted_tok    = nullptr; // [N * n_expert_used]
    float    * d_pp_sorted_w      = nullptr; // [N * n_expert_used]
    int32_t  * d_pp_tok_to_sorted = nullptr; // [N * n_expert_used]
    int32_t  * d_pp_tile_exp      = nullptr; // [pp_max_tiles]
    int32_t  * d_pp_tile_soff     = nullptr; // [pp_max_tiles]
    int32_t  * d_pp_tile_ncnt     = nullptr; // [pp_max_tiles]
    float    * d_pp_moe_mid       = nullptr; // [N * n_expert_used, n_ff_exp]
    int8_t   * d_pp_moe_mid_i8    = nullptr; // [N * n_expert_used, n_ff_exp]
    float    * d_pp_moe_mid_sc    = nullptr; // [n_ff_exp / 32, N * n_expert_used]
    float    * d_pp_moe_mid_sum   = nullptr; // [n_ff_exp / 32, N * n_expert_used]
    float    * d_pp_shexp_mid     = nullptr; // [N, n_ff_exp]
    float    * d_pp_moe_down_out  = nullptr; // [N * n_expert_used, n_embd] (zero-atomic flat down output!)
    Q8Blk128 * d_pp_q8_embd       = nullptr; // [N, n_embd / 128] (portable / small-N MoE)
    Q8Blk128 * d_pp_q8_moe        = nullptr; // [N * (n_expert_used + 1), n_ff_exp / 128]
    float    * d_pp_splitk_tmp    = nullptr; // [N * 4, n_embd]
    int        pp_max_tiles       = 0;

    template <typename T>
    T * alloc(size_t count) {
        T * p = nullptr;
        size_t nb = count * sizeof(T);
        HIP_CHECK(hipMalloc(&p, nb));
        total_bytes += nb;
        return p;
    }

    const FP8Plan & get_fp8_plan(int M, int N, int K) {
        uint64_t key = ((uint64_t)M << 40) | ((uint64_t)N << 20) | (uint64_t)K;
        auto it = fp8_plans.find(key);
        if (it != fp8_plans.end()) return it->second;
        FP8Plan & pl = fp8_plans[key];
        HIPBLASLT_CHECK(hipblasLtMatmulDescCreate(&pl.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_one, sizeof(d_scale_one)));
        HIPBLASLT_CHECK(hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&pl.layA, HIP_R_8F_E4M3, K, M, K));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&pl.layB, HIP_R_8F_E4M3, K, N, K));
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutCreate(&pl.layC, HIP_R_32F,     M, N, M));
        int returned = 0;
        HIPBLASLT_CHECK(hipblasLtMatmulAlgoGetHeuristic(
            hblt, pl.desc, pl.layA, pl.layB, pl.layC, pl.layC, lt_pref, 1, &pl.algo, &returned));
        if (returned <= 0) {
            fprintf(stderr, "hipBLASLt FP8 E4M3 heuristic returned 0 algos for M=%d N=%d K=%d!\n", M, N, K);
            exit(1);
        }
        pl.valid = true;
        return pl;
    }

    void gemm_f16_tn(
            const __half * d_A_mk, const __half * d_B_nk, float * d_C_nm,
            int M, int N, int K, bool add_residual, hipStream_t s, int ldc = -1) {
        if (ldc <= 0) ldc = M;
        if (backend == PP_BACKEND_NATIVE || !rb) {
            dim3 bl(16, 16), gr((M + 63) / 64, (N + 63) / 64);
            native_f16_gemm_tn_kernel<<<gr, bl, 0, s>>>(d_A_mk, d_B_nk, d_C_nm, M, N, K, add_residual, ldc);
            return;
        }
        float alpha = 1.0f, beta = add_residual ? 1.0f : 0.0f;
        ROCBLAS_CHECK(rocblas_gemm_ex(
            rb, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K,
            &alpha,
            d_A_mk, rocblas_datatype_f16_r, K,
            d_B_nk, rocblas_datatype_f16_r, K,
            &beta,
            d_C_nm, rocblas_datatype_f32_r, ldc,
            d_C_nm, rocblas_datatype_f32_r, ldc,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }

    bool probe_fp8_support() {
        if (hipblasLtCreate(&hblt) != HIPBLAS_STATUS_SUCCESS || !hblt) return false;
        if (hipblasLtMatmulPreferenceCreate(&lt_pref) != HIPBLAS_STATUS_SUCCESS) return false;
        if (hipblasLtMatmulPreferenceSetAttribute(
                lt_pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)) != HIPBLAS_STATUS_SUCCESS)
            return false;
        // Probe a standard 64x64x64 FP8 E4M3 matmul heuristic without crashing if Tensile lib is absent!
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        hipblasLtMatmulHeuristicResult_t algo{};
        int returned = 0;
        bool ok = false;
        if (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS) {
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (hipblasLtMatrixLayoutCreate(&lA, HIP_R_8F_E4M3, 64, 64, 64) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&lB, HIP_R_8F_E4M3, 64, 64, 64) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&lC, HIP_R_32F,     64, 64, 64) == HIPBLAS_STATUS_SUCCESS) {
                if (hipblasLtMatmulAlgoGetHeuristic(hblt, desc, lA, lB, lC, lC, lt_pref, 1, &algo, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0)
                    ok = true;
            }
        }
        if (lC) (void)hipblasLtMatrixLayoutDestroy(lC);
        if (lB) (void)hipblasLtMatrixLayoutDestroy(lB);
        if (lA) (void)hipblasLtMatrixLayoutDestroy(lA);
        if (desc) (void)hipblasLtMatmulDescDestroy(desc);
        if (!ok) {
            if (lt_pref) { (void)hipblasLtMatmulPreferenceDestroy(lt_pref); lt_pref = nullptr; }
            if (hblt)    { (void)hipblasLtDestroy(hblt); hblt = nullptr; }
        }
        return ok;
    }

    bool probe_rocblas_support(hipStream_t stream) {
        if (rocblas_create_handle(&rb) != rocblas_status_success || !rb) { rb = nullptr; return false; }
        if (rocblas_set_stream(rb, stream) != rocblas_status_success) {
            (void)rocblas_destroy_handle(rb); rb = nullptr; return false;
        }
        __half * d_a = nullptr, * d_b = nullptr; float * d_c = nullptr;
        bool ok = false;
        if (hipMalloc(&d_a, 16 * 16 * 2) == hipSuccess &&
            hipMalloc(&d_b, 16 * 16 * 2) == hipSuccess &&
            hipMalloc(&d_c, 16 * 16 * 4) == hipSuccess) {
            (void)hipMemsetAsync(d_a, 0, 16 * 16 * 2, stream);
            (void)hipMemsetAsync(d_b, 0, 16 * 16 * 2, stream);
            (void)hipMemsetAsync(d_c, 0, 16 * 16 * 4, stream);
            float a1 = 1.0f, b0 = 0.0f;
            rocblas_status st = rocblas_gemm_ex(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                16, 16, 16, &a1,
                d_a, rocblas_datatype_f16_r, 16,
                d_b, rocblas_datatype_f16_r, 16, &b0,
                d_c, rocblas_datatype_f32_r, 16,
                d_c, rocblas_datatype_f32_r, 16,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            if (st == rocblas_status_success && hipStreamSynchronize(stream) == hipSuccess) ok = true;
        }
        if (d_a) (void)hipFree(d_a);
        if (d_b) (void)hipFree(d_b);
        if (d_c) (void)hipFree(d_c);
        if (!ok) { (void)rocblas_destroy_handle(rb); rb = nullptr; }
        return ok;
    }

    // mode_str: "auto" | "i8-fused" | "i8" | "fp8" | "fused" | "fp8-fused" | "fp8-lt" | "hipblaslt" | "fp16" | "native"
    void init(const RDNAModel & m, hipStream_t stream, const RDNAArchInfo & arch, int chunk = 512,
              const std::string & mode_str = "auto", int extra_max_k = 0, size_t extra_max_mat = 0) {
        if (!is_valid_pp_mode(mode_str)) {
            fprintf(stderr, "Error: Unknown --pp-mode '%s' (valid: auto | i8-fused | i8 | fp8-fused | fp8 | fp8-lt | fp16 | native)\n", mode_str.c_str());
            exit(1);
        }
        max_chunk = chunk;
        // On RDNA 4 auto mode: pure Q2U ({-3,-1,+1,+3} exact in FP8 E4M3) uses fp8-fused for peak speed;
        // LUT/high-precision formats (V4-64 / S4-8b / Q3G-PERM / Q4I / mixed DP) use i8-fused (0% LUT error,
        // 1.8x-7.5x lower logit drift than fp8-fused, 0 d_w_slab / 0 hipBLASLt workspace!).
        bool pure_q2u_body = (!m.layers.empty() && !m.is_minicpm5_moe);
        if (pure_q2u_body) {
            for (const auto & lw : m.layers) {
                if (lw.ffn_gate.type != RDNA_TYPE_Q2U || lw.ffn_up.type != RDNA_TYPE_Q2U || lw.ffn_down.type != RDNA_TYPE_Q2U ||
                    (lw.is_fa ? (lw.attn_q.type != RDNA_TYPE_Q2U || lw.attn_output.type != RDNA_TYPE_Q2U)
                              : (lw.attn_qkv.type != RDNA_TYPE_Q2U || lw.ssm_out.type != RDNA_TYPE_Q2U))) {
                    pure_q2u_body = false;
                    break;
                }
            }
        }
        bool has_ptq1 = (!m.layers.empty() && !m.is_minicpm5_moe && m.layers[0].ffn_gate.type == RDNA_TYPE_PTQ1_0);
        bool want_i8     = (mode_str == "i8" || mode_str == "i8-fused" || (mode_str == "auto" && arch.has_hw_fp8 && !pure_q2u_body));
        bool want_fused  = (mode_str == "fused" || mode_str == "fp8-fused" || mode_str == "fp8" || (mode_str == "auto" && arch.has_hw_fp8 && pure_q2u_body));
        bool want_fp8_lt = (mode_str == "fp8-lt" || mode_str == "hipblaslt");
        bool want_native = (mode_str == "native");
        if (has_ptq1 && (want_fused || want_fp8_lt)) {
            fprintf(stderr, "[RDNA-PREFILL] Note: PTQ1_0 uses exact signed INT8 {-1,0,+1} WMMA -> promoting %s to i8-fused.\n", mode_str.c_str());
            want_fused = false; want_fp8_lt = false; want_i8 = true;
        }
        if (m.is_minicpm5_moe && (want_fused || want_fp8_lt)) {
            fprintf(stderr, "[RDNA-PREFILL] Note: MiniCPM5 Q4_K/Q6_K uses exact INT8 WMMA -> promoting %s to i8-fused.\n", mode_str.c_str());
            want_fused = false; want_fp8_lt = false; want_i8 = true;
        }

        if ((want_i8 || want_fused || want_fp8_lt) && !arch.has_hw_fp8) {
            fprintf(stderr, "[RDNA-PREFILL] Note: Fused INT8/FP8 WMMA requires RDNA 4 (gfx12xx); detected %s (%s) -> falling back to FP16.\n",
                    arch.gcn_arch.c_str(), arch.gen_label.c_str());
            want_i8 = false; want_fused = false; want_fp8_lt = false;
        }

        if (want_native) {
            backend = PP_BACKEND_NATIVE;
        } else if (want_i8) {
            // Pure-HIP RDNA 4 Fused Exact INT8 WMMA: 0 d_w_slab, 0 BLAS, 0 LUT error!
            backend = PP_BACKEND_I8_FUSED;
        } else if (want_fused) {
            // Pure-HIP RDNA 4 Fused WMMA: 0 d_w_slab, 0 BLAS calls, 0 Tensile files needed at runtime!
            backend = PP_BACKEND_FP8_FUSED;
        } else {
            bool has_rb = probe_rocblas_support(stream);
            if (want_fp8_lt && probe_fp8_support()) {
                backend = PP_BACKEND_FP8;
            } else {
                if (want_fp8_lt) {
                    fprintf(stderr, "[RDNA-PREFILL] Note: hipBLASLt FP8 Tensile library unavailable for %s -> falling back.\n",
                            arch.gcn_arch.c_str());
                }
                if (has_rb) {
                    backend = PP_BACKEND_FP16;
                } else {
                    fprintf(stderr, "[RDNA-PREFILL] Note: rocBLAS FP16 Tensile unavailable for %s -> using pure-HIP native tiled GEMM!\n",
                            arch.gcn_arch.c_str());
                    backend = PP_BACKEND_NATIVE;
                }
            }
        }
        use_i8  = (backend == PP_BACKEND_I8_FUSED);
        use_fp8 = (backend == PP_BACKEND_FP8 || backend == PP_BACKEND_FP8_FUSED);
        bool need_w_slab = (backend != PP_BACKEND_FP8_FUSED && backend != PP_BACKEND_I8_FUSED);
        bool need_lt_ws  = (backend == PP_BACKEND_FP8);

        size_t max_mat = extra_max_mat;
        for (const auto & lw : m.layers) {
            auto chk = [&](const RDNAMatrix & mt) { max_mat = std::max(max_mat, (size_t)mt.M * mt.K); };
            if (m.is_minicpm5_moe) {
                chk(lw.attn_q); chk(lw.attn_gate); chk(lw.attn_k); chk(lw.attn_v); chk(lw.attn_output);
                if (!lw.is_moe) { chk(lw.ffn_gate); chk(lw.ffn_up); chk(lw.ffn_down); }
                else { chk(lw.ffn_gate_shexp); chk(lw.ffn_up_shexp); chk(lw.ffn_down_shexp); }
            } else {
                if (!lw.is_fa) { chk(lw.attn_qkv); chk(lw.attn_gate); chk(lw.ssm_out); }
                else { chk(lw.attn_q); chk(lw.attn_k); chk(lw.attn_v); chk(lw.attn_output); }
                chk(lw.ffn_gate); chk(lw.ffn_up); chk(lw.ffn_down);
            }
        }
        int max_k = std::max({2 * m.n_embd, m.gdn_d_inner, m.n_ff, m.n_ff_exp, m.n_head * m.head_dim, extra_max_k});

        // Split PrefillWorkspace into WDDM-friendly sub-slabs.
        // In PP_BACKEND_FP8_FUSED / PP_BACKEND_I8_FUSED, d_w_slab & d_lt_ws are COMPLETELY ELIMINATED!
        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        constexpr size_t F16_W_CAP_ELEMS = 20ULL * 1024ULL * 1024ULL; // 40.00 MiB FP16 strip cap
        f16_w_cap_elems = std::min(max_mat, std::max(F16_W_CAP_ELEMS, (size_t)64 * (size_t)max_k));
        size_t w_slab_bytes = need_w_slab
            ? (use_fp8 ? a256(max_mat * sizeof(uint8_t)) : a256(f16_w_cap_elems * sizeof(__half)))
            : 0;

        size_t c_off = 0;
        auto resv_c = [&](size_t bytes) -> size_t { size_t o = c_off; c_off += a256(bytes); return o; };
        size_t off_x_rot_fp8 = 0, off_amax = 0, off_s1 = 0, off_sb = 0, off_lt = 0;
        size_t off_x_rot_i8 = 0, off_x_rot_i8_sc = 0, off_x_rot_i8_sum = 0, off_x_rot_f16 = 0;
        if (use_i8) {
            off_x_rot_i8    = resv_c((size_t)chunk * max_k * sizeof(int8_t));
            if (m.is_minicpm5_moe) {
                off_x_rot_i8_sc  = resv_c((size_t)chunk * (max_k / 32) * sizeof(float));
                off_x_rot_i8_sum = resv_c((size_t)chunk * (max_k / 32) * sizeof(float));
            } else {
                off_x_rot_i8_sc  = resv_c((size_t)chunk * (max_k / 64) * sizeof(float));
            }
            off_amax        = resv_c(2ULL * (size_t)chunk * sizeof(uint32_t));
        } else if (use_fp8) {
            off_x_rot_fp8 = resv_c((size_t)chunk * max_k * sizeof(uint8_t));
            off_amax      = resv_c(sizeof(uint32_t));
            off_s1        = resv_c(sizeof(float));
            off_sb        = resv_c(sizeof(float));
            if (need_lt_ws) off_lt = resv_c(lt_ws_bytes);
        }
        size_t off_x          = resv_c((size_t)chunk * m.n_embd * sizeof(float));
        size_t off_x_norm_f16 = resv_c((size_t)chunk * m.n_embd * sizeof(__half));
        off_x_rot_f16         = resv_c((size_t)chunk * max_k * sizeof(__half));
        size_t off_rms        = resv_c((size_t)chunk * sizeof(float));
        size_t core_slab_bytes = c_off;

        // Non-overlapping stage union: GDN (+ RDNA 4 WY tail!) | FA | FFN | MoE (0 extra VRAM on non-MoE!)
        size_t g_qkv  = 0;
        size_t g_conv = a256((size_t)chunk * m.gdn_conv_channels * sizeof(float));
        size_t g_gate = g_conv + a256((size_t)chunk * m.gdn_conv_channels * sizeof(float));
        size_t g_beta = g_gate + a256((size_t)chunk * m.gdn_d_inner * sizeof(float));
        size_t g_g    = g_beta + a256((size_t)chunk * m.gdn_num_v_heads * sizeof(float));
        size_t gdn_sz = g_g    + a256((size_t)chunk * m.gdn_num_v_heads * sizeof(float));

        bool use_gdn_wy = (arch.has_hw_fp8 && chunk >= 64 && m.gdn_num_v_heads > 0 && m.gdn_num_k_heads > 0);
        size_t n_wy_ch  = (size_t)(chunk + 63) / 64;
        size_t g_wy_G = gdn_sz, g_wy_W = gdn_sz, g_wy_U = gdn_sz, g_wy_T = gdn_sz;
        size_t gdn_wy_sz = gdn_sz;
        if (use_gdn_wy) {
            g_wy_G    = gdn_sz;
            g_wy_W    = g_wy_G + a256((size_t)m.gdn_num_v_heads * n_wy_ch * 64 * sizeof(float));
            g_wy_U    = g_wy_W + a256((size_t)m.gdn_num_v_heads * n_wy_ch * 64 * 128 * sizeof(__half));
            g_wy_T    = g_wy_U + a256((size_t)m.gdn_num_v_heads * n_wy_ch * 64 * 128 * sizeof(__half));
            gdn_wy_sz = g_wy_T + a256((size_t)m.gdn_num_v_heads * n_wy_ch * 64 * 64  * sizeof(__half));
        }

        size_t f_q    = 0;
        size_t f_gate = m.is_minicpm5_moe ? a256((size_t)chunk * m.n_head * m.head_dim * sizeof(float)) : 0;
        size_t f_k    = m.is_minicpm5_moe ? (f_gate + a256((size_t)chunk * m.n_head * m.head_dim * sizeof(float)))
                                          : a256((size_t)chunk * m.n_head * 2 * m.head_dim * sizeof(float));
        size_t f_v    = f_k + a256((size_t)chunk * m.n_head_kv * m.head_dim * sizeof(float));
        size_t f_qrot = f_v + a256((size_t)chunk * m.n_head_kv * m.head_dim * sizeof(float));
        size_t f_out  = f_qrot + a256((size_t)chunk * m.n_head * m.head_dim * sizeof(float));
        size_t fa_sz  = f_out  + a256((size_t)chunk * m.n_head * m.head_dim * sizeof(float));

        size_t ff_gate = 0;
        size_t ff_up   = a256((size_t)chunk * m.n_ff * sizeof(float));
        size_t ffn_sz  = ff_up + a256((size_t)chunk * m.n_ff * sizeof(float));

        size_t moe_sz = 0;
        size_t m_rlog = 0, m_idx = 0, m_w = 0, m_cnt = 0, m_off = 0, m_cur = 0, m_tot = 0;
        size_t m_stok = 0, m_sw = 0, m_t2s = 0, m_texp = 0, m_tsoff = 0, m_tncnt = 0;
        size_t m_mid = 0, m_midi8 = 0, m_midsc = 0, m_midsum = 0, m_shmid = 0, m_dnout = 0;
        size_t m_q8e = 0, m_q8m = 0, m_sk = 0;
        if (m.is_minicpm5_moe) {
            size_t tot_a = (size_t)chunk * (size_t)m.n_expert_used;
            pp_max_tiles = (int)(tot_a / 32ULL) + m.n_expert + 4;
            size_t mo = 0;
            auto rm = [&](size_t nb) -> size_t { size_t o = mo; mo += a256(nb); return o; };
            m_rlog = rm((size_t)chunk * m.n_expert * sizeof(float));
            m_idx  = rm(tot_a * sizeof(int32_t));
            m_w    = rm(tot_a * sizeof(float));
            size_t after_route = mo;
            // Sub-union A: RDNA 4 Grouped INT8 WMMA MoE
            m_cnt    = rm((size_t)m.n_expert * sizeof(int32_t));
            m_off    = rm((size_t)(m.n_expert + 1) * sizeof(int32_t));
            m_cur    = rm((size_t)m.n_expert * sizeof(int32_t));
            m_tot    = rm(sizeof(int32_t));
            m_stok   = rm(tot_a * sizeof(int32_t));
            m_sw     = rm(tot_a * sizeof(float));
            m_t2s    = rm(tot_a * sizeof(int32_t));
            m_texp   = rm((size_t)pp_max_tiles * sizeof(int32_t));
            m_tsoff  = rm((size_t)pp_max_tiles * sizeof(int32_t));
            m_tncnt  = rm((size_t)pp_max_tiles * sizeof(int32_t));
            m_mid    = rm(tot_a * (size_t)m.n_ff_exp * sizeof(float));
            m_midi8  = rm(tot_a * (size_t)m.n_ff_exp * sizeof(int8_t));
            m_midsc  = rm(tot_a * (size_t)(m.n_ff_exp / 32) * sizeof(float));
            m_midsum = rm(tot_a * (size_t)(m.n_ff_exp / 32) * sizeof(float));
            m_shmid  = rm((size_t)chunk * (size_t)m.n_ff_exp * sizeof(float));
            m_dnout  = rm(tot_a * (size_t)m.n_embd * sizeof(float));
            size_t moe_wmma_sz = mo;
            // Sub-union B: Portable / small-N Q8 MoE (shares router_logits, moe_idx, moe_w!)
            mo = after_route;
            m_q8e = rm((size_t)chunk * (size_t)(m.n_embd / 128) * sizeof(Q8Blk128));
            m_q8m = rm((size_t)chunk * (size_t)(m.n_expert_used + 1) * (size_t)(m.n_ff_exp / 128) * sizeof(Q8Blk128));
            m_sk  = rm((size_t)chunk * 9ULL * (size_t)m.n_embd * sizeof(float));
            moe_sz = std::max(moe_wmma_sz, mo);
        }
        stage_slab_bytes = std::max({gdn_wy_sz, fa_sz, ffn_sz, moe_sz});

        total_bytes = w_slab_bytes + core_slab_bytes + stage_slab_bytes;
        if (w_slab_bytes > 0) HIP_CHECK(hipMalloc(&d_w_slab, w_slab_bytes));
        HIP_CHECK(hipMalloc(&d_core_slab, core_slab_bytes));
        HIP_CHECK(hipMalloc(&d_stage_slab, stage_slab_bytes));

        auto ptr_c = [&](size_t off) -> uint8_t * { return d_core_slab + off; };
        auto ptr_s = [&](size_t off) -> uint8_t * { return d_stage_slab + off; };
        if (use_i8) {
            d_x_rot_i8       = (int8_t   *)ptr_c(off_x_rot_i8);
            d_x_rot_i8_sc    = (float    *)ptr_c(off_x_rot_i8_sc);
            d_x_rot_i8_sum   = m.is_minicpm5_moe ? (float *)ptr_c(off_x_rot_i8_sum) : nullptr;
            d_x_amax_u32     = (uint32_t *)ptr_c(off_amax);
            d_x_amax_u32_alt = d_x_amax_u32 + chunk;
            amax_pp_slot     = 0;
            amax_dirty[0]    = 0;
            amax_dirty[1]    = 0;
            HIP_CHECK(hipMemset(d_x_amax_u32, 0, 2ULL * (size_t)chunk * sizeof(uint32_t)));
        } else if (use_fp8) {
            d_w_fp8      = need_w_slab ? (uint8_t *)d_w_slab : nullptr;
            d_x_rot_fp8  = (uint8_t  *)ptr_c(off_x_rot_fp8);
            d_x_amax_u32 = (uint32_t *)ptr_c(off_amax);
            d_scale_one  = (float    *)ptr_c(off_s1);
            d_scale_b    = (float    *)ptr_c(off_sb);
            d_lt_ws      = need_lt_ws ? (void *)ptr_c(off_lt) : nullptr;
            float one = 1.0f;
            HIP_CHECK(hipMemcpy(d_scale_one, &one, 4, hipMemcpyHostToDevice));
        } else {
            d_w_f16 = (__half *)d_w_slab;
        }
        d_x            = (float  *)ptr_c(off_x);
        d_x_norm_f16   = (__half *)ptr_c(off_x_norm_f16);
        d_x_rot_f16    = (__half *)ptr_c(off_x_rot_f16);
        d_rms_scales   = (float  *)ptr_c(off_rms);

        // GDN view (d_gdn_s_out aliases dead d_gdn_qkv; d_gdn_norm_out aliases dead d_gdn_qkv_conv!)
        d_gdn_qkv      = (float *)ptr_s(g_qkv);
        d_gdn_qkv_conv = (float *)ptr_s(g_conv);
        d_gdn_gate     = (float *)ptr_s(g_gate);
        d_gdn_beta     = (float *)ptr_s(g_beta);
        d_gdn_g        = (float *)ptr_s(g_g);
        d_gdn_s_out    = d_gdn_qkv;
        d_gdn_norm_out = d_gdn_qkv_conv;
        if (use_gdn_wy) {
            d_gdn_wy_G  = (float  *)ptr_s(g_wy_G);
            d_gdn_wy_W  = (__half *)ptr_s(g_wy_W);
            d_gdn_wy_U  = (__half *)ptr_s(g_wy_U);
            d_gdn_wy_T  = (__half *)ptr_s(g_wy_T);
            // KK + QK (<= 2 MiB on 27B) alias dead d_gdn_qkv (20 MiB) strictly before state kernel writes d_gdn_s_out!
            size_t gram_bytes = a256((size_t)m.gdn_num_k_heads * n_wy_ch * 64 * 64 * sizeof(__half));
            d_gdn_wy_KK = (__half *)ptr_s(g_qkv);
            d_gdn_wy_QK = (__half *)ptr_s(g_qkv + gram_bytes);
        }

        // FA view (shares d_stage_slab with GDN, FFN & MoE)
        d_fa_q         = (float *)ptr_s(f_q);
        d_fa_gate      = m.is_minicpm5_moe ? (float *)ptr_s(f_gate) : nullptr;
        d_fa_k         = (float *)ptr_s(f_k);
        d_fa_v         = (float *)ptr_s(f_v);
        d_fa_q_rot     = (float *)ptr_s(f_qrot);
        d_fa_out       = (float *)ptr_s(f_out);

        // FFN view (shares d_stage_slab with GDN, FA & MoE; d_ffn_mid writes in-place into d_ffn_gate!)
        d_ffn_gate     = (float *)ptr_s(ff_gate);
        d_ffn_up       = (float *)ptr_s(ff_up);
        d_ffn_mid      = d_ffn_gate;

        if (m.is_minicpm5_moe) {
            d_pp_router_logits = (float    *)ptr_s(m_rlog);
            d_pp_moe_idx       = (int32_t  *)ptr_s(m_idx);
            d_pp_moe_w         = (float    *)ptr_s(m_w);
            d_pp_exp_counts    = (int32_t  *)ptr_s(m_cnt);
            d_pp_exp_offsets   = (int32_t  *)ptr_s(m_off);
            d_pp_exp_cursors   = (int32_t  *)ptr_s(m_cur);
            d_pp_total_tiles   = (int32_t  *)ptr_s(m_tot);
            d_pp_sorted_tok    = (int32_t  *)ptr_s(m_stok);
            d_pp_sorted_w      = (float    *)ptr_s(m_sw);
            d_pp_tok_to_sorted = (int32_t  *)ptr_s(m_t2s);
            d_pp_tile_exp      = (int32_t  *)ptr_s(m_texp);
            d_pp_tile_soff     = (int32_t  *)ptr_s(m_tsoff);
            d_pp_tile_ncnt     = (int32_t  *)ptr_s(m_tncnt);
            d_pp_moe_mid       = (float    *)ptr_s(m_mid);
            d_pp_moe_mid_i8    = (int8_t   *)ptr_s(m_midi8);
            d_pp_moe_mid_sc    = (float    *)ptr_s(m_midsc);
            d_pp_moe_mid_sum   = (float    *)ptr_s(m_midsum);
            d_pp_shexp_mid     = (float    *)ptr_s(m_shmid);
            d_pp_moe_down_out  = (float    *)ptr_s(m_dnout);
            d_pp_q8_embd       = (Q8Blk128 *)ptr_s(m_q8e);
            d_pp_q8_moe        = (Q8Blk128 *)ptr_s(m_q8m);
            d_pp_splitk_tmp    = (float    *)ptr_s(m_sk);
        }
    }

    ~PrefillWorkspace() {
        for (auto & kv : fp8_plans) {
            if (kv.second.desc) (void)hipblasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.layA) (void)hipblasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) (void)hipblasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) (void)hipblasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (lt_pref)      (void)hipblasLtMatmulPreferenceDestroy(lt_pref);
        if (hblt)         (void)hipblasLtDestroy(hblt);
        if (rb)           (void)rocblas_destroy_handle(rb);
        if (d_stage_slab) (void)hipFree(d_stage_slab);
        if (d_core_slab)  (void)hipFree(d_core_slab);
        if (d_w_slab)     (void)hipFree(d_w_slab);
    }
};

template <bool APPLY_NORM>
static inline void prepare_rotated_x_prefill(
        const float * d_src, const float * d_norm, const float * d_signs, const float * d_rms_scales,
        PrefillWorkspace & pw, int N, int width, hipStream_t s, int hadamard_block = 512) {
    if (hadamard_block == 1024) {
        if (pw.use_i8) {
            batched_fwht1024_prefill_kernel<APPLY_NORM, false><<<dim3(width / 1024, N), 128, 0, s>>>(
                d_src, d_norm, d_signs, d_rms_scales, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, nullptr, width, N);
        } else {
            batched_fwht1024_prefill_kernel<APPLY_NORM, true><<<dim3(width / 1024, N), 128, 0, s>>>(
                d_src, d_norm, d_signs, d_rms_scales, nullptr, nullptr, pw.d_x_rot_f16, width, N);
        }
        return;
    }
    if (pw.use_i8) {
        int cur_slot  = pw.amax_pp_slot;
        int next_slot = cur_slot ^ 1;
        uint32_t * amax_cur  = (cur_slot  == 0) ? pw.d_x_amax_u32 : pw.d_x_amax_u32_alt;
        uint32_t * amax_next = (next_slot == 0) ? pw.d_x_amax_u32 : pw.d_x_amax_u32_alt;
        if (pw.amax_dirty[cur_slot] > 0) {
            HIP_CHECK(hipMemsetAsync(amax_cur, 0, (size_t)pw.amax_dirty[cur_slot] * sizeof(uint32_t), s));
            pw.amax_dirty[cur_slot] = 0;
        }
        batched_fwht512_to_f16_pertok_amax_kernel<APPLY_NORM><<<dim3(width / 512, N), 128, 0, s>>>(
            d_src, d_norm, d_signs, d_rms_scales, pw.d_x_rot_f16, width, amax_cur);
        f16_to_i8_pertok_kernel<<<dim3(((width >> 3) + 255) / 256, N), 256, 0, s>>>(
            pw.d_x_rot_f16, pw.d_x_rot_i8, amax_cur, pw.d_x_rot_i8_sc, width, amax_next);
        pw.amax_dirty[cur_slot] = N;
        if (N >= pw.amax_dirty[next_slot]) pw.amax_dirty[next_slot] = 0;
        pw.amax_pp_slot = next_slot;
    } else if (pw.use_fp8) {
        HIP_CHECK(hipMemsetAsync(pw.d_x_amax_u32, 0, 4, s));
        batched_fwht512_to_f16_kernel<APPLY_NORM><<<dim3(width / 512, N), 128, 0, s>>>(
            d_src, d_norm, d_signs, d_rms_scales, pw.d_x_rot_f16, width, pw.d_x_amax_u32);
        size_t n4 = ((size_t)N * width) >> 2;
        f16_to_fp8_scaled_kernel<<<(int)((n4 + 255) / 256), 256, 0, s>>>(
            pw.d_x_rot_f16, pw.d_x_rot_fp8, pw.d_x_amax_u32, pw.d_scale_b, n4);
    } else {
        batched_fwht512_to_f16_kernel<APPLY_NORM><<<dim3(width / 512, N), 128, 0, s>>>(
            d_src, d_norm, d_signs, d_rms_scales, pw.d_x_rot_f16, width, nullptr);
    }
}

static inline void prepare_swiglu_rotated_x_prefill(
        const float * d_gate, const float * d_up, const float * d_signs,
        PrefillWorkspace & pw, int N, int width, hipStream_t s, int hadamard_block = 512) {
    if (hadamard_block == 1024) {
        if (pw.use_i8) {
            batched_swiglu_fwht1024_prefill_kernel<false><<<dim3(width / 1024, N), 128, 0, s>>>(
                d_gate, d_up, d_signs, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, nullptr, width, N);
        } else {
            batched_swiglu_fwht1024_prefill_kernel<true><<<dim3(width / 1024, N), 128, 0, s>>>(
                d_gate, d_up, d_signs, nullptr, nullptr, pw.d_x_rot_f16, width, N);
        }
        return;
    }
    if (pw.use_i8) {
        int cur_slot  = pw.amax_pp_slot;
        int next_slot = cur_slot ^ 1;
        uint32_t * amax_cur  = (cur_slot  == 0) ? pw.d_x_amax_u32 : pw.d_x_amax_u32_alt;
        uint32_t * amax_next = (next_slot == 0) ? pw.d_x_amax_u32 : pw.d_x_amax_u32_alt;
        if (pw.amax_dirty[cur_slot] > 0) {
            HIP_CHECK(hipMemsetAsync(amax_cur, 0, (size_t)pw.amax_dirty[cur_slot] * sizeof(uint32_t), s));
            pw.amax_dirty[cur_slot] = 0;
        }
        batched_swiglu_fwht512_to_f16_pertok_amax_kernel<<<dim3(width / 512, N), 128, 0, s>>>(
            d_gate, d_up, d_signs, pw.d_x_rot_f16, width, amax_cur);
        f16_to_i8_pertok_kernel<<<dim3(((width >> 3) + 255) / 256, N), 256, 0, s>>>(
            pw.d_x_rot_f16, pw.d_x_rot_i8, amax_cur, pw.d_x_rot_i8_sc, width, amax_next);
        pw.amax_dirty[cur_slot] = N;
        if (N >= pw.amax_dirty[next_slot]) pw.amax_dirty[next_slot] = 0;
        pw.amax_pp_slot = next_slot;
    } else if (pw.use_fp8) {
        HIP_CHECK(hipMemsetAsync(pw.d_x_amax_u32, 0, 4, s));
        batched_swiglu_fwht512_to_f16_kernel<<<dim3(width / 512, N), 128, 0, s>>>(
            d_gate, d_up, d_signs, pw.d_x_rot_f16, width, pw.d_x_amax_u32);
        size_t n4 = ((size_t)N * width) >> 2;
        f16_to_fp8_scaled_kernel<<<(int)((n4 + 255) / 256), 256, 0, s>>>(
            pw.d_x_rot_f16, pw.d_x_rot_fp8, pw.d_x_amax_u32, pw.d_scale_b, n4);
    } else {
        batched_swiglu_fwht512_to_f16_kernel<<<dim3(width / 512, N), 128, 0, s>>>(
            d_gate, d_up, d_signs, pw.d_x_rot_f16, width, nullptr);
    }
}

// Fused Gate + Up -> SwiGLU dispatcher (4-wave 64M x 64N, 8 waves/SIMD, 0 spills!)
static inline bool dispatch_rdna_ffn_swiglu_fused(
        const RDNAMatrix & gate, const RDNAMatrix & up, const RDNAModel & m,
        PrefillWorkspace & pw, float * d_mid_f32, int N, hipStream_t s) {
    if (gate.type != up.type || gate.M != up.M || gate.K != up.K) return false;
    if (pw.backend == PP_BACKEND_I8_FUSED) {
        if (gate.type == RDNA_TYPE_Q4_K) {
            dim3 gr((gate.M + 63) / 64, (N + 63) / 64);
            fused_q4k_wmma_i8_swiglu_kernel<<<gr, 128, 0, s>>>(
                gate.soa, up.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, pw.d_x_rot_i8_sum,
                d_mid_f32, gate.M, N, gate.K);
            return true;
        }
        if (N <= 16) {
            dim3 gr(gate.M / 32, 1);
            switch (gate.type) {
                case RDNA_TYPE_V4_64:    fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_V4_64>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_v4_64_lut32_i8,   pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q2U:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q2U>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_S4_8B:    fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_S4_8B>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_s4_8b_shape16_i8, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q4I:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q4I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q3G_PERM><<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q8I:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q8I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q4A:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q4A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q6I:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q6I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q5A:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q5A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                case RDNA_TYPE_Q3A:      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q3A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
                default: return false;
            }
        }
        dim3 gr((gate.M + 63) / 64, (N + 63) / 64);
        switch (gate.type) {
            case RDNA_TYPE_V4_64:    fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_V4_64>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_v4_64_lut32_i8,   pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q2U:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q2U>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_S4_8B:    fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_S4_8B>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_s4_8b_shape16_i8, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q4I:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q4I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q3G_PERM><<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q8I:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q8I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q4A:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q4A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q6I:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q6I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q5A:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q5A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q3A:      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q3A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_PTQ1_0:   fused_ptq1_wmma_i8_swiglu_kernel<<<gr, 128, 0, s>>>(gate.soa, up.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_mid_f32, gate.M, N, gate.K); return true;
            default: return false;
        }
    }
    if (pw.backend == PP_BACKEND_FP8_FUSED) {
        dim3 gr((gate.M + 63) / 64, (N + 63) / 64);
        switch (gate.type) {
            case RDNA_TYPE_V4_64:    fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_V4_64>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_v4_64_lut32_fp8,   pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q2U:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q2U>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_S4_8B:    fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_S4_8B>   <<<gr, 128, 0, s>>>(gate.soa, up.soa, m.d_s4_8b_shape16_fp8, pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q4I:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q4I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q3G_PERM><<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q8I:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q8I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q4A:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q4A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q6I:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q6I>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q5A:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q5A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            case RDNA_TYPE_Q3A:      fused_rdna_wmma_fp8_swiglu_kernel<RDNA_TYPE_Q3A>     <<<gr, 128, 0, s>>>(gate.soa, up.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_mid_f32, gate.M, N, gate.K, gate.t_scale, up.t_scale); return true;
            default: return false;
        }
    }
    return false;
}

static inline void dispatch_rdna_gemm(
        const RDNAMatrix & mat, const RDNAModel & m,
        PrefillWorkspace & pw, float * d_y_f32, int N, bool add_residual, hipStream_t s) {
    if (pw.backend == PP_BACKEND_I8_FUSED) {
        if (mat.type == RDNA_TYPE_Q4_K || mat.type == RDNA_TYPE_Q6_K) {
            dim3 gr((mat.M + 63) / 64, (N + 63) / 64);
            if (mat.type == RDNA_TYPE_Q4_K) {
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q4_K><<<gr, 128, 0, s>>>(
                    mat.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, pw.d_x_rot_i8_sum, d_y_f32, mat.M, N, mat.K, add_residual);
            } else {
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q6_K><<<gr, 128, 0, s>>>(
                    mat.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, pw.d_x_rot_i8_sum, d_y_f32, mat.M, N, mat.K, add_residual);
            }
            return;
        }
        if (N <= 16) {
            dim3 gr(mat.M / 32, 1);
            switch (mat.type) {
                case RDNA_TYPE_V4_64:    fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_V4_64>   <<<gr, 128, 0, s>>>(mat.soa, m.d_v4_64_lut32_i8,   pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q2U:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q2U>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_S4_8B:    fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_S4_8B>   <<<gr, 128, 0, s>>>(mat.soa, m.d_s4_8b_shape16_i8, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q4I:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q4I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q3G_PERM><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q8I:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q8I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q4A:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q4A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q6I:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q6I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q5A:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q5A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_Q3A:      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q3A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
                case RDNA_TYPE_PTQ1_0:   fused_ptq1_wmma_i8_gemm_n16_kernel                    <<<gr, 128, 0, s>>>(mat.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, add_residual); break;
                default: fprintf(stderr, "Unsupported matrix type %u in Fused INT8 WMMA N16\n", mat.type); exit(1);
            }
            return;
        }
        dim3 gr((mat.M + 127) / 128, (N + 63) / 64);
        switch (mat.type) {
            case RDNA_TYPE_V4_64:    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_V4_64,    false><<<gr, 128, 0, s>>>(mat.soa, m.d_v4_64_lut32_i8,   pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q2U:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q2U,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_S4_8B:    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_S4_8B,    false><<<gr, 128, 0, s>>>(mat.soa, m.d_s4_8b_shape16_i8, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q4I:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4I,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3G_PERM, false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q8I:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q8I,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q4A:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4A,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q6I:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q6I,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q5A:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q5A,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q3A:      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3A,      false><<<gr, 128, 0, s>>>(mat.soa, nullptr,              pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_PTQ1_0: {
                size_t n_elems = (size_t)N * mat.M;
                bool use_sk2 = (N > 64 && d_y_f32 == pw.d_x && pw.d_stage_slab != nullptr &&
                                (mat.M / 128) <= 48 && (mat.K / 128) >= 80 && ((n_elems & 3ULL) == 0) &&
                                (2ULL * n_elems * sizeof(float) <= pw.stage_slab_bytes));
                if (use_sk2) {
                    dim3 gr2(gr.x, gr.y, 2);
                    float * d_part = (float *)pw.d_stage_slab;
                    fused_ptq1_wmma_i8_gemm_kernel<2, 1><<<gr2, 128, 0, s>>>(mat.soa, nullptr, nullptr, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_part, nullptr, nullptr, mat.M, 0, 0, N, mat.K, false);
                    prefill_splitk2_reduce_f32_kernel<<<(int)(((n_elems >> 2) + 255) / 256), 256, 0, s>>>(d_part, d_y_f32, n_elems, add_residual);
                } else {
                    fused_ptq1_wmma_i8_gemm_kernel<1, 1><<<gr, 128, 0, s>>>(mat.soa, nullptr, nullptr, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, d_y_f32, nullptr, nullptr, mat.M, 0, 0, N, mat.K, add_residual);
                }
                break;
            }
            default: fprintf(stderr, "Unsupported matrix type %u in Fused INT8 WMMA prefill\n", mat.type); exit(1);
        }
        return;
    }
    if (pw.backend == PP_BACKEND_FP8_FUSED) {
        dim3 gr((mat.M + 127) / 128, (N + 63) / 64);
        switch (mat.type) {
            case RDNA_TYPE_V4_64:    fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_V4_64>   <<<gr, 128, 0, s>>>(mat.soa, m.d_v4_64_lut32_fp8,   pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q2U:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q2U>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_S4_8B:    fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_S4_8B>   <<<gr, 128, 0, s>>>(mat.soa, m.d_s4_8b_shape16_fp8, pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q4I:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q4I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q3G_PERM: fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q3G_PERM><<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q8I:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q8I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q4A:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q4A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q6I:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q6I>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q5A:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q5A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            case RDNA_TYPE_Q3A:      fused_rdna_wmma_fp8_gemm_kernel<RDNA_TYPE_Q3A>     <<<gr, 128, 0, s>>>(mat.soa, nullptr,               pw.d_x_rot_fp8, pw.d_scale_b, d_y_f32, mat.M, N, mat.K, mat.t_scale, add_residual); break;
            default: fprintf(stderr, "Unsupported matrix type %u in Fused FP8 WMMA prefill\n", mat.type); exit(1);
        }
        return;
    }
    dim3 gr(mat.M / 32, mat.K / 256), bl(32, 4);
    if (pw.use_fp8) {
        float w_div = rdna_fp8_w_div(mat.type);
        float inv_w_div = 1.0f / w_div;
        switch (mat.type) {
            case RDNA_TYPE_V4_64:    dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_V4_64>   <<<gr, bl, 0, s>>>(mat.soa, m.d_v4_64_lut32,   pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q2U:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q2U>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_S4_8B:    dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_S4_8B>   <<<gr, bl, 0, s>>>(mat.soa, m.d_s4_8b_shape16, pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q4I:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q4I>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q3G_PERM: dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q3G_PERM><<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q8I:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q8I>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q4A:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q4A>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q6I:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q6I>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q5A:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q5A>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            case RDNA_TYPE_Q3A:      dequant_rdna_soa_to_fp8_kernel<RDNA_TYPE_Q3A>     <<<gr, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_fp8, mat.M, mat.K, inv_w_div); break;
            default: fprintf(stderr, "Unsupported matrix type %u in FP8 prefill\n", mat.type); exit(1);
        }
        const FP8Plan & pl = pw.get_fp8_plan(mat.M, N, mat.K);
        float alpha = mat.t_scale * w_div, beta = add_residual ? 1.0f : 0.0f;
        HIPBLASLT_CHECK(hipblasLtMatmul(
            pw.hblt, pl.desc, &alpha,
            pw.d_w_fp8, pl.layA,
            pw.d_x_rot_fp8, pl.layB,
            &beta,
            d_y_f32, pl.layC,
            d_y_f32, pl.layC,
            &pl.algo.algo, pw.d_lt_ws, pw.lt_ws_bytes, s));
    } else {
        int strip_m = (int)((pw.f16_w_cap_elems / (size_t)mat.K) & ~63ULL);
        if (strip_m < 32) strip_m = 32;
        if (strip_m > mat.M) strip_m = mat.M;
        for (int m0 = 0; m0 < mat.M; m0 += strip_m) {
            int mc = std::min(strip_m, mat.M - m0);
            dim3 gr_s(mc / 32, mat.K / 256);
            int tile0 = m0 >> 5;
            switch (mat.type) {
                case RDNA_TYPE_V4_64:    dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_V4_64>   <<<gr_s, bl, 0, s>>>(mat.soa, m.d_v4_64_lut32,   pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q2U:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q2U>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_S4_8B:    dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_S4_8B>   <<<gr_s, bl, 0, s>>>(mat.soa, m.d_s4_8b_shape16, pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q4I:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q4I>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q3G_PERM: dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q3G_PERM><<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q8I:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q8I>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q4A:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q4A>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q6I:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q6I>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q5A:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q5A>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_Q3A:      dequant_rdna_soa_to_f16_kernel<RDNA_TYPE_Q3A>     <<<gr_s, bl, 0, s>>>(mat.soa, nullptr,           pw.d_w_f16, mc, mat.K, mat.t_scale, tile0); break;
                case RDNA_TYPE_PTQ1_0:   dequant_ptq1_0_soa_to_f16_kernel                  <<<dim3(mc / 32, mat.K / 128), 32, 0, s>>>(mat.soa, pw.d_w_f16, mc, mat.K, tile0); break;
                case RDNA_TYPE_Q4_K:     dequant_kquant_soa_to_f16_kernel<RDNA_TYPE_Q4_K>  <<<dim3(mc / 32, mat.K / 256), dim3(32, 8), 0, s>>>(mat.soa, pw.d_w_f16, mc, mat.K, tile0); break;
                case RDNA_TYPE_Q6_K:     dequant_kquant_soa_to_f16_kernel<RDNA_TYPE_Q6_K>  <<<dim3(mc / 32, mat.K / 256), dim3(32, 8), 0, s>>>(mat.soa, pw.d_w_f16, mc, mat.K, tile0); break;
                default: fprintf(stderr, "Unsupported matrix type %u in prefill\n", mat.type); exit(1);
            }
            pw.gemm_f16_tn(pw.d_w_f16, pw.d_x_rot_f16, d_y_f32 + m0, mc, N, mat.K, add_residual, s, mat.M);
        }
    }
}

static inline void dispatch_rdna_gemm_2(
        const RDNAMatrix & m0, float * y0,
        const RDNAMatrix & m1, float * y1,
        const RDNAModel & m, PrefillWorkspace & pw, int N, hipStream_t s) {
    if (pw.backend == PP_BACKEND_I8_FUSED && N > 16 &&
        m0.type == RDNA_TYPE_PTQ1_0 && m1.type == RDNA_TYPE_PTQ1_0 &&
        m0.K == m1.K && (m0.M & 127) == 0 && (m1.M & 127) == 0) {
        dim3 gr((m0.M + m1.M) / 128, (N + 63) / 64);
        fused_ptq1_wmma_i8_gemm_kernel<1, 2><<<gr, 128, 0, s>>>(
            m0.soa, m1.soa, nullptr, pw.d_x_rot_i8, pw.d_x_rot_i8_sc,
            y0, y1, nullptr, m0.M, m1.M, 0, N, m0.K, false);
        return;
    }
    dispatch_rdna_gemm(m0, m, pw, y0, N, false, s);
    dispatch_rdna_gemm(m1, m, pw, y1, N, false, s);
}

static inline void dispatch_rdna_gemm_3(
        const RDNAMatrix & m0, float * y0,
        const RDNAMatrix & m1, float * y1,
        const RDNAMatrix & m2, float * y2,
        const RDNAModel & m, PrefillWorkspace & pw, int N, hipStream_t s) {
    if (pw.backend == PP_BACKEND_I8_FUSED && N > 16 &&
        m0.type == RDNA_TYPE_PTQ1_0 && m1.type == RDNA_TYPE_PTQ1_0 && m2.type == RDNA_TYPE_PTQ1_0 &&
        m0.K == m1.K && m0.K == m2.K &&
        (m0.M & 127) == 0 && (m1.M & 127) == 0 && (m2.M & 127) == 0) {
        dim3 gr((m0.M + m1.M + m2.M) / 128, (N + 63) / 64);
        fused_ptq1_wmma_i8_gemm_kernel<1, 3><<<gr, 128, 0, s>>>(
            m0.soa, m1.soa, m2.soa, pw.d_x_rot_i8, pw.d_x_rot_i8_sc,
            y0, y1, y2, m0.M, m1.M, m2.M, N, m0.K, false);
        return;
    }
    dispatch_rdna_gemm(m0, m, pw, y0, N, false, s);
    dispatch_rdna_gemm(m1, m, pw, y1, N, false, s);
    dispatch_rdna_gemm(m2, m, pw, y2, N, false, s);
}
