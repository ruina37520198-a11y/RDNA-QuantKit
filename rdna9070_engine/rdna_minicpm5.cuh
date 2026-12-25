#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_wmma_i8.cuh"
#include "rdna_moe_cpu.cuh"

// ============================================================================
// MiniCPM5-15B-A2.5B Native AMD RDNA 4 / RDNA 1-3.5 HIP Engine Kernels
//
// Architecture (openbmb/MiniCPM5-15B-A2.5B, general.architecture="minicpm5_moe"):
//   - 28 layers: Layer 0 = Dense SwiGLU (ff=8192); Layers 1..27 = MoE
//     (160 routed experts, top-16, sigmoid + exp_probs_b bias, norm * 3.66,
//      + 1 ungated shared expert, ff_exp=512).
//   - All 28 layers use Gated Full Attention: 32 Q heads / 2 KV heads (16:1 GQA),
//     head_dim=128, full 128-dim NEOX split-half RoPE (freq_base=5e6), NO QK-norm,
//     separate attn_gate projection -> attn_out * sigmoid(attn_gate).
//   - Zero-conversion direct GGML Q4_K (type 12) + Q6_K (type 14) Wave32 SoA:
//       * Q4_K: 36 u32 / 256w (0 extra VRAM!), 6-op bitwise scale/min unpack,
//               1-cycle dp4a_us decode + exact INT8 WMMA prefill.
//       * Q6_K: 53 u32 / 256w (+0.95%), 4-op zero-mul u6->s6 int8x4 unpack
//               -> dp4a_ss decode + exact 16-elem-aligned INT8 WMMA prefill.
//   - Fused decode kernels:
//       * 1-CTA Fused RMSNorm -> Q8Blk128 (+ optional FP32 x_norm for router)
//       * Fused Q+Gate+K(+V) Q4_K GEMV (K=1 & K=3)
//       * 0-LDS 0-Barrier 128-dim NEOX RoPE + Compact KVQ8HeadTok128 (136 B)
//       * GQA=8 Split-KV FlashDecoding -> Direct Q8Blk128 output (0 DRAM roundtrip!)
//       * Fused 17-Expert Gate+Up+SwiGLU -> Direct Q8Blk128 (all 16+1 experts!)
//       * Deterministic 17-Expert Weighted Down + Residual Add (0 atomicAdd!)
//   - Hardware-limit RDNA 4 Prefill:
//       * Conflict-free head_dim=128 FlashAttention WMMA (sK[32][136], sV_T[128][40])
//       * Exact Q4_K / Q6_K INT8 WMMA GEMM + Fused Q4_K SwiGLU WMMA
//       * GPU Counting-Sort + Zero-Sync Grouped MoE INT8 WMMA (64M x 32N)
//       * Portable non-RDNA4 fallback across all 7 RDNA generations (0 spills!)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 20)
    #define RDNA_MCPM_K3_MIN_WAVES 4
#elif defined(__HIP_DEVICE_COMPILE__) && ( \
        ((RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 30)) || \
        defined(__gfx1102__) || defined(__gfx1103__) || \
        defined(__gfx1150__) || defined(__gfx1152__) || defined(__gfx1153__))
    #define RDNA_MCPM_K3_MIN_WAVES 8
#else
    #define RDNA_MCPM_K3_MIN_WAVES 12
#endif

// Compact 136-byte Q8_0 KV token for head_dim=128 (4 subblocks x 32 dims; 2x smaller than head_dim=256!)
struct __align__(8) KVQ8HeadTok128 {
    int8_t qs[128];
    __half d[4];
};
static_assert(sizeof(KVQ8HeadTok128) == 136, "KVQ8HeadTok128 must be 136 bytes");

static constexpr float MCPM_LOG2E_OVER_SQRT128 = 0.12751743101500037f; // log2(e) / sqrt(128)

// ============================================================================
// 1. Core Bit-Exact Helpers (Q6_K u6->s6, Q4_K scale/min unpack, Q8 quant)
// ============================================================================

// Convert 4 unsigned 6-bit ints [0..63] in bytes -> exact signed int8x4 [-32..+31]
// Zero quarter-rate v_mul_lo_u32, zero cross-byte carry: 4 full-rate 1-cycle VALU ops!
__device__ __forceinline__ uint32_t mcpm_u6_to_s6_i8x4(uint32_t u) {
    uint32_t s = (~u) & 0x20202020u;
    return (u & 0x1F1F1F1Fu) | s | (s << 1) | (s << 2);
}

__device__ __forceinline__ void mcpm_unpack_q4k_scales(
        uint32_t s0, uint32_t s1, uint32_t s2,
        uint32_t & sc03, uint32_t & m03, uint32_t & sc47, uint32_t & m47) {
    sc03 =  s0       & 0x3F3F3F3Fu;
    m03  =  s1       & 0x3F3F3F3Fu;
    sc47 = (s2       & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    m47  = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

// 1 Wave32 warp (32 lanes = 32 elems) -> 1 subblock of Q8Blk128
__device__ __forceinline__ void mcpm_warp_quant_32_to_q8blk(
        float val, Q8Blk128 * dst, int blk128, int sub, int lane) {
    float amax = warp_reduce_max32(fabsf(val));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(val / d))) : 0;
    int isum = warp_reduce_sum32_i(q);
    uint32_t b = (uint32_t)(uint8_t)(int8_t)q;
    uint32_t p = b | (__shfl_xor(b, 1, 32) << 8) | (__shfl_xor(b, 2, 32) << 16) | (__shfl_xor(b, 3, 32) << 24);
    if ((lane & 3) == 0) dst[blk128].q[sub * 8 + (lane >> 2)] = (int32_t)p;
    if (lane == 0) dst[blk128].ds[sub] = __halves2half2(__float2half(d), __short_as_half((short)isum));
}

// 1 Wave32 warp (32 lanes x 4 elems = 128 elems) -> ENTIRE Q8Blk128 (4 subblocks x 8 lanes!)
__device__ __forceinline__ void mcpm_grp8_quant_128_to_q8blk(
        const float (&v)[4], Q8Blk128 * dst, int blk128, int lane) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = grp8_reduce_max(amax);
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(v[0] * inv))) : 0;
    int q1 = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(v[1] * inv))) : 0;
    int q2 = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(v[2] * inv))) : 0;
    int q3 = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(v[3] * inv))) : 0;
    int isum = q0 + q1 + q2 + q3;
    isum += __shfl_xor(isum, 4, 32);
    isum += __shfl_xor(isum, 2, 32);
    isum += __shfl_xor(isum, 1, 32);
    uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0 |
                     ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                     ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                     ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    dst[blk128].q[lane] = (int32_t)packed;
    if ((lane & 7) == 0) {
        dst[blk128].ds[lane >> 3] = __halves2half2(__float2half(d), __short_as_half((short)isum));
    }
}

// ============================================================================
// 2. Unrotated GGML Q4_K / Q6_K Token Embedding Lookup (0 LDS, 0 Barriers!)
//    Unified across K=1, K=3, and Prefill N; works from GPU VRAM & --cpu-embd!
//    grid = dim3(n_embd / 256, batch), block = 32
// ============================================================================
__global__ __launch_bounds__(32, 16)
void embed_q4k_kernel(
        const uint32_t * __restrict__ emb_raw_u32, // row-major [n_vocab, n_embd/256, 36]
        int n_embd,
        const int32_t * __restrict__ d_toks,
        float * __restrict__ x_out) {
    int kb   = blockIdx.x;
    int b    = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int tok  = d_toks[b];
    int n256 = n_embd >> 8;
    const uint32_t * blk = emb_raw_u32 + ((size_t)tok * n256 + kb) * 36;

    uint32_t dm_u = blk[0];
    __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
    float d    = __low2float(dm_h2);
    float dmin = __high2float(dm_h2);

    uint32_t sc03, m03, sc47, m47;
    mcpm_unpack_q4k_scales(blk[1], blk[2], blk[3], sc03, m03, sc47, m47);

    const uint8_t * qs = reinterpret_cast<const uint8_t *>(blk + 4);
    float * dst = x_out + (size_t)b * n_embd + kb * 256;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t q = qs[c * 32 + lane];
        uint32_t sc_w = (c < 2) ? sc03 : sc47;
        uint32_t mn_w = (c < 2) ? m03  : m47;
        int sh = (c & 1) * 16;
        float sc0 = (float)((sc_w >> (sh + 0)) & 0xFFu);
        float sc1 = (float)((sc_w >> (sh + 8)) & 0xFFu);
        float mn0 = (float)((mn_w >> (sh + 0)) & 0xFFu);
        float mn1 = (float)((mn_w >> (sh + 8)) & 0xFFu);
        dst[c * 64 +      lane] = __fmaf_rn(d * sc0, (float)(q & 0xFu), -(dmin * mn0));
        dst[c * 64 + 32 + lane] = __fmaf_rn(d * sc1, (float)(q >> 4),   -(dmin * mn1));
    }
}

__global__ __launch_bounds__(32, 16)
void embed_q6k_kernel(
        const uint8_t * __restrict__ emb_raw_u8, // row-major [n_vocab, n_embd/256, 210]
        int n_embd,
        const int32_t * __restrict__ d_toks,
        float * __restrict__ x_out) {
    int kb   = blockIdx.x;
    int b    = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int tok  = d_toks[b];
    int n256 = n_embd >> 8;
    const uint8_t * blk = emb_raw_u8 + ((size_t)tok * n256 + kb) * 210;
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t  * sc = reinterpret_cast<const int8_t *>(blk + 192);
    uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    float * dst = x_out + (size_t)b * n_embd + kb * 256;
    int is = lane >> 4; // 0 or 1

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t * ql_h = ql + h * 64;
        const uint8_t * qh_h = qh + h * 32;
        const int8_t  * sc_h = sc + h * 8;
        uint8_t ql0 = ql_h[lane], ql1 = ql_h[lane + 32], qhb = qh_h[lane];
        int q1 = (int)((ql0 & 0xFu) | (((qhb >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0xFu) | (((qhb >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4)   | (((qhb >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4)   | (((qhb >> 6) & 3u) << 4)) - 32;
        dst[h * 128 +  0 + lane] = d * (float)sc_h[is + 0] * (float)q1;
        dst[h * 128 + 32 + lane] = d * (float)sc_h[is + 2] * (float)q2;
        dst[h * 128 + 64 + lane] = d * (float)sc_h[is + 4] * (float)q3;
        dst[h * 128 + 96 + lane] = d * (float)sc_h[is + 6] * (float)q4;
    }
}

// ============================================================================
// 3. Single-CTA Fused RMSNorm -> Unrotated Q8Blk128 (+ Optional FP32 x_norm)
//    Coalesced float4 loads/stores, 0 local scratch array, parallel Q8Blk128!
//    Supports any (n_embd % 128) == 0. grid = dim3(1, batch), block = 512 (or 256)
// ============================================================================
template <bool SAVE_NORM>
__global__ __launch_bounds__(512, 2)
void mcpm_rmsnorm_q8_fused_kernel(
        const float * __restrict__ src_x,
        const float * __restrict__ norm_w,
        float * __restrict__ x_norm_out,
        Q8Blk128 * __restrict__ q8_out,
        int n_embd, float eps) {
    int b        = blockIdx.y;
    int tid      = threadIdx.x;
    int wid      = tid >> 5;
    int lane     = tid & 31;
    int n_warps  = blockDim.x >> 5;
    int n_blk128 = n_embd >> 7; // 16 for n_embd=2048

    const float4 * xr4  = reinterpret_cast<const float4 *>(src_x + (size_t)b * n_embd);
    const float4 * nw4  = reinterpret_cast<const float4 *>(norm_w);
    float4 *       xno4 = SAVE_NORM ? reinterpret_cast<float4 *>(x_norm_out + (size_t)b * n_embd) : nullptr;
    Q8Blk128 *     q8_b = q8_out + (size_t)b * n_blk128;

    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (wid < n_blk128) {
        x0 = xr4[wid * 32 + lane];
        ss = __fmaf_rn(x0.x, x0.x, __fmaf_rn(x0.y, x0.y, __fmaf_rn(x0.z, x0.z, x0.w * x0.w)));
        for (int blk = wid + n_warps; blk < n_blk128; blk += n_warps) {
            float4 xv = xr4[blk * 32 + lane];
            ss = __fmaf_rn(xv.x, xv.x, __fmaf_rn(xv.y, xv.y, __fmaf_rn(xv.z, xv.z, __fmaf_rn(xv.w, xv.w, ss))));
        }
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float ws[16];
    if (lane == 0) ws[wid] = ss;
    __syncthreads();
    float tot = warp_reduce_sum32((lane < n_warps) ? ws[lane] : 0.0f);
    float sc  = rsqrtf(tot / (float)n_embd + eps);

    if (wid < n_blk128) {
        {
            int idx4 = wid * 32 + lane;
            float4 nw = nw4[idx4];
            float v[4] = { x0.x * sc * nw.x, x0.y * sc * nw.y, x0.z * sc * nw.z, x0.w * sc * nw.w };
            if constexpr (SAVE_NORM) xno4[idx4] = make_float4(v[0], v[1], v[2], v[3]);
            mcpm_grp8_quant_128_to_q8blk(v, q8_b, wid, lane);
        }
        for (int blk = wid + n_warps; blk < n_blk128; blk += n_warps) {
            int idx4 = blk * 32 + lane;
            float4 xv = xr4[idx4], nw = nw4[idx4];
            float v[4] = { xv.x * sc * nw.x, xv.y * sc * nw.y, xv.z * sc * nw.z, xv.w * sc * nw.w };
            if constexpr (SAVE_NORM) xno4[idx4] = make_float4(v[0], v[1], v[2], v[3]);
            mcpm_grp8_quant_128_to_q8blk(v, q8_b, blk, lane);
        }
    }
}

// ============================================================================
// 4. Bit-Exact Wave32 SoA Q4_K & Q6_K Dot Products (K=1 & K=3, 0-ULP K1==K3!)
// ============================================================================
__device__ __forceinline__ float dot_q4k_soa_blk256(
        const uint32_t * __restrict__ wp,
        const Q8Blk128 & xb0, const Q8Blk128 & xb1) {
    uint32_t dm_u = wp[32 * 32];
    __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
    float d    = __low2float(dm_h2);
    float dmin = __high2float(dm_h2);

    uint32_t sc03, m03, sc47, m47;
    mcpm_unpack_q4k_scales(wp[33 * 32], wp[34 * 32], wp[35 * 32], sc03, m03, sc47, m47);

    float acc_pos = 0.0f, acc_neg = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const Q8Blk128 & xb = (sb < 4) ? xb0 : xb1;
        int sub = sb & 3;
        const int32_t * xq = xb.q + sub * 8;
        int4 v0 = *(const int4 *)(xq + 0);
        int4 v1 = *(const int4 *)(xq + 4);
        const uint32_t * ws = wp + sb * 4 * 32;
        uint32_t p0 = ws[0 * 32], p1 = ws[1 * 32], p2 = ws[2 * 32], p3 = ws[3 * 32];

        int qdot = 0;
        qdot = dp4a_us( p0       & 0x0F0F0F0Fu, v0.x, qdot);
        qdot = dp4a_us((p0 >> 4) & 0x0F0F0F0Fu, v0.y, qdot);
        qdot = dp4a_us( p1       & 0x0F0F0F0Fu, v0.z, qdot);
        qdot = dp4a_us((p1 >> 4) & 0x0F0F0F0Fu, v0.w, qdot);
        qdot = dp4a_us( p2       & 0x0F0F0F0Fu, v1.x, qdot);
        qdot = dp4a_us((p2 >> 4) & 0x0F0F0F0Fu, v1.y, qdot);
        qdot = dp4a_us( p3       & 0x0F0F0F0Fu, v1.z, qdot);
        qdot = dp4a_us((p3 >> 4) & 0x0F0F0F0Fu, v1.w, qdot);

        uint32_t sc_w = (sb < 4) ? sc03 : sc47;
        uint32_t mn_w = (sb < 4) ? m03  : m47;
        int sh = (sb & 3) * 8;
        float sc_f = (float)((sc_w >> sh) & 0xFFu);
        float mn_f = (float)((mn_w >> sh) & 0xFFu);
        __half2 ds = xb.ds[sub];
        float d8 = __low2float(ds);
        float isum_f = (float)(int)__half_as_short(__high2half(ds));
        acc_pos = __fmaf_rn(d8, sc_f * (float)qdot, acc_pos);
        acc_neg = __fmaf_rn(d8, mn_f * isum_f,      acc_neg);
    }
    return __fmaf_rn(d, acc_pos, -(dmin * acc_neg));
}

__device__ __forceinline__ void dot_q4k_soa_blk256_k3(
        const uint32_t * __restrict__ wp,
        const Q8Blk128 & x0a, const Q8Blk128 & x0b,
        const Q8Blk128 & x1a, const Q8Blk128 & x1b,
        const Q8Blk128 & x2a, const Q8Blk128 & x2b,
        float & out0, float & out1, float & out2) {
    uint32_t dm_u = wp[32 * 32];
    __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
    float d    = __low2float(dm_h2);
    float dmin = __high2float(dm_h2);

    uint32_t sc03, m03, sc47, m47;
    mcpm_unpack_q4k_scales(wp[33 * 32], wp[34 * 32], wp[35 * 32], sc03, m03, sc47, m47);

    float ap0 = 0.0f, an0 = 0.0f, ap1 = 0.0f, an1 = 0.0f, ap2 = 0.0f, an2 = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const Q8Blk128 & b0 = (sb < 4) ? x0a : x0b;
        const Q8Blk128 & b1 = (sb < 4) ? x1a : x1b;
        const Q8Blk128 & b2 = (sb < 4) ? x2a : x2b;
        int sub = sb & 3;
        const int32_t * q0 = b0.q + sub * 8;
        const int32_t * q1 = b1.q + sub * 8;
        const int32_t * q2 = b2.q + sub * 8;
        const uint32_t * ws = wp + sb * 4 * 32;

        int s0 = 0, s1 = 0, s2 = 0;
        {
            uint32_t p0 = ws[0 * 32], p1 = ws[1 * 32];
            uint32_t w0 = p0 & 0x0F0F0F0Fu, w1 = (p0 >> 4) & 0x0F0F0F0Fu;
            uint32_t w2 = p1 & 0x0F0F0F0Fu, w3 = (p1 >> 4) & 0x0F0F0F0Fu;
            int4 u0 = *(const int4 *)(q0 + 0), u1 = *(const int4 *)(q1 + 0), u2 = *(const int4 *)(q2 + 0);
            s0 = dp4a_us(w0, u0.x, s0); s1 = dp4a_us(w0, u1.x, s1); s2 = dp4a_us(w0, u2.x, s2);
            s0 = dp4a_us(w1, u0.y, s0); s1 = dp4a_us(w1, u1.y, s1); s2 = dp4a_us(w1, u2.y, s2);
            s0 = dp4a_us(w2, u0.z, s0); s1 = dp4a_us(w2, u1.z, s1); s2 = dp4a_us(w2, u2.z, s2);
            s0 = dp4a_us(w3, u0.w, s0); s1 = dp4a_us(w3, u1.w, s1); s2 = dp4a_us(w3, u2.w, s2);
        }
        {
            uint32_t p2 = ws[2 * 32], p3 = ws[3 * 32];
            uint32_t w0 = p2 & 0x0F0F0F0Fu, w1 = (p2 >> 4) & 0x0F0F0F0Fu;
            uint32_t w2 = p3 & 0x0F0F0F0Fu, w3 = (p3 >> 4) & 0x0F0F0F0Fu;
            int4 u0 = *(const int4 *)(q0 + 4), u1 = *(const int4 *)(q1 + 4), u2 = *(const int4 *)(q2 + 4);
            s0 = dp4a_us(w0, u0.x, s0); s1 = dp4a_us(w0, u1.x, s1); s2 = dp4a_us(w0, u2.x, s2);
            s0 = dp4a_us(w1, u0.y, s0); s1 = dp4a_us(w1, u1.y, s1); s2 = dp4a_us(w1, u2.y, s2);
            s0 = dp4a_us(w2, u0.z, s0); s1 = dp4a_us(w2, u1.z, s1); s2 = dp4a_us(w2, u2.z, s2);
            s0 = dp4a_us(w3, u0.w, s0); s1 = dp4a_us(w3, u1.w, s1); s2 = dp4a_us(w3, u2.w, s2);
        }

        uint32_t sc_w = (sb < 4) ? sc03 : sc47;
        uint32_t mn_w = (sb < 4) ? m03  : m47;
        int sh = (sb & 3) * 8;
        float sc_f = (float)((sc_w >> sh) & 0xFFu);
        float mn_f = (float)((mn_w >> sh) & 0xFFu);
        __half2 ds0 = b0.ds[sub], ds1 = b1.ds[sub], ds2 = b2.ds[sub];
        ap0 = __fmaf_rn(__low2float(ds0), sc_f * (float)s0, ap0);
        an0 = __fmaf_rn(__low2float(ds0), mn_f * (float)(int)__half_as_short(__high2half(ds0)), an0);
        ap1 = __fmaf_rn(__low2float(ds1), sc_f * (float)s1, ap1);
        an1 = __fmaf_rn(__low2float(ds1), mn_f * (float)(int)__half_as_short(__high2half(ds1)), an1);
        ap2 = __fmaf_rn(__low2float(ds2), sc_f * (float)s2, ap2);
        an2 = __fmaf_rn(__low2float(ds2), mn_f * (float)(int)__half_as_short(__high2half(ds2)), an2);
    }
    out0 += __fmaf_rn(d, ap0, -(dmin * an0));
    out1 += __fmaf_rn(d, ap1, -(dmin * an1));
    out2 += __fmaf_rn(d, ap2, -(dmin * an2));
}

__device__ __forceinline__ float dot_q6k_soa_blk256(
        const uint32_t * __restrict__ wp,
        const Q8Blk128 & xb0, const Q8Blk128 & xb1) {
    uint32_t d_u = wp[52 * 32];
    uint16_t d_bits = (uint16_t)d_u;
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));

    float acc = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const Q8Blk128 & xb = (sb < 4) ? xb0 : xb1;
        int sub = sb & 3;
        const int32_t * xq = xb.q + sub * 8;
        uint32_t sc_w = wp[(48 + (sb >> 1)) * 32];
        int sh = (sb & 1) * 16;
        float sc0 = (float)(int8_t)((sc_w >> (sh + 0)) & 0xFFu);
        float sc1 = (float)(int8_t)((sc_w >> (sh + 8)) & 0xFFu);

        int dot0 = 0, dot1 = 0;
        {
            const uint32_t * w0 = wp + (sb * 2 + 0) * 3 * 32;
            uint32_t lo0 = w0[0 * 32], lo1 = w0[1 * 32], hi = w0[2 * 32];
            int4 v = *(const int4 *)(xq + 0);
            dot0 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4)), v.x, dot0);
            dot0 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4)), v.y, dot0);
            dot0 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4)), v.z, dot0);
            dot0 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4)), v.w, dot0);
        }
        {
            const uint32_t * w1 = wp + (sb * 2 + 1) * 3 * 32;
            uint32_t lo0 = w1[0 * 32], lo1 = w1[1 * 32], hi = w1[2 * 32];
            int4 v = *(const int4 *)(xq + 4);
            dot1 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4)), v.x, dot1);
            dot1 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4)), v.y, dot1);
            dot1 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4)), v.z, dot1);
            dot1 = dp4a_ss((int)mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4)), v.w, dot1);
        }
        float d8 = __low2float(xb.ds[sub]);
        acc = __fmaf_rn(d8, __fmaf_rn(sc0, (float)dot0, sc1 * (float)dot1), acc);
    }
    return d * acc;
}

__device__ __forceinline__ void dot_q6k_soa_blk256_k3(
        const uint32_t * __restrict__ wp,
        const Q8Blk128 & x0a, const Q8Blk128 & x0b,
        const Q8Blk128 & x1a, const Q8Blk128 & x1b,
        const Q8Blk128 & x2a, const Q8Blk128 & x2b,
        float & out0, float & out1, float & out2) {
    uint32_t d_u = wp[52 * 32];
    uint16_t d_bits = (uint16_t)d_u;
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const Q8Blk128 & b0 = (sb < 4) ? x0a : x0b;
        const Q8Blk128 & b1 = (sb < 4) ? x1a : x1b;
        const Q8Blk128 & b2 = (sb < 4) ? x2a : x2b;
        int sub = sb & 3;
        const int32_t * q0 = b0.q + sub * 8;
        const int32_t * q1 = b1.q + sub * 8;
        const int32_t * q2 = b2.q + sub * 8;
        uint32_t sc_w = wp[(48 + (sb >> 1)) * 32];
        int sh = (sb & 1) * 16;
        float sc0 = (float)(int8_t)((sc_w >> (sh + 0)) & 0xFFu);
        float sc1 = (float)(int8_t)((sc_w >> (sh + 8)) & 0xFFu);

        int d00 = 0, d01 = 0, d02 = 0;
        {
            const uint32_t * w0 = wp + (sb * 2 + 0) * 3 * 32;
            uint32_t lo0 = w0[0 * 32], lo1 = w0[1 * 32], hi = w0[2 * 32];
            int s0 = (int)mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4));
            int s1 = (int)mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4));
            int s2 = (int)mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4));
            int s3 = (int)mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4));
            int4 u0 = *(const int4 *)(q0 + 0), u1 = *(const int4 *)(q1 + 0), u2 = *(const int4 *)(q2 + 0);
            d00 = dp4a_ss(s0, u0.x, d00); d01 = dp4a_ss(s0, u1.x, d01); d02 = dp4a_ss(s0, u2.x, d02);
            d00 = dp4a_ss(s1, u0.y, d00); d01 = dp4a_ss(s1, u1.y, d01); d02 = dp4a_ss(s1, u2.y, d02);
            d00 = dp4a_ss(s2, u0.z, d00); d01 = dp4a_ss(s2, u1.z, d01); d02 = dp4a_ss(s2, u2.z, d02);
            d00 = dp4a_ss(s3, u0.w, d00); d01 = dp4a_ss(s3, u1.w, d01); d02 = dp4a_ss(s3, u2.w, d02);
        }
        int d10 = 0, d11 = 0, d12 = 0;
        {
            const uint32_t * w1 = wp + (sb * 2 + 1) * 3 * 32;
            uint32_t lo0 = w1[0 * 32], lo1 = w1[1 * 32], hi = w1[2 * 32];
            int s0 = (int)mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4));
            int s1 = (int)mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4));
            int s2 = (int)mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4));
            int s3 = (int)mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4));
            int4 u0 = *(const int4 *)(q0 + 4), u1 = *(const int4 *)(q1 + 4), u2 = *(const int4 *)(q2 + 4);
            d10 = dp4a_ss(s0, u0.x, d10); d11 = dp4a_ss(s0, u1.x, d11); d12 = dp4a_ss(s0, u2.x, d12);
            d10 = dp4a_ss(s1, u0.y, d10); d11 = dp4a_ss(s1, u1.y, d11); d12 = dp4a_ss(s1, u2.y, d12);
            d10 = dp4a_ss(s2, u0.z, d10); d11 = dp4a_ss(s2, u1.z, d11); d12 = dp4a_ss(s2, u2.z, d12);
            d10 = dp4a_ss(s3, u0.w, d10); d11 = dp4a_ss(s3, u1.w, d11); d12 = dp4a_ss(s3, u2.w, d12);
        }
        a0 = __fmaf_rn(__low2float(b0.ds[sub]), __fmaf_rn(sc0, (float)d00, sc1 * (float)d10), a0);
        a1 = __fmaf_rn(__low2float(b1.ds[sub]), __fmaf_rn(sc0, (float)d01, sc1 * (float)d11), a1);
        a2 = __fmaf_rn(__low2float(b2.ds[sub]), __fmaf_rn(sc0, (float)d02, sc1 * (float)d12), a2);
    }
    out0 += d * a0;
    out1 += d * a1;
    out2 += d * a2;
}

__device__ __forceinline__ void dot_q4k_soa_blk256_pair(
        const uint32_t * __restrict__ wg,
        const uint32_t * __restrict__ wu,
        const Q8Blk128 & xb0, const Q8Blk128 & xb1,
        float & out_g, float & out_u) {
    uint32_t dmg_u = wg[32 * 32], dmu_u = wu[32 * 32];
    __half2 dmg_h2 = *reinterpret_cast<const __half2 *>(&dmg_u);
    __half2 dmu_h2 = *reinterpret_cast<const __half2 *>(&dmu_u);
    float dg = __low2float(dmg_h2), dming = __high2float(dmg_h2);
    float du = __low2float(dmu_h2), dminu = __high2float(dmu_h2);

    uint32_t gsc03, gm03, gsc47, gm47;
    uint32_t usc03, um03, usc47, um47;
    mcpm_unpack_q4k_scales(wg[33 * 32], wg[34 * 32], wg[35 * 32], gsc03, gm03, gsc47, gm47);
    mcpm_unpack_q4k_scales(wu[33 * 32], wu[34 * 32], wu[35 * 32], usc03, um03, usc47, um47);

    float ap_g = 0.0f, an_g = 0.0f, ap_u = 0.0f, an_u = 0.0f;
    auto do_half = [&](const Q8Blk128 & xb, int sb_base,
                       uint32_t gsc, uint32_t gmn, uint32_t usc, uint32_t umn) {
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int32_t * xq = xb.q + sub * 8;
            int4 v0 = *(const int4 *)(xq + 0);
            int4 v1 = *(const int4 *)(xq + 4);
            int sb = sb_base + sub;
            const uint32_t * wgs = wg + sb * 4 * 32;
            const uint32_t * wus = wu + sb * 4 * 32;
            uint32_t gp0 = wgs[0 * 32], gp1 = wgs[1 * 32], gp2 = wgs[2 * 32], gp3 = wgs[3 * 32];
            uint32_t up0 = wus[0 * 32], up1 = wus[1 * 32], up2 = wus[2 * 32], up3 = wus[3 * 32];

            int qg = 0, qu = 0;
            qg = dp4a_us( gp0       & 0x0F0F0F0Fu, v0.x, qg);
            qu = dp4a_us( up0       & 0x0F0F0F0Fu, v0.x, qu);
            qg = dp4a_us((gp0 >> 4) & 0x0F0F0F0Fu, v0.y, qg);
            qu = dp4a_us((up0 >> 4) & 0x0F0F0F0Fu, v0.y, qu);
            qg = dp4a_us( gp1       & 0x0F0F0F0Fu, v0.z, qg);
            qu = dp4a_us( up1       & 0x0F0F0F0Fu, v0.z, qu);
            qg = dp4a_us((gp1 >> 4) & 0x0F0F0F0Fu, v0.w, qg);
            qu = dp4a_us((up1 >> 4) & 0x0F0F0F0Fu, v0.w, qu);
            qg = dp4a_us( gp2       & 0x0F0F0F0Fu, v1.x, qg);
            qu = dp4a_us( up2       & 0x0F0F0F0Fu, v1.x, qu);
            qg = dp4a_us((gp2 >> 4) & 0x0F0F0F0Fu, v1.y, qg);
            qu = dp4a_us((up2 >> 4) & 0x0F0F0F0Fu, v1.y, qu);
            qg = dp4a_us( gp3       & 0x0F0F0F0Fu, v1.z, qg);
            qu = dp4a_us( up3       & 0x0F0F0F0Fu, v1.z, qu);
            qg = dp4a_us((gp3 >> 4) & 0x0F0F0F0Fu, v1.w, qg);
            qu = dp4a_us((up3 >> 4) & 0x0F0F0F0Fu, v1.w, qu);

            int sh = sub * 8;
            __half2 ds = xb.ds[sub];
            float d8 = __low2float(ds);
            float isum_f = (float)(int)__half_as_short(__high2half(ds));
            ap_g = __fmaf_rn(d8, (float)((gsc >> sh) & 0xFFu) * (float)qg, ap_g);
            an_g = __fmaf_rn(d8, (float)((gmn >> sh) & 0xFFu) * isum_f,    an_g);
            ap_u = __fmaf_rn(d8, (float)((usc >> sh) & 0xFFu) * (float)qu, ap_u);
            an_u = __fmaf_rn(d8, (float)((umn >> sh) & 0xFFu) * isum_f,    an_u);
        }
    };
    do_half(xb0, 0, gsc03, gm03, usc03, um03);
    do_half(xb1, 4, gsc47, gm47, usc47, um47);
    out_g += __fmaf_rn(dg, ap_g, -(dming * an_g));
    out_u += __fmaf_rn(du, ap_u, -(dminu * an_u));
}

template <uint32_t FMT>
__device__ __forceinline__ float dot_kquant_soa_blk256(
        const uint32_t * __restrict__ wp, const Q8Blk128 & xb0, const Q8Blk128 & xb1) {
    if constexpr (FMT == RDNA_TYPE_Q4_K) return dot_q4k_soa_blk256(wp, xb0, xb1);
    else                                 return dot_q6k_soa_blk256(wp, xb0, xb1);
}

template <uint32_t FMT>
__device__ __forceinline__ void dot_kquant_soa_blk256_k3(
        const uint32_t * __restrict__ wp,
        const Q8Blk128 & x0a, const Q8Blk128 & x0b,
        const Q8Blk128 & x1a, const Q8Blk128 & x1b,
        const Q8Blk128 & x2a, const Q8Blk128 & x2b,
        float & out0, float & out1, float & out2) {
    if constexpr (FMT == RDNA_TYPE_Q4_K) dot_q4k_soa_blk256_k3(wp, x0a, x0b, x1a, x1b, x2a, x2b, out0, out1, out2);
    else                                 dot_q6k_soa_blk256_k3(wp, x0a, x0b, x1a, x1b, x2a, x2b, out0, out1, out2);
}

template <uint32_t FMT>
static constexpr int mcpm_soa_nw_v = (FMT == RDNA_TYPE_Q4_K) ? RDNA_Q4K_SOA_NW : RDNA_Q6K_SOA_NW;

// ============================================================================
// 5. Generic Q4_K / Q6_K GEMV Kernels (K=1 & K=3) + Fused QKV+Gate + Dense SwiGLU->Q8
// ============================================================================
template <uint32_t FMT, int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void kquant_gemv_kw_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        float * __restrict__ dst,
        int n_kblk256) {
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk;
        kb_end   = min(n_kblk256, kb_start + chunk);
    }
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        acc += dot_kquant_soa_blk256<FMT>(w_soa + tile_base + (size_t)kb * (NW * 32), x_q8[kb * 2], x_q8[kb * 2 + 1]);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc; __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) dst[row] += acc; else dst[row] = acc;
    } else {
        dst[(size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row] = acc;
    }
}

template <uint32_t FMT, int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_MCPM_K3_MIN_WAVES)
void kquant_gemv_k3_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        float * __restrict__ dst0, float * __restrict__ dst1, float * __restrict__ dst2,
        int n_kblk256) {
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk;
        kb_end   = min(n_kblk256, kb_start + chunk);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        dot_kquant_soa_blk256_k3<FMT>(
            w_soa + tile_base + (size_t)kb * (NW * 32),
            x0_q8[kb * 2], x0_q8[kb * 2 + 1],
            x1_q8[kb * 2], x1_q8[kb * 2 + 1],
            x2_q8[kb * 2], x2_q8[kb * 2 + 1],
            a0, a1, a2);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32], r2[K_WARPS][32];
        r0[w][lane] = a0; r1[w][lane] = a1; r2[w][lane] = a2; __syncthreads();
        if (w != 0) return;
        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { a0 += r0[k][lane]; a1 += r1[k][lane]; a2 += r2[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += a0; dst1[row] += a1; dst2[row] += a2; }
        else                                         { dst0[row]  = a0; dst1[row]  = a1; dst2[row]  = a2; }
    } else {
        size_t off = (size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row;
        dst0[off] = a0; dst1[off] = a1; dst2[off] = a2;
    }
}

// Fused Q4_K Multi-Matrix Q + Gate + K + V (supports Q4_K OR Q6_K V!) — saves 84 launches/token!
template <int K_WARPS, uint32_t FMT_V>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void mcpm_qkv_gate_q4k_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1,
        const uint32_t * __restrict__ w2, const uint32_t * __restrict__ w3,
        float * __restrict__ y0, float * __restrict__ y1,
        float * __restrict__ y2, float * __restrict__ y3,
        int t0, int t1, int t2,
        const Q8Blk128 * __restrict__ x_q8, int n_kblk256) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    float acc = 0.0f;
    float * dst;
    int tile;
    if (gtile < t0 + t1 + t2) {
        const uint32_t * w_soa;
        if (gtile < t0) {
            w_soa = w0; dst = y0; tile = gtile;
        } else if (gtile < t0 + t1) {
            w_soa = w1; dst = y1; tile = gtile - t0;
        } else {
            w_soa = w2; dst = y2; tile = gtile - t0 - t1;
        }
        size_t tile_base = (size_t)tile * n_kblk256 * (RDNA_Q4K_SOA_NW * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            acc += dot_q4k_soa_blk256(w_soa + tile_base + (size_t)kb * (RDNA_Q4K_SOA_NW * 32), x_q8[kb * 2], x_q8[kb * 2 + 1]);
        }
    } else {
        constexpr int NW_V = mcpm_soa_nw_v<FMT_V>;
        dst = y3;
        tile = gtile - t0 - t1 - t2;
        size_t tile_base = (size_t)tile * n_kblk256 * (NW_V * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            acc += dot_kquant_soa_blk256<FMT_V>(w3 + tile_base + (size_t)kb * (NW_V * 32), x_q8[kb * 2], x_q8[kb * 2 + 1]);
        }
    }
    int row = (tile << 5) + lane;
    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc; __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    dst[row] = acc;
}

template <int K_WARPS, uint32_t FMT_V>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_MCPM_K3_MIN_WAVES)
void mcpm_qkv_gate_q4k_k3_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1,
        const uint32_t * __restrict__ w2, const uint32_t * __restrict__ w3,
        float * __restrict__ y0, float * __restrict__ y1,
        float * __restrict__ y2, float * __restrict__ y3,
        int t0, int t1, int t2, int s0, int s1, int s2, int s3,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        int n_kblk256) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float * dst;
    int tile, stride;
    if (gtile < t0 + t1 + t2) {
        const uint32_t * w_soa;
        if (gtile < t0) {
            w_soa = w0; dst = y0; tile = gtile; stride = s0;
        } else if (gtile < t0 + t1) {
            w_soa = w1; dst = y1; tile = gtile - t0; stride = s1;
        } else {
            w_soa = w2; dst = y2; tile = gtile - t0 - t1; stride = s2;
        }
        size_t tile_base = (size_t)tile * n_kblk256 * (RDNA_Q4K_SOA_NW * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            dot_q4k_soa_blk256_k3(
                w_soa + tile_base + (size_t)kb * (RDNA_Q4K_SOA_NW * 32),
                x0_q8[kb * 2], x0_q8[kb * 2 + 1],
                x1_q8[kb * 2], x1_q8[kb * 2 + 1],
                x2_q8[kb * 2], x2_q8[kb * 2 + 1],
                a0, a1, a2);
        }
    } else {
        constexpr int NW_V = mcpm_soa_nw_v<FMT_V>;
        dst = y3;
        tile = gtile - t0 - t1 - t2;
        stride = s3;
        size_t tile_base = (size_t)tile * n_kblk256 * (NW_V * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            dot_kquant_soa_blk256_k3<FMT_V>(
                w3 + tile_base + (size_t)kb * (NW_V * 32),
                x0_q8[kb * 2], x0_q8[kb * 2 + 1],
                x1_q8[kb * 2], x1_q8[kb * 2 + 1],
                x2_q8[kb * 2], x2_q8[kb * 2 + 1],
                a0, a1, a2);
        }
    }
    int row = (tile << 5) + lane;
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32], r2[K_WARPS][32];
        r0[w][lane] = a0; r1[w][lane] = a1; r2[w][lane] = a2; __syncthreads();
        if (w != 0) return;
        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { a0 += r0[k][lane]; a1 += r1[k][lane]; a2 += r2[k][lane]; }
    }
    dst[row] = a0; dst[(size_t)stride + row] = a1; dst[(size_t)2 * stride + row] = a2;
}

// Fused Dense Layer-0 Gate + Up + SwiGLU -> Direct Q8Blk128 (0 FP32 DRAM roundtrip!)
// grid = dim3(n_ff / 32, batch), block = dim3(32, K_WARPS)
template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void mcpm_dense_swiglu_q8_kernel(
        const uint32_t * __restrict__ w_gate_soa,
        const uint32_t * __restrict__ w_up_soa,
        const Q8Blk128 * __restrict__ x_q8,
        Q8Blk128 * __restrict__ q8_out,
        int n_ff, int n_kblk256) {
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    int tile = blockIdx.x, b = blockIdx.y, w = threadIdx.y, lane = threadIdx.x;
    const Q8Blk128 * xb = x_q8 + (size_t)b * (n_kblk256 * 2);
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
    float ag = 0.0f, au = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        const Q8Blk128 & x0 = xb[kb * 2], & x1 = xb[kb * 2 + 1];
        size_t off = tile_base + (size_t)kb * (NW * 32);
        if constexpr (FMT == RDNA_TYPE_Q4_K) {
            dot_q4k_soa_blk256_pair(w_gate_soa + off, w_up_soa + off, x0, x1, ag, au);
        } else {
            ag += dot_kquant_soa_blk256<FMT>(w_gate_soa + off, x0, x1);
            au += dot_kquant_soa_blk256<FMT>(w_up_soa   + off, x0, x1);
        }
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float rg[K_WARPS][32], ru[K_WARPS][32];
        rg[w][lane] = ag; ru[w][lane] = au; __syncthreads();
        if (w != 0) return;
        ag = 0.0f; au = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { ag += rg[k][lane]; au += ru[k][lane]; }
    }
    float v = silu_f(ag) * au;
    mcpm_warp_quant_32_to_q8blk(v, q8_out + (size_t)b * (n_ff >> 7), tile >> 2, tile & 3, lane);
}

// Opt #4: Single-Weight-Read K=3 Fused Dense Layer-0 (Gate, Up)+SwiGLU -> Direct Q8Blk128!
// Reads Gate & Up weights ONCE for all 3 tokens (3x less DRAM bandwidth than batch-3 loop), 0-ULP K1==K3!
// grid = n_ff / 32, block = dim3(32, K_WARPS)
template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void mcpm_dense_swiglu_q8_k3_kernel(
        const uint32_t * __restrict__ w_gate_soa,
        const uint32_t * __restrict__ w_up_soa,
        const Q8Blk128 * __restrict__ x0_q8,
        const Q8Blk128 * __restrict__ x1_q8,
        const Q8Blk128 * __restrict__ x2_q8,
        Q8Blk128 * __restrict__ q8_out,
        int n_ff, int n_kblk256) {
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        dot_kquant_soa_blk256_k3<FMT>(
            w_gate_soa + tile_base + (size_t)kb * (NW * 32),
            x0_q8[kb * 2], x0_q8[kb * 2 + 1],
            x1_q8[kb * 2], x1_q8[kb * 2 + 1],
            x2_q8[kb * 2], x2_q8[kb * 2 + 1],
            g0, g1, g2);
    }
    __shared__ float s0[K_WARPS][32], s1[K_WARPS][32], s2[K_WARPS][32];
    if constexpr (K_WARPS > 1) {
        s0[w][lane] = g0; s1[w][lane] = g1; s2[w][lane] = g2; __syncthreads();
        if (w == 0) {
            g0 = 0.0f; g1 = 0.0f; g2 = 0.0f;
#pragma unroll
            for (int k = 0; k < K_WARPS; ++k) { g0 += s0[k][lane]; g1 += s1[k][lane]; g2 += s2[k][lane]; }
        }
        __syncthreads();
    }
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        dot_kquant_soa_blk256_k3<FMT>(
            w_up_soa + tile_base + (size_t)kb * (NW * 32),
            x0_q8[kb * 2], x0_q8[kb * 2 + 1],
            x1_q8[kb * 2], x1_q8[kb * 2 + 1],
            x2_q8[kb * 2], x2_q8[kb * 2 + 1],
            u0, u1, u2);
    }
    if constexpr (K_WARPS > 1) {
        s0[w][lane] = u0; s1[w][lane] = u1; s2[w][lane] = u2; __syncthreads();
        if (w != 0) return;
        u0 = 0.0f; u1 = 0.0f; u2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { u0 += s0[k][lane]; u1 += s1[k][lane]; u2 += s2[k][lane]; }
    }
    int n_blk128 = n_ff >> 7;
    mcpm_warp_quant_32_to_q8blk(silu_f(g0) * u0, q8_out + (size_t)0 * n_blk128, tile >> 2, tile & 3, lane);
    mcpm_warp_quant_32_to_q8blk(silu_f(g1) * u1, q8_out + (size_t)1 * n_blk128, tile >> 2, tile & 3, lane);
    mcpm_warp_quant_32_to_q8blk(silu_f(g2) * u2, q8_out + (size_t)2 * n_blk128, tile >> 2, tile & 3, lane);
}

// ============================================================================
// 6. FP32 MoE Router + Sigmoid + exp_probs_b Top-K Selection + Normalize
//    + Fused 17-Expert Decode Gate+Up+SwiGLU->Q8 & Weighted Down+Residual Add
// ============================================================================
// Decode & Small-N Router GEMV: grid = dim3(n_expert, batch), block = dim3(32, 4) = 128 (640 warps -> full BW!)
__global__ __launch_bounds__(128, 4)
void mcpm_moe_router_gemv_kernel(
        const float * __restrict__ x_norm,       // [batch, n_embd]
        const float * __restrict__ ffn_gate_inp, // [n_expert, n_embd]
        float * __restrict__ logits_out,         // [batch, n_expert]
        int n_embd, int n_expert) {
    int e = blockIdx.x, b = blockIdx.y, lane = threadIdx.x, w = threadIdx.y;
    int n4 = n_embd >> 2;
    const float4 * x4 = (const float4 *)(x_norm + (size_t)b * n_embd);
    const float4 * w4 = (const float4 *)(ffn_gate_inp + (size_t)e * n_embd);
    float acc = 0.0f;
#pragma unroll 4
    for (int i = w * 32 + lane; i < n4; i += 128) {
        float4 xv = x4[i], wv = w4[i];
        acc = __fmaf_rn(xv.x, wv.x, __fmaf_rn(xv.y, wv.y, __fmaf_rn(xv.z, wv.z, __fmaf_rn(xv.w, wv.w, acc))));
    }
    acc = warp_reduce_sum32(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[w] = acc;
    __syncthreads();
    if (w == 0 && lane == 0) {
        logits_out[(size_t)b * n_expert + e] = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    }
}

// Batched FP32 Router Tiled GEMM for Prefill (32M x 32N, block = dim3(16, 16) = 256)
// grid = dim3((n_expert + 31) / 32, (N + 31) / 32)
__global__ __launch_bounds__(256, 2)
void mcpm_pp_router_gemm_kernel(
        const float * __restrict__ x_norm,       // [N, n_embd] (unnormalized x -> apply norm_w * rms!)
        const float * __restrict__ norm_w,       // [n_embd] (or nullptr if x_norm already normed)
        const float * __restrict__ rms_scales,   // [N] (or nullptr)
        const float * __restrict__ ffn_gate_inp, // [n_expert, n_embd]
        float * __restrict__ logits_out,         // [N, n_expert]
        int n_expert, int N, int n_embd) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ float sW[BM][BK + 1];
    __shared__ float sX[BN][BK + 1];

    int bm = blockIdx.x * BM, bn = blockIdx.y * BN;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int lr = tid >> 3, lk = (tid & 7) << 2; // 32 rows x 8 float4s = 256 threads!

    float acc[2][2] = {{0,0},{0,0}};
    float rms_row = (rms_scales && (bn + lr < N)) ? rms_scales[bn + lr] : 1.0f;

    for (int k0 = 0; k0 < n_embd; k0 += BK) {
        int gm = bm + lr, gn = bn + lr, gk = k0 + lk;
        if (gm < n_expert && gk + 3 < n_embd) {
            float4 wv = *(const float4 *)(ffn_gate_inp + (size_t)gm * n_embd + gk);
            sW[lr][lk + 0] = wv.x; sW[lr][lk + 1] = wv.y; sW[lr][lk + 2] = wv.z; sW[lr][lk + 3] = wv.w;
        } else {
            sW[lr][lk + 0] = sW[lr][lk + 1] = sW[lr][lk + 2] = sW[lr][lk + 3] = 0.0f;
        }
        if (gn < N && gk + 3 < n_embd) {
            float4 xv = *(const float4 *)(x_norm + (size_t)gn * n_embd + gk);
            if (norm_w) {
                float4 nw = *(const float4 *)(norm_w + gk);
                xv.x *= rms_row * nw.x; xv.y *= rms_row * nw.y;
                xv.z *= rms_row * nw.z; xv.w *= rms_row * nw.w;
            }
            sX[lr][lk + 0] = xv.x; sX[lr][lk + 1] = xv.y; sX[lr][lk + 2] = xv.z; sX[lr][lk + 3] = xv.w;
        } else {
            sX[lr][lk + 0] = sX[lr][lk + 1] = sX[lr][lk + 2] = sX[lr][lk + 3] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float w0 = sW[tx * 2 + 0][k], w1 = sW[tx * 2 + 1][k];
            float x0 = sX[ty * 2 + 0][k], x1 = sX[ty * 2 + 1][k];
            acc[0][0] = __fmaf_rn(w0, x0, acc[0][0]);
            acc[0][1] = __fmaf_rn(w1, x0, acc[0][1]);
            acc[1][0] = __fmaf_rn(w0, x1, acc[1][0]);
            acc[1][1] = __fmaf_rn(w1, x1, acc[1][1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int gn = bn + ty * 2 + j;
        if (gn < N) {
            float * dst = logits_out + (size_t)gn * n_expert;
            int gm0 = bm + tx * 2 + 0, gm1 = bm + tx * 2 + 1;
            if (gm0 < n_expert) dst[gm0] = acc[j][0];
            if (gm1 < n_expert) dst[gm1] = acc[j][1];
        }
    }
}

// Deterministic FP32 Sigmoid + exp_probs_b Top-K Router Selection + Normalization (* routed_scale)
// Supports any n_expert <= 256, n_used <= 32. grid = batch, block = 32 (1 warp, 0 LDS, 0 barriers!)
__global__ __launch_bounds__(32, 16)
void mcpm_moe_topk_select_kernel(
        const float * __restrict__ router_logits, // [batch, n_expert]
        const float * __restrict__ exp_probs_b,   // [n_expert]
        int32_t * __restrict__ out_idx,           // [batch, n_used]
        float   * __restrict__ out_w,             // [batch, n_used]
        int n_expert, int n_used, bool norm_w, float scale_w) {
    int b    = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    int n_r  = (n_expert + 31) >> 5;

    float pr[8], sc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = r * 32 + lane;
        if (r < n_r && e < n_expert) {
            float lg = router_logits[(size_t)b * n_expert + e];
            float p  = 1.0f / (1.0f + expf(-lg));
            pr[r] = p;
            sc[r] = p + exp_probs_b[e];
        } else {
            pr[r] = 0.0f;
            sc[r] = -1e38f;
        }
    }

    int32_t my_sel_idx = 0;
    float   my_sel_p   = 0.0f;
    float   wsum       = 0.0f;

    for (int k = 0; k < n_used; ++k) {
        float bv = sc[0], bp = pr[0];
        int32_t bi = lane;
#pragma unroll
        for (int r = 1; r < 8; ++r) {
            int32_t ei = r * 32 + lane;
            if (sc[r] > bv || (sc[r] == bv && ei < bi)) { bv = sc[r]; bi = ei; bp = pr[r]; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float xv = __shfl_xor(bv, off, 32);
            int32_t xi = __shfl_xor(bi, off, 32);
            float xp = __shfl_xor(bp, off, 32);
            if (xv > bv || (xv == bv && xi < bi)) { bv = xv; bi = xi; bp = xp; }
        }
        if (lane == k) { my_sel_idx = bi; my_sel_p = bp; }
        wsum += bp;
        if ((bi & 31) == lane) {
            int rh = bi >> 5;
            if      (rh == 0) sc[0] = -1e38f;
            else if (rh == 1) sc[1] = -1e38f;
            else if (rh == 2) sc[2] = -1e38f;
            else if (rh == 3) sc[3] = -1e38f;
            else if (rh == 4) sc[4] = -1e38f;
            else if (rh == 5) sc[5] = -1e38f;
            else if (rh == 6) sc[6] = -1e38f;
            else              sc[7] = -1e38f;
        }
    }

    if (lane < n_used) {
        float wf = norm_w ? ((my_sel_p / (wsum + 1e-20f)) * scale_w) : (my_sel_p * scale_w);
        out_idx[(size_t)b * n_used + lane] = my_sel_idx;
        out_w[(size_t)b * n_used + lane]   = wf;
    }
}

// Zero-Sync Coherent Mailbox Signal: copies [batch] router selection + Q8Blk128 to pinned Host RAM
// and releases gpu_ready so CPU AVX-512/AVX2 workers run CONCURRENTLY with GPU Shared+GPU Routed Experts!
// grid = 1, block = 256 (0.5 us total, 100% static HIP Graph capturable!)
__global__ __launch_bounds__(256, 1)
void mcpm_moe_signal_cpu_kernel(
        MoECpuMailbox * __restrict__ mb,
        const int32_t  * __restrict__ moe_idx,   // [batch, n_used]
        const float    * __restrict__ moe_w,     // [batch, n_used]
        const Q8Blk128 * __restrict__ q8_embd,   // [batch, n_embd/128]
        int layer_idx, int batch, int n_used, int n_embd) {
    int tid = threadIdx.x;
    // [Slice B P1]: Sticky status_err check CTA-uniformly BEFORE overwriting mailbox or advancing gpu_ready!
    __shared__ uint32_t s_err;
    if (tid == 0) {
        s_err = __hip_atomic_load((uint32_t *)&mb->status_err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) |
                __hip_atomic_load((uint32_t *)&mb->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (s_err != 0u) return;

    int n_r = batch * n_used;
    for (int i = tid; i < n_r; i += 256) {
        mb->moe_idx[i] = moe_idx[i];
        mb->moe_w[i]   = moe_w[i];
    }
    int n_q8_u32 = (batch * (n_embd >> 7)) * (int)(sizeof(Q8Blk128) / 4);
    const uint32_t * src_u = reinterpret_cast<const uint32_t *>(q8_embd);
    uint32_t       * dst_u = reinterpret_cast<uint32_t *>(mb->q8_embd);
    for (int i = tid; i < n_q8_u32; i += 256) {
        dst_u[i] = src_u[i];
    }
    if (tid == 0) {
        mb->layer_idx  = layer_idx;
        mb->batch_size = batch;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_fetch_add((uint32_t *)&mb->gpu_ready, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Vectorized Zero-Copy Coherent Add from pinned CPU Prefill output into GPU pw.d_x
// grid = dim3(((n_embd >> 2) + 255) / 256, N), block = 256
__global__ __launch_bounds__(256, 4)
void mcpm_add_f32_mapped_kernel(
        const float * __restrict__ src_mapped, // [N, n_embd] coherent pinned host buffer
        float       * __restrict__ dst_x,      // [N, n_embd]
        int n_embd) {
    int c4 = blockIdx.x * 256 + threadIdx.x;
    int n4 = n_embd >> 2;
    if (c4 >= n4) return;
    int t = blockIdx.y;
    size_t base = (size_t)t * n_embd + (size_t)c4 * 4;
    const volatile float * sp = reinterpret_cast<const volatile float *>(src_mapped + base);
    float4 cur = *reinterpret_cast<const float4 *>(dst_x + base);
    cur.x += sp[0]; cur.y += sp[1]; cur.z += sp[2]; cur.w += sp[3];
    *reinterpret_cast<float4 *>(dst_x + base) = cur;
}

// Fused 17-Expert (16 routed + 1 shared) Gate + Up + SwiGLU -> Direct Q8Blk128!
// Supports static OR dynamic GPU hot-expert slot indirection (d_exp_slot[e_id] -> slot or -1 for CPU).
// grid = dim3(n_ff_exp / 32, (n_used + 1) * batch), block = dim3(32, K_WARPS)
template <uint32_t FMT_EXP, uint32_t FMT_SH, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void mcpm_moe_gate_up_swiglu_q8_kernel(
        const uint32_t * __restrict__ gate_exps_soa,
        const uint32_t * __restrict__ up_exps_soa,
        size_t exp_stride_u32,
        const uint32_t * __restrict__ gate_sh_soa,
        const uint32_t * __restrict__ up_sh_soa,
        const int32_t  * __restrict__ moe_idx,   // [batch, n_used]
        const Q8Blk128 * __restrict__ x_q8,      // [batch, n_embd/128]
        Q8Blk128       * __restrict__ q8_moe,    // [batch * (n_used + 1), n_ff_exp/128]
        int n_used, int n_ff_exp, int n_kblk256, int n_gpu_exp,
        const int16_t  * __restrict__ d_exp_slot = nullptr) {
    int tile = blockIdx.x;
    int slot = blockIdx.y;
    int n_active = n_used + 1;
    int b     = slot / n_active;
    int e_loc = slot % n_active;
    int w     = threadIdx.y;
    int lane  = threadIdx.x;

    const Q8Blk128 * xb = x_q8 + (size_t)b * (n_kblk256 * 2);
    float ag = 0.0f, au = 0.0f;

    if (e_loc < n_used) {
        if (n_gpu_exp <= 0) return;
        int e_id = moe_idx[(size_t)b * n_used + e_loc];
        int g_slot = d_exp_slot ? (int)d_exp_slot[e_id] : e_id;
        if (g_slot < 0 || g_slot >= n_gpu_exp) return;
        constexpr int NW = mcpm_soa_nw_v<FMT_EXP>;
        size_t base = (size_t)g_slot * exp_stride_u32 + (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            const Q8Blk128 & x0 = xb[kb * 2], & x1 = xb[kb * 2 + 1];
            size_t off = base + (size_t)kb * (NW * 32);
            if constexpr (FMT_EXP == RDNA_TYPE_Q4_K) {
                dot_q4k_soa_blk256_pair(gate_exps_soa + off, up_exps_soa + off, x0, x1, ag, au);
            } else {
                ag += dot_kquant_soa_blk256<FMT_EXP>(gate_exps_soa + off, x0, x1);
                au += dot_kquant_soa_blk256<FMT_EXP>(up_exps_soa   + off, x0, x1);
            }
        }
    } else {
        constexpr int NW = mcpm_soa_nw_v<FMT_SH>;
        size_t base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
            const Q8Blk128 & x0 = xb[kb * 2], & x1 = xb[kb * 2 + 1];
            size_t off = base + (size_t)kb * (NW * 32);
            if constexpr (FMT_SH == RDNA_TYPE_Q4_K) {
                dot_q4k_soa_blk256_pair(gate_sh_soa + off, up_sh_soa + off, x0, x1, ag, au);
            } else {
                ag += dot_kquant_soa_blk256<FMT_SH>(gate_sh_soa + off, x0, x1);
                au += dot_kquant_soa_blk256<FMT_SH>(up_sh_soa   + off, x0, x1);
            }
        }
    }

    if constexpr (K_WARPS > 1) {
        __shared__ float rg[K_WARPS][32], ru[K_WARPS][32];
        rg[w][lane] = ag; ru[w][lane] = au; __syncthreads();
        if (w != 0) return;
        ag = 0.0f; au = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { ag += rg[k][lane]; au += ru[k][lane]; }
    }
    float v = silu_f(ag) * au;
    mcpm_warp_quant_32_to_q8blk(v, q8_moe + (size_t)slot * (n_ff_exp >> 7), tile >> 2, tile & 3, lane);
}

// Deterministic Fused 17-Expert Weighted Down GEMV (SPLIT_E chunks -> 0 atomicAdd, 0-ULP K1==K3!)
// When SPLIT_E == 9 (default for n_used>=8): chunks 0..7 take balanced routed pairs (0 branch!), chunk 8 takes shared!
// grid = dim3(n_embd / 32, SPLIT_E, batch), block = dim3(32, 2)
template <uint32_t FMT_EXP, uint32_t FMT_SH, int SPLIT_E>
__global__ __launch_bounds__(64, RDNA_GEMV_LAUNCH_MIN_WAVES)
void mcpm_moe_down_weighted_kernel(
        const uint32_t * __restrict__ down_exps_soa,
        size_t exp_stride_u32,
        const uint32_t * __restrict__ down_sh_soa,
        const int32_t  * __restrict__ moe_idx,  // [batch, n_used]
        const float    * __restrict__ moe_w,    // [batch, n_used]
        const Q8Blk128 * __restrict__ q8_moe,   // [batch * (n_used + 1), n_ff_exp/128]
        float          * __restrict__ dst_part, // [batch, SPLIT_E, n_embd]
        int n_embd, int n_used, int n_kblk256, int n_gpu_exp,
        const int16_t  * __restrict__ d_exp_slot = nullptr) {
    int tile  = blockIdx.x;
    int chunk = blockIdx.y;
    int b     = blockIdx.z;
    int w     = threadIdx.y; // 0 or 1
    int lane  = threadIdx.x;
    int row   = (tile << 5) + lane;

    int n_active = n_used + 1;
    int q8_exp_stride = n_kblk256 * 2;
    const Q8Blk128 * q8_b = q8_moe + (size_t)b * n_active * q8_exp_stride;

    float acc = 0.0f;
    if constexpr (SPLIT_E == 9) {
        if (chunk < 8) {
            if (n_gpu_exp > 0) {
                constexpr int NW = mcpm_soa_nw_v<FMT_EXP>;
                int e_start = (chunk * n_used) >> 3;
                int e_end   = ((chunk + 1) * n_used) >> 3;
#pragma unroll 1
                for (int e_loc = e_start; e_loc < e_end; ++e_loc) {
                    int e_id = moe_idx[(size_t)b * n_used + e_loc];
                    int g_slot = d_exp_slot ? (int)d_exp_slot[e_id] : e_id;
                    if (g_slot < 0 || g_slot >= n_gpu_exp) continue;
                    const Q8Blk128 * xe = q8_b + (size_t)e_loc * q8_exp_stride;
                    float we  = moe_w[(size_t)b * n_used + e_loc];
                    size_t base = (size_t)g_slot * exp_stride_u32 + (size_t)tile * n_kblk256 * (NW * 32) + lane;
                    float edot = 0.0f;
#pragma unroll 1
                    for (int kb = w; kb < n_kblk256; kb += 2) {
                        edot += dot_kquant_soa_blk256<FMT_EXP>(down_exps_soa + base + (size_t)kb * (NW * 32), xe[kb * 2], xe[kb * 2 + 1]);
                    }
                    acc = __fmaf_rn(we, edot, acc);
                }
            }
        } else {
            constexpr int NW = mcpm_soa_nw_v<FMT_SH>;
            const Q8Blk128 * xe = q8_b + (size_t)n_used * q8_exp_stride;
            size_t base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
            float edot = 0.0f;
#pragma unroll 1
            for (int kb = w; kb < n_kblk256; kb += 2) {
                edot += dot_kquant_soa_blk256<FMT_SH>(down_sh_soa + base + (size_t)kb * (NW * 32), xe[kb * 2], xe[kb * 2 + 1]);
            }
            acc = edot;
        }
    } else if constexpr (SPLIT_E == 1) {
        // Shared-expert-only fast path when 100% routed experts are on CPU (n_gpu_exp == 0)!
        constexpr int NW = mcpm_soa_nw_v<FMT_SH>;
        const Q8Blk128 * xe = q8_b + (size_t)n_used * q8_exp_stride;
        size_t base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
        float edot = 0.0f;
#pragma unroll 1
        for (int kb = w; kb < n_kblk256; kb += 2) {
            edot += dot_kquant_soa_blk256<FMT_SH>(down_sh_soa + base + (size_t)kb * (NW * 32), xe[kb * 2], xe[kb * 2 + 1]);
        }
        acc = edot;
    } else {
        int e_start = (chunk * n_active) / SPLIT_E;
        int e_end   = ((chunk + 1) * n_active) / SPLIT_E;
#pragma unroll 1
        for (int e_loc = e_start; e_loc < e_end; ++e_loc) {
            const Q8Blk128 * xe = q8_b + (size_t)e_loc * q8_exp_stride;
            if (e_loc < n_used) {
                if (n_gpu_exp <= 0) continue;
                int e_id  = moe_idx[(size_t)b * n_used + e_loc];
                int g_slot = d_exp_slot ? (int)d_exp_slot[e_id] : e_id;
                if (g_slot < 0 || g_slot >= n_gpu_exp) continue;
                constexpr int NW = mcpm_soa_nw_v<FMT_EXP>;
                float we  = moe_w[(size_t)b * n_used + e_loc];
                size_t base = (size_t)g_slot * exp_stride_u32 + (size_t)tile * n_kblk256 * (NW * 32) + lane;
                float edot = 0.0f;
#pragma unroll 1
                for (int kb = w; kb < n_kblk256; kb += 2) {
                    edot += dot_kquant_soa_blk256<FMT_EXP>(down_exps_soa + base + (size_t)kb * (NW * 32), xe[kb * 2], xe[kb * 2 + 1]);
                }
                acc = __fmaf_rn(we, edot, acc);
            } else {
                constexpr int NW = mcpm_soa_nw_v<FMT_SH>;
                size_t base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
                float edot = 0.0f;
#pragma unroll 1
                for (int kb = w; kb < n_kblk256; kb += 2) {
                    edot += dot_kquant_soa_blk256<FMT_SH>(down_sh_soa + base + (size_t)kb * (NW * 32), xe[kb * 2], xe[kb * 2 + 1]);
                }
                acc += edot;
            }
        }
    }

    __shared__ float red[2][32];
    red[w][lane] = acc;
    __syncthreads();
    if (w != 0) return;
    float sum = red[0][lane] + red[1][lane];
    dst_part[((size_t)b * SPLIT_E + chunk) * n_embd + row] = sum;
}

template <int SPLIT_E>
__global__ __launch_bounds__(256, 4)
void mcpm_split_reduce_batched_add_kernel(
        const float * __restrict__ part, // [batch, SPLIT_E, n_embd]
        float * __restrict__ dst_x,      // [batch, n_embd]
        int n_embd) {
    int r = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (r >= n_embd) return;
    const float * pb = part + (size_t)b * SPLIT_E * n_embd + r;
    float s = pb[0];
#pragma unroll
    for (int k = 1; k < SPLIT_E; ++k) s += pb[(size_t)k * n_embd];
    dst_x[(size_t)b * n_embd + r] += s;
}

// Fused Split-K / Split-E (+ Optional Zero-Sync CPU MoE Wait & Merge!) Residual Add + Next-Layer RMSNorm -> Q8Blk128!
// Eliminates 55 kernel launches & 55 DRAM reads of d_x per token (both K=1 and K=3, 0-ULP K1==K3!)
// grid = dim3(1, batch), block = 512 (or 256 for n_embd < 2048)
template <int SPLIT, bool SAVE_NORM, bool HAS_CPU = false>
__global__ __launch_bounds__(512, 2)
void mcpm_split_reduce_add_rmsnorm_q8_kernel(
        const float * __restrict__ part,      // base pointer; batch b starts at b * part_batch_stride_f
        size_t part_batch_stride_f,           // floats between batch elements (SPLIT*n_embd or d_sk1-d_sk0)
        float * __restrict__ dst_x,           // [batch, n_embd] (updated in-place!)
        const float * __restrict__ norm_w,    // [n_embd]
        float * __restrict__ x_norm_out,      // [batch, n_embd] (when SAVE_NORM)
        Q8Blk128 * __restrict__ q8_out,       // [batch, n_embd/128]
        int n_embd, float eps,
        MoECpuMailbox * __restrict__ d_mb = nullptr) {
    int b        = blockIdx.y;
    int tid      = threadIdx.x;
    int wid      = tid >> 5;
    int lane     = tid & 31;
    int n_warps  = blockDim.x >> 5;
    int n_blk128 = n_embd >> 7;
    int n4       = n_embd >> 2;

    __shared__ int s_cpu_err;
    if constexpr (HAS_CPU) {
        if (tid == 0) {
            // [Slice B P1]: Sticky status_err check BEFORE spinning or reading d_mb->cpu_out!
            // If an earlier layer timed out or aborted, suppress waiting & CPU merge on ALL subsequent layers.
            int err = ((__hip_atomic_load((uint32_t *)&d_mb->status_err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) ||
                       (__hip_atomic_load((uint32_t *)&d_mb->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u)) ? 1 : 0;
            if (!err) {
                uint32_t target = __hip_atomic_load((uint32_t *)&d_mb->gpu_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                int spins = 0;
                while ((int32_t)(__hip_atomic_load((uint32_t *)&d_mb->cpu_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0) {
                    if (__hip_atomic_load((uint32_t *)&d_mb->abort_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0u ||
                        __hip_atomic_load((uint32_t *)&d_mb->status_err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                        err = 1;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(2);
                    if (++spins > 100000000) {
                        err = 1;
                        break; // TDR safety guard -> mark sticky status_err & skip dirty cpu_b read!
                    }
                }
                if (err) {
                    __hip_atomic_store((uint32_t *)&d_mb->status_err, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __threadfence_system();
            s_cpu_err = err;
        }
        __syncthreads();
    }

    const float4 * p4_b = reinterpret_cast<const float4 *>(part + (size_t)b * part_batch_stride_f);
    float4 *       x4_b = reinterpret_cast<float4 *>(dst_x + (size_t)b * n_embd);
    const float4 * nw4  = reinterpret_cast<const float4 *>(norm_w);
    float4 *       xno4 = SAVE_NORM ? reinterpret_cast<float4 *>(x_norm_out + (size_t)b * n_embd) : nullptr;
    Q8Blk128 *     q8_b = q8_out + (size_t)b * n_blk128;
    const volatile float * cpu_b = HAS_CPU ? reinterpret_cast<const volatile float *>(d_mb->cpu_out + (size_t)b * n_embd) : nullptr;
    const bool use_cpu_b = HAS_CPU && (s_cpu_err == 0);

    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (wid < n_blk128) {
        {
            int idx4 = wid * 32 + lane;
            float4 s4 = p4_b[idx4];
#pragma unroll
            for (int k = 1; k < SPLIT; ++k) {
                float4 pk = p4_b[(size_t)k * n4 + idx4];
                s4.x += pk.x; s4.y += pk.y; s4.z += pk.z; s4.w += pk.w;
            }
            if constexpr (HAS_CPU) {
                if (use_cpu_b) {
                    const volatile float * cp = cpu_b + idx4 * 4;
                    s4.x += cp[0]; s4.y += cp[1]; s4.z += cp[2]; s4.w += cp[3];
                }
            }
            float4 cur = x4_b[idx4];
            x0 = make_float4(cur.x + s4.x, cur.y + s4.y, cur.z + s4.z, cur.w + s4.w);
            x4_b[idx4] = x0;
            ss = __fmaf_rn(x0.x, x0.x, __fmaf_rn(x0.y, x0.y, __fmaf_rn(x0.z, x0.z, x0.w * x0.w)));
        }
        for (int blk = wid + n_warps; blk < n_blk128; blk += n_warps) {
            int idx4 = blk * 32 + lane;
            float4 s4 = p4_b[idx4];
#pragma unroll
            for (int k = 1; k < SPLIT; ++k) {
                float4 pk = p4_b[(size_t)k * n4 + idx4];
                s4.x += pk.x; s4.y += pk.y; s4.z += pk.z; s4.w += pk.w;
            }
            if constexpr (HAS_CPU) {
                if (use_cpu_b) {
                    const volatile float * cp = cpu_b + idx4 * 4;
                    s4.x += cp[0]; s4.y += cp[1]; s4.z += cp[2]; s4.w += cp[3];
                }
            }
            float4 cur = x4_b[idx4];
            float4 xv = make_float4(cur.x + s4.x, cur.y + s4.y, cur.z + s4.z, cur.w + s4.w);
            x4_b[idx4] = xv;
            ss = __fmaf_rn(xv.x, xv.x, __fmaf_rn(xv.y, xv.y, __fmaf_rn(xv.z, xv.z, __fmaf_rn(xv.w, xv.w, ss))));
        }
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float ws[16];
    if (lane == 0) ws[wid] = ss;
    __syncthreads();
    float tot = warp_reduce_sum32((lane < n_warps) ? ws[lane] : 0.0f);
    float sc  = rsqrtf(tot / (float)n_embd + eps);

    if (wid < n_blk128) {
        {
            int idx4 = wid * 32 + lane;
            float4 nw = nw4[idx4];
            float v[4] = { x0.x * sc * nw.x, x0.y * sc * nw.y, x0.z * sc * nw.z, x0.w * sc * nw.w };
            if constexpr (SAVE_NORM) xno4[idx4] = make_float4(v[0], v[1], v[2], v[3]);
            mcpm_grp8_quant_128_to_q8blk(v, q8_b, wid, lane);
        }
        for (int blk = wid + n_warps; blk < n_blk128; blk += n_warps) {
            int idx4 = blk * 32 + lane;
            float4 xv = x4_b[idx4], nw = nw4[idx4];
            float v[4] = { xv.x * sc * nw.x, xv.y * sc * nw.y, xv.z * sc * nw.z, xv.w * sc * nw.w };
            if constexpr (SAVE_NORM) xno4[idx4] = make_float4(v[0], v[1], v[2], v[3]);
            mcpm_grp8_quant_128_to_q8blk(v, q8_b, blk, lane);
        }
    }
}

// ============================================================================
// 7. Head-Dim-128 Full NEOX RoPE (NO QK-Norm) + Compact KVQ8HeadTok128
//    + GQA=8 Split-KV FlashDecoding -> Direct Q8Blk128 (K=1 & K=3)
//    + RDNA 4 Conflict-Free FlashAttention-2/4 WMMA Prefill (128-dim)
// ============================================================================
__device__ __forceinline__ void mcpm_rope128_neox_warp(
        float (&x)[4], int pos, float freq_base, int lane) {
    float inv_log_base = -(2.0f / 128.0f) * log2f(freq_base);
    float fpos = (float)pos;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float partner = __shfl_xor(x[j], 16, 32);
        int pair = ((lane & 15) << 2) + j; // 0..63
        float th = fpos * exp2f(inv_log_base * (float)pair);
        float st, ct;
        sincosf(th, &st, &ct);
        x[j] = (lane < 16) ? (x[j] * ct - partner * st) : (partner * st + x[j] * ct);
    }
}

// Unified K=1 / K=3 (FROM_DPOS=true) & Prefill N (FROM_DPOS=false) 128-dim RoPE + Q8 KV Store!
// grid = dim3(n_head + n_kv, batch), block = 32 (0 LDS, 0 barriers!)
template <bool FROM_DPOS>
__global__ __launch_bounds__(32, 16)
void fa_rope128_kvstore_q8_kernel(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const int32_t * __restrict__ d_pos, int pos0,
        float * __restrict__ q_rot_out,
        KVQ8HeadTok128 * const * __restrict__ page_table,
        int n_head, int n_kv, float freq_base) {
    int h    = blockIdx.x;
    int b    = blockIdx.y;
    int lane = threadIdx.x;
    int pos  = FROM_DPOS ? d_pos[b] : (pos0 + b);
    int d0   = lane * 4;

    if (h < n_head) {
        float4 q4 = *(const float4 *)(q_buf + ((size_t)b * n_head + h) * 128 + d0);
        float q[4] = { q4.x, q4.y, q4.z, q4.w };
        mcpm_rope128_neox_warp(q, pos, freq_base, lane);
        *(float4 *)(q_rot_out + ((size_t)b * n_head + h) * 128 + d0) = make_float4(q[0], q[1], q[2], q[3]);
    } else {
        int kvh = h - n_head;
        float4 k4 = *(const float4 *)(k_buf + ((size_t)b * n_kv + kvh) * 128 + d0);
        float4 v4 = *(const float4 *)(v_buf + ((size_t)b * n_kv + kvh) * 128 + d0);
        float k[4] = { k4.x, k4.y, k4.z, k4.w };
        float v[4] = { v4.x, v4.y, v4.z, v4.w };
        mcpm_rope128_neox_warp(k, pos, freq_base, lane);

        int pg_i = pos / KV_PAGE_SIZE, t_pg = pos % KV_PAGE_SIZE;
        KVQ8HeadTok128 * pg = page_table[pg_i];
        KVQ8HeadTok128 & kh = pg[(0 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
        KVQ8HeadTok128 & vh = pg[(1 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];

        float ak = grp8_reduce_max(fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3]))));
        float av = grp8_reduce_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        float dk = ak * (1.0f / 127.0f), dv = av * (1.0f / 127.0f);
        float ik = (ak > 1e-12f) ? (127.0f / ak) : 0.0f;
        float iv = (av > 1e-12f) ? (127.0f / av) : 0.0f;
        uint32_t pk = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(k[0] * ik))) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(k[1] * ik))) << 8) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(k[2] * ik))) << 16) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(k[3] * ik))) << 24);
        uint32_t pv = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(v[0] * iv))) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(v[1] * iv))) << 8) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(v[2] * iv))) << 16) |
                     ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(v[3] * iv))) << 24);
        *(uint32_t *)(kh.qs + d0) = pk;
        *(uint32_t *)(vh.qs + d0) = pv;
        if ((lane & 7) == 0) {
            kh.d[lane >> 3] = __float2half(dk);
            vh.d[lane >> 3] = __float2half(dv);
        }
    }
}

__device__ __forceinline__ void mcpm_quantize_q128_lane_i8(
        float4 q4, int32_t & q_i8, float & d_out) {
    float amax = fmaxf(fmaxf(fabsf(q4.x), fabsf(q4.y)), fmaxf(fabsf(q4.z), fabsf(q4.w)));
    amax = grp8_reduce_max(amax);
    d_out = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, (int)rintf(q4.x * inv)));
    int q1 = max(-127, min(127, (int)rintf(q4.y * inv)));
    int q2 = max(-127, min(127, (int)rintf(q4.z * inv)));
    int q3 = max(-127, min(127, (int)rintf(q4.w * inv)));
    q_i8 = (int32_t)((uint32_t)(uint8_t)(int8_t)q0 |
                    ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                    ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                    ((uint32_t)(uint8_t)(int8_t)q3 << 24));
}

// GQA Split-KV Stage 1 for head_dim=128 (K_TOK in {1, 3}, S_WARPS=2 warps/token/split, branchless 1-exp2f, 0 spills!)
// grid = dim3(n_head / GQA, FA_SPLIT_KV), block = dim3(32, K_TOK * S_WARPS)
template <int K_TOK, int GQA, int S_WARPS = 2>
__global__ __launch_bounds__(32 * K_TOK * S_WARPS, (K_TOK * S_WARPS >= 4) ? 2 : 4)
void fa_decode_splitkv_q8_128_multi_kernel(
        const float * __restrict__ q_rot,
        KVQ8HeadTok128 * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos0,
        float * __restrict__ part_m, float * __restrict__ part_l, float * __restrict__ part_o,
        int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp  = blockIdx.x, sp = blockIdx.y;
    int lane = threadIdx.x;
    int wy   = threadIdx.y;
    int b    = (S_WARPS > 1) ? (wy / S_WARPS) : wy;
    int sw   = (S_WARPS > 1) ? (wy % S_WARPS) : 0;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int pos0 = *d_pos0;
    int q_pos_b = pos0 + b;
    int seq_b = q_pos_b + 1;
    int seq_max = pos0 + K_TOK;
    int n_pages_max = (seq_max + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

    if (sp >= n_pages_max) {
        if (sw == 0 && lane == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int slot = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
                part_m[slot] = -1e30f; part_l[slot] = 0.0f;
            }
        }
        return;
    }

    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);
    int32_t q_i8[GQA];
    float dq[GQA], ov[GQA][4], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        float4 q4 = *(const float4 *)(q_rot + ((size_t)b * n_head + (qh_base + g)) * 128 + lane * 4);
        float d_q;
        mcpm_quantize_q128_lane_i8(q4, q_i8[g], d_q);
        dq[g] = d_q * MCPM_LOG2E_OVER_SQRT128;
        ov[g][0] = ov[g][1] = ov[g][2] = ov[g][3] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    int q8_bi = lane >> 3;
    int pg_stride = FA_SPLIT_KV * S_WARPS;
    for (int pg_i = sp + sw * FA_SPLIT_KV; pg_i < n_pages_max; pg_i += pg_stride) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_b - pg_pos0);
        if (t_end <= 0) break;
        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos_b);
        const KVQ8HeadTok128 * pg   = page_table[pg_i];
        const KVQ8HeadTok128 * pg_k = pg + (0 * n_kv + kv_h) * KV_PAGE_SIZE;
        const KVQ8HeadTok128 * pg_v = pg + (1 * n_kv + kv_h) * KV_PAGE_SIZE;
        for (int t = 0; t < t_end; ++t) {
            const KVQ8HeadTok128 & kh = pg_k[t];
            float dk = __half2float(kh.d[q8_bi]);
            int32_t ki = *(const int32_t *)(kh.qs + lane * 4);
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + t, q_pos_b) : 0.0f;

            float al_g[GQA], p_g[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int idot = dp4a_ss(ki, q_i8[g], 0);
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

            const KVQ8HeadTok128 & vh = pg_v[t];
            float dv = __half2float(vh.d[q8_bi]);
            int32_t vi = *(const int32_t *)(vh.qs + lane * 4);
            const int8_t * vs = reinterpret_cast<const int8_t *>(&vi);
            float vf0 = (float)vs[0] * dv, vf1 = (float)vs[1] * dv;
            float vf2 = (float)vs[2] * dv, vf3 = (float)vs[3] * dv;

#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float al = al_g[g], p = p_g[g];
                ov[g][0] = __fmaf_rn(ov[g][0], al, p * vf0);
                ov[g][1] = __fmaf_rn(ov[g][1], al, p * vf1);
                ov[g][2] = __fmaf_rn(ov[g][2], al, p * vf2);
                ov[g][3] = __fmaf_rn(ov[g][3], al, p * vf3);
            }
        }
    }

    if constexpr (S_WARPS == 1) {
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int slot_out = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
            if (lane == 0) { part_m[slot_out] = m_run[g]; part_l[slot_out] = l_run[g]; }
            *(float4 *)(part_o + (size_t)slot_out * 128 + lane * 4) =
                make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        }
    } else {
        // Fast exit when only sw==0 had pages (seq <= 512): 0 LDS, 0 __syncthreads!
        if (sp + FA_SPLIT_KV >= n_pages_max) {
            if (sw == 0) {
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    int slot_out = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
                    if (lane == 0) { part_m[slot_out] = m_run[g]; part_l[slot_out] = l_run[g]; }
                    *(float4 *)(part_o + (size_t)slot_out * 128 + lane * 4) =
                        make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
                }
            }
            return;
        }
        // Merge S_WARPS=2 warps in compact LDS (K_TOK * GQA * (128+2) floats <= 6.2 KB!)
        __shared__ float sm_m[K_TOK][GQA];
        __shared__ float sm_l[K_TOK][GQA];
        __shared__ float4 sm_o[K_TOK][GQA][32];
        if (sw == 1) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                if (lane == 0) { sm_m[b][g] = m_run[g]; sm_l[b][g] = l_run[g]; }
                sm_o[b][g][lane] = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
            }
        }
        __syncthreads();
        if (sw == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float m0 = m_run[g], l0 = l_run[g];
                float m1 = sm_m[b][g], l1 = sm_l[b][g];
                float4 o0 = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
                if (l1 > 0.0f) {
                    float4 o1 = sm_o[b][g][lane];
                    if (l0 <= 0.0f) {
                        m0 = m1; l0 = l1; o0 = o1;
                    } else {
                        bool upd = (m1 > m0);
                        float mn = upd ? m1 : m0;
                        float ev = exp2f(upd ? (m0 - m1) : (m1 - m0));
                        float a0 = upd ? ev : 1.0f;
                        float a1 = upd ? 1.0f : ev;
                        l0 = __fmaf_rn(l0, a0, l1 * a1);
                        o0.x = __fmaf_rn(o0.x, a0, o1.x * a1);
                        o0.y = __fmaf_rn(o0.y, a0, o1.y * a1);
                        o0.z = __fmaf_rn(o0.z, a0, o1.z * a1);
                        o0.w = __fmaf_rn(o0.w, a0, o1.w * a1);
                        m0 = mn;
                    }
                }
                int slot_out = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
                if (lane == 0) { part_m[slot_out] = m0; part_l[slot_out] = l0; }
                *(float4 *)(part_o + (size_t)slot_out * 128 + lane * 4) = o0;
            }
        }
    }
}

// Multi-Warp Split-KV Stage 2 Reduce + Sigmoid(attn_gate) -> Direct Q8Blk128 (4 warps/CTA -> 4x parallel!)
// grid = dim3(n_head, K_TOK), block = dim3(32, 4) = 128
template <int K_TOK>
__global__ __launch_bounds__(128, 4)
void fa_splitkv_reduce_128_gate_q8_multi_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const float * __restrict__ part_o,
        const float * __restrict__ gate_buf, const int32_t * __restrict__ d_pos0,
        Q8Blk128 * __restrict__ q8_out, int n_head) {
    int qh = blockIdx.x, b = blockIdx.y, lane = threadIdx.x, w = threadIdx.y;
    int seq_b = *d_pos0 + b + 1;
    int n_pages_b = (seq_b + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int n_sp = min(FA_SPLIT_KV, n_pages_b);
    if (n_sp < 1) n_sp = 1;
    int base_s = (b * n_head + qh) * FA_SPLIT_KV;

    // Fast 1-split path (seq <= 16): 0 LDS, 0 __syncthreads!
    if (n_sp == 1) {
        if (w != 0) return;
        float l = part_l[base_s];
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float4 pv = *(const float4 *)(part_o + (size_t)base_s * 128 + lane * 4);
        float4 g4 = *(const float4 *)(gate_buf + ((size_t)b * n_head + qh) * 128 + lane * 4);
        float y[4] = {
            (pv.x * inv_l) / (1.0f + expf(-g4.x)),
            (pv.y * inv_l) / (1.0f + expf(-g4.y)),
            (pv.z * inv_l) / (1.0f + expf(-g4.z)),
            (pv.w * inv_l) / (1.0f + expf(-g4.w))
        };
        mcpm_grp8_quant_128_to_q8blk(y, q8_out, b * n_head + qh, lane);
        return;
    }

    float mw = -1e30f, lw = 0.0f;
    float ow[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int s = w; s < n_sp; s += 4) {
        float l = part_l[base_s + s];
        if (l > 0.0f) {
            float m = part_m[base_s + s];
            float4 pv = *(const float4 *)(part_o + (size_t)(base_s + s) * 128 + lane * 4);
            if (lw <= 0.0f) {
                mw = m; lw = l;
                ow[0] = pv.x; ow[1] = pv.y; ow[2] = pv.z; ow[3] = pv.w;
            } else {
                bool upd = (m > mw);
                float mn = upd ? m : mw;
                float ev = exp2f(upd ? (mw - m) : (m - mw));
                float a0 = upd ? ev : 1.0f;
                float a1 = upd ? 1.0f : ev;
                lw = __fmaf_rn(lw, a0, l * a1);
                ow[0] = __fmaf_rn(ow[0], a0, pv.x * a1);
                ow[1] = __fmaf_rn(ow[1], a0, pv.y * a1);
                ow[2] = __fmaf_rn(ow[2], a0, pv.z * a1);
                ow[3] = __fmaf_rn(ow[3], a0, pv.w * a1);
                mw = mn;
            }
        }
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float4 sm_o[4][32];
    if (lane == 0) { sm_m[w] = mw; sm_l[w] = lw; }
    sm_o[w][lane] = make_float4(ow[0], ow[1], ow[2], ow[3]);
    __syncthreads();
    if (w != 0) return;

    float mm = -1e30f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (sm_l[k] > 0.0f) mm = fmaxf(mm, sm_m[k]);
    }
    float lsum = 0.0f;
    float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float lk = sm_l[k];
        if (lk > 0.0f) {
            float wk = exp2f(sm_m[k] - mm);
            lsum = __fmaf_rn(wk, lk, lsum);
            float4 pk = sm_o[k][lane];
            o[0] = __fmaf_rn(wk, pk.x, o[0]); o[1] = __fmaf_rn(wk, pk.y, o[1]);
            o[2] = __fmaf_rn(wk, pk.z, o[2]); o[3] = __fmaf_rn(wk, pk.w, o[3]);
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    float4 g4 = *(const float4 *)(gate_buf + ((size_t)b * n_head + qh) * 128 + lane * 4);
    float y[4] = {
        (o[0] * inv_l) / (1.0f + expf(-g4.x)),
        (o[1] * inv_l) / (1.0f + expf(-g4.y)),
        (o[2] * inv_l) / (1.0f + expf(-g4.z)),
        (o[3] * inv_l) / (1.0f + expf(-g4.w))
    };
    // Each head is 128 dims = EXACTLY 1 Q8Blk128!
    mcpm_grp8_quant_128_to_q8blk(y, q8_out, b * n_head + qh, lane);
}

// Portable Batched Causal Prefill Attention (head_dim=128, GQA=8, dp4a_ss, 0 LDS, works on ALL RDNA!)
// grid = dim3(n_head / GQA, N), block = 32
template <int GQA>
__global__ __launch_bounds__(32, RDNA_KV_LAUNCH_MIN_BLOCKS * 2)
void batched_fa_causal_prefill_128_gqa_kernel(
        const float * __restrict__ q_rot, const float * __restrict__ gate_buf,
        KVQ8HeadTok128 * const * __restrict__ page_table, int pos0,
        float * __restrict__ out, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int q_pos = pos0 + t;
    int seq_len = q_pos + 1;
    int n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int q8_bi = lane >> 3;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    int32_t q_i8[GQA];
    float dq[GQA], ov[GQA][4], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        float4 q4 = *(const float4 *)(q_rot + ((size_t)t * n_head + qh_base + g) * 128 + lane * 4);
        float d_q;
        mcpm_quantize_q128_lane_i8(q4, q_i8[g], d_q);
        dq[g] = d_q * MCPM_LOG2E_OVER_SQRT128;
        ov[g][0] = ov[g][1] = ov[g][2] = ov[g][3] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    for (int pg_i = 0; pg_i < n_pages; ++pg_i) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_len - pg_pos0);
        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos);
        const KVQ8HeadTok128 * pg   = page_table[pg_i];
        const KVQ8HeadTok128 * pg_k = pg + (0 * n_kv + kv_h) * KV_PAGE_SIZE;
        const KVQ8HeadTok128 * pg_v = pg + (1 * n_kv + kv_h) * KV_PAGE_SIZE;
        for (int ti = 0; ti < t_end; ++ti) {
            const KVQ8HeadTok128 & kh = pg_k[ti];
            float dk = __half2float(kh.d[q8_bi]);
            int32_t ki = *(const int32_t *)(kh.qs + lane * 4);
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + ti, q_pos) : 0.0f;
            float al_g[GQA], p_g[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int idot = dp4a_ss(ki, q_i8[g], 0);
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
            const KVQ8HeadTok128 & vh = pg_v[ti];
            float dv = __half2float(vh.d[q8_bi]);
            int32_t vi = *(const int32_t *)(vh.qs + lane * 4);
            const int8_t * vs = reinterpret_cast<const int8_t *>(&vi);
            float vf0 = (float)vs[0] * dv, vf1 = (float)vs[1] * dv;
            float vf2 = (float)vs[2] * dv, vf3 = (float)vs[3] * dv;
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float al = al_g[g], p = p_g[g];
                ov[g][0] = __fmaf_rn(ov[g][0], al, p * vf0);
                ov[g][1] = __fmaf_rn(ov[g][1], al, p * vf1);
                ov[g][2] = __fmaf_rn(ov[g][2], al, p * vf2);
                ov[g][3] = __fmaf_rn(ov[g][3], al, p * vf3);
            }
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = qh_base + g;
        float inv_l = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
        float4 g4 = *(const float4 *)(gate_buf + ((size_t)t * n_head + qh) * 128 + lane * 4);
        *(float4 *)(out + ((size_t)t * n_head + qh) * 128 + lane * 4) = make_float4(
            (ov[g][0] * inv_l) / (1.0f + expf(-g4.x)),
            (ov[g][1] * inv_l) / (1.0f + expf(-g4.y)),
            (ov[g][2] * inv_l) / (1.0f + expf(-g4.z)),
            (ov[g][3] * inv_l) / (1.0f + expf(-g4.w)));
    }
}

// RDNA 4 (gfx12xx) Native INT8 QK + FP16 PV FlashAttention-2 WMMA Prefill (head_dim=128)
// - Native INT8 WMMA for Q*K^T (0 K dequant, 4.6 KB sK_i8, 2x WMMA throughput, exact g=32 Decode parity!)
// - Unified BN=32 Softmax (1x O_acc rescale per 32 KV tokens) + 8-bank rotated sV_T stores + AttnFocusTable!
// grid = dim3(n_head / GQA_W, (N + TOK_WAVES*16 - 1) / (TOK_WAVES*16)), block = 32 * GQA_W * TOK_WAVES
template <int GQA_W, int TOK_WAVES>
__global__ __launch_bounds__(32 * GQA_W * TOK_WAVES, 2)
void batched_fa_causal_prefill_128_wmma_rdna4_kernel(
        const float * __restrict__ q_rot,
        const float * __restrict__ gate_buf,
        KVQ8HeadTok128 * const * __restrict__ page_table,
        int pos0,
        float * __restrict__ out,
        int n_head, int n_kv, int N,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    typedef float    v8f __attribute__((ext_vector_type(8)));
    typedef _Float16 v8h __attribute__((ext_vector_type(8)));

    constexpr int NWAVES = GQA_W * TOK_WAVES;
    constexpr int BQ_TOK = TOK_WAVES * 16;

    int grp   = blockIdx.x, q_blk = blockIdx.y;
    int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int ln_r  = lane & 15, ln_h = lane >> 4;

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

    rdna_v2i Q_i8[8];
    float    Q_sc[4];
    {
        const float * q_ptr = (t_q < N) ? (q_rot + ((size_t)t_q * n_head + qh) * 128) : nullptr;
        auto pack4_i8 = [](float x0, float x1, float x2, float x3, float inv) -> int {
            int q0 = max(-127, min(127, (int)rintf(x0 * inv)));
            int q1 = max(-127, min(127, (int)rintf(x1 * inv)));
            int q2 = max(-127, min(127, (int)rintf(x2 * inv)));
            int q3 = max(-127, min(127, (int)rintf(x3 * inv)));
            return (int)((uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                         ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
        };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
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
            Q_sc[g] = d_q * MCPM_LOG2E_OVER_SQRT128;
            Q_i8[g * 2 + 0] = { pack4_i8(a0.x, a0.y, a0.z, a0.w, inv), pack4_i8(b0.x, b0.y, b0.z, b0.w, inv) };
            Q_i8[g * 2 + 1] = { pack4_i8(a1.x, a1.y, a1.z, a1.w, inv), pack4_i8(b1.x, b1.y, b1.z, b1.w, inv) };
        }
    }

    v8f O_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) O_acc[dt] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f;
    float l_run = 0.0f;

    alignas(16) __shared__ union {
        struct {
            uint4  sK_i8[32][9];    // 4.6 KB: [t32][g*2 + ln_h], 0 bank conflict!
            float  sK_d[4][36];     // 0.58 KB: [g][t32], 16B aligned broadcast!
            __half sV_T[128][40];   // 10.2 KB (BLOCK_N+8) -> 15.4 KB total!
        } kv;
        float s_out[NWAVES][128];   // <= 4 KB
    } smem;

    int q8_bi  = lane >> 3;
    int base_d = lane * 4;
    int col_u4 = q8_bi * 2 + ((lane >> 1) & 1);
    int word_i = ((lane >> 1) & 2) | (lane & 1);

    for (int pg0 = 0; pg0 < n_pages_cta; pg0 += 2) {
#pragma unroll 1
        for (int t32 = wid; t32 < 32; t32 += NWAVES) {
            int pg_i = pg0 + (t32 >> 4);
            int t_pg = t32 & 15;
            int g_pos_k = pg_i * KV_PAGE_SIZE + t_pg;
            int32_t ki = 0, vi = 0;
            float dk = 0.0f, dv = 0.0f;
            if (pg_i < n_pages_cta && g_pos_k <= max_pos_cta) {
                const KVQ8HeadTok128 * pg8 = page_table[pg_i];
                const KVQ8HeadTok128 & kh = pg8[(0 * n_kv + kv_h) * KV_PAGE_SIZE + t_pg];
                const KVQ8HeadTok128 & vh = pg8[(1 * n_kv + kv_h) * KV_PAGE_SIZE + t_pg];
                dk = __half2float(kh.d[q8_bi]);
                dv = __half2float(vh.d[q8_bi]);
                ki = *(const int32_t *)(kh.qs + base_d);
                vi = *(const int32_t *)(vh.qs + base_d);
            }
            ((int32_t *)&smem.kv.sK_i8[t32][col_u4])[word_i] = ki;
            if ((lane & 7) == 0) smem.kv.sK_d[q8_bi][t32] = dk;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j = (k + (lane >> 1)) & 3;
                int8_t sb = (int8_t)(((uint32_t)vi >> (j * 8)) & 0xFFu);
                smem.kv.sV_T[base_d + j][t32] = __float2half_rn((float)sb * dv);
            }
        }
        __syncthreads();

        int pg0_pos0 = pg0 * KV_PAGE_SIZE;
        if (t_q_wave0 < N && pg0_pos0 <= max_pos_wave) {
            bool has_sub1 = (pg0 + 1 < n_pages_cta) && (pg0_pos0 + 16 <= max_pos_wave);
            bool tile_focus = layer_focus && attn_focus_page_active(focus, pg0_pos0, pg0_pos0 + (has_sub1 ? 32 : 16), max_pos_wave);

            auto compute_qk_sub = [&](int kv_off) -> v8f {
                v8f S_acc = {0,0,0,0,0,0,0,0};
                const rdna_v8i z = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int g = 0; g < 4; ++g) {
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
                }
                return S_acc;
            };

            v8f S_acc0 = compute_qk_sub(0);
            float m_tile = -1e30f;
            int kv_base0 = pg0_pos0 + ln_h * 8;
            bool need_mask0 = (pg0_pos0 + 15 > pos0 + t_q_wave0) || (t_q_wave0 + 15 >= N);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int kp = kv_base0 + i;
                bool ok = q_valid && ((!need_mask0) || (kp <= g_pos_q));
                float s = ok ? S_acc0[i] : -1e30f;
                if (ok && tile_focus) {
                    float fb = attn_focus_bias_log2(focus, kp, g_pos_q);
                    if (fb != 0.0f) s += fb;
                }
                S_acc0[i] = s;
                m_tile = fmaxf(m_tile, s);
            }

            v8f S_acc1 = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
            if (has_sub1) {
                S_acc1 = compute_qk_sub(16);
                int kv_base1 = pg0_pos0 + 16 + ln_h * 8;
                bool need_mask1 = (pg0_pos0 + 31 > pos0 + t_q_wave0) || (t_q_wave0 + 15 >= N);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kp = kv_base1 + i;
                    bool ok = q_valid && ((!need_mask1) || (kp <= g_pos_q));
                    float s = ok ? S_acc1[i] : -1e30f;
                    if (ok && tile_focus) {
                        float fb = attn_focus_bias_log2(focus, kp, g_pos_q);
                        if (fb != 0.0f) s += fb;
                    }
                    S_acc1[i] = s;
                    m_tile = fmaxf(m_tile, s);
                }
            }

            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));
            float m_new = fmaxf(m_run, m_tile);
            float alpha = (m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;

            v8h P_vec0, P_vec1;
            float l_tile = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (S_acc0[i] > -1e20f) ? exp2f(S_acc0[i] - m_new) : 0.0f;
                l_tile += p; P_vec0[i] = (_Float16)p;
            }
            if (has_sub1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float p = (S_acc1[i] > -1e20f) ? exp2f(S_acc1[i] - m_new) : 0.0f;
                    l_tile += p; P_vec1[i] = (_Float16)p;
                }
            }
            l_tile += __shfl_xor(l_tile, 16, 32);
            l_run = l_run * alpha + l_tile;
            bool any_rescale = (__ballot(q_valid && (m_new > m_run)) != 0);
            m_run = m_new;

            if (any_rescale) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) O_acc[dt][i] *= alpha;
                }
            }
            if (has_sub1) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    v8h vv0 = *(const v8h *)__builtin_assume_aligned(&smem.kv.sV_T[dt * 16 + ln_r][ 0 + ln_h * 8], 16);
                    v8h vv1 = *(const v8h *)__builtin_assume_aligned(&smem.kv.sV_T[dt * 16 + ln_r][16 + ln_h * 8], 16);
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv0, P_vec0, O_acc[dt]);
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv1, P_vec1, O_acc[dt]);
                }
            } else {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    v8h vv0 = *(const v8h *)__builtin_assume_aligned(&smem.kv.sV_T[dt * 16 + ln_r][ 0 + ln_h * 8], 16);
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv0, P_vec0, O_acc[dt]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) O_acc[dt][i] *= inv_l;
    }

    float * my_out = smem.s_out[wid];
#pragma unroll 1
    for (int ql = 0; ql < 16; ++ql) {
        if (ln_r == ql) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d0 = dt * 16 + ln_h * 8;
                *(float4 *)(my_out + d0 + 0) = make_float4(O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3]);
                *(float4 *)(my_out + d0 + 4) = make_float4(O_acc[dt][4], O_acc[dt][5], O_acc[dt][6], O_acc[dt][7]);
            }
        }
        __builtin_amdgcn_wave_barrier();
        int t_out = t_q_wave0 + ql;
        if (t_out < N) {
            float4 o4 = *(const float4 *)(my_out + base_d);
            float4 g4 = *(const float4 *)(gate_buf + ((size_t)t_out * n_head + qh) * 128 + base_d);
            *(float4 *)(out + ((size_t)t_out * n_head + qh) * 128 + base_d) = make_float4(
                o4.x / (1.0f + expf(-g4.x)), o4.y / (1.0f + expf(-g4.y)),
                o4.z / (1.0f + expf(-g4.z)), o4.w / (1.0f + expf(-g4.w)));
        }
        __builtin_amdgcn_wave_barrier();
    }
#endif
}

// ============================================================================
// 8. Prefill Activation Quantizers (Per-Group-32 INT8 + FP16) & Dequantizers
// ============================================================================
// 1-Pass Unrotated (optional RMSNorm) -> X_i8 [N, width] + X_sc32 [width/32, N] + X_fsum32 [width/32, N]
// grid = dim3(width / 128, N), block = 128 (4 warps = 4 subblocks of 32!)
template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void batched_unrotated_to_i8_g32_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ d_rms_scales,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc32, float * __restrict__ dst_fsum32,
        int width, int N) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int sb  = blockIdx.x * 4 + wid;
    int t   = blockIdx.y;
    int idx = sb * 32 + lane;
    float v = src_x[(size_t)t * width + idx];
    if constexpr (APPLY_NORM) v *= d_rms_scales[t] * norm_w[idx];
    float amax = warp_reduce_max32(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(v / d))) : 0;
    int isum = warp_reduce_sum32_i(q);
    dst_i8[(size_t)t * width + idx] = (int8_t)q;
    if (lane == 0) {
        dst_sc32[(size_t)sb * N + t]   = d;
        dst_fsum32[(size_t)sb * N + t] = d * (float)isum;
    }
}

// Unrotated FP32 -> FP16 (for --pp-mode native / fp16 / RDNA 1-3.5 fallback)
// grid = dim3(width / 256, N), block = 256
template <bool APPLY_NORM>
__global__ __launch_bounds__(256, 4)
void batched_unrotated_to_f16_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ d_rms_scales,
        __half * __restrict__ dst_f16, int width) {
    int t   = blockIdx.y;
    int idx = blockIdx.x * 256 + threadIdx.x;
    float v = src_x[(size_t)t * width + idx];
    if constexpr (APPLY_NORM) v *= d_rms_scales[t] * norm_w[idx];
    dst_f16[(size_t)t * width + idx] = __float2half_rn(v);
}

// Batched Unrotated SwiGLU -> FP16 (for native/fp16 dense L0 & shexp fallback)
__global__ __launch_bounds__(256, 4)
void batched_swiglu_unrotated_to_f16_kernel(
        const float * __restrict__ gate, const float * __restrict__ up,
        __half * __restrict__ dst_f16, int width) {
    int t   = blockIdx.y;
    int idx = blockIdx.x * 256 + threadIdx.x;
    size_t off = (size_t)t * width + idx;
    dst_f16[off] = __float2half_rn(silu_f(gate[off]) * up[off]);
}

// Dequantize Wave32 SoA Q4_K / Q6_K -> Row-Major FP16 [M_strip, K] (for --pp-mode native / fp16)
// grid = dim3(M_strip / 32, K / 256), block = dim3(32, 8) (lane=row%32, sb=0..7!)
template <uint32_t FMT>
__global__ __launch_bounds__(256, 4)
void dequant_kquant_soa_to_f16_kernel(
        const uint32_t * __restrict__ w_soa,
        __half * __restrict__ dst_f16,
        int M, int K, int tile0 = 0) {
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    int tile = blockIdx.x, kb = blockIdx.y, lane = threadIdx.x, sb = threadIdx.y;
    int row = (tile << 5) + lane;
    int n256 = K >> 8;
    const uint32_t * wp = w_soa + ((size_t)(tile0 + tile) * n256 + kb) * (NW * 32) + lane;
    __half2 * out2 = (__half2 *)(dst_f16 + (size_t)row * K + kb * 256 + sb * 32);

    if constexpr (FMT == RDNA_TYPE_Q4_K) {
        uint32_t dm_u = wp[32 * 32];
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
        float d = __low2float(dm_h2), dmin = __high2float(dm_h2);
        uint32_t sc03, m03, sc47, m47;
        mcpm_unpack_q4k_scales(wp[33 * 32], wp[34 * 32], wp[35 * 32], sc03, m03, sc47, m47);
        uint32_t sc_w = (sb < 4) ? sc03 : sc47;
        uint32_t mn_w = (sb < 4) ? m03  : m47;
        int sh = (sb & 3) * 8;
        float dsc = d    * (float)((sc_w >> sh) & 0xFFu);
        float dmn = dmin * (float)((mn_w >> sh) & 0xFFu);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t p = wp[(sb * 4 + t) * 32];
            uint32_t lo = p & 0x0F0F0F0Fu, hi = (p >> 4) & 0x0F0F0F0Fu;
            out2[t * 4 + 0] = __floats2half2_rn(__fmaf_rn(dsc, (float)( lo        & 0xFFu), -dmn),
                                                __fmaf_rn(dsc, (float)((lo >>  8) & 0xFFu), -dmn));
            out2[t * 4 + 1] = __floats2half2_rn(__fmaf_rn(dsc, (float)((lo >> 16) & 0xFFu), -dmn),
                                                __fmaf_rn(dsc, (float)((lo >> 24) & 0xFFu), -dmn));
            out2[t * 4 + 2] = __floats2half2_rn(__fmaf_rn(dsc, (float)( hi        & 0xFFu), -dmn),
                                                __fmaf_rn(dsc, (float)((hi >>  8) & 0xFFu), -dmn));
            out2[t * 4 + 3] = __floats2half2_rn(__fmaf_rn(dsc, (float)((hi >> 16) & 0xFFu), -dmn),
                                                __fmaf_rn(dsc, (float)((hi >> 24) & 0xFFu), -dmn));
        }
    } else { // RDNA_TYPE_Q6_K
        uint32_t d_u = wp[52 * 32];
        uint16_t d_bits = (uint16_t)d_u;
        float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
        uint32_t sc_w = wp[(48 + (sb >> 1)) * 32];
        int sh = (sb & 1) * 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float dsc = d * (float)(int8_t)((sc_w >> (sh + h * 8)) & 0xFFu);
            const uint32_t * w16 = wp + (sb * 2 + h) * 3 * 32;
            uint32_t lo0 = w16[0 * 32], lo1 = w16[1 * 32], hi = w16[2 * 32];
            uint32_t u4[4] = {
                mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4)),
                mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4)),
                mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4)),
                mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4))
            };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t s = u4[q];
                out2[h * 8 + q * 2 + 0] = __floats2half2_rn((float)(int8_t)( s        & 0xFFu) * dsc,
                                                            (float)(int8_t)((s >>  8) & 0xFFu) * dsc);
                out2[h * 8 + q * 2 + 1] = __floats2half2_rn((float)(int8_t)((s >> 16) & 0xFFu) * dsc,
                                                            (float)(int8_t)((s >> 24) & 0xFFu) * dsc);
            }
        }
    }
}

// ============================================================================
// 9. Exact RDNA 4 (gfx12xx) Fused Q4_K / Q6_K INT8 WMMA Dense GEMM & SwiGLU
//    - 0-VGPR-spill 64M x 64N (NT=2 per warp: 2 M-tiles x 2 N-halves)
//    - 0-bank-conflict XOR-swizzled s_x[2][64][4] + s_xsc[2][2][64] + s_xsum[2][2][64]
//    - Exact 32-elem (Q4_K) and 16-elem (Q6_K) scales -> matches Q8Blk128 decode!
// ============================================================================
// Main 64M x 64N Exact Q4_K / Q6_K INT8 WMMA Dense GEMM (grid = dim3((M+63)/64, (N+63)/64), block = 128)
template <uint32_t FMT>
__global__ __launch_bounds__(128, 2)
void fused_kquant_wmma_i8_gemm_kernel(
        const uint32_t * __restrict__ W_soa,
        const int8_t   * __restrict__ X_i8,     // [N, K]
        const float    * __restrict__ X_sc32,   // [K/32, N]
        const float    * __restrict__ X_fsum32, // [K/32, N] (used for Q4_K)
        float          * __restrict__ Y_f32,    // [N, M]
        int M, int N, int K, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    constexpr int NT = 2;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int mw = wid & 1, nw = wid >> 1; // 2 M-tiles (64M) x 2 N-halves (32N/warp -> NT=2, 0 VGPR spills!)
    int m_tile32 = bx * 2 + mw, n_blk = by * N_BLK, nt_base = nw * NT;
    int max_m_tile32 = (M >> 5) - 1;
    bool m_valid = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc_top[nt] = {0,0,0,0,0,0,0,0}; acc_bot[nt] = {0,0,0,0,0,0,0,0}; }

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][2][N_BLK];
    __shared__ float s_xsum[2][2][(FMT == RDNA_TYPE_Q4_K) ? N_BLK : 1];

    int n256 = K >> 8;
    int ln_m = lane & 15, ln_k = lane >> 4, col_base = ln_k * 2, n_off = ln_k * 8;
    int swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1);
    int x_nr = tid >> 1, half_k = tid & 1, swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;

    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
        s_xsc[0][half_k][x_nr] = x_valid0 ? X_sc32[(size_t)half_k * N + gn_ld0] : 0.0f;
        if constexpr (FMT == RDNA_TYPE_Q4_K) {
            s_xsum[0][half_k][x_nr] = x_valid0 ? X_fsum32[(size_t)half_k * N + gn_ld0] : 0.0f;
        }
    }
    __syncthreads();

    int total_g = n256 * 4;
    int buf = 0;
    const uint32_t * w_tile_base = W_soa + ((size_t)safe_m_tile32 * n256) * (NW * 32) + lane;
    float d_val = 0.0f, dmin_val = 0.0f;
    uint32_t sc03 = 0u, m03 = 0u, sc47 = 0u, m47 = 0u;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2, g = gi & 3;
        const uint32_t * w_kb = w_tile_base + (size_t)kb * (NW * 32);
        if (g == 0) {
            if constexpr (FMT == RDNA_TYPE_Q4_K) {
                uint32_t dm_u = w_kb[32 * 32];
                __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
                d_val = __low2float(dm_h2); dmin_val = __high2float(dm_h2);
                mcpm_unpack_q4k_scales(w_kb[33 * 32], w_kb[34 * 32], w_kb[35 * 32], sc03, m03, sc47, m47);
            } else {
                uint16_t d_bits = (uint16_t)w_kb[52 * 32];
                d_val = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            }
        }

        uint4 xp0 = make_uint4(0,0,0,0), xp1 = make_uint4(0,0,0,0);
        float xsc_p = 0.0f, xsum_p = 0.0f;
        if (gi + 1 < total_g && x_valid0) {
            int next_k = (gi + 1) * 64, next_sb = (gi + 1) * 2 + half_k;
            xp0 = *(const uint4 *)(x_ptr0 + next_k +  0);
            xp1 = *(const uint4 *)(x_ptr0 + next_k + 16);
            xsc_p = X_sc32[(size_t)next_sb * N + gn_ld0];
            if constexpr (FMT == RDNA_TYPE_Q4_K) xsum_p = X_fsum32[(size_t)next_sb * N + gn_ld0];
        }

        if constexpr (FMT == RDNA_TYPE_Q4_K) {
            uint32_t sc_w = (g < 2) ? sc03 : sc47;
            uint32_t mn_w = (g < 2) ? m03  : m47;
            int sh = (g & 1) * 16;
#pragma unroll 1
            for (int kp = 0; kp < 2; ++kp) {
                float dsc = d_val    * (float)((sc_w >> (sh + kp * 8)) & 0xFFu);
                float dmn = dmin_val * (float)((mn_w >> (sh + kp * 8)) & 0xFFu);
                float dsc_p = __shfl_xor(dsc, 16, 32), dmn_p = __shfl_xor(dmn, 16, 32);
                float dsct = (ln_k == 0) ? dsc : dsc_p, dscb = (ln_k == 0) ? dsc_p : dsc;
                float dmnt = (ln_k == 0) ? dmn : dmn_p, dmnb = (ln_k == 0) ? dmn_p : dmn;
                const uint32_t * ws = w_kb + (g * 2 + kp) * 4 * 32;
                uint32_t p0 = ws[0*32], p1 = ws[1*32], p2 = ws[2*32], p3 = ws[3*32];
                rdna_v2i vwt0, vwb0, vwt1, vwb1;
                rdna_make_vw_pair(p0 & 0x0F0F0F0Fu, (p0 >> 4) & 0x0F0F0F0Fu, p1 & 0x0F0F0F0Fu, (p1 >> 4) & 0x0F0F0F0Fu, ln_k, vwt0, vwb0);
                rdna_make_vw_pair(p2 & 0x0F0F0F0Fu, (p2 >> 4) & 0x0F0F0F0Fu, p3 & 0x0F0F0F0Fu, (p3 >> 4) & 0x0F0F0F0Fu, ln_k, vwt1, vwb1);
                int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint4 xv = s_x[buf][(nt_base + nt) * 16 + ln_m][col_p];
                    rdna_v2i vxa = {(int)xv.x, (int)xv.y}, vxb = {(int)xv.z, (int)xv.w};
                    rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwt0, z, false);
                    rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwb0, z, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwt1, gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwb1, gb, false);
                    const float * xsc  = &s_xsc[buf][kp][(nt_base + nt) * 16 + n_off];
                    const float * xsum = &s_xsum[buf][kp][(nt_base + nt) * 16 + n_off];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[nt][i] = __fmaf_rn((float)gt[i] * xsc[i], dsct, __fmaf_rn(-xsum[i], dmnt, acc_top[nt][i]));
                        acc_bot[nt][i] = __fmaf_rn((float)gb[i] * xsc[i], dscb, __fmaf_rn(-xsum[i], dmnb, acc_bot[nt][i]));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else { // RDNA_TYPE_Q6_K (exact 16-element scales, 1 sub-16 at a time -> 0 VGPR spills!)
            uint32_t sc4 = w_kb[(48 + g) * 32];
#pragma unroll 1
            for (int kp = 0; kp < 2; ++kp) {
                int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll 1
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    const uint32_t * w16 = w_kb + (g * 4 + kp * 2 + sub16) * 3 * 32;
                    uint32_t lo0 = w16[0*32], lo1 = w16[1*32], hi = w16[2*32];
                    rdna_v2i vwt, vwb;
                    rdna_make_vw_pair(
                        mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4)),
                        ln_k, vwt, vwb);
                    float ds = d_val * (float)(int8_t)((sc4 >> ((kp * 2 + sub16) * 8)) & 0xFFu);
                    float ds_p = __shfl_xor(ds, 16, 32);
                    float dst = (ln_k == 0) ? ds : ds_p, dsb = (ln_k == 0) ? ds_p : ds;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        uint4 xv = s_x[buf][(nt_base + nt) * 16 + ln_m][col_p];
                        rdna_v2i vx = (sub16 == 0) ? rdna_v2i{(int)xv.x, (int)xv.y} : rdna_v2i{(int)xv.z, (int)xv.w};
                        rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx, true, vwt, z, false);
                        rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx, true, vwb, z, false);
                        const float * xsc = &s_xsc[buf][kp][(nt_base + nt) * 16 + n_off];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_top[nt][i] = __fmaf_rn((float)gt[i] * xsc[i], dst, acc_top[nt][i]);
                            acc_bot[nt][i] = __fmaf_rn((float)gb[i] * xsc[i], dsb, acc_bot[nt][i]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }

        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(xp0.x, xp0.y, xp1.x, xp1.y);
            s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(xp0.z, xp0.w, xp1.z, xp1.w);
            s_xsc[nbuf][half_k][x_nr] = xsc_p;
            if constexpr (FMT == RDNA_TYPE_Q4_K) s_xsum[nbuf][half_k][x_nr] = xsum_p;
        }
        buf ^= 1;
        __syncthreads();
    }

    if (!m_valid) return;
    int m0 = m_tile32 * 32 + ln_m, m1 = m0 + 16;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n_base = n_blk + (nt_base + nt) * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float * y_row = Y_f32 + (size_t)gn * M;
                if (add_residual) { y_row[m0] += acc_top[nt][i]; y_row[m1] += acc_bot[nt][i]; }
                else              { y_row[m0]  = acc_top[nt][i]; y_row[m1]  = acc_bot[nt][i]; }
            }
        }
    }
#endif
}

// Fused 64M x 64N Q4_K Gate + Up -> SwiGLU Exact INT8 WMMA (0 VGPR spills!)
// grid = dim3((M + 63) / 64, (N + 63) / 64), block = 128 (4 warps = 2 M-tiles x 2 N-halves -> NT=2)
__global__ __launch_bounds__(128, 2)
void fused_q4k_wmma_i8_swiglu_kernel(
        const uint32_t * __restrict__ W_gate_soa,
        const uint32_t * __restrict__ W_up_soa,
        const int8_t   * __restrict__ X_i8,
        const float    * __restrict__ X_sc32,
        const float    * __restrict__ X_fsum32,
        float          * __restrict__ Y_mid,
        int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = RDNA_Q4K_SOA_NW;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int mw = wid & 1, nw = wid >> 1;
    int m_tile32 = bx * 2 + mw;
    int n_blk = by * N_BLK;
    int max_m_tile32 = (M >> 5) - 1;
    bool m_valid = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    rdna_v8f ag_t[2], ag_b[2], au_t[2], au_b[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        ag_t[nt] = {0,0,0,0,0,0,0,0}; ag_b[nt] = {0,0,0,0,0,0,0,0};
        au_t[nt] = {0,0,0,0,0,0,0,0}; au_b[nt] = {0,0,0,0,0,0,0,0};
    }

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][2][N_BLK];
    __shared__ float s_xsum[2][2][N_BLK];

    int n256 = K >> 8;
    int ln_m = lane & 15, ln_k = lane >> 4, col_base = ln_k * 2, n_off = ln_k * 8;
    int swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1);
    int x_nr = tid >> 1, half_k = tid & 1, swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;

    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
        s_xsc[0][half_k][x_nr]  = x_valid0 ? X_sc32[(size_t)half_k * N + gn_ld0]   : 0.0f;
        s_xsum[0][half_k][x_nr] = x_valid0 ? X_fsum32[(size_t)half_k * N + gn_ld0] : 0.0f;
    }
    __syncthreads();

    int total_g = n256 * 4, buf = 0;
    size_t tile_u32 = ((size_t)safe_m_tile32 * n256) * (NW * 32) + lane;
    const uint32_t * wg_base = W_gate_soa + tile_u32;
    const uint32_t * wu_base = W_up_soa   + tile_u32;
    int nt_base = nw * 2;

    auto do_half_q4k = [&](const uint32_t * w_kb, int g, rdna_v8f (&at)[2], rdna_v8f (&ab)[2]) {
        uint32_t dm_u = w_kb[32 * 32];
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
        float d_v = __low2float(dm_h2), dm_v = __high2float(dm_h2);
        uint32_t sc03, m03, sc47, m47;
        mcpm_unpack_q4k_scales(w_kb[33 * 32], w_kb[34 * 32], w_kb[35 * 32], sc03, m03, sc47, m47);
        uint32_t sc_w = (g < 2) ? sc03 : sc47, mn_w = (g < 2) ? m03 : m47;
        int sh = (g & 1) * 16;
        const rdna_v8i z = {0,0,0,0,0,0,0,0};
#pragma unroll 1
        for (int kp = 0; kp < 2; ++kp) {
            float dsc = d_v  * (float)((sc_w >> (sh + kp * 8)) & 0xFFu);
            float dmn = dm_v * (float)((mn_w >> (sh + kp * 8)) & 0xFFu);
            float dsc_p = __shfl_xor(dsc, 16, 32), dmn_p = __shfl_xor(dmn, 16, 32);
            float dsct = (ln_k == 0) ? dsc : dsc_p, dscb = (ln_k == 0) ? dsc_p : dsc;
            float dmnt = (ln_k == 0) ? dmn : dmn_p, dmnb = (ln_k == 0) ? dmn_p : dmn;
            const uint32_t * ws = w_kb + (g * 2 + kp) * 4 * 32;
            uint32_t p0 = ws[0*32], p1 = ws[1*32], p2 = ws[2*32], p3 = ws[3*32];
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            rdna_make_vw_pair(p0 & 0x0F0F0F0Fu, (p0 >> 4) & 0x0F0F0F0Fu, p1 & 0x0F0F0F0Fu, (p1 >> 4) & 0x0F0F0F0Fu, ln_k, vwt0, vwb0);
            rdna_make_vw_pair(p2 & 0x0F0F0F0Fu, (p2 >> 4) & 0x0F0F0F0Fu, p3 & 0x0F0F0F0Fu, (p3 >> 4) & 0x0F0F0F0Fu, ln_k, vwt1, vwb1);
            int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint4 xv = s_x[buf][(nt_base + nt) * 16 + ln_m][col_p];
                rdna_v2i vxa = {(int)xv.x, (int)xv.y}, vxb = {(int)xv.z, (int)xv.w};
                rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwt0, z, false);
                rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwb0, z, false);
                gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwt1, gt, false);
                gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwb1, gb, false);
                const float * xsc  = &s_xsc[buf][kp][(nt_base + nt) * 16 + n_off];
                const float * xsum = &s_xsum[buf][kp][(nt_base + nt) * 16 + n_off];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    at[nt][i] = __fmaf_rn((float)gt[i] * xsc[i], dsct, __fmaf_rn(-xsum[i], dmnt, at[nt][i]));
                    ab[nt][i] = __fmaf_rn((float)gb[i] * xsc[i], dscb, __fmaf_rn(-xsum[i], dmnb, ab[nt][i]));
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2, g = gi & 3;
        uint4 xp0 = make_uint4(0,0,0,0), xp1 = make_uint4(0,0,0,0);
        float xsc_p = 0.0f, xsum_p = 0.0f;
        if (gi + 1 < total_g && x_valid0) {
            int next_k = (gi + 1) * 64, next_sb = (gi + 1) * 2 + half_k;
            xp0 = *(const uint4 *)(x_ptr0 + next_k +  0);
            xp1 = *(const uint4 *)(x_ptr0 + next_k + 16);
            xsc_p  = X_sc32[(size_t)next_sb * N + gn_ld0];
            xsum_p = X_fsum32[(size_t)next_sb * N + gn_ld0];
        }
        do_half_q4k(wg_base + (size_t)kb * (NW * 32), g, ag_t, ag_b);
        do_half_q4k(wu_base + (size_t)kb * (NW * 32), g, au_t, au_b);
        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(xp0.x, xp0.y, xp1.x, xp1.y);
            s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(xp0.z, xp0.w, xp1.z, xp1.w);
            s_xsc[nbuf][half_k][x_nr]  = xsc_p;
            s_xsum[nbuf][half_k][x_nr] = xsum_p;
        }
        buf ^= 1;
        __syncthreads();
    }

    if (!m_valid) return;
    int m0 = m_tile32 * 32 + ln_m, m1 = m0 + 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n_base = n_blk + (nt_base + nt) * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float * y_row = Y_mid + (size_t)gn * M;
                y_row[m0] = silu_f(ag_t[nt][i]) * au_t[nt][i];
                y_row[m1] = silu_f(ag_b[nt][i]) * au_b[nt][i];
            }
        }
    }
#endif
}

// ============================================================================
// 10. Zero-Sync GPU MoE Counting-Sort + Grouped INT8 WMMA Prefill (64M x 32N)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mcpm_moe_count_experts_kernel(
        const int32_t * __restrict__ moe_idx, // [N * n_used]
        int32_t * __restrict__ exp_counts,    // [n_expert] (must be zeroed before!)
        int total_assigns, int n_gpu_exp,
        const int16_t * __restrict__ d_exp_slot = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total_assigns) {
        int e = moe_idx[i];
        int g_slot = d_exp_slot ? (int)d_exp_slot[e] : e;
        if (g_slot >= 0 && g_slot < n_gpu_exp) atomicAdd(&exp_counts[g_slot], 1);
    }
}

// Exclusive prefix sum + build flat (expert, s_off, n_cnt) work-tile table for BN=32 (0 CPU sync!)
// grid = 1, block = 256 (supports n_expert <= 256)
template <int BN>
__global__ __launch_bounds__(256, 1)
void mcpm_moe_prefix_and_tiles_kernel(
        const int32_t * __restrict__ exp_counts,  // [n_expert]
        int32_t * __restrict__ exp_offsets,       // [n_expert + 1]
        int32_t * __restrict__ exp_cursors,       // [n_expert]
        int32_t * __restrict__ tile_exp,          // [max_tiles]
        int32_t * __restrict__ tile_soff,         // [max_tiles]
        int32_t * __restrict__ tile_ncnt,         // [max_tiles]
        int32_t * __restrict__ d_total_tiles,     // [1]
        int n_expert,
        int max_tiles) {
    if (threadIdx.x != 0) return;
    int off = 0, t_id = 0;
    for (int e = 0; e < n_expert; ++e) {
        int c = exp_counts[e];
        exp_offsets[e] = off;
        exp_cursors[e] = off;
        for (int local = 0; local < c; local += BN) {
            if (t_id < max_tiles) {
                tile_exp[t_id]  = e;
                tile_soff[t_id] = off + local;
                tile_ncnt[t_id] = min(BN, c - local);
                t_id++;
            }
        }
        off += c;
    }
    exp_offsets[n_expert] = off;
    d_total_tiles[0] = t_id;
}

__global__ __launch_bounds__(256, 4)
void mcpm_moe_scatter_tokens_kernel(
        const int32_t * __restrict__ moe_idx,       // [N, n_used]
        const float   * __restrict__ moe_w,         // [N, n_used]
        int32_t * __restrict__ exp_cursors,         // [n_expert]
        int32_t * __restrict__ sorted_tok,          // [N * n_used]
        float   * __restrict__ sorted_w,            // [N * n_used]
        int32_t * __restrict__ tok_to_sorted,       // [N * n_used] (maps token slot -> sorted row, or -1 if CPU!)
        int N, int n_used, int n_gpu_exp,
        const int16_t * __restrict__ d_exp_slot = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N * n_used) return;
    int tok = i / n_used;
    int e   = moe_idx[i];
    int g_slot = d_exp_slot ? (int)d_exp_slot[e] : e;
    if (g_slot >= 0 && g_slot < n_gpu_exp) {
        int dst = atomicAdd(&exp_cursors[g_slot], 1);
        sorted_tok[dst]  = tok;
        sorted_w[dst]    = moe_w[i];
        tok_to_sorted[i] = dst;
    } else {
        tok_to_sorted[i] = -1;
    }
}

// Grouped MoE Gate + Up + SwiGLU INT8 WMMA (64M x 32N, 4 warps = 2 M-tiles x 2 N-tiles -> NT=1, 5 KB LDS, 0 spills!)
// grid = dim3(n_ff_exp / 64, max_tiles), block = 128
__global__ __launch_bounds__(128, 4)
void fused_moe_q4k_wmma_i8_swiglu_kernel(
        const uint32_t * __restrict__ gate_exps_soa,
        const uint32_t * __restrict__ up_exps_soa,
        size_t exp_stride_u32,
        const int32_t  * __restrict__ tile_exp,
        const int32_t  * __restrict__ tile_soff,
        const int32_t  * __restrict__ tile_ncnt,
        const int32_t  * __restrict__ d_total_tiles,
        const int32_t  * __restrict__ sorted_tok,
        const int8_t   * __restrict__ X_i8,      // [N, K]
        const float    * __restrict__ X_sc32,    // [K/32, N]
        const float    * __restrict__ X_fsum32,  // [K/32, N]
        float          * __restrict__ Y_mid,     // [N * n_used, M]
        int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    int tid_n = blockIdx.y;
    if (tid_n >= d_total_tiles[0]) return;
    constexpr int NW = RDNA_Q4K_SOA_NW;
    constexpr int N_BLK = 32;

    int e_id  = tile_exp[tid_n];
    int s_off = tile_soff[tid_n];
    int n_cnt = tile_ncnt[tid_n];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int mw = wid & 1, nw = wid >> 1; // 2 M-tiles (64M) x 2 N-tiles (16N each -> NT=1!)
    int m_tile32 = blockIdx.x * 2 + mw;

    rdna_v8f ag_t = {0,0,0,0,0,0,0,0}, ag_b = {0,0,0,0,0,0,0,0};
    rdna_v8f au_t = {0,0,0,0,0,0,0,0}, au_b = {0,0,0,0,0,0,0,0};

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][2][N_BLK];
    __shared__ float s_xsum[2][2][N_BLK];

    int n256 = K >> 8;
    int ln_m = lane & 15, ln_k = lane >> 4, col_base = ln_k * 2, n_off = ln_k * 8;
    int swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1);
    int l_nr = tid >> 1, l_hk = tid & 1;
    bool l_valid = (l_nr < n_cnt);
    int l_tok = l_valid ? sorted_tok[s_off + l_nr] : 0;
    const int8_t * l_ptr = X_i8 + (size_t)l_tok * K + l_hk * 32;
    int l_swz = (l_nr & 2) | ((l_nr >> 2) & 1);

    if (l_nr < N_BLK) {
        uint4 v0 = l_valid ? *(const uint4 *)(l_ptr +  0) : make_uint4(0,0,0,0);
        uint4 v1 = l_valid ? *(const uint4 *)(l_ptr + 16) : make_uint4(0,0,0,0);
        s_x[0][l_nr][(0 + l_hk) ^ l_swz] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][l_nr][(2 + l_hk) ^ l_swz] = make_uint4(v0.z, v0.w, v1.z, v1.w);
        s_xsc[0][l_hk][l_nr]  = l_valid ? X_sc32[(size_t)l_hk * N + l_tok]   : 0.0f;
        s_xsum[0][l_hk][l_nr] = l_valid ? X_fsum32[(size_t)l_hk * N + l_tok] : 0.0f;
    }
    __syncthreads();

    int total_g = n256 * 4, buf = 0;
    size_t tile_u32 = (size_t)e_id * exp_stride_u32 + ((size_t)m_tile32 * n256) * (NW * 32) + lane;
    const uint32_t * wg_base = gate_exps_soa + tile_u32;
    const uint32_t * wu_base = up_exps_soa   + tile_u32;

    auto do_one_q4k = [&](const uint32_t * w_kb, int g, rdna_v8f & at, rdna_v8f & ab) {
        uint32_t dm_u = w_kb[32 * 32];
        __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
        float d_v = __low2float(dm_h2), dm_v = __high2float(dm_h2);
        uint32_t sc03, m03, sc47, m47;
        mcpm_unpack_q4k_scales(w_kb[33 * 32], w_kb[34 * 32], w_kb[35 * 32], sc03, m03, sc47, m47);
        uint32_t sc_w = (g < 2) ? sc03 : sc47, mn_w = (g < 2) ? m03 : m47;
        int sh = (g & 1) * 16;
        const rdna_v8i z = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            float dsc = d_v  * (float)((sc_w >> (sh + kp * 8)) & 0xFFu);
            float dmn = dm_v * (float)((mn_w >> (sh + kp * 8)) & 0xFFu);
            float dsc_p = __shfl_xor(dsc, 16, 32), dmn_p = __shfl_xor(dmn, 16, 32);
            float dsct = (ln_k == 0) ? dsc : dsc_p, dscb = (ln_k == 0) ? dsc_p : dsc;
            float dmnt = (ln_k == 0) ? dmn : dmn_p, dmnb = (ln_k == 0) ? dmn_p : dmn;
            const uint32_t * ws = w_kb + (g * 2 + kp) * 4 * 32;
            uint32_t p0 = ws[0*32], p1 = ws[1*32], p2 = ws[2*32], p3 = ws[3*32];
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            rdna_make_vw_pair(p0 & 0x0F0F0F0Fu, (p0 >> 4) & 0x0F0F0F0Fu, p1 & 0x0F0F0F0Fu, (p1 >> 4) & 0x0F0F0F0Fu, ln_k, vwt0, vwb0);
            rdna_make_vw_pair(p2 & 0x0F0F0F0Fu, (p2 >> 4) & 0x0F0F0F0Fu, p3 & 0x0F0F0F0Fu, (p3 >> 4) & 0x0F0F0F0Fu, ln_k, vwt1, vwb1);
            int col_p = (col_base + kp) ^ swz_ld;
            uint4 x0 = s_x[buf][nw * 16 + ln_m][col_p];
            rdna_v2i vxa = {(int)x0.x, (int)x0.y}, vxb = {(int)x0.z, (int)x0.w};
            rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwt0, z, false);
            rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwb0, z, false);
            gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwt1, gt, false);
            gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwb1, gb, false);
            const float * xsc  = &s_xsc[buf][kp][nw * 16 + n_off];
            const float * xsum = &s_xsum[buf][kp][nw * 16 + n_off];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                at[i] = __fmaf_rn((float)gt[i] * xsc[i], dsct, __fmaf_rn(-xsum[i], dmnt, at[i]));
                ab[i] = __fmaf_rn((float)gb[i] * xsc[i], dscb, __fmaf_rn(-xsum[i], dmnb, ab[i]));
            }
        }
    };

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2, g = gi & 3;
        uint4 xp0 = make_uint4(0,0,0,0), xp1 = make_uint4(0,0,0,0);
        float xsc_p = 0.0f, xsum_p = 0.0f;
        if (gi + 1 < total_g && l_nr < N_BLK && l_valid) {
            int next_k = (gi + 1) * 64, next_sb = (gi + 1) * 2 + l_hk;
            xp0 = *(const uint4 *)(l_ptr + next_k +  0);
            xp1 = *(const uint4 *)(l_ptr + next_k + 16);
            xsc_p  = X_sc32[(size_t)next_sb * N + l_tok];
            xsum_p = X_fsum32[(size_t)next_sb * N + l_tok];
        }
        do_one_q4k(wg_base + (size_t)kb * (NW * 32), g, ag_t, ag_b);
        do_one_q4k(wu_base + (size_t)kb * (NW * 32), g, au_t, au_b);
        if (gi + 1 < total_g && l_nr < N_BLK) {
            int nbuf = buf ^ 1;
            s_x[nbuf][l_nr][(0 + l_hk) ^ l_swz] = make_uint4(xp0.x, xp0.y, xp1.x, xp1.y);
            s_x[nbuf][l_nr][(2 + l_hk) ^ l_swz] = make_uint4(xp0.z, xp0.w, xp1.z, xp1.w);
            s_xsc[nbuf][l_hk][l_nr]  = xsc_p;
            s_xsum[nbuf][l_hk][l_nr] = xsum_p;
        }
        buf ^= 1;
        __syncthreads();
    }

    int m0 = m_tile32 * 32 + ln_m, m1 = m0 + 16;
    int n_base = nw * 16 + n_off;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ln = n_base + i;
        if (ln < n_cnt) {
            float * y_row = Y_mid + (size_t)(s_off + ln) * M;
            y_row[m0] = silu_f(ag_t[i]) * au_t[i];
            y_row[m1] = silu_f(ag_b[i]) * au_b[i];
        }
    }
#endif
}

// Grouped MoE Down INT8 WMMA (128M x 32N, Q4_K or Q6_K) -> Flat Non-Atomic Y_sorted (0 atomicAdd, 0 spills!)
// grid = dim3(n_embd / 128, max_tiles), block = 128 (4 warps = 4 M-tiles x 2 N-tiles!)
template <uint32_t FMT>
__global__ __launch_bounds__(128, 2)
void fused_moe_down_wmma_i8_kernel(
        const uint32_t * __restrict__ down_exps_soa,
        size_t exp_stride_u32,
        const int32_t  * __restrict__ tile_exp,
        const int32_t  * __restrict__ tile_soff,
        const int32_t  * __restrict__ tile_ncnt,
        const int32_t  * __restrict__ d_total_tiles,
        const float    * __restrict__ sorted_w,
        const int8_t   * __restrict__ X_mid_i8,    // [total_assigns, K]
        const float    * __restrict__ X_mid_sc32,  // [K/32, total_assigns]
        const float    * __restrict__ X_mid_fsum32,// [K/32, total_assigns]
        float          * __restrict__ Y_sorted,    // [total_assigns, M] (coalesced non-atomic store!)
        int M, int total_assigns, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    int tid_n = blockIdx.y;
    if (tid_n >= d_total_tiles[0]) return;
    constexpr int NW = mcpm_soa_nw_v<FMT>;
    constexpr int N_BLK = 32;

    int e_id  = tile_exp[tid_n];
    int s_off = tile_soff[tid_n];
    int n_cnt = tile_ncnt[tid_n];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int m_tile32 = blockIdx.x * 4 + wid;

    rdna_v8f acc_t[2], acc_b[2];
    acc_t[0] = {0,0,0,0,0,0,0,0}; acc_t[1] = {0,0,0,0,0,0,0,0};
    acc_b[0] = {0,0,0,0,0,0,0,0}; acc_b[1] = {0,0,0,0,0,0,0,0};

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][2][N_BLK];
    __shared__ float s_xsum[2][2][(FMT == RDNA_TYPE_Q4_K) ? N_BLK : 1];

    int n256 = K >> 8;
    int ln_m = lane & 15, ln_k = lane >> 4, col_base = ln_k * 2, n_off = ln_k * 8;
    int swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1);
    int l_nr = tid >> 1, l_hk = tid & 1;
    bool l_valid = (l_nr < n_cnt);
    int l_row = l_valid ? (s_off + l_nr) : 0;
    const int8_t * l_ptr = X_mid_i8 + (size_t)l_row * K + l_hk * 32;
    int l_swz = (l_nr & 2) | ((l_nr >> 2) & 1);

    if (l_nr < N_BLK) {
        uint4 v0 = l_valid ? *(const uint4 *)(l_ptr +  0) : make_uint4(0,0,0,0);
        uint4 v1 = l_valid ? *(const uint4 *)(l_ptr + 16) : make_uint4(0,0,0,0);
        s_x[0][l_nr][(0 + l_hk) ^ l_swz] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][l_nr][(2 + l_hk) ^ l_swz] = make_uint4(v0.z, v0.w, v1.z, v1.w);
        s_xsc[0][l_hk][l_nr] = l_valid ? X_mid_sc32[(size_t)l_hk * total_assigns + l_row] : 0.0f;
        if constexpr (FMT == RDNA_TYPE_Q4_K) {
            s_xsum[0][l_hk][l_nr] = l_valid ? X_mid_fsum32[(size_t)l_hk * total_assigns + l_row] : 0.0f;
        }
    }
    __syncthreads();

    int total_g = n256 * 4, buf = 0;
    const uint32_t * w_tile_base = down_exps_soa + (size_t)e_id * exp_stride_u32 +
                                   ((size_t)m_tile32 * n256) * (NW * 32) + lane;
    float d_val = 0.0f, dmin_val = 0.0f;
    uint32_t sc03 = 0u, m03 = 0u, sc47 = 0u, m47 = 0u;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2, g = gi & 3;
        const uint32_t * w_kb = w_tile_base + (size_t)kb * (NW * 32);
        if (g == 0) {
            if constexpr (FMT == RDNA_TYPE_Q4_K) {
                uint32_t dm_u = w_kb[32 * 32];
                __half2 dm_h2 = *reinterpret_cast<const __half2 *>(&dm_u);
                d_val = __low2float(dm_h2); dmin_val = __high2float(dm_h2);
                mcpm_unpack_q4k_scales(w_kb[33 * 32], w_kb[34 * 32], w_kb[35 * 32], sc03, m03, sc47, m47);
            } else {
                uint16_t d_bits = (uint16_t)w_kb[52 * 32];
                d_val = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            }
        }

        uint4 xp0 = make_uint4(0,0,0,0), xp1 = make_uint4(0,0,0,0);
        float xsc_p = 0.0f, xsum_p = 0.0f;
        if (gi + 1 < total_g && l_nr < N_BLK && l_valid) {
            int next_k = (gi + 1) * 64, next_sb = (gi + 1) * 2 + l_hk;
            xp0 = *(const uint4 *)(l_ptr + next_k +  0);
            xp1 = *(const uint4 *)(l_ptr + next_k + 16);
            xsc_p = X_mid_sc32[(size_t)next_sb * total_assigns + l_row];
            if constexpr (FMT == RDNA_TYPE_Q4_K) xsum_p = X_mid_fsum32[(size_t)next_sb * total_assigns + l_row];
        }

        if constexpr (FMT == RDNA_TYPE_Q4_K) {
            uint32_t sc_w = (g < 2) ? sc03 : sc47, mn_w = (g < 2) ? m03 : m47;
            int sh = (g & 1) * 16;
#pragma unroll 1
            for (int kp = 0; kp < 2; ++kp) {
                float dsc = d_val    * (float)((sc_w >> (sh + kp * 8)) & 0xFFu);
                float dmn = dmin_val * (float)((mn_w >> (sh + kp * 8)) & 0xFFu);
                float dsc_p = __shfl_xor(dsc, 16, 32), dmn_p = __shfl_xor(dmn, 16, 32);
                float dsct = (ln_k == 0) ? dsc : dsc_p, dscb = (ln_k == 0) ? dsc_p : dsc;
                float dmnt = (ln_k == 0) ? dmn : dmn_p, dmnb = (ln_k == 0) ? dmn_p : dmn;
                const uint32_t * ws = w_kb + (g * 2 + kp) * 4 * 32;
                uint32_t p0 = ws[0*32], p1 = ws[1*32], p2 = ws[2*32], p3 = ws[3*32];
                rdna_v2i vwt0, vwb0, vwt1, vwb1;
                rdna_make_vw_pair(p0 & 0x0F0F0F0Fu, (p0 >> 4) & 0x0F0F0F0Fu, p1 & 0x0F0F0F0Fu, (p1 >> 4) & 0x0F0F0F0Fu, ln_k, vwt0, vwb0);
                rdna_make_vw_pair(p2 & 0x0F0F0F0Fu, (p2 >> 4) & 0x0F0F0F0Fu, p3 & 0x0F0F0F0Fu, (p3 >> 4) & 0x0F0F0F0Fu, ln_k, vwt1, vwb1);
                int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint4 xv = s_x[buf][nt * 16 + ln_m][col_p];
                    rdna_v2i vxa = {(int)xv.x, (int)xv.y}, vxb = {(int)xv.z, (int)xv.w};
                    rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwt0, z, false);
                    rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vwb0, z, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwt1, gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vwb1, gb, false);
                    const float * xsc  = &s_xsc[buf][kp][nt * 16 + n_off];
                    const float * xsum = &s_xsum[buf][kp][nt * 16 + n_off];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_t[nt][i] = __fmaf_rn((float)gt[i] * xsc[i], dsct, __fmaf_rn(-xsum[i], dmnt, acc_t[nt][i]));
                        acc_b[nt][i] = __fmaf_rn((float)gb[i] * xsc[i], dscb, __fmaf_rn(-xsum[i], dmnb, acc_b[nt][i]));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else { // Q6_K (1 sub-16 at a time -> 0 VGPR spills!)
            uint32_t sc4 = w_kb[(48 + g) * 32];
#pragma unroll 1
            for (int kp = 0; kp < 2; ++kp) {
                int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll 1
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    const uint32_t * w16 = w_kb + (g * 4 + kp * 2 + sub16) * 3 * 32;
                    uint32_t lo0 = w16[0*32], lo1 = w16[1*32], hi = w16[2*32];
                    rdna_v2i vwt, vwb;
                    rdna_make_vw_pair(
                        mcpm_u6_to_s6_i8x4(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4)),
                        mcpm_u6_to_s6_i8x4(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4)),
                        ln_k, vwt, vwb);
                    float ds = d_val * (float)(int8_t)((sc4 >> ((kp * 2 + sub16) * 8)) & 0xFFu);
                    float ds_p = __shfl_xor(ds, 16, 32);
                    float dst = (ln_k == 0) ? ds : ds_p, dsb = (ln_k == 0) ? ds_p : ds;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint4 xv = s_x[buf][nt * 16 + ln_m][col_p];
                        rdna_v2i vx = (sub16 == 0) ? rdna_v2i{(int)xv.x, (int)xv.y} : rdna_v2i{(int)xv.z, (int)xv.w};
                        rdna_v8i gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx, true, vwt, z, false);
                        rdna_v8i gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx, true, vwb, z, false);
                        const float * xsc = &s_xsc[buf][kp][nt * 16 + n_off];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_t[nt][i] = __fmaf_rn((float)gt[i] * xsc[i], dst, acc_t[nt][i]);
                            acc_b[nt][i] = __fmaf_rn((float)gb[i] * xsc[i], dsb, acc_b[nt][i]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }

        if (gi + 1 < total_g && l_nr < N_BLK) {
            int nbuf = buf ^ 1;
            s_x[nbuf][l_nr][(0 + l_hk) ^ l_swz] = make_uint4(xp0.x, xp0.y, xp1.x, xp1.y);
            s_x[nbuf][l_nr][(2 + l_hk) ^ l_swz] = make_uint4(xp0.z, xp0.w, xp1.z, xp1.w);
            s_xsc[nbuf][l_hk][l_nr] = xsc_p;
            if constexpr (FMT == RDNA_TYPE_Q4_K) s_xsum[nbuf][l_hk][l_nr] = xsum_p;
        }
        buf ^= 1;
        __syncthreads();
    }

    int m0 = m_tile32 * 32 + ln_m, m1 = m0 + 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n_base = nt * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ln = n_base + i;
            if (ln < n_cnt) {
                float w = sorted_w[s_off + ln];
                float * y_row = Y_sorted + (size_t)(s_off + ln) * M;
                y_row[m0] = w * acc_t[nt][i];
                y_row[m1] = w * acc_b[nt][i];
            }
        }
    }
#endif
}

// Deterministic Zero-Atomic Token-Major MoE Gather-Add (float4 vectorized, 0 atomicAdd!)
// grid = dim3(((n_embd >> 2) + 255) / 256, N), block = 256
__global__ __launch_bounds__(256, 4)
void mcpm_moe_gather_add_kernel(
        const float   * __restrict__ Y_sorted,      // [N * n_used, n_embd]
        const int32_t * __restrict__ tok_to_sorted, // [N, n_used]
        float         * __restrict__ dst_x,         // [N, n_embd]
        int n_embd, int n_used) {
    __shared__ int32_t s_slots[32];
    int tid = threadIdx.x;
    int t   = blockIdx.y;
    if (tid < n_used) s_slots[tid] = tok_to_sorted[(size_t)t * n_used + tid];
    __syncthreads();

    int c4 = blockIdx.x * 256 + tid;
    int n4 = n_embd >> 2;
    if (c4 >= n4) return;
    float4 acc = *(const float4 *)(dst_x + (size_t)t * n_embd + c4 * 4);
    for (int k = 0; k < n_used; ++k) {
        int sl = s_slots[k];
        if (sl >= 0) {
            float4 v = *(const float4 *)(Y_sorted + (size_t)sl * n_embd + c4 * 4);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    *(float4 *)(dst_x + (size_t)t * n_embd + c4 * 4) = acc;
}
