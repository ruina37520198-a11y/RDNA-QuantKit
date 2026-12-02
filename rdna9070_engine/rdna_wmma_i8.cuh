#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_wmma_fp8.cuh"

// ============================================================================
// Fused On-The-Fly RDNA-Q -> VGPR Exact INT8 WMMA GEMM (RDNA 4 gfx1200/1201)
//
// Advantages over FP8 E4M3 WMMA (rdna_wmma_fp8.cuh):
//   1. 0.000% weight LUT error vs decode across ALL 5 RDNA formats (150..154)!
//      Q3G-PERM uses exact decode Q3G_LUT_LO/HI {-127,-79,-45,-15,+15,+45,+79,+127}
//      instead of distorted FP8 E4M3 {-128,-80,-44,-15,...}.
//   2. Per-token (body) and per-group-64 (unrotated MTP) INT8 activations (7-bit
//      mantissa vs 3-bit FP8 E4M3) -> eliminates FP8 prefill KL drift across all
//      LUT/high-precision formats (1.8x-7.5x lower max logit diff than fp8-fused!).
//   3. 0 d_w_slab, 0 hipBLASLt workspace, 0 VGPR/SGPR Spill across ALL 13+ targets!
// ============================================================================

static constexpr uint32_t RDNA_Q2U_I8_LUT = 0x0301FFFDu; // {-3, -1, +1, +3} exact signed int8

#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
typedef int rdna_v8i __attribute__((ext_vector_type(8)));

// Unpack 4 nibbles in [0..15] -> signed int8x4 in [-8..+7] in 5 full-rate VALU ops (0 perm, 0 mul, 0 carry!)
static __device__ __forceinline__ uint32_t rdna_unpack_q4i_4_to_i8(uint32_t c4) {
    uint32_t t  = c4 ^ 0x08080808u;
    uint32_t m  = t & 0x08080808u;
    uint32_t m4 = m << 4;
    return t | (m4 - m) | m4; // 0x08 -> 0xF8, 0x00 -> 0x00 (0 v_mul_lo_u32!)
}

// Exact odd-integer byte negation mask with ZERO quarter-rate v_mul_lo_u32!
// For any odd signed int8 v (bit 0 == 1): -v == (~v) + 1 == v ^ 0xFE.
// Uses full-rate 1-cycle __umul24 + shift/sub/or -> 4 full-rate dual-issue VALU ops!
static __device__ __forceinline__ uint32_t sign4_to_odd_negmask(uint32_t sgn4) {
    uint32_t sb = __umul24(sgn4, 0x00204081u) & 0x01010101u;
    uint32_t s7 = sb << 7;
    return (s7 - (sb << 1)) | s7; // 0x01 -> 0xFE, 0x00 -> 0x00 (0 borrow, 0 v_mul_lo_u32!)
}
#endif

static inline uint32_t rdna_host_encode_odd4_to_i8(uint32_t raw4, bool is_unsigned_shape) {
    uint32_t out = 0u;
    for (int j = 0; j < 4; ++j) {
        uint8_t b = (uint8_t)((raw4 >> (8 * j)) & 0xFFu);
        int iv = is_unsigned_shape ? (2 * (int)b + 1) : (2 * (int)(int8_t)b + 1);
        out |= ((uint32_t)(uint8_t)(int8_t)iv) << (8 * j);
    }
    return out;
}

// ============================================================================
// 1. 1-Pass Fused FWHT-512 -> X_i8 [N, width] + X_sc [width/64, N] (0 atomics!)
//    grid = dim3(width / 512, N), block = 128 (4 warps; each warp = 2 group-64s)
// ============================================================================
template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void batched_fwht512_to_i8_g64_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scales,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, int width, int N) {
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

    float vf[4];
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) {
            float pr = __shfl_xor(val, st, 32);
            val = (lane & st) ? (pr - val) : (val + pr);
        }
        vf[sk] = val * 0.044194173824159216f;
    }

    int8_t * yr = dst_i8 + (size_t)t * width + blk512 * 512 + warp_id * 128;
    int gi_base = blk512 * 8 + warp_id * 2;
#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
        float a = vf[gh * 2 + 0];
        float b = vf[gh * 2 + 1];
        float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
        float d = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        yr[gh * 64 +      lane] = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
        yr[gh * 64 + 32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
        if (lane == 0) dst_sc[(size_t)(gi_base + gh) * N + t] = d;
    }
}

// 1-Pass Unrotated (optional RMSNorm) -> X_i8 [N, width] + X_sc [width/64, N] (for Batched MTP Prefill!)
// grid = dim3(width / 256, N), block = 128 (4 warps = 4 group-64s)
template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void batched_unrotated_to_i8_g64_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ d_rms_scales,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, int width, int N) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gi = blockIdx.x * 4 + warp_id;
    int t  = blockIdx.y;
    int base = gi * 64;
    const float * xr = src_x + (size_t)t * width + base;
    float sc = APPLY_NORM ? d_rms_scales[t] : 1.0f;
    float a = APPLY_NORM ? (xr[lane]      * sc * norm_w[base + lane])      : xr[lane];
    float b = APPLY_NORM ? (xr[32 + lane] * sc * norm_w[base + 32 + lane]) : xr[32 + lane];
    float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int8_t * yr = dst_i8 + (size_t)t * width + base;
    yr[lane]      = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
    yr[32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
    if (lane == 0) dst_sc[(size_t)gi * N + t] = d;
}

// 1-Pass Batched MTP Concat RMSNorm(embd) || RMSNorm(hidden) -> X_i8 [N, 2*n_embd] + X_sc [2*n_embd/64, N]
// grid = dim3((2 * n_embd) / 256, N), block = 128
__global__ __launch_bounds__(128, 8)
void batched_mtp_concat_norm_to_i8_g64_kernel(
        const float * __restrict__ embd, const float * __restrict__ hidden,
        const float * __restrict__ norm_e, const float * __restrict__ norm_h,
        const float * __restrict__ rms_e, const float * __restrict__ rms_h,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, int n_embd, int N) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gi = blockIdx.x * 4 + warp_id;
    int t  = blockIdx.y;
    int base = gi * 64;
    float a, b;
    if (base < n_embd) {
        const float * xr = embd + (size_t)t * n_embd + base;
        float sc = rms_e[t];
        a = xr[lane]      * sc * norm_e[base + lane];
        b = xr[32 + lane] * sc * norm_e[base + 32 + lane];
    } else {
        int hb = base - n_embd;
        const float * xr = hidden + (size_t)t * n_embd + hb;
        float sc = rms_h[t];
        a = xr[lane]      * sc * norm_h[hb + lane];
        b = xr[32 + lane] * sc * norm_h[hb + 32 + lane];
    }
    float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int8_t * yr = dst_i8 + (size_t)t * (2 * n_embd) + base;
    yr[lane]      = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
    yr[32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
    if (lane == 0) dst_sc[(size_t)gi * N + t] = d;
}

// Fast vectorized FP16 [N, K] -> signed INT8 [N, K] using per-token amax[N] -> X_sc[N] (0 global contention!)
// Also zeroes optional d_amax_next[t] for ping-pong amax reuse (eliminates 1,024 hipMemsetAsync launches/PP2048!)
// Each thread converts 8 halfs (uint4) -> 8 int8s (uint2); grid = dim3((K/8 + 255)/256, N), block = 256
__global__ __launch_bounds__(256, 4)
void f16_to_i8_pertok_kernel(
        const __half * __restrict__ src_f16,
        int8_t * __restrict__ dst_i8,
        const uint32_t * __restrict__ d_amax_tok,
        float * __restrict__ dst_sc_tok,
        int K,
        uint32_t * __restrict__ d_amax_next = nullptr) {
    int t = blockIdx.y;
    int idx8 = blockIdx.x * 256 + threadIdx.x;
    int n8 = K >> 3;
    float amax = __uint_as_float(d_amax_tok[t]);
    float d = amax * (1.0f / 127.0f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst_sc_tok[t] = d;
        if (d_amax_next) d_amax_next[t] = 0u;
    }
    if (idx8 >= n8) return;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const __half2 * s2 = (const __half2 *)(src_f16 + (size_t)t * K + (size_t)idx8 * 8);
    uint32_t out0 = 0u, out1 = 0u;
    auto pack2 = [&](__half2 h2) -> uint32_t {
        float2 f = __half22float2(h2);
        uint32_t b0 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(f.x * inv)));
        uint32_t b1 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(f.y * inv)));
        return b0 | (b1 << 8);
    };
    out0 = pack2(s2[0]) | (pack2(s2[1]) << 16);
    out1 = pack2(s2[2]) | (pack2(s2[3]) << 16);
    *(uint2 *)(dst_i8 + (size_t)t * K + (size_t)idx8 * 8) = make_uint2(out0, out1);
}

// Per-token FWHT-512 -> coalesced uint2 (4xFP16) store + per-token amax[N]
template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void batched_fwht512_to_f16_pertok_amax_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scales,
        __half * __restrict__ dst_f16, int width, uint32_t * __restrict__ d_amax_tok) {
    int blk512 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float * xr = src_x + (size_t)t * width;
    float sc = APPLY_NORM ? d_rms_scales[t] : 1.0f;
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = APPLY_NORM ? (xr[idx] * sc * norm_w[idx] * signs[idx]) : (xr[idx] * signs[idx]);
    }
    alignas(16) __shared__ float s[512];
    float x0 = v[0]+v[2], x2 = v[0]-v[2], x1 = v[1]+v[3], x3 = v[1]-v[3];
    s[0*128+tid] = x0+x1; s[1*128+tid] = x0-x1; s[2*128+tid] = x2+x3; s[3*128+tid] = x2-x3;
    __syncthreads();
    float u0 = s[warp_id*128+0*32+lane], u1 = s[warp_id*128+1*32+lane];
    float u2 = s[warp_id*128+2*32+lane], u3 = s[warp_id*128+3*32+lane];
    float t0 = u0+u2, t2 = u0-u2, t1 = u1+u3, t3 = u1-u3;
    float sub[4] = { t0+t1, t0-t1, t2+t3, t2-t3 };
    __half * sh_w = (__half *)(s + warp_id * 128);
    float w_amax = 0.0f;
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        float vf = val * 0.044194173824159216f;
        w_amax = fmaxf(w_amax, fabsf(vf));
        sh_w[sk * 32 + lane] = __float2half(vf);
    }
    __builtin_amdgcn_wave_barrier();
    *(uint2 *)(dst_f16 + (size_t)t * width + blk512 * 512 + warp_id * 128 + lane * 4) =
        *(const uint2 *)(sh_w + lane * 4);
    w_amax = warp_reduce_max32(w_amax);
    __shared__ float wm[4];
    if (lane == 0) wm[warp_id] = w_amax;
    __syncthreads();
    if (tid == 0) {
        float bm = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        atomicMax(&d_amax_tok[t], __float_as_uint(bm));
    }
}

__global__ __launch_bounds__(128, 8)
void batched_swiglu_fwht512_to_f16_pertok_amax_kernel(
        const float * __restrict__ src_gate, const float * __restrict__ src_up,
        const float * __restrict__ signs, __half * __restrict__ dst_f16,
        int width, uint32_t * __restrict__ d_amax_tok) {
    int blk512 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float * gr = src_gate + (size_t)t * width;
    const float * ur = src_up   + (size_t)t * width;
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = silu_f(gr[idx]) * ur[idx] * signs[idx];
    }
    alignas(16) __shared__ float s[512];
    float x0 = v[0]+v[2], x2 = v[0]-v[2], x1 = v[1]+v[3], x3 = v[1]-v[3];
    s[0*128+tid] = x0+x1; s[1*128+tid] = x0-x1; s[2*128+tid] = x2+x3; s[3*128+tid] = x2-x3;
    __syncthreads();
    float u0 = s[warp_id*128+0*32+lane], u1 = s[warp_id*128+1*32+lane];
    float u2 = s[warp_id*128+2*32+lane], u3 = s[warp_id*128+3*32+lane];
    float t0 = u0+u2, t2 = u0-u2, t1 = u1+u3, t3 = u1-u3;
    float sub[4] = { t0+t1, t0-t1, t2+t3, t2-t3 };
    __half * sh_w = (__half *)(s + warp_id * 128);
    float w_amax = 0.0f;
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        float vf = val * 0.044194173824159216f;
        w_amax = fmaxf(w_amax, fabsf(vf));
        sh_w[sk * 32 + lane] = __float2half(vf);
    }
    __builtin_amdgcn_wave_barrier();
    *(uint2 *)(dst_f16 + (size_t)t * width + blk512 * 512 + warp_id * 128 + lane * 4) =
        *(const uint2 *)(sh_w + lane * 4);
    w_amax = warp_reduce_max32(w_amax);
    __shared__ float wm[4];
    if (lane == 0) wm[warp_id] = w_amax;
    __syncthreads();
    if (tid == 0) {
        float bm = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        atomicMax(&d_amax_tok[t], __float_as_uint(bm));
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
template <uint32_t FMT>
static __device__ __forceinline__ void rdna_unpack_g64_to_i8_vw(
        const uint32_t * __restrict__ wp, uint32_t v_lut_i8, int ln_k,
        rdna_v2i (&vw_top)[4], rdna_v2i (&vw_bot)[4], uint32_t zp_pair = 0u) {
    if constexpr (FMT == RDNA_TYPE_Q4A) {
        uint32_t z0s = (zp_pair & 0xFFu) * 0x01010101u;
        uint32_t z1s = ((zp_pair >> 8) & 0xFFu) * 0x01010101u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t zs = (ks < 2) ? z0s : z1s;
            uint32_t p0 = wp[(ks * 2 + 0) * 32];
            uint32_t p1 = wp[(ks * 2 + 1) * 32];
            rdna_make_vw_pair(
                swar_sub_u7_to_i8((p0 << 3) & 0x78787878u, zs),
                swar_sub_u7_to_i8((p0 >> 1) & 0x78787878u, zs),
                swar_sub_u7_to_i8((p1 << 3) & 0x78787878u, zs),
                swar_sub_u7_to_i8((p1 >> 1) & 0x78787878u, zs),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q6I) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t * wph = wp + half * 6 * 32;
            uint32_t lo0 = wph[0*32], lo1 = wph[1*32], hi0 = wph[4*32];
            rdna_make_vw_pair(
                swar_sub_u7_to_i8(( lo0       & 0x0F0F0F0Fu) | (( hi0       & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 2) & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(( lo1       & 0x0F0F0F0Fu) | (((hi0 >> 4) & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 6) & 0x03030303u) << 4), 0x20202020u),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t lo2 = wph[2*32], lo3 = wph[3*32], hi1 = wph[5*32];
            rdna_make_vw_pair(
                swar_sub_u7_to_i8(( lo2       & 0x0F0F0F0Fu) | (( hi1       & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 2) & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(( lo3       & 0x0F0F0F0Fu) | (((hi1 >> 4) & 0x03030303u) << 4), 0x20202020u),
                swar_sub_u7_to_i8(((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 6) & 0x03030303u) << 4), 0x20202020u),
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
                swar_sub_u7_to_i8(((lo0 << 2) & 0x3C3C3C3Cu) | (( hi       & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo0 >> 2) & 0x3C3C3C3Cu) | (((hi >> 1) & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo1 << 2) & 0x3C3C3C3Cu) | (((hi >> 2) & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo1 >> 2) & 0x3C3C3C3Cu) | (((hi >> 3) & 0x01010101u) << 6), zs),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t lo2 = wph[2*32], lo3 = wph[3*32];
            rdna_make_vw_pair(
                swar_sub_u7_to_i8(((lo2 << 2) & 0x3C3C3C3Cu) | (((hi >> 4) & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo2 >> 2) & 0x3C3C3C3Cu) | (((hi >> 5) & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo3 << 2) & 0x3C3C3C3Cu) | (((hi >> 6) & 0x01010101u) << 6), zs),
                swar_sub_u7_to_i8(((lo3 >> 2) & 0x3C3C3C3Cu) | (((hi >> 7) & 0x01010101u) << 6), zs),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3A) {
        uint32_t z0s = (zp_pair & 0xFFu) * 0x01010101u;
        uint32_t z1s = ((zp_pair >> 8) & 0xFFu) * 0x01010101u;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t zs = (half == 0) ? z0s : z1s;
            uint32_t A = wp[(half * 3 + 0) * 32];
            uint32_t B = wp[(half * 3 + 1) * 32];
            uint32_t C = wp[(half * 3 + 2) * 32];
            rdna_make_vw_pair(
                swar_sub_u7_to_i8((A << 4) & 0x70707070u, zs),
                swar_sub_u7_to_i8((A << 1) & 0x70707070u, zs),
                swar_sub_u7_to_i8((B << 4) & 0x70707070u, zs),
                swar_sub_u7_to_i8((B << 1) & 0x70707070u, zs),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t s6 = ((A >> 2) & 0x30303030u) | ((B & 0x40404040u));
            uint32_t s7 = ((B >> 3) & 0x10101010u) | ((C >> 1) & 0x60606060u);
            rdna_make_vw_pair(
                swar_sub_u7_to_i8((C << 4) & 0x70707070u, zs),
                swar_sub_u7_to_i8((C << 1) & 0x70707070u, zs),
                swar_sub_u7_to_i8(s6, zs),
                swar_sub_u7_to_i8(s7, zs),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t A = wp[(half * 3 + 0) * 32];
            uint32_t B = wp[(half * 3 + 1) * 32];
            uint32_t C = wp[(half * 3 + 2) * 32];
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  A       & 0x07070707u),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (A >> 3) & 0x07070707u),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  B       & 0x07070707u),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (B >> 3) & 0x07070707u),
                ln_k, vw_top[half * 2 + 0], vw_bot[half * 2 + 0]);
            uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
            uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  C       & 0x07070707u),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (C >> 3) & 0x07070707u),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s6),
                __builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s7),
                ln_k, vw_top[half * 2 + 1], vw_bot[half * 2 + 1]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q2U) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p = wp[ks * 32];
            rdna_make_vw_pair(
                __builtin_amdgcn_perm(0, RDNA_Q2U_I8_LUT,  p       & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_I8_LUT, (p >> 2) & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_I8_LUT, (p >> 4) & 0x03030303u),
                __builtin_amdgcn_perm(0, RDNA_Q2U_I8_LUT, (p >> 6) & 0x03030303u),
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q8I) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            rdna_make_vw_pair(
                wp[(ks * 4 + 0) * 32], wp[(ks * 4 + 1) * 32],
                wp[(ks * 4 + 2) * 32], wp[(ks * 4 + 3) * 32],
                ln_k, vw_top[ks], vw_bot[ks]);
        }
    } else if constexpr (FMT == RDNA_TYPE_Q4I) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p0 = wp[(ks * 2 + 0) * 32];
            uint32_t p1 = wp[(ks * 2 + 1) * 32];
            rdna_make_vw_pair(
                rdna_unpack_q4i_4_to_i8( p0       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8((p0 >> 4) & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8( p1       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8((p1 >> 4) & 0x0F0F0F0Fu),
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
                uint32_t v = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((code & 0xFu) << 2), (int)v_lut_i8);
                out4[b] = v ^ sign4_to_odd_negmask(code >> 4);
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
                uint32_t v = (uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut_i8);
                out4[j] = v ^ (sgn ? 0xFEFEFEFEu : 0u);
            }
            rdna_make_vw_pair(out4[0], out4[1], out4[2], out4[3], ln_k, vw_top[ks], vw_bot[ks]);
        }
    }
}
#endif

// ============================================================================
// 2. Main Fused RDNA-Q -> VGPR Exact INT8 WMMA GEMM Kernel (128M x 64N, RDNA 4)
//    v3.4 Upgrades:
//      - 2D L2 / 64MB Infinity-Cache Tile Swizzling (GROUP_M = 8)
//      - 0-Bank-Conflict XOR-Swizzled uint4 s_x[2][64][4] (8,192 B LDS, 0 padding!)
//      - Unified 2-nt 4-Way ILP Double-K WMMA (reads s_x ONCE for Top+Bot, 183..184 VGPR -> 8 waves/SIMD!)
//      - Zero quarter-rate v_mul_lo_u32 in S4-8b & Q4I unpackers!
// ============================================================================
template <uint32_t FMT, bool PER_G64_SC = false>
__global__ __launch_bounds__(128, PER_G64_SC ? 3 : 6)
void fused_rdna_wmma_i8_gemm_kernel(
        const uint32_t * __restrict__ W_soa,    // [M/32, K/256, NW, 32]
        const uint32_t * __restrict__ lut_i8,   // V4_64: 32 u32 odd-i8; S4_8B: 16 u32 odd-i8; else nullptr
        const int8_t   * __restrict__ X_i8,     // [N, K] row-major signed int8
        const float    * __restrict__ X_sc,     // [N] if !PER_G64_SC, else [K/64, N]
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

    uint32_t v_lut_i8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_i8 = lut_i8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_i8 = lut_i8[lane & 15];

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc_top[nt] = {0,0,0,0,0,0,0,0};
        acc_bot[nt] = {0,0,0,0,0,0,0,0};
    }

    // 0-bank-conflict XOR-swizzled Double-K LDS (8,192 B = 0 padding!)
    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][PER_G64_SC ? N_BLK : 1];

    int n256 = K >> 8;
    int ln_m = lane & 15;
    int ln_k = lane >> 4;
    int col_base = ln_k * 2;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);

    int x_nr   = tid >> 1; // 0..63
    int half_k = tid & 1;  // 0 (bytes 0..31) or 1 (bytes 32..63)
    int swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
    }
    bool xsc_valid = PER_G64_SC && (tid < N_BLK) && (n_blk + tid < N);
    if constexpr (PER_G64_SC) {
        if (tid < N_BLK) s_xsc[0][tid] = xsc_valid ? X_sc[n_blk + tid] : 0.0f;
    }
    __syncthreads();

    int total_g = n256 * 4;
    int buf = 0;
    const uint32_t * w_tile_base = W_soa + ((size_t)safe_m_tile32 * n256) * (NW * 32) + lane;
    constexpr int NC_META = 4 * GW;
    uint32_t sc_word = rdna_is_g32_v<FMT> ? w_tile_base[(NC_META + 0) * 32] : w_tile_base[(NW - 1) * 32];
    int n_off = ln_k * 8;

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2;
        int g  = gi & 3;
        if constexpr (rdna_is_g32_v<FMT>) {
            if ((g & 1) == 0 && gi > 0) {
                sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + (g >> 1)) * 32];
            }
        } else {
            if (g == 0 && gi > 0) {
                sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NW - 1) * 32];
            }
        }

        // 1. Async register-prefetch of next X_i8 tile (& optional X_sc group)
        uint4 x_pref0 = make_uint4(0,0,0,0), x_pref1 = make_uint4(0,0,0,0);
        float xsc_pref = 0.0f;
        int next_k = (gi + 1) * 64;
        if (gi + 1 < total_g) {
            if (x_valid0) {
                x_pref0 = *(const uint4 *)(x_ptr0 + next_k +  0);
                x_pref1 = *(const uint4 *)(x_ptr0 + next_k + 16);
            }
            if constexpr (PER_G64_SC) {
                if (xsc_valid) xsc_pref = X_sc[(size_t)(gi + 1) * N + n_blk + tid];
            }
        }

        // 2. Unpack group-64 weights directly into EXACT signed INT8 VGPRs
        const uint32_t * wp = w_tile_base + (size_t)kb * (NW * 32) + g * (GW * 32);
        uint32_t zp_pair = 0u;
        if constexpr (rdna_is_asym_v<FMT>) {
            uint32_t zp_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + 2 + (g >> 1)) * 32];
            zp_pair = (zp_word >> ((g & 1) * 16)) & 0xFFFFu;
        }
        rdna_v2i vw_top[4], vw_bot[4];
        rdna_unpack_g64_to_i8_vw<FMT>(wp, v_lut_i8, ln_k, vw_top, vw_bot, zp_pair);

        const rdna_v8i z = {0,0,0,0,0,0,0,0};
        if constexpr (rdna_is_g32_v<FMT>) {
            int sh = (g & 1) * 16;
            uint32_t sc0 = (sc_word >> (sh + 0)) & 0xFFu;
            uint32_t sc1 = (sc_word >> (sh + 8)) & 0xFFu;
            float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
            float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
            float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
            float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
            float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8i gt0 = z, gb0 = z, gt1 = z, gb1 = z;
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_top[kp * 2 + 0], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_bot[kp * 2 + 0], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_top[kp * 2 + 0], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_bot[kp * 2 + 0], gb1, false);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_top[kp * 2 + 1], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_bot[kp * 2 + 1], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_top[kp * 2 + 1], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_bot[kp * 2 + 1], gb1, false);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
                    if constexpr (PER_G64_SC) {
                        const float * xsc0 = &s_xsc[buf][(nb + 0) * 16 + n_off];
                        const float * xsc1 = &s_xsc[buf][(nb + 1) * 16 + n_off];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float s0 = xsc0[i], s1 = xsc1[i];
                            acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dwt * s0, acc_top[nb + 0][i]);
                            acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dwb * s0, acc_bot[nb + 0][i]);
                            acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dwt * s1, acc_top[nb + 1][i]);
                            acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dwb * s1, acc_bot[nb + 1][i]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dwt, acc_top[nb + 0][i]);
                            acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dwb, acc_bot[nb + 0][i]);
                            acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dwt, acc_top[nb + 1][i]);
                            acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dwb, acc_bot[nb + 1][i]);
                        }
                    }
                    if constexpr (!PER_G64_SC) __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (PER_G64_SC) __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            // Exact group-64 E4M4 scale (single shuffle!)
            uint32_t sc = (sc_word >> (g * 8)) & 0xFFu;
            float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
            float dw_peer = __shfl_xor(dw, 16, 32);
            float dw_top = (ln_k == 0) ? dw : dw_peer;
            float dw_bot = (ln_k == 0) ? dw_peer : dw;

            // 3. Unified 2-nt 4-Way ILP Double-K INT8 WMMA (reads s_x ONCE for both Top+Bot, 0 RAW stalls!)
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                rdna_v8i gt0 = z, gb0 = z, gt1 = z, gb1 = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y};
                    rdna_v2i vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_top[kp * 2 + 0], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_bot[kp * 2 + 0], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_top[kp * 2 + 0], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_bot[kp * 2 + 0], gb1, false);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w};
                    rdna_v2i vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_top[kp * 2 + 1], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_bot[kp * 2 + 1], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_top[kp * 2 + 1], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_bot[kp * 2 + 1], gb1, false);
                }
                if constexpr (PER_G64_SC) {
                    const float * xsc0 = &s_xsc[buf][(nb + 0) * 16 + n_off];
                    const float * xsc1 = &s_xsc[buf][(nb + 1) * 16 + n_off];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float s0 = xsc0[i], s1 = xsc1[i];
                        acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dw_top * s0, acc_top[nb + 0][i]);
                        acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dw_bot * s0, acc_bot[nb + 0][i]);
                        acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dw_top * s1, acc_top[nb + 1][i]);
                        acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dw_bot * s1, acc_bot[nb + 1][i]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dw_top, acc_top[nb + 0][i]);
                        acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dw_bot, acc_bot[nb + 0][i]);
                        acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dw_top, acc_top[nb + 1][i]);
                        acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dw_bot, acc_bot[nb + 1][i]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // 4. Commit already-arrived x_pref into s_x[buf^1] & single barrier!
        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(x_pref0.x, x_pref0.y, x_pref1.x, x_pref1.y);
            s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(x_pref0.z, x_pref0.w, x_pref1.z, x_pref1.w);
            if constexpr (PER_G64_SC) {
                if (tid < N_BLK) s_xsc[nbuf][tid] = xsc_pref;
            }
        }
        buf ^= 1;
        __syncthreads();
    }

    if (!m_valid) return;

    int m0 = m_tile32 * 32 + ln_m;
    int m1 = m0 + 16;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n_base = n_blk + nt * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float * y_row = Y_f32 + (size_t)gn * M;
                float t_eff = t_scale * rdna_i8_inv_zscale_v<FMT>;
                float sc_fin = PER_G64_SC ? t_eff : (t_eff * X_sc[gn]);
                float v0 = acc_top[nt][i] * sc_fin;
                float v1 = acc_bot[nt][i] * sc_fin;
                if (add_residual) { y_row[m0] += v0; y_row[m1] += v1; }
                else              { y_row[m0]  = v0; y_row[m1]  = v1; }
            }
        }
    }
#endif
}

// ============================================================================
// 3. Fused 4-Wave FFN Gate + Up -> SwiGLU Exact INT8 WMMA Kernel (64M x 64N)
//    - 4 waves (128 threads = 1 wave/SIMD, 185..187 VGPR -> 8 waves/SIMD, 0 spills!)
//    - grid = dim3((M + 63) / 64, (N + 63) / 64), block = 128
// ============================================================================
template <uint32_t FMT>
__global__ __launch_bounds__(128, 6)
void fused_rdna_wmma_i8_swiglu_kernel(
        const uint32_t * __restrict__ W_gate_soa,
        const uint32_t * __restrict__ W_up_soa,
        const uint32_t * __restrict__ lut_i8,
        const int8_t   * __restrict__ X_i8,
        const float    * __restrict__ X_sc,     // [N] per-token scale
        float          * __restrict__ Y_mid_f32,// [N, M] row-major SwiGLU output
        int M, int N, int K, float t_scale_g, float t_scale_u) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    int tid   = threadIdx.x; // 0..127
    int wid   = tid >> 5;    // 0..3
    int is_up = wid >> 1;    // 0 = gate, 1 = up
    int wm    = wid & 1;     // 0..1
    int lane  = tid & 31;

    int m_tile32      = bx * 2 + wm;
    int n_blk         = by * N_BLK;
    int max_m_tile32  = (M >> 5) - 1;
    bool m_valid      = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    uint32_t v_lut_i8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_i8 = lut_i8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_i8 = lut_i8[lane & 15];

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
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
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
            if ((g & 1) == 0 && gi > 0) {
                sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NC_META + (g >> 1)) * 32];
            }
        } else {
            if (g == 0 && gi > 0) {
                sc_word = w_tile_base[(size_t)kb * (NW * 32) + (NW - 1) * 32];
            }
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
        rdna_unpack_g64_to_i8_vw<FMT>(wp, v_lut_i8, ln_k, vw_top, vw_bot, zp_pair);

        const rdna_v8i z = {0,0,0,0,0,0,0,0};
        if constexpr (rdna_is_g32_v<FMT>) {
            int sh = (g & 1) * 16;
            uint32_t sc0 = (sc_word >> (sh + 0)) & 0xFFu;
            uint32_t sc1 = (sc_word >> (sh + 8)) & 0xFFu;
            float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
            float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
            float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
            float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
            float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8i gt0 = z, gb0 = z, gt1 = z, gb1 = z;
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = smem.s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = smem.s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_top[kp * 2 + 0], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_bot[kp * 2 + 0], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_top[kp * 2 + 0], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_bot[kp * 2 + 0], gb1, false);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_top[kp * 2 + 1], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_bot[kp * 2 + 1], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_top[kp * 2 + 1], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_bot[kp * 2 + 1], gb1, false);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dwt, acc_top[nb + 0][i]);
                        acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dwb, acc_bot[nb + 0][i]);
                        acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dwt, acc_top[nb + 1][i]);
                        acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dwb, acc_bot[nb + 1][i]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else {
            uint32_t sc = (sc_word >> (g * 8)) & 0xFFu;
            float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
            float dw_peer = __shfl_xor(dw, 16, 32);
            float dw_top = (ln_k == 0) ? dw : dw_peer;
            float dw_bot = (ln_k == 0) ? dw_peer : dw;

#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                rdna_v8i gt0 = z, gb0 = z, gt1 = z, gb1 = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int col_p = (col_base + kp) ^ swz_ld;
                    uint4 x0 = smem.s_x[buf][(nb + 0) * 16 + ln_m][col_p];
                    uint4 x1 = smem.s_x[buf][(nb + 1) * 16 + ln_m][col_p];
                    rdna_v2i vx0a = {(int)x0.x, (int)x0.y};
                    rdna_v2i vx1a = {(int)x1.x, (int)x1.y};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_top[kp * 2 + 0], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_bot[kp * 2 + 0], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_top[kp * 2 + 0], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_bot[kp * 2 + 0], gb1, false);
                    rdna_v2i vx0b = {(int)x0.z, (int)x0.w};
                    rdna_v2i vx1b = {(int)x1.z, (int)x1.w};
                    gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_top[kp * 2 + 1], gt0, false);
                    gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_bot[kp * 2 + 1], gb0, false);
                    gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_top[kp * 2 + 1], gt1, false);
                    gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_bot[kp * 2 + 1], gb1, false);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_top[nb + 0][i] = __fmaf_rn((float)gt0[i], dw_top, acc_top[nb + 0][i]);
                    acc_bot[nb + 0][i] = __fmaf_rn((float)gb0[i], dw_bot, acc_bot[nb + 0][i]);
                    acc_top[nb + 1][i] = __fmaf_rn((float)gt1[i], dw_top, acc_top[nb + 1][i]);
                    acc_bot[nb + 1][i] = __fmaf_rn((float)gb1[i], dw_bot, acc_bot[nb + 1][i]);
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
                    float xsc = X_sc[gn] * rdna_i8_inv_zscale_v<FMT>;
                    float sc_g = t_scale_g * xsc;
                    float sc_u = t_scale_u * xsc;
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

// ============================================================================
// 4. Small-Batch (N <= 16) 32M x 16N 4-Wave Split-K Exact INT8 WMMA GEMM (RDNA 4)
//    - Designed for DFlash verify/draft blocks (N = 1..16):
//      * 4x more CTAs (M/32 vs M/128) -> saturates all 56 CUs even at M=4096 / M=1024!
//      * NT=1 (16N) -> 4x fewer WMMAs, -48 VGPR accumulators, 0 spills, high occupancy!
//      * Zero __syncthreads() inside the K-loop (private 1 KB s_x per wave)!
//    - grid = dim3(M / 32, 1), block = 128
// ============================================================================
template <uint32_t FMT>
__global__ __launch_bounds__(128, 6)
void fused_rdna_wmma_i8_gemm_n16_kernel(
        const uint32_t * __restrict__ W_soa,    // [M/32, K/256, NW, 32]
        const uint32_t * __restrict__ lut_i8,   // V4_64: 32 u32 odd-i8; S4_8B: 16 u32 odd-i8; else nullptr
        const int8_t   * __restrict__ X_i8,     // [N, K] row-major signed int8 (N <= 16)
        const float    * __restrict__ X_sc,     // [N] per-token scale
        float          * __restrict__ Y_f32,    // [N, M] row-major FP32
        int M, int N, int K, float t_scale, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    constexpr int NC_META = 4 * GW;

    int m_tile32 = blockIdx.x;
    int tid      = threadIdx.x;
    int wid      = tid >> 5;
    int lane     = tid & 31;

    uint32_t v_lut_i8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_i8 = lut_i8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_i8 = lut_i8[lane & 15];

    rdna_v8f acc_top = {0,0,0,0,0,0,0,0};
    rdna_v8f acc_bot = {0,0,0,0,0,0,0,0};

    alignas(16) __shared__ union {
        uint4 s_x[4][16][4];     // 4,096 B: 1 private 16x64 tile per wave -> 0 CTA barriers in K-loop!
        float s_red[4][16][32];  // 8,192 B: final 4-wave K reduction
    } smem;

    int n256     = K >> 8;
    int ln_m     = lane & 15;
    int ln_k     = lane >> 4;
    int col_base = ln_k * 2;
    int n_off    = ln_k * 8;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);

    int x_nr     = lane >> 1; // 0..15
    int half_k   = lane & 1;  // 0 (bytes 0..31) or 1 (bytes 32..63)
    int swz_st   = (x_nr & 2) | ((x_nr >> 2) & 1);
    bool x_valid = (x_nr < N);
    const int8_t * x_ptr = X_i8 + (size_t)(x_valid ? x_nr : 0) * K + half_k * 32;
    const uint32_t * w_tile_base = W_soa + ((size_t)m_tile32 * n256) * (NW * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int kb = wid; kb < n256; kb += 4) {
        const uint32_t * w_kb = w_tile_base + (size_t)kb * (NW * 32);
        uint32_t sc_word0 = rdna_is_g32_v<FMT> ? w_kb[(NC_META + 0) * 32] : w_kb[(NW - 1) * 32];
        uint32_t sc_word1 = rdna_is_g32_v<FMT> ? w_kb[(NC_META + 1) * 32] : sc_word0;
        uint32_t zp_word0 = rdna_is_asym_v<FMT> ? w_kb[(NC_META + 2) * 32] : 0u;
        uint32_t zp_word1 = rdna_is_asym_v<FMT> ? w_kb[(NC_META + 3) * 32] : 0u;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int k_off = kb * 256 + g * 64;
            uint4 v0 = x_valid ? *(const uint4 *)(x_ptr + k_off +  0) : make_uint4(0,0,0,0);
            uint4 v1 = x_valid ? *(const uint4 *)(x_ptr + k_off + 16) : make_uint4(0,0,0,0);
            smem.s_x[wid][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
            smem.s_x[wid][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
            __builtin_amdgcn_wave_barrier();

            const uint32_t * wp = w_kb + g * (GW * 32);
            uint32_t zp_pair = 0u;
            if constexpr (rdna_is_asym_v<FMT>) {
                uint32_t zw = (g < 2) ? zp_word0 : zp_word1;
                zp_pair = (zw >> ((g & 1) * 16)) & 0xFFFFu;
            }
            rdna_v2i vw_top[4], vw_bot[4];
            rdna_unpack_g64_to_i8_vw<FMT>(wp, v_lut_i8, ln_k, vw_top, vw_bot, zp_pair);

            if constexpr (rdna_is_g32_v<FMT>) {
                uint32_t scw = (g < 2) ? sc_word0 : sc_word1;
                int sh = (g & 1) * 16;
                uint32_t sc0 = (scw >> (sh + 0)) & 0xFFu;
                uint32_t sc1 = (scw >> (sh + 8)) & 0xFFu;
                float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
                float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
                float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
                float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
                float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8i gt = z, gb = z;
                    uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
                    rdna_v2i vxa = {(int)x0.x, (int)x0.y};
                    rdna_v2i vxb = {(int)x0.z, (int)x0.w};
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_top[kp * 2 + 0], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_bot[kp * 2 + 0], gb, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_top[kp * 2 + 1], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_bot[kp * 2 + 1], gb, false);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[i] = __fmaf_rn((float)gt[i], dwt, acc_top[i]);
                        acc_bot[i] = __fmaf_rn((float)gb[i], dwb, acc_bot[i]);
                    }
                }
            } else {
                uint32_t sc = (sc_word0 >> (g * 8)) & 0xFFu;
                float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
                float dw_peer = __shfl_xor(dw, 16, 32);
                float dw_top = (ln_k == 0) ? dw : dw_peer;
                float dw_bot = (ln_k == 0) ? dw_peer : dw;
                rdna_v8i gt = z, gb = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
                    rdna_v2i vxa = {(int)x0.x, (int)x0.y};
                    rdna_v2i vxb = {(int)x0.z, (int)x0.w};
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_top[kp * 2 + 0], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_bot[kp * 2 + 0], gb, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_top[kp * 2 + 1], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_bot[kp * 2 + 1], gb, false);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_top[i] = __fmaf_rn((float)gt[i], dw_top, acc_top[i]);
                    acc_bot[i] = __fmaf_rn((float)gb[i], dw_bot, acc_bot[i]);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem.s_red[wid][n_off + i][ln_m]      = acc_top[i];
        smem.s_red[wid][n_off + i][ln_m + 16] = acc_bot[i];
    }
    __syncthreads();

    float t_eff = t_scale * rdna_i8_inv_zscale_v<FMT>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gn = wid * 4 + r;
        if (gn < N) {
            float sum = (smem.s_red[0][gn][lane] + smem.s_red[1][gn][lane])
                      + (smem.s_red[2][gn][lane] + smem.s_red[3][gn][lane]);
            float val = sum * (t_eff * X_sc[gn]);
            float * dst = Y_f32 + (size_t)gn * M + m_tile32 * 32 + lane;
            if (add_residual) *dst += val;
            else              *dst  = val;
        }
    }
#endif
}

// ============================================================================
// 5. Small-Batch (N <= 16) 32M x 16N Fused Gate+Up->SwiGLU INT8 WMMA (RDNA 4)
//    - wid=0,1: Gate (kb = 0,2,... / 1,3,...); wid=2,3: Up (kb = 0,2,... / 1,3,...)
//    - grid = dim3(M / 32, 1), block = 128
// ============================================================================
template <uint32_t FMT>
__global__ __launch_bounds__(128, 6)
void fused_rdna_wmma_i8_swiglu_n16_kernel(
        const uint32_t * __restrict__ W_gate_soa,
        const uint32_t * __restrict__ W_up_soa,
        const uint32_t * __restrict__ lut_i8,
        const int8_t   * __restrict__ X_i8,
        const float    * __restrict__ X_sc,
        float          * __restrict__ Y_mid_f32,
        int M, int N, int K, float t_scale_g, float t_scale_u) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    constexpr int NC_META = 4 * GW;

    int m_tile32 = blockIdx.x;
    int tid      = threadIdx.x;
    int wid      = tid >> 5;
    int is_up    = wid >> 1; // 0 = gate, 1 = up
    int kw       = wid & 1;  // 0 or 1
    int lane     = tid & 31;

    uint32_t v_lut_i8 = 0u;
    if constexpr (FMT == RDNA_TYPE_V4_64)      v_lut_i8 = lut_i8[lane];
    else if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut_i8 = lut_i8[lane & 15];

    rdna_v8f acc_top = {0,0,0,0,0,0,0,0};
    rdna_v8f acc_bot = {0,0,0,0,0,0,0,0};

    alignas(16) __shared__ union {
        uint4 s_x[4][16][4];
        float s_red[4][16][32];
    } smem;

    int n256     = K >> 8;
    int ln_m     = lane & 15;
    int ln_k     = lane >> 4;
    int col_base = ln_k * 2;
    int n_off    = ln_k * 8;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);

    int x_nr     = lane >> 1;
    int half_k   = lane & 1;
    int swz_st   = (x_nr & 2) | ((x_nr >> 2) & 1);
    bool x_valid = (x_nr < N);
    const int8_t * x_ptr = X_i8 + (size_t)(x_valid ? x_nr : 0) * K + half_k * 32;
    const uint32_t * w_tile_base = (is_up ? W_up_soa : W_gate_soa) + ((size_t)m_tile32 * n256) * (NW * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int kb = kw; kb < n256; kb += 2) {
        const uint32_t * w_kb = w_tile_base + (size_t)kb * (NW * 32);
        uint32_t sc_word0 = rdna_is_g32_v<FMT> ? w_kb[(NC_META + 0) * 32] : w_kb[(NW - 1) * 32];
        uint32_t sc_word1 = rdna_is_g32_v<FMT> ? w_kb[(NC_META + 1) * 32] : sc_word0;
        uint32_t zp_word0 = rdna_is_asym_v<FMT> ? w_kb[(NC_META + 2) * 32] : 0u;
        uint32_t zp_word1 = rdna_is_asym_v<FMT> ? w_kb[(NC_META + 3) * 32] : 0u;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int k_off = kb * 256 + g * 64;
            uint4 v0 = x_valid ? *(const uint4 *)(x_ptr + k_off +  0) : make_uint4(0,0,0,0);
            uint4 v1 = x_valid ? *(const uint4 *)(x_ptr + k_off + 16) : make_uint4(0,0,0,0);
            smem.s_x[wid][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
            smem.s_x[wid][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
            __builtin_amdgcn_wave_barrier();

            const uint32_t * wp = w_kb + g * (GW * 32);
            uint32_t zp_pair = 0u;
            if constexpr (rdna_is_asym_v<FMT>) {
                uint32_t zw = (g < 2) ? zp_word0 : zp_word1;
                zp_pair = (zw >> ((g & 1) * 16)) & 0xFFFFu;
            }
            rdna_v2i vw_top[4], vw_bot[4];
            rdna_unpack_g64_to_i8_vw<FMT>(wp, v_lut_i8, ln_k, vw_top, vw_bot, zp_pair);

            if constexpr (rdna_is_g32_v<FMT>) {
                uint32_t scw = (g < 2) ? sc_word0 : sc_word1;
                int sh = (g & 1) * 16;
                uint32_t sc0 = (scw >> (sh + 0)) & 0xFFu;
                uint32_t sc1 = (scw >> (sh + 8)) & 0xFFu;
                float dw0 = (sc0 == 0u) ? 0.0f : __uint_as_float((((sc0 >> 4) + 119u) << 23) | ((sc0 & 0xFu) << 19));
                float dw1 = (sc1 == 0u) ? 0.0f : __uint_as_float((((sc1 >> 4) + 119u) << 23) | ((sc1 & 0xFu) << 19));
                float dw0_p = __shfl_xor(dw0, 16, 32), dw1_p = __shfl_xor(dw1, 16, 32);
                float dw_t0 = (ln_k == 0) ? dw0 : dw0_p, dw_b0 = (ln_k == 0) ? dw0_p : dw0;
                float dw_t1 = (ln_k == 0) ? dw1 : dw1_p, dw_b1 = (ln_k == 0) ? dw1_p : dw1;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    rdna_v8i gt = z, gb = z;
                    uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
                    rdna_v2i vxa = {(int)x0.x, (int)x0.y};
                    rdna_v2i vxb = {(int)x0.z, (int)x0.w};
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_top[kp * 2 + 0], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_bot[kp * 2 + 0], gb, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_top[kp * 2 + 1], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_bot[kp * 2 + 1], gb, false);
                    float dwt = (kp == 0) ? dw_t0 : dw_t1;
                    float dwb = (kp == 0) ? dw_b0 : dw_b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_top[i] = __fmaf_rn((float)gt[i], dwt, acc_top[i]);
                        acc_bot[i] = __fmaf_rn((float)gb[i], dwb, acc_bot[i]);
                    }
                }
            } else {
                uint32_t sc = (sc_word0 >> (g * 8)) & 0xFFu;
                float dw = (sc == 0u) ? 0.0f : __uint_as_float((((sc >> 4) + 119u) << 23) | ((sc & 0xFu) << 19));
                float dw_peer = __shfl_xor(dw, 16, 32);
                float dw_top = (ln_k == 0) ? dw : dw_peer;
                float dw_bot = (ln_k == 0) ? dw_peer : dw;
                rdna_v8i gt = z, gb = z;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
                    rdna_v2i vxa = {(int)x0.x, (int)x0.y};
                    rdna_v2i vxb = {(int)x0.z, (int)x0.w};
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_top[kp * 2 + 0], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_bot[kp * 2 + 0], gb, false);
                    gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_top[kp * 2 + 1], gt, false);
                    gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_bot[kp * 2 + 1], gb, false);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_top[i] = __fmaf_rn((float)gt[i], dw_top, acc_top[i]);
                    acc_bot[i] = __fmaf_rn((float)gb[i], dw_bot, acc_bot[i]);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem.s_red[wid][n_off + i][ln_m]      = acc_top[i];
        smem.s_red[wid][n_off + i][ln_m + 16] = acc_bot[i];
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gn = wid * 4 + r;
        if (gn < N) {
            float xsc = X_sc[gn] * rdna_i8_inv_zscale_v<FMT>;
            float gv = (smem.s_red[0][gn][lane] + smem.s_red[1][gn][lane]) * (t_scale_g * xsc);
            float uv = (smem.s_red[2][gn][lane] + smem.s_red[3][gn][lane]) * (t_scale_u * xsc);
            Y_mid_f32[(size_t)gn * M + m_tile32 * 32 + lane] = silu_f(gv) * uv;
        }
    }
#endif
}
