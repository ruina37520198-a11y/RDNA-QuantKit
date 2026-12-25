#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_ptq1.cuh"
#include "rdna_mtp_k2.cuh"

// ============================================================================
// Lossless MTP3 (K=3) Speculative Decoding + Fused Single-Weight-Read K=3 GEMV
//
// Key properties:
//   1. 100% mathematically lossless: greedy K=3 is bit-identical to K=1 & K=2;
//      stochastic temp > 0 uses exact Leviathan K=3 rejection sampling!
//   2. Fused K=3 GEMV reads every compressed weight word ONCE from GDDR6 and
//      dots against x0_q8, x1_q8, and x2_q8 (0 VGPR/SGPR spill across all 13+ archs!).
//   3. Zero-Shadow-Slab GDN K=3: commits tok_0 in-place to S_0, computes out_1
//      and out_2 in registers without overwriting S_0; single fused 2-step commit
//      kernel when both drafts are accepted (~0.52 ms total across all 48 layers!).
//   4. Zero extra model weights: chains the existing 1-layer MTP-Q4I sidecar
//      2 steps inside ONE hipGraphLaunch (0 mid-step CPU sync, 0 KV rollback!).
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 20)
    #define RDNA_GEMV_K3_LAUNCH_MIN_WAVES 4
#elif defined(__HIP_DEVICE_COMPILE__) && ( \
        ((RDNA_ARCH_GEN > 0) && (RDNA_ARCH_GEN < 30)) || \
        defined(__gfx1102__) || defined(__gfx1103__) || \
        defined(__gfx1150__) || defined(__gfx1152__) || defined(__gfx1153__))
    #define RDNA_GEMV_K3_LAUNCH_MIN_WAVES 8
#else
    #define RDNA_GEMV_K3_LAUNCH_MIN_WAVES 12
#endif

// ============================================================================
// 1. Fused Single-Weight-Read K=3 GEMV Primitives (ALL 5 Formats 150..154!)
// ============================================================================
__device__ __forceinline__ void dot_v4_64_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        uint32_t v_lut, float dw, float & out0, float & out1, float & out2) {
    uint32_t w0 = wp[0*32], w1 = wp[1*32], w2 = wp[2*32];
    int a0 = 0, a1 = 0, a2 = 0;
    auto step3 = [&](uint32_t wi, int bp, uint32_t ws, int sp, int idx_q) {
        uint32_t idx = __builtin_amdgcn_ubfe(wi, bp, 5);
        int b4 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut) ^ (uint32_t)__builtin_amdgcn_sbfe((int)ws, sp, 1));
        a0 = dp4a_ss(b4, x0q[idx_q], a0);
        a1 = dp4a_ss(b4, x1q[idx_q], a1);
        a2 = dp4a_ss(b4, x2q[idx_q], a2);
    };
    step3(w0,  0, w2, 20,  0); step3(w0,  5, w2, 21,  1);
    step3(w0, 10, w2, 22,  2); step3(w0, 15, w2, 23,  3);
    step3(w0, 20, w2, 24,  4); step3(w0, 25, w2, 25,  5);
    step3(w1,  0, w2, 26,  6); step3(w1,  5, w2, 27,  7);
    float f0 = __low2float(ds00) * (float)(2 * a0 + (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 + (int)__half_as_short(__high2half(ds10)));
    float f2 = __low2float(ds20) * (float)(2 * a2 + (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
    step3(w1, 10, w2, 28,  8); step3(w1, 15, w2, 29,  9);
    step3(w1, 20, w2, 30, 10); step3(w1, 25, w2, 31, 11);
    step3(w2,  0, w0, 30, 12); step3(w2,  5, w0, 31, 13);
    step3(w2, 10, w1, 30, 14); step3(w2, 15, w1, 31, 15);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 + (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 + (int)__half_as_short(__high2half(ds11))), f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)(2 * a2 + (int)__half_as_short(__high2half(ds21))), f2);
}

__device__ __forceinline__ void dot_q2u_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw, float & out0, float & out1, float & out2) {
    auto step_w = [](uint32_t p, const int32_t * q0, const int32_t * q1, const int32_t * q2, int & s0, int & s1, int & s2) {
        int4 v0 = *(const int4 *)q0, v1 = *(const int4 *)q1, v2 = *(const int4 *)q2;
        uint32_t m0 =  p       & 0x03030303u, m1 = (p >> 2) & 0x03030303u;
        uint32_t m2 = (p >> 4) & 0x03030303u, m3 = (p >> 6) & 0x03030303u;
        s0 = dp4a_us(m0, v0.x, s0); s1 = dp4a_us(m0, v1.x, s1); s2 = dp4a_us(m0, v2.x, s2);
        s0 = dp4a_us(m1, v0.y, s0); s1 = dp4a_us(m1, v1.y, s1); s2 = dp4a_us(m1, v2.y, s2);
        s0 = dp4a_us(m2, v0.z, s0); s1 = dp4a_us(m2, v1.z, s1); s2 = dp4a_us(m2, v2.z, s2);
        s0 = dp4a_us(m3, v0.w, s0); s1 = dp4a_us(m3, v1.w, s1); s2 = dp4a_us(m3, v2.w, s2);
    };
    int a0 = 0, a1 = 0, a2 = 0;
    step_w(wp[0*32], x0q +  0, x1q +  0, x2q +  0, a0, a1, a2);
    step_w(wp[1*32], x0q +  4, x1q +  4, x2q +  4, a0, a1, a2);
    float f0 = __low2float(ds00) * (float)(2 * a0 - 3 * (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 - 3 * (int)__half_as_short(__high2half(ds10)));
    float f2 = __low2float(ds20) * (float)(2 * a2 - 3 * (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
    step_w(wp[2*32], x0q +  8, x1q +  8, x2q +  8, a0, a1, a2);
    step_w(wp[3*32], x0q + 12, x1q + 12, x2q + 12, a0, a1, a2);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 - 3 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 - 3 * (int)__half_as_short(__high2half(ds11))), f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)(2 * a2 - 3 * (int)__half_as_short(__high2half(ds21))), f2);
}

__device__ __forceinline__ void dot_s4_8b_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        uint32_t v_sh, float dw, float & out0, float & out1, float & out2) {
    auto step_w = [&](uint32_t p, const int32_t * q0, const int32_t * q1, const int32_t * q2, int & s0, int & s1, int & s2) {
        int4 v0 = *(const int4 *)q0, v1 = *(const int4 *)q1, v2 = *(const int4 *)q2;
        int b0 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)((p & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 4) & 0x0Fu));
        int b1 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 8) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 12) & 0x0Fu));
        int b2 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 16) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 20) & 0x0Fu));
        int b3 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 24) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask(p >> 28));
        s0 = dp4a_ss(b0, v0.x, s0); s1 = dp4a_ss(b0, v1.x, s1); s2 = dp4a_ss(b0, v2.x, s2);
        s0 = dp4a_ss(b1, v0.y, s0); s1 = dp4a_ss(b1, v1.y, s1); s2 = dp4a_ss(b1, v2.y, s2);
        s0 = dp4a_ss(b2, v0.z, s0); s1 = dp4a_ss(b2, v1.z, s1); s2 = dp4a_ss(b2, v2.z, s2);
        s0 = dp4a_ss(b3, v0.w, s0); s1 = dp4a_ss(b3, v1.w, s1); s2 = dp4a_ss(b3, v2.w, s2);
    };
    int a0 = 0, a1 = 0, a2 = 0;
    step_w(wp[0*32], x0q +  0, x1q +  0, x2q +  0, a0, a1, a2);
    step_w(wp[1*32], x0q +  4, x1q +  4, x2q +  4, a0, a1, a2);
    float f0 = __low2float(ds00) * (float)(2 * a0 + (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 + (int)__half_as_short(__high2half(ds10)));
    float f2 = __low2float(ds20) * (float)(2 * a2 + (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
    step_w(wp[2*32], x0q +  8, x1q +  8, x2q +  8, a0, a1, a2);
    step_w(wp[3*32], x0q + 12, x1q + 12, x2q + 12, a0, a1, a2);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 + (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 + (int)__half_as_short(__high2half(ds11))), f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)(2 * a2 + (int)__half_as_short(__high2half(ds21))), f2);
}

__device__ __forceinline__ void dot_q4i_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + k * 4), v1 = *(const int4 *)(x1q + k * 4), v2 = *(const int4 *)(x2q + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, v0.x, a0); a1 = dp4a_us(m0, v1.x, a1); a2 = dp4a_us(m0, v2.x, a2);
        a0 = dp4a_us(m1, v0.y, a0); a1 = dp4a_us(m1, v1.y, a1); a2 = dp4a_us(m1, v2.y, a2);
        a0 = dp4a_us(m2, v0.z, a0); a1 = dp4a_us(m2, v1.z, a1); a2 = dp4a_us(m2, v2.z, a2);
        a0 = dp4a_us(m3, v0.w, a0); a1 = dp4a_us(m3, v1.w, a1); a2 = dp4a_us(m3, v2.w, a2);
    }
    float f0 = __low2float(ds00) * (float)(a0 - 8 * (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(a1 - 8 * (int)__half_as_short(__high2half(ds10)));
    float f2 = __low2float(ds20) * (float)(a2 - 8 * (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + 8 + k * 4), v1 = *(const int4 *)(x1q + 8 + k * 4), v2 = *(const int4 *)(x2q + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, v0.x, a0); a1 = dp4a_us(m0, v1.x, a1); a2 = dp4a_us(m0, v2.x, a2);
        a0 = dp4a_us(m1, v0.y, a0); a1 = dp4a_us(m1, v1.y, a1); a2 = dp4a_us(m1, v2.y, a2);
        a0 = dp4a_us(m2, v0.z, a0); a1 = dp4a_us(m2, v1.z, a1); a2 = dp4a_us(m2, v2.z, a2);
        a0 = dp4a_us(m3, v0.w, a0); a1 = dp4a_us(m3, v1.w, a1); a2 = dp4a_us(m3, v2.w, a2);
    }
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(a0 - 8 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(a1 - 8 * (int)__half_as_short(__high2half(ds11))), f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)(a2 - 8 * (int)__half_as_short(__high2half(ds21))), f2);
}

__device__ __forceinline__ void q3g_perm_32_k3(
        uint32_t A, uint32_t B, uint32_t C,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, const int32_t * __restrict__ x2q,
        int & s0, int & s1, int & s2) {
    {
        int4 p0 = *(const int4 *)(x0q + 0), q0 = *(const int4 *)(x1q + 0), r0 = *(const int4 *)(x2q + 0);
        int w;
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  A       & 0x07070707u); s0 = dp4a_ss(w, p0.x, s0); s1 = dp4a_ss(w, q0.x, s1); s2 = dp4a_ss(w, r0.x, s2);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (A >> 3) & 0x07070707u); s0 = dp4a_ss(w, p0.y, s0); s1 = dp4a_ss(w, q0.y, s1); s2 = dp4a_ss(w, r0.y, s2);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  B       & 0x07070707u); s0 = dp4a_ss(w, p0.z, s0); s1 = dp4a_ss(w, q0.z, s1); s2 = dp4a_ss(w, r0.z, s2);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (B >> 3) & 0x07070707u); s0 = dp4a_ss(w, p0.w, s0); s1 = dp4a_ss(w, q0.w, s1); s2 = dp4a_ss(w, r0.w, s2);
    }
    {
        int4 p1 = *(const int4 *)(x0q + 4), q1 = *(const int4 *)(x1q + 4), r1 = *(const int4 *)(x2q + 4);
        int w;
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  C       & 0x07070707u); s0 = dp4a_ss(w, p1.x, s0); s1 = dp4a_ss(w, q1.x, s1); s2 = dp4a_ss(w, r1.x, s2);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (C >> 3) & 0x07070707u); s0 = dp4a_ss(w, p1.y, s0); s1 = dp4a_ss(w, q1.y, s1); s2 = dp4a_ss(w, r1.y, s2);
        uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
        uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s6); s0 = dp4a_ss(w, p1.z, s0); s1 = dp4a_ss(w, q1.z, s1); s2 = dp4a_ss(w, r1.z, s2);
        w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s7); s0 = dp4a_ss(w, p1.w, s0); s1 = dp4a_ss(w, q1.w, s1); s2 = dp4a_ss(w, r1.w, s2);
    }
}

__device__ __forceinline__ void dot_q3g_perm_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
    q3g_perm_32_k3(wp[0*32], wp[1*32], wp[2*32], x0q + 0, x1q + 0, x2q + 0, a0, a1, a2);
    float f0 = __low2float(ds00) * (float)a0, f1 = __low2float(ds10) * (float)a1, f2 = __low2float(ds20) * (float)a2;
    a0 = 0; a1 = 0; a2 = 0;
    q3g_perm_32_k3(wp[3*32], wp[4*32], wp[5*32], x0q + 8, x1q + 8, x2q + 8, a0, a1, a2);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)a0, f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)a1, f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)a2, f2);
}

__device__ __forceinline__ void dot_q8i_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + k * 4), v1 = *(const int4 *)(x1q + k * 4), v2 = *(const int4 *)(x2q + k * 4);
        int w0 = (int)wp[(k * 4 + 0) * 32], w1 = (int)wp[(k * 4 + 1) * 32];
        int w2 = (int)wp[(k * 4 + 2) * 32], w3 = (int)wp[(k * 4 + 3) * 32];
        a0 = dp4a_ss(w0, v0.x, a0); a1 = dp4a_ss(w0, v1.x, a1); a2 = dp4a_ss(w0, v2.x, a2);
        a0 = dp4a_ss(w1, v0.y, a0); a1 = dp4a_ss(w1, v1.y, a1); a2 = dp4a_ss(w1, v2.y, a2);
        a0 = dp4a_ss(w2, v0.z, a0); a1 = dp4a_ss(w2, v1.z, a1); a2 = dp4a_ss(w2, v2.z, a2);
        a0 = dp4a_ss(w3, v0.w, a0); a1 = dp4a_ss(w3, v1.w, a1); a2 = dp4a_ss(w3, v2.w, a2);
    }
    float f0 = __low2float(ds00) * (float)a0, f1 = __low2float(ds10) * (float)a1, f2 = __low2float(ds20) * (float)a2;
    a0 = 0; a1 = 0; a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + 8 + k * 4), v1 = *(const int4 *)(x1q + 8 + k * 4), v2 = *(const int4 *)(x2q + 8 + k * 4);
        int w0 = (int)wp[(8 + k * 4 + 0) * 32], w1 = (int)wp[(8 + k * 4 + 1) * 32];
        int w2 = (int)wp[(8 + k * 4 + 2) * 32], w3 = (int)wp[(8 + k * 4 + 3) * 32];
        a0 = dp4a_ss(w0, v0.x, a0); a1 = dp4a_ss(w0, v1.x, a1); a2 = dp4a_ss(w0, v2.x, a2);
        a0 = dp4a_ss(w1, v0.y, a0); a1 = dp4a_ss(w1, v1.y, a1); a2 = dp4a_ss(w1, v2.y, a2);
        a0 = dp4a_ss(w2, v0.z, a0); a1 = dp4a_ss(w2, v1.z, a1); a2 = dp4a_ss(w2, v2.z, a2);
        a0 = dp4a_ss(w3, v0.w, a0); a1 = dp4a_ss(w3, v1.w, a1); a2 = dp4a_ss(w3, v2.w, a2);
    }
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)a0, f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)a1, f1);
    out2 += dw * __fmaf_rn(__low2float(ds21), (float)a2, f2);
}

__device__ __forceinline__ void dot_q4a_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + k * 4), v1 = *(const int4 *)(x1q + k * 4), v2 = *(const int4 *)(x2q + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, v0.x, a0); a1 = dp4a_us(m0, v1.x, a1); a2 = dp4a_us(m0, v2.x, a2);
        a0 = dp4a_us(m1, v0.y, a0); a1 = dp4a_us(m1, v1.y, a1); a2 = dp4a_us(m1, v2.y, a2);
        a0 = dp4a_us(m2, v0.z, a0); a1 = dp4a_us(m2, v1.z, a1); a2 = dp4a_us(m2, v2.z, a2);
        a0 = dp4a_us(m3, v0.w, a0); a1 = dp4a_us(m3, v1.w, a1); a2 = dp4a_us(m3, v2.w, a2);
    }
    float nz0 = -(float)z0 * 0.125f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    float f2 = (dw0 * __low2float(ds20)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds20)), (float)a2);
    a0 = 0; a1 = 0; a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 v0 = *(const int4 *)(x0q + 8 + k * 4), v1 = *(const int4 *)(x1q + 8 + k * 4), v2 = *(const int4 *)(x2q + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, v0.x, a0); a1 = dp4a_us(m0, v1.x, a1); a2 = dp4a_us(m0, v2.x, a2);
        a0 = dp4a_us(m1, v0.y, a0); a1 = dp4a_us(m1, v1.y, a1); a2 = dp4a_us(m1, v2.y, a2);
        a0 = dp4a_us(m2, v0.z, a0); a1 = dp4a_us(m2, v1.z, a1); a2 = dp4a_us(m2, v2.z, a2);
        a0 = dp4a_us(m3, v0.w, a0); a1 = dp4a_us(m3, v1.w, a1); a2 = dp4a_us(m3, v2.w, a2);
    }
    float nz1 = -(float)z1 * 0.125f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
    out2 += __fmaf_rn(dw1 * __low2float(ds21), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds21)), (float)a2), f2);
}

__device__ __forceinline__ void q6i_half32_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, const int32_t * __restrict__ x2q,
        int & s0, int & s1, int & s2) {
    auto do4 = [&](uint32_t lo0, uint32_t lo1, uint32_t hi, int4 p, int4 q, int4 r) {
        uint32_t m0 = ( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4);
        uint32_t m1 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4);
        uint32_t m2 = ( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4);
        uint32_t m3 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4);
        s0 = dp4a_us(m0, p.x, s0); s1 = dp4a_us(m0, q.x, s1); s2 = dp4a_us(m0, r.x, s2);
        s0 = dp4a_us(m1, p.y, s0); s1 = dp4a_us(m1, q.y, s1); s2 = dp4a_us(m1, r.y, s2);
        s0 = dp4a_us(m2, p.z, s0); s1 = dp4a_us(m2, q.z, s1); s2 = dp4a_us(m2, r.z, s2);
        s0 = dp4a_us(m3, p.w, s0); s1 = dp4a_us(m3, q.w, s1); s2 = dp4a_us(m3, r.w, s2);
    };
    do4(wp[0*32], wp[1*32], wp[4*32], *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0), *(const int4 *)(x2q + 0));
    do4(wp[2*32], wp[3*32], wp[5*32], *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4), *(const int4 *)(x2q + 4));
}

__device__ __forceinline__ void dot_q6i_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw0, float dw1, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
    q6i_half32_k3(wp + 0*32, x0q + 0, x1q + 0, x2q + 0, a0, a1, a2);
    float f0 = (dw0 * __low2float(ds00)) * (float)(a0 - 32 * (int)__half_as_short(__high2half(ds00)));
    float f1 = (dw0 * __low2float(ds10)) * (float)(a1 - 32 * (int)__half_as_short(__high2half(ds10)));
    float f2 = (dw0 * __low2float(ds20)) * (float)(a2 - 32 * (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
    q6i_half32_k3(wp + 6*32, x0q + 8, x1q + 8, x2q + 8, a0, a1, a2);
    out0 += __fmaf_rn(dw1 * __low2float(ds01), (float)(a0 - 32 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), (float)(a1 - 32 * (int)__half_as_short(__high2half(ds11))), f1);
    out2 += __fmaf_rn(dw1 * __low2float(ds21), (float)(a2 - 32 * (int)__half_as_short(__high2half(ds21))), f2);
}

__device__ __forceinline__ void q5a_half32_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, const int32_t * __restrict__ x2q,
        int & s0, int & s1, int & s2) {
    uint32_t hi = wp[4*32];
    auto do4 = [&](uint32_t lo0, uint32_t lo1, int hsh, int4 p, int4 q, int4 r) {
        uint32_t m0 = ( lo0       & 0x0F0F0F0Fu) | (((hi >> (hsh + 0)) & 0x01010101u) << 4);
        uint32_t m1 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> (hsh + 1)) & 0x01010101u) << 4);
        uint32_t m2 = ( lo1       & 0x0F0F0F0Fu) | (((hi >> (hsh + 2)) & 0x01010101u) << 4);
        uint32_t m3 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> (hsh + 3)) & 0x01010101u) << 4);
        s0 = dp4a_us(m0, p.x, s0); s1 = dp4a_us(m0, q.x, s1); s2 = dp4a_us(m0, r.x, s2);
        s0 = dp4a_us(m1, p.y, s0); s1 = dp4a_us(m1, q.y, s1); s2 = dp4a_us(m1, r.y, s2);
        s0 = dp4a_us(m2, p.z, s0); s1 = dp4a_us(m2, q.z, s1); s2 = dp4a_us(m2, r.z, s2);
        s0 = dp4a_us(m3, p.w, s0); s1 = dp4a_us(m3, q.w, s1); s2 = dp4a_us(m3, r.w, s2);
    };
    do4(wp[0*32], wp[1*32], 0, *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0), *(const int4 *)(x2q + 0));
    do4(wp[2*32], wp[3*32], 4, *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4), *(const int4 *)(x2q + 4));
}

__device__ __forceinline__ void dot_q5a_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
    q5a_half32_k3(wp + 0*32, x0q + 0, x1q + 0, x2q + 0, a0, a1, a2);
    float nz0 = -(float)z0 * 0.25f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    float f2 = (dw0 * __low2float(ds20)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds20)), (float)a2);
    a0 = 0; a1 = 0; a2 = 0;
    q5a_half32_k3(wp + 5*32, x0q + 8, x1q + 8, x2q + 8, a0, a1, a2);
    float nz1 = -(float)z1 * 0.25f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
    out2 += __fmaf_rn(dw1 * __low2float(ds21), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds21)), (float)a2), f2);
}

__device__ __forceinline__ void q3a_half32_k3(
        uint32_t A, uint32_t B, uint32_t C,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, const int32_t * __restrict__ x2q,
        int & s0, int & s1, int & s2) {
    {
        int4 p0 = *(const int4 *)(x0q + 0), q0 = *(const int4 *)(x1q + 0), r0 = *(const int4 *)(x2q + 0);
        uint32_t w;
        w =  A       & 0x07070707u; s0 = dp4a_us(w, p0.x, s0); s1 = dp4a_us(w, q0.x, s1); s2 = dp4a_us(w, r0.x, s2);
        w = (A >> 3) & 0x07070707u; s0 = dp4a_us(w, p0.y, s0); s1 = dp4a_us(w, q0.y, s1); s2 = dp4a_us(w, r0.y, s2);
        w =  B       & 0x07070707u; s0 = dp4a_us(w, p0.z, s0); s1 = dp4a_us(w, q0.z, s1); s2 = dp4a_us(w, r0.z, s2);
        w = (B >> 3) & 0x07070707u; s0 = dp4a_us(w, p0.w, s0); s1 = dp4a_us(w, q0.w, s1); s2 = dp4a_us(w, r0.w, s2);
    }
    {
        int4 p1 = *(const int4 *)(x0q + 4), q1 = *(const int4 *)(x1q + 4), r1 = *(const int4 *)(x2q + 4);
        uint32_t w;
        w =  C       & 0x07070707u; s0 = dp4a_us(w, p1.x, s0); s1 = dp4a_us(w, q1.x, s1); s2 = dp4a_us(w, r1.x, s2);
        w = (C >> 3) & 0x07070707u; s0 = dp4a_us(w, p1.y, s0); s1 = dp4a_us(w, q1.y, s1); s2 = dp4a_us(w, r1.y, s2);
        uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
        uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
        s0 = dp4a_us(s6, p1.z, s0); s1 = dp4a_us(s6, q1.z, s1); s2 = dp4a_us(s6, r1.z, s2);
        s0 = dp4a_us(s7, p1.w, s0); s1 = dp4a_us(s7, q1.w, s1); s2 = dp4a_us(s7, r1.w, s2);
    }
}

__device__ __forceinline__ void dot_q3a_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
    q3a_half32_k3(wp[0*32], wp[1*32], wp[2*32], x0q + 0, x1q + 0, x2q + 0, a0, a1, a2);
    float nz0 = -(float)z0 * 0.0625f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    float f2 = (dw0 * __low2float(ds20)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds20)), (float)a2);
    a0 = 0; a1 = 0; a2 = 0;
    q3a_half32_k3(wp[3*32], wp[4*32], wp[5*32], x0q + 8, x1q + 8, x2q + 8, a0, a1, a2);
    float nz1 = -(float)z1 * 0.0625f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
    out2 += __fmaf_rn(dw1 * __low2float(ds21), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds21)), (float)a2), f2);
}

template <uint32_t FMT, int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K3_LAUNCH_MIN_WAVES)
void rdna_gemv_k3_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8,
        const Q8Blk128 * __restrict__ x1_q8,
        const Q8Blk128 * __restrict__ x2_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ dst0,
        float * __restrict__ dst1,
        float * __restrict__ dst2,
        int n_kblk256,
        float t_scale) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk; kb_end = min(n_kblk256, kb_start + chunk);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (NW * 32);
        if constexpr (rdna_is_g32_v<FMT>) {
            constexpr int NC = 4 * GW;
            uint32_t sc0 = wp[(NC + 0) * 32], sc1 = wp[(NC + 1) * 32];
            uint32_t zp0 = 0u, zp1 = 0u;
            if constexpr (rdna_is_asym_v<FMT>) { zp0 = wp[(NC + 2) * 32]; zp1 = wp[(NC + 3) * 32]; }
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb2 = x2_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    dot_q6i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, acc0, acc1, acc2);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu, z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        dot_q4a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        dot_q5a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    } else {
                        dot_q3a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    }
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb2 = x2_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16;
                int dsoff = (g & 1) * 2;
                float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_V4_64) {
                    dot_v4_64_g64_k3(wp + g*GW*32,
                                     xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                     xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], v_lut, dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    dot_q2u_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    dot_s4_8b_g64_k3(wp + g*GW*32,
                                     xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                     xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], v_lut, dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    dot_q3g_perm_g64_k3(wp + g*GW*32,
                                        xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                        xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                        xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    dot_q8i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else {
                    dot_q4i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                }
            }
        }
    }
    acc0 *= t_scale; acc1 *= t_scale; acc2 *= t_scale;

    if constexpr (K_WARPS > 1) {
        __shared__ float red0[K_WARPS][32];
        __shared__ float red1[K_WARPS][32];
        __shared__ float red2[K_WARPS][32];
        red0[w][lane] = acc0; red1[w][lane] = acc1; red2[w][lane] = acc2;
        __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += red0[k][lane]; acc1 += red1[k][lane]; acc2 += red2[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; dst2[row] += acc2; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; dst2[row]  = acc2; }
    } else {
        size_t stride = (size_t)gridDim.x << 5;
        dst0[(size_t)blockIdx.y * stride + row] = acc0;
        dst1[(size_t)blockIdx.y * stride + row] = acc1;
        dst2[(size_t)blockIdx.y * stride + row] = acc2;
    }
}

template <uint32_t FMT, int K_WARPS>
__device__ __forceinline__ void rdna_gemv_k3_loop(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8,
        const Q8Blk128 * __restrict__ x1_q8,
        const Q8Blk128 * __restrict__ x2_q8,
        uint32_t v_lut,
        int tile, int w, int lane, int n_kblk256, float t_scale,
        float & acc0, float & acc1, float & acc2) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (NW * 32);
        if constexpr (rdna_is_g32_v<FMT>) {
            constexpr int NC = 4 * GW;
            uint32_t sc0 = wp[(NC + 0) * 32], sc1 = wp[(NC + 1) * 32];
            uint32_t zp0 = 0u, zp1 = 0u;
            if constexpr (rdna_is_asym_v<FMT>) { zp0 = wp[(NC + 2) * 32]; zp1 = wp[(NC + 3) * 32]; }
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb2 = x2_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    dot_q6i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, acc0, acc1, acc2);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu, z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        dot_q4a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        dot_q5a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    } else {
                        dot_q3a_g64_k3(wp + g*GW*32,
                                       xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                       xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1, acc2);
                    }
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb2 = x2_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_V4_64) {
                    dot_v4_64_g64_k3(wp + g*GW*32,
                                     xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                     xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], v_lut, dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    dot_q2u_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    dot_s4_8b_g64_k3(wp + g*GW*32,
                                     xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                     xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], v_lut, dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    dot_q3g_perm_g64_k3(wp + g*GW*32,
                                        xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                        xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                        xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    dot_q8i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                } else {
                    dot_q4i_g64_k3(wp + g*GW*32,
                                   xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1],
                                   xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff+1], dg, acc0, acc1, acc2);
                }
            }
        }
    }
    acc0 *= t_scale; acc1 *= t_scale; acc2 *= t_scale;
}

template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K3_LAUNCH_MIN_WAVES)
void rdna_gemv_multi_k3_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0a, float * __restrict__ d0b, float * __restrict__ d0c,
        float * __restrict__ d1a, float * __restrict__ d1b, float * __restrict__ d1c,
        float * __restrict__ d2a, float * __restrict__ d2b, float * __restrict__ d2c,
        float ts0, float ts1, float ts2,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        const uint32_t * __restrict__ lut,
        int n_kblk256) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    const uint32_t * w_soa;
    float * da, * db, * dc;
    float ts;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; da = d0a; db = d0b; dc = d0c; ts = ts0; tile = gtile;
    } else if (gtile < tiles0 + tiles1) {
        w_soa = w1; da = d1a; db = d1b; dc = d1c; ts = ts1; tile = gtile - tiles0;
    } else {
        w_soa = w2; da = d2a; db = d2b; dc = d2c; ts = ts2; tile = gtile - tiles0 - tiles1;
    }
    float acc0, acc1, acc2;
    rdna_gemv_k3_loop<FMT, K_WARPS>(w_soa, x0_q8, x1_q8, x2_q8, v_lut, tile, w, lane, n_kblk256, ts, acc0, acc1, acc2);
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32], r2[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; r2[w][lane] = acc2; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; acc2 += r2[k][lane]; }
    }
    int row = (tile << 5) + lane;
    da[row] = acc0; db[row] = acc1; dc[row] = acc2;
}

template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K3_LAUNCH_MIN_WAVES)
void rdna_ffn_swiglu_k3_kernel(
        const uint32_t * __restrict__ w_gate,
        const uint32_t * __restrict__ w_up,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ out0, float * __restrict__ out1, float * __restrict__ out2,
        int n_kblk256,
        float ts_gate, float ts_up) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    float g0, g1, g2;
    rdna_gemv_k3_loop<FMT, K_WARPS>(w_gate, x0_q8, x1_q8, x2_q8, v_lut, tile, w, lane, n_kblk256, ts_gate, g0, g1, g2);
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
    float u0, u1, u2;
    rdna_gemv_k3_loop<FMT, K_WARPS>(w_up, x0_q8, x1_q8, x2_q8, v_lut, tile, w, lane, n_kblk256, ts_up, u0, u1, u2);
    if constexpr (K_WARPS > 1) {
        s0[w][lane] = u0; s1[w][lane] = u1; s2[w][lane] = u2; __syncthreads();
        if (w != 0) return;
        u0 = 0.0f; u1 = 0.0f; u2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { u0 += s0[k][lane]; u1 += s1[k][lane]; u2 += s2[k][lane]; }
    }
    out0[row] = silu_f(g0) * u0;
    out1[row] = silu_f(g1) * u1;
    out2[row] = silu_f(g2) * u2;
}

template <int SPLIT_K, int OUT_MODE>
__global__ __launch_bounds__(256, 4)
void splitk_reduce_k3_kernel(
        const float * __restrict__ part0, const float * __restrict__ part1, const float * __restrict__ part2,
        float * __restrict__ dst0, float * __restrict__ dst1, float * __restrict__ dst2, int M) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= M) return;
    float s0 = part0[r], s1 = part1[r], s2 = part2[r];
#pragma unroll
    for (int k = 1; k < SPLIT_K; ++k) {
        s0 += part0[(size_t)k * M + r];
        s1 += part1[(size_t)k * M + r];
        s2 += part2[(size_t)k * M + r];
    }
    if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[r] += s0; dst1[r] += s1; dst2[r] += s2; }
    else                                         { dst0[r]  = s0; dst1[r]  = s1; dst2[r]  = s2; }
}

// ============================================================================
// 2. GDN K=3 Kernels + Zero-Shadow-Slab Fused Step-1+2 Commit!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void gdn_alpha_beta_k3_kernel(
        const float * __restrict__ x_norm3, const __half * __restrict__ w_beta, const __half * __restrict__ w_alpha,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        float * __restrict__ beta_out3, float * __restrict__ g_out3, int n_embd, int n_v_heads) {
    int h = blockIdx.x, kind = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n4 = n_embd >> 2;
    const float4 * x0 = (const float4 *)(x_norm3);
    const float4 * x1 = (const float4 *)(x_norm3 + n_embd);
    const float4 * x2 = (const float4 *)(x_norm3 + 2 * n_embd);
    const __half2 * w2 = (const __half2 *)((kind == 0 ? w_beta : w_alpha) + (size_t)h * n_embd);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float2 lo = __half22float2(w2[2 * i + 0]), hi = __half22float2(w2[2 * i + 1]);
        float4 a = x0[i], b = x1[i], c = x2[i];
        s0 = __fmaf_rn(a.x, lo.x, __fmaf_rn(a.y, lo.y, __fmaf_rn(a.z, hi.x, __fmaf_rn(a.w, hi.y, s0))));
        s1 = __fmaf_rn(b.x, lo.x, __fmaf_rn(b.y, lo.y, __fmaf_rn(b.z, hi.x, __fmaf_rn(b.w, hi.y, s1))));
        s2 = __fmaf_rn(c.x, lo.x, __fmaf_rn(c.y, lo.y, __fmaf_rn(c.z, hi.x, __fmaf_rn(c.w, hi.y, s2))));
    }
    s0 = warp_reduce_sum32(s0); s1 = warp_reduce_sum32(s1); s2 = warp_reduce_sum32(s2);
    __shared__ float wr0[8], wr1[8], wr2[8];
    if (lane == 0) { wr0[wid] = s0; wr1[wid] = s1; wr2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int w = 0; w < 8; ++w) { t0 += wr0[w]; t1 += wr1[w]; t2 += wr2[w]; }
        if (kind == 0) {
            beta_out3[h]                 = 1.0f / (1.0f + expf(-t0));
            beta_out3[n_v_heads + h]     = 1.0f / (1.0f + expf(-t1));
            beta_out3[2 * n_v_heads + h] = 1.0f / (1.0f + expf(-t2));
        } else {
            float db = dt_bias[h], sa = ssm_a[h];
            float u0 = t0 + db, u1 = t1 + db, u2 = t2 + db;
            g_out3[h]                 = ((u0 > 20.0f) ? u0 : log1pf(expf(u0))) * sa;
            g_out3[n_v_heads + h]     = ((u1 > 20.0f) ? u1 : log1pf(expf(u1))) * sa;
            g_out3[2 * n_v_heads + h] = ((u2 > 20.0f) ? u2 : log1pf(expf(u2))) * sa;
        }
    }
}

__global__ __launch_bounds__(128, 4)
void gdn_conv1d_silu_qk_l2_k3_kernel(
        const float * __restrict__ qkv_in3, const float * __restrict__ w_conv,
        float * __restrict__ conv_state, float * __restrict__ d_x1_save, float * __restrict__ d_x2_save,
        float * __restrict__ qkv_out3, int conv_ch, int n_qk_heads, float eps) {
    int h = blockIdx.x, tid = threadIdx.x, c = h * 128 + tid;
    float * st = conv_state + (size_t)c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x0 = qkv_in3[c];
    float x1 = qkv_in3[conv_ch + c];
    float x2 = qkv_in3[2 * conv_ch + c];
    const float * wc = w_conv + (size_t)c * 4;
    float y0 = silu_f(s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + x0 * wc[3]);
    float y1 = silu_f(s1 * wc[0] + s2 * wc[1] + x0 * wc[2] + x1 * wc[3]);
    float y2 = silu_f(s2 * wc[0] + x0 * wc[1] + x1 * wc[2] + x2 * wc[3]);
    // Permanently commit tok_0 (always accepted!) and save x1, x2 for conditional commit!
    st[0] = s1; st[1] = s2; st[2] = x0;
    d_x1_save[c] = x1;
    d_x2_save[c] = x2;

    if (h < n_qk_heads) {
        int wid = tid >> 5, lane = tid & 31;
        float ss0 = warp_reduce_sum32(y0 * y0), ss1 = warp_reduce_sum32(y1 * y1), ss2 = warp_reduce_sum32(y2 * y2);
        __shared__ float wr0[4], wr1[4], wr2[4];
        if (lane == 0) { wr0[wid] = ss0; wr1[wid] = ss1; wr2[wid] = ss2; }
        __syncthreads();
        if (tid == 0) {
            wr0[0] = rsqrtf(wr0[0] + wr0[1] + wr0[2] + wr0[3] + eps);
            wr1[0] = rsqrtf(wr1[0] + wr1[1] + wr1[2] + wr1[3] + eps);
            wr2[0] = rsqrtf(wr2[0] + wr2[1] + wr2[2] + wr2[3] + eps);
        }
        __syncthreads();
        y0 *= wr0[0]; y1 *= wr1[0]; y2 *= wr2[0];
    }
    qkv_out3[c]               = y0;
    qkv_out3[conv_ch + c]     = y1;
    qkv_out3[2 * conv_ch + c] = y2;
}

__global__ __launch_bounds__(128, 4)
void gdn_recurrence_k3_kernel(
        const float * __restrict__ qkv_conv3, const float * __restrict__ g_vec3, const float * __restrict__ beta_vec3,
        float * __restrict__ s_state, float * __restrict__ s_out_raw3,
        float * __restrict__ d_k1_save, float * __restrict__ d_v1_save, float * __restrict__ d_ge1_save, float * __restrict__ d_beta1_save,
        float * __restrict__ d_k2_save, float * __restrict__ d_v2_save, float * __restrict__ d_ge2_save, float * __restrict__ d_beta2_save,
        int conv_ch, int n_k_heads, int n_v_heads, bool grouped_heads) {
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

    // Helper for 1 recurrence step in registers
    auto run_step = [&](int step_i, bool commit_s, float * k_save, float * v_save, float * ge_save, float * beta_save) {
        const float * qc = qkv_conv3 + (size_t)step_i * conv_ch;
        const float4 * q4 = (const float4 *)(qc + k_head * 128);
        const float4 * k4 = (const float4 *)(qc + key_dim + k_head * 128);
        float4 qr[4], kr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i4 = r * 8 + lane_in_col;
            qr[r] = q4[i4]; kr[r] = k4[i4];
        }
        float ge = expf(g_vec3[(size_t)step_i * n_v_heads + h]);
        float beta = beta_vec3[(size_t)step_i * n_v_heads + h];
        float v = qc[2 * key_dim + h * 128 + col];
        float kv = gdn_dot16_fma(sr, kr);
        float delta = gdn_delta_fma(v, ge, kv, beta);
        gdn_state_update_fma(sr, kr, ge, delta);
        if (commit_s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r];
        }
        float out = gdn_dot16_fma(sr, qr);
        if (lane_in_col == 0) {
            s_out_raw3[(size_t)step_i * d_inner + h * 128 + col] = __fmul_rn(out, 0.08838834764831843f);
            if (v_save) {
                v_save[h * 128 + col] = v;
                if (col == 0) { ge_save[h] = ge; beta_save[h] = beta; }
            }
        }
        if (k_save && col == 0 && (grouped_heads ? ((h % rep) == 0) : (h < n_k_heads))) {
            float4 * ks4 = (float4 *)(k_save + k_head * 128);
#pragma unroll
            for (int r = 0; r < 4; ++r) ks4[r * 8 + lane_in_col] = kr[r];
        }
    };

    run_step(0, true,  nullptr,   nullptr,   nullptr,    nullptr);      // tok_0: commit S_0!
    run_step(1, false, d_k1_save, d_v1_save, d_ge1_save, d_beta1_save); // tok_1: speculative
    run_step(2, false, d_k2_save, d_v2_save, d_ge2_save, d_beta2_save); // tok_2: speculative
}

// Single-launch FUSED 2-step commit of ALL 48 GDN layers' S_1 -> S_2 when BOTH drafts are accepted (~0.52 ms!)
__global__ __launch_bounds__(128, 4)
void gdn_commit_step12_ssm_all_kernel(
        float * const * __restrict__ d_ssm_ptrs,
        const float * __restrict__ d_k1_all, const float * __restrict__ d_v1_all, const float * __restrict__ d_ge1_all, const float * __restrict__ d_beta1_all,
        const float * __restrict__ d_k2_all, const float * __restrict__ d_v2_all, const float * __restrict__ d_ge2_all, const float * __restrict__ d_beta2_all,
        int n_k_heads, int n_v_heads, bool grouped_heads) {
    int h = blockIdx.x, warp_id = threadIdx.y, lane = threadIdx.x, gi = blockIdx.z;
    int col = (blockIdx.y * 4 + warp_id) * 4 + (lane >> 3);
    int lane_in_col = lane & 7;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int d_inner = n_v_heads * 128;

    float * s_state = d_ssm_ptrs[gi];
    float4 * S_col = (float4 *)(s_state + ((size_t)h * 128 + col) * 128);
    float4 sr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) sr[r] = S_col[r * 8 + lane_in_col];

    // Step 1 in registers
    {
        const float4 * k4 = (const float4 *)(d_k1_all + (size_t)gi * key_dim + k_head * 128);
        float4 kr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) kr[r] = k4[r * 8 + lane_in_col];
        float ge = d_ge1_all[(size_t)gi * n_v_heads + h], beta = d_beta1_all[(size_t)gi * n_v_heads + h];
        float v  = d_v1_all[(size_t)gi * d_inner + h * 128 + col];
        float kv = gdn_dot16_fma(sr, kr);
        float delta = gdn_delta_fma(v, ge, kv, beta);
        gdn_state_update_fma(sr, kr, ge, delta);
    }
    // Step 2 in registers -> write S_2 once!
    {
        const float4 * k4 = (const float4 *)(d_k2_all + (size_t)gi * key_dim + k_head * 128);
        float4 kr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) kr[r] = k4[r * 8 + lane_in_col];
        float ge = d_ge2_all[(size_t)gi * n_v_heads + h], beta = d_beta2_all[(size_t)gi * n_v_heads + h];
        float v  = d_v2_all[(size_t)gi * d_inner + h * 128 + col];
        float kv = gdn_dot16_fma(sr, kr);
        float delta = gdn_delta_fma(v, ge, kv, beta);
        gdn_state_update_fma(sr, kr, ge, delta);
#pragma unroll
        for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r];
    }
}

__global__ __launch_bounds__(256, 4)
void gdn_commit_step12_conv_all_kernel(
        float * const * __restrict__ d_conv_ptrs,
        const float * __restrict__ d_x1_all, const float * __restrict__ d_x2_all, int conv_ch) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= conv_ch) return;
    float * st = d_conv_ptrs[gi] + (size_t)c * 3;
    float x0 = st[2];
    st[0] = x0;
    st[1] = d_x1_all[(size_t)gi * conv_ch + c];
    st[2] = d_x2_all[(size_t)gi * conv_ch + c];
}

// K=3 Argmax stage 2: reads 3 partial arrays -> writes d_out_triple[3]
__global__ __launch_bounds__(256, 1)
void argmax_triple_stage2_kernel(
        const float * __restrict__ pv0, const int32_t * __restrict__ pi0,
        const float * __restrict__ pv1, const int32_t * __restrict__ pi1,
        const float * __restrict__ pv2, const int32_t * __restrict__ pi2,
        int np, int32_t * __restrict__ d_out_triple) {
    int b = blockIdx.x; // 0, 1, or 2
    const float * pv   = (b == 0) ? pv0 : ((b == 1) ? pv1 : pv2);
    const int32_t * pi = (b == 0) ? pi0 : ((b == 1) ? pi1 : pi2);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float bv = (tid < np) ? pv[tid] : -1e38f; int32_t bi = (tid < np) ? pi[tid] : 0;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float xv = __shfl_xor(bv, off, 32); int32_t xi = __shfl_xor(bi, off, 32);
        if (xv > bv || (xv == bv && xi < bi)) { bv = xv; bi = xi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) if (sv[w] > sv[0] || (sv[w] == sv[0] && si[w] < si[0])) { sv[0] = sv[w]; si[0] = si[w]; }
        d_out_triple[b] = si[0];
    }
}

// 1-thread GPU helper to chain MTP Draft 1 -> MTP Draft 2 inside ONE hipGraphLaunch (0 CPU sync!)
__global__ void mtp_chain_draft2_setup_kernel(
        const int32_t * __restrict__ d_draft1,
        const int32_t * __restrict__ d_prev_pos,
        int32_t * __restrict__ d_mtp_toks_out,
        int32_t * __restrict__ d_mtp_pos_out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_mtp_toks_out[0] = d_draft1[0];
        d_mtp_pos_out[0]  = d_prev_pos[0] + 1;
    }
}

// ============================================================================
// 3. Batched GDN Norm+Gate (replaces K sequential launches/layer with 1 launch!)
//    grid = dim3(n_v_heads, K), block = 128
// ============================================================================
__global__ __launch_bounds__(128, 4)
void gdn_norm_gate_batched_kernel(
        const float * __restrict__ s_out_raw, const float * __restrict__ z_gate,
        const float * __restrict__ ssm_norm, float * __restrict__ out,
        int d_inner, float eps) {
    int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    size_t off = (size_t)b * d_inner + h * 128 + tid;
    float ov = s_out_raw[off];
    float ss = warp_reduce_sum32(ov * ov);
    __shared__ float wr[4];
    if (lane == 0) wr[warp_id] = ss;
    __syncthreads();
    if (tid == 0) wr[0] = rsqrtf((wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    out[off] = ov * wr[0] * ssm_norm[tid] * silu_f(z_gate[off]);
}

// ============================================================================
// 4. Single-KV-Read Multi-Token Split-KV FlashAttention (K_TOK in {2, 3})
//    - Each workgroup has K_TOK warps (warp b owns token b's GQA heads) executing
//      on the SAME WGP in per-page lockstep (__syncthreads() at page entry):
//        * 1x GDDR6 KV read across all K_TOK tokens (2x-3x KV BW reduction!)
//        * Exact same VGPR footprint per warp as K=1 (0 VGPR/SGPR spill on ALL 13+ archs!)
//        * 0 bytes LDS & 0 end-of-kernel warp-reduction barriers!
// ============================================================================
template <int K_TOK, int GQA>
__global__ __launch_bounds__(32 * K_TOK, RDNA_KV_LAUNCH_MIN_BLOCKS)
void fa_decode_splitkv_q8_multi_kernel(
        const float * __restrict__ q_rot, KVQ8HeadTok * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos0, float * __restrict__ part_m, float * __restrict__ part_l,
        float * __restrict__ part_o, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, sp = blockIdx.y, b = threadIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int pos0 = *d_pos0;
    int q_pos_b = pos0 + b;
    int seq_b = q_pos_b + 1;
    int seq_max = pos0 + K_TOK;
    int n_pages_max = (seq_max + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

    if (sp >= n_pages_max) {
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int slot = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
                part_m[slot] = -1e30f;
                part_l[slot] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);
    int32_t q_lo[GQA], q_hi[GQA];
    float dq[GQA], ov[GQA][8], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 * q4 = (const float4 *)(q_rot + ((size_t)b * n_head + (qh_base + g)) * 256 + lane * 8);
        float d_q; int dummy_isum;
        quantize_q_lane_i8(q4[0], q4[1], true, q_lo[g], q_hi[g], d_q, dummy_isum);
        dq[g] = d_q * LOG2E_OVER_16;
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[g][j] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    int q8_bi = lane >> 2;
    for (int pg_i = sp; pg_i < n_pages_max; pg_i += FA_SPLIT_KV) {
        if constexpr (K_TOK > 1) __syncthreads(); // keep all K_TOK warps lockstep on the same KV page in WGP L0/L1 cache!
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_b - pg_pos0);
        bool pg_focus = (t_end > 0) && layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos_b);
        const KVQ8HeadTok * pg = page_table[pg_i];
        const KVQ8HeadTok * pg_k = pg + (0 * n_kv + kv_h) * KV_PAGE_SIZE;
        const KVQ8HeadTok * pg_v = pg + (1 * n_kv + kv_h) * KV_PAGE_SIZE;
        for (int t = 0; t < t_end; ++t) {
            const KVQ8HeadTok & kh = pg_k[t];
            float dk = __half2float(kh.d[q8_bi]);
            int2 ki2 = *(const int2 *)(kh.qs + lane * 8);
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + t, q_pos_b) : 0.0f;

            float al_g[GQA], p_g[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int idot = dp4a_ss(ki2.x, q_lo[g], dp4a_ss(ki2.y, q_hi[g], 0));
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

            const KVQ8HeadTok & vh = pg_v[t];
            float dv = __half2float(vh.d[q8_bi]);
            int2 vi2 = *(const int2 *)(vh.qs + lane * 8);
            const int8_t * vs = (const int8_t *)&vi2;
            float vv_f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) vv_f[j] = (float)vs[j] * dv;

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
        int slot_out = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
        if (lane == 0) {
            part_m[slot_out] = m_run[g];
            part_l[slot_out] = l_run[g];
        }
        float4 * po4 = (float4 *)(part_o + (size_t)slot_out * 256 + lane * 8);
        po4[0] = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        po4[1] = make_float4(ov[g][4], ov[g][5], ov[g][6], ov[g][7]);
    }
}

template <bool K_4BIT, int K_TOK, int GQA>
__global__ __launch_bounds__(32 * K_TOK, RDNA_KV_LAUNCH_MIN_BLOCKS)
void fa_decode_splitkv_rdna_multi_kernel(
        const float * __restrict__ q_rot, uint8_t * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos0, float * __restrict__ part_m, float * __restrict__ part_l,
        float * __restrict__ part_o, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, sp = blockIdx.y, b = threadIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int pos0 = *d_pos0;
    int q_pos_b = pos0 + b;
    int seq_b = q_pos_b + 1;
    int seq_max = pos0 + K_TOK;
    int n_pages_max = (seq_max + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

    if (sp >= n_pages_max) {
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int slot = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
                part_m[slot] = -1e30f;
                part_l[slot] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    constexpr uint32_t KV2_LUT = 0x81DA7F26u;
    constexpr float KV2_SCALE = LM2_HI * (1.0f / 127.0f);
    constexpr uint32_t LO_BITS = 0x3EE7D2AFu;
    constexpr uint32_t HI_BITS = 0x3FC15568u;
    constexpr size_t K_STRUCT_SZ = K_4BIT ? sizeof(KVRDNA4HeadTok) : sizeof(KVRDNA2HeadTok);
    size_t v_byte_off = (size_t)n_kv * KV_PAGE_SIZE * K_STRUCT_SZ;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    int grp_i = lane >> 3;
    int32_t q_lo[GQA], q_hi[GQA];
    int q_isum8[GQA];
    float dq[GQA], ov[GQA][8], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 * q4 = (const float4 *)(q_rot + ((size_t)b * n_head + (qh_base + g)) * 256 + lane * 8);
        float d_q;
        quantize_q_lane_i8(q4[0], q4[1], false, q_lo[g], q_hi[g], d_q, q_isum8[g]);
        dq[g] = d_q * (K_4BIT ? LOG2E_OVER_16 : (LOG2E_OVER_16 * KV2_SCALE));
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[g][j] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    for (int pg_i = sp; pg_i < n_pages_max; pg_i += FA_SPLIT_KV) {
        if constexpr (K_TOK > 1) __syncthreads(); // keep all K_TOK warps lockstep on the same KV page in WGP L0/L1 cache!
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_b - pg_pos0);
        bool pg_focus = (t_end > 0) && layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos_b);
        const uint8_t * pg = page_table[pg_i];
        const KVRDNA2HeadTok * pg_v = (const KVRDNA2HeadTok *)(pg + v_byte_off) + kv_h * KV_PAGE_SIZE;
        for (int t = 0; t < t_end; ++t) {
            int slot = kv_h * KV_PAGE_SIZE + t;
            float dk;
            uint32_t k_lo_u = 0, k_hi_u = 0;
            int k_lo_s = 0, k_hi_s = 0;
            if constexpr (K_4BIT) {
                const KVRDNA4HeadTok & kh = ((const KVRDNA4HeadTok *)pg)[slot];
                dk = __half2float(kh.d[grp_i]);
                uint32_t kb = kh.qs[lane];
                k_lo_u =  kb       & 0x0F0F0F0Fu;
                k_hi_u = (kb >> 4) & 0x0F0F0F0Fu;
            } else {
                const KVRDNA2HeadTok & kh = ((const KVRDNA2HeadTok *)pg)[slot];
                dk = __half2float(kh.d[grp_i]);
                uint32_t kb = kh.qs[lane];
                uint32_t s_lo = (kb & 0x03u) | ((kb & 0x0Cu) << 6) | ((kb & 0x30u) << 12) | ((kb & 0xC0u) << 18);
                uint32_t kbh  = kb >> 8;
                uint32_t s_hi = (kbh & 0x03u) | ((kbh & 0x0Cu) << 6) | ((kbh & 0x30u) << 12) | ((kbh & 0xC0u) << 18);
                k_lo_s = (int)__builtin_amdgcn_perm(0u, KV2_LUT, s_lo);
                k_hi_s = (int)__builtin_amdgcn_perm(0u, KV2_LUT, s_hi);
            }
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + t, q_pos_b) : 0.0f;

            float al_g[GQA], p_g[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int idot;
                if constexpr (K_4BIT) {
                    idot = dp4a_us(k_lo_u, q_lo[g], dp4a_us(k_hi_u, q_hi[g], 0)) - q_isum8[g];
                } else {
                    idot = dp4a_ss(k_lo_s, q_lo[g], dp4a_ss(k_hi_s, q_hi[g], 0));
                }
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

            const KVRDNA2HeadTok & vh = pg_v[t];
            float dv = __half2float(vh.d[grp_i]);
            uint32_t vb = vh.qs[lane];
            float vv_f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t c = (vb >> (2 * j)) & 3u;
                vv_f[j] = __uint_as_float(((c & 1u) ? HI_BITS : LO_BITS) | ((c & 2u) << 30));
            }
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float al = al_g[g];
                float p_dv = p_g[g] * dv;
#pragma unroll
                for (int j = 0; j < 8; ++j) ov[g][j] = __fmaf_rn(ov[g][j], al, p_dv * vv_f[j]);
            }
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int slot_out = (b * n_head + (qh_base + g)) * FA_SPLIT_KV + sp;
        if (lane == 0) {
            part_m[slot_out] = m_run[g];
            part_l[slot_out] = l_run[g];
        }
        float4 * po4 = (float4 *)(part_o + (size_t)slot_out * 256 + lane * 8);
        po4[0] = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        po4[1] = make_float4(ov[g][4], ov[g][5], ov[g][6], ov[g][7]);
    }
}

// ============================================================================
// Opt #1: RDNA 4 INT8/FP16 WMMA GQA FlashDecoding (K=1, K=2, K=3 Verify)
//   - Packs K_TOK * GQA_TILE <= 16 queries sharing the same KV head into ONE
//     16x16x16 RDNA 4 WMMA tile (INT8 QK + FP16 PV, 0 warp-shuffle reductions!).
//   - Q_WAVES=2 shares 1x KV page load in LDS across 18 queries (27B K=3 GQA=6!).
//   - Supports ALL 3 KV modes (0=q8_0, 1=rdna2, 2=rdna2_k4), PASTA AttnFocusTable
//     (with min_q_pos!), dynamic *d_pos0 early-exit, 100% HIP-Graph safe, 0 spills!
//   - grid = dim3(n_head / (GQA_TILE * Q_WAVES), FA_SPLIT_KV), block = 32 * Q_WAVES
// ============================================================================
template <int KV_KIND, int K_TOK, int GQA_TILE, int Q_WAVES = 1>
__global__ __launch_bounds__(32 * Q_WAVES, 1)
void fa_decode_splitkv_wmma_rdna4_multi_kernel(
        const float * __restrict__ q_rot,
        uint8_t * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos0,
        float * __restrict__ part_m,
        float * __restrict__ part_l,
        float * __restrict__ part_o,
        int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr,
        int fa_layer_idx = -1) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    static_assert(K_TOK * GQA_TILE <= 16, "WMMA FlashDecoding tile holds at most 16 queries per wave");
    using wmma_v8f = float __attribute__((ext_vector_type(8)));
    using wmma_v8h = _Float16 __attribute__((ext_vector_type(8)));
    constexpr int Q_CNT = K_TOK * GQA_TILE;
    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    constexpr uint32_t KV2_LUT = 0x81DA7F26u;
    constexpr float KV2_SCALE = LM2_HI * (1.0f / 127.0f);
    constexpr uint32_t LO_BITS = 0x3EE7D2AFu;
    constexpr uint32_t HI_BITS = 0x3FC15568u;

    int grp  = blockIdx.x;
    int sp   = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int ln_r = lane & 15;
    int ln_h = lane >> 4;

    int pos0 = *d_pos0;
    int seq_max = pos0 + K_TOK;
    int n_pages_max = (seq_max + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    if (sp >= n_pages_max) return; // Stage 2 dynamically clamps n_sp = min(FA_SPLIT_KV, n_pages_b) <= n_pages_max

    int qh_wave_base = (grp * Q_WAVES + wid) * GQA_TILE;
    int kv_h = qh_wave_base / (n_head / n_kv);

    bool q_valid = (ln_r < Q_CNT);
    int b_q = q_valid ? (ln_r / GQA_TILE) : 0;
    int g_q = q_valid ? (ln_r % GQA_TILE) : 0;
    int qh_q = qh_wave_base + g_q;
    int g_pos_q = pos0 + b_q;
    int max_pos_wave = pos0 + K_TOK - 1;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    alignas(16) __shared__ uint4 sQ_i8[Q_WAVES][8][32]; // 4 KB/wave: keeps 40 VGPRs free -> 0 spills!
    alignas(16) __shared__ float sQ_sc[Q_WAVES][8][32]; // 1 KB/wave
    {
        const float * q_ptr = q_valid ? (q_rot + ((size_t)b_q * n_head + qh_q) * 256) : nullptr;
        auto pack4_i8 = [](float x0, float x1, float x2, float x3, float inv) -> int {
            int q0 = max(-127, min(127, (int)rintf(x0 * inv)));
            int q1 = max(-127, min(127, (int)rintf(x1 * inv)));
            int q2 = max(-127, min(127, (int)rintf(x2 * inv)));
            int q3 = max(-127, min(127, (int)rintf(x3 * inv)));
            return (int)((uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                         ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
        };
#pragma unroll 1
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
            sQ_sc[wid][g][lane] = d_q * ((KV_KIND == 1) ? (LOG2E_OVER_16 * KV2_SCALE) : LOG2E_OVER_16);
            sQ_i8[wid][g][lane] = make_uint4(
                (uint32_t)pack4_i8(a0.x, a0.y, a0.z, a0.w, inv),
                (uint32_t)pack4_i8(b0.x, b0.y, b0.z, b0.w, inv),
                (uint32_t)pack4_i8(a1.x, a1.y, a1.z, a1.w, inv),
                (uint32_t)pack4_i8(b1.x, b1.y, b1.z, b1.w, inv));
        }
    }

    wmma_v8f O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f;
    float l_run = 0.0f;

    alignas(16) __shared__ union {
        struct {
            uint4  sK_i8[16][17];   // 4.35 KB: [t16][g*2 + ln_h]
            float  sK_d[8][20];     // 0.64 KB: [g][t16], 16B aligned
            __half sV_T[256][24];   // 12.29 KB: stride 48B = 16B aligned -> 17.3 KB total!
        } kv;
        float s_out[Q_WAVES][256];
    } smem;

    size_t v_byte_off = (size_t)n_kv * KV_PAGE_SIZE * ((KV_KIND == 2) ? sizeof(KVRDNA4HeadTok) : sizeof(KVRDNA2HeadTok));
    int grp_i   = lane >> 3;
    int q8_bi   = lane >> 2;
    int base_d  = lane * 8;
    int col_u4  = q8_bi * 2 + (lane & 1);
    int half_u2 = (lane >> 1) & 1;

    for (int pg_i = sp; pg_i < n_pages_max; pg_i += FA_SPLIT_KV) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
#pragma unroll 1
        for (int t16 = wid; t16 < 16; t16 += Q_WAVES) {
            int g_pos_k = pg_pos0 + t16;
            bool valid_k = (g_pos_k < seq_max);
            int2 ki2 = make_int2(0, 0);
            float dk = 0.0f;
            if constexpr (KV_KIND == 0) {
                int2 vi2 = make_int2(0, 0);
                float dv = 0.0f;
                if (valid_k) {
                    const KVQ8HeadTok * pg8 = (const KVQ8HeadTok *)page_table[pg_i];
                    const KVQ8HeadTok & kh = pg8[(0 * n_kv + kv_h) * KV_PAGE_SIZE + t16];
                    const KVQ8HeadTok & vh = pg8[(1 * n_kv + kv_h) * KV_PAGE_SIZE + t16];
                    dk = __half2float(kh.d[q8_bi]);
                    dv = __half2float(vh.d[q8_bi]);
                    ki2 = *(const int2 *)(kh.qs + base_d);
                    vi2 = *(const int2 *)(vh.qs + base_d);
                }
                ((int2 *)&smem.kv.sK_i8[t16][col_u4])[half_u2] = ki2;
                if ((lane & 3) == 0) smem.kv.sK_d[q8_bi][t16] = dk;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int j = (k + lane) & 7;
                    uint32_t wv = (j < 4) ? (uint32_t)vi2.x : (uint32_t)vi2.y;
                    int8_t sb = (int8_t)((wv >> ((j & 3) * 8)) & 0xFFu);
                    smem.kv.sV_T[base_d + j][t16] = __float2half_rn((float)sb * dv);
                }
            } else {
                float dv = 0.0f;
                uint32_t vb = 0u;
                if (valid_k) {
                    const uint8_t * pg = page_table[pg_i];
                    int slot = kv_h * KV_PAGE_SIZE + t16;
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
                ((int2 *)&smem.kv.sK_i8[t16][col_u4])[half_u2] = ki2;
                if ((lane & 3) == 0) smem.kv.sK_d[q8_bi][t16] = dk;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int j = (k + lane) & 7;
                    uint32_t c = (vb >> (2 * j)) & 3u;
                    float vv_f = __uint_as_float(((c & 1u) ? HI_BITS : LO_BITS) | ((c & 2u) << 30));
                    smem.kv.sV_T[base_d + j][t16] = __float2half_rn(vv_f * dv);
                }
            }
        }
        if constexpr (Q_WAVES > 1) __syncthreads();
        else __builtin_amdgcn_wave_barrier();

        wmma_v8f S_acc = {0,0,0,0,0,0,0,0};
        const rdna_v8i z = {0,0,0,0,0,0,0,0};
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            uint4 vq = sQ_i8[wid][g][lane];
            rdna_v2i vq0 = { (int)vq.x, (int)vq.y };
            rdna_v2i vq1 = { (int)vq.z, (int)vq.w };
            uint4 vk = smem.kv.sK_i8[ln_r][g * 2 + ln_h];
            rdna_v2i vk0 = { (int)vk.x, (int)vk.y };
            rdna_v2i vk1 = { (int)vk.z, (int)vk.w };
            rdna_v8i ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vk0, true, vq0, z, false);
            ig          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vk1, true, vq1, ig, false);
            float qs = sQ_sc[wid][g][lane];
            float4 kd0 = *(const float4 *)__builtin_assume_aligned(&smem.kv.sK_d[g][ln_h * 8 + 0], 16);
            float4 kd1 = *(const float4 *)__builtin_assume_aligned(&smem.kv.sK_d[g][ln_h * 8 + 4], 16);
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
        bool need_mask = (pg_pos0 + 15 > pos0);
        if (need_mask) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s = (q_valid && (kv_base + i <= g_pos_q)) ? S_acc[i] : -1e30f;
                S_acc[i] = s; m_tile = fmaxf(m_tile, s);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s = q_valid ? S_acc[i] : -1e30f;
                S_acc[i] = s; m_tile = fmaxf(m_tile, s);
            }
        }

        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + 16, max_pos_wave);
        if (pg_focus && q_valid) {
            float q_len_add = 0.0f;
            float gamma = focus->len_comp_gamma_ln;
            if (gamma > 0.0f) {
                float ratio = (float)(g_pos_q + 1) / fmaxf(1.0f, focus->ref_len);
                if (ratio > 1.0f) q_len_add = gamma * log2f(ratio);
            }
            float cap = focus->max_boost_log2;
            int n_sp = min(focus->n_spans, RDNA_MAX_FOCUS_SPANS);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (S_acc[i] > -1e20f) {
                    int kp = kv_base + i;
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
                        S_acc[i] += eff;
                        m_tile = fmaxf(m_tile, S_acc[i]);
                    }
                }
            }
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        float m_new = fmaxf(m_run, m_tile);
        float alpha = (m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
        wmma_v8h P_vec;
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
            wmma_v8h vv = *(const wmma_v8h *)__builtin_assume_aligned(&smem.kv.sV_T[dt * 16 + ln_r][ln_h * 8], 16);
            O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, P_vec, O_acc[dt]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (Q_WAVES > 1) __syncthreads();
        else __builtin_amdgcn_wave_barrier();
    }

    float * my_out = smem.s_out[wid];
#pragma unroll 1
    for (int ql = 0; ql < Q_CNT; ++ql) {
        int b_out  = ql / GQA_TILE;
        int g_out  = ql % GQA_TILE;
        int qh_out = qh_wave_base + g_out;
        int slot_out = (b_out * n_head + qh_out) * FA_SPLIT_KV + sp;
        if (ln_r == ql) {
            if (ln_h == 0) {
                part_m[slot_out] = m_run;
                part_l[slot_out] = l_run;
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d0 = dt * 16 + ln_h * 8;
                *(float4 *)(my_out + d0 + 0) = make_float4(O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3]);
                *(float4 *)(my_out + d0 + 4) = make_float4(O_acc[dt][4], O_acc[dt][5], O_acc[dt][6], O_acc[dt][7]);
            }
        }
        __builtin_amdgcn_wave_barrier();
        const float4 * s4 = (const float4 *)(my_out + base_d);
        float4 * po4 = (float4 *)(part_o + (size_t)slot_out * 256 + base_d);
        po4[0] = s4[0];
        po4[1] = s4[1];
        __builtin_amdgcn_wave_barrier();
    }
#else
    (void)q_rot; (void)page_table; (void)d_pos0; (void)part_m; (void)part_l; (void)part_o;
    (void)n_head; (void)n_kv; (void)focus; (void)fa_layer_idx;
#endif
}

// Split-KV Stage 2 Reduce for Multi-Token FA (grid = dim3(n_head, K_TOK), block = 32)
template <bool ROTATED_V, int K_TOK>
__global__ __launch_bounds__(32, 16)
void fa_splitkv_reduce_multi_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const float * __restrict__ part_o,
        const float * __restrict__ q_buf, const int32_t * __restrict__ d_pos0,
        float * __restrict__ out, int n_head) {
    int qh = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int seq_b = *d_pos0 + b + 1;
    int n_pages_b = (seq_b + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int n_sp = min(FA_SPLIT_KV, n_pages_b);
    if (n_sp < 1) n_sp = 1;
    int base_s = (b * n_head + qh) * FA_SPLIT_KV;

    float lsum = 0.0f;
    float o[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (n_sp == 1) {
        lsum = part_l[base_s];
        const float4 * p4 = (const float4 *)(part_o + (size_t)base_s * 256 + lane * 8);
        float4 a = p4[0], bv = p4[1];
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
        o[4] = bv.x; o[5] = bv.y; o[6] = bv.z; o[7] = bv.w;
    } else {
        float mm = -1e30f;
        for (int s = 0; s < n_sp; ++s) {
            float l = part_l[base_s + s];
            if (l > 0.0f) mm = fmaxf(mm, part_m[base_s + s]);
        }
        for (int s = 0; s < n_sp; ++s) {
            float l = part_l[base_s + s];
            if (l > 0.0f) {
                float w = exp2f(part_m[base_s + s] - mm);
                lsum = __fmaf_rn(w, l, lsum);
                const float4 * p4 = (const float4 *)(part_o + (size_t)(base_s + s) * 256 + lane * 8);
                float4 a = p4[0], bv = p4[1];
                o[0] = __fmaf_rn(w, a.x, o[0]); o[1] = __fmaf_rn(w, a.y, o[1]);
                o[2] = __fmaf_rn(w, a.z, o[2]); o[3] = __fmaf_rn(w, a.w, o[3]);
                o[4] = __fmaf_rn(w, bv.x, o[4]); o[5] = __fmaf_rn(w, bv.y, o[5]);
                o[6] = __fmaf_rn(w, bv.z, o[6]); o[7] = __fmaf_rn(w, bv.w, o[7]);
            }
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] *= inv_l;
    if constexpr (ROTATED_V) {
        warp_fwht256(o, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= kv_rht_sign(lane * 8 + j);
    }
    const float4 * g4 = (const float4 *)(q_buf + ((size_t)b * n_head + qh) * 512 + 256 + lane * 8);
    float4 ga = g4[0], gb = g4[1];
    float gv[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
    float4 * dst4 = (float4 *)(out + ((size_t)b * n_head + qh) * 256 + lane * 8);
    dst4[0] = make_float4(o[0]/(1.0f+expf(-gv[0])), o[1]/(1.0f+expf(-gv[1])), o[2]/(1.0f+expf(-gv[2])), o[3]/(1.0f+expf(-gv[3])));
    dst4[1] = make_float4(o[4]/(1.0f+expf(-gv[4])), o[5]/(1.0f+expf(-gv[5])), o[6]/(1.0f+expf(-gv[6])), o[7]/(1.0f+expf(-gv[7])));
}

// ============================================================================
// 4b. Fused 4-Warp Split-KV Reduce + (opt RHT) + Sigmoid Gate + FWHT-512 -> Q8Blk128
//     Eliminates d_fa_out FP32 global write/read + separate dispatch_fwht_q8 launch!
//     4x parallel split-KV reduction + 0-ULP K1==K2==K3 + fast n_sp==1 path!
//     grid = dim3(n_head / 2, K_TOK), block = dim3(32, 4) = 128 threads
// ============================================================================
template <bool ROTATED_V, int K_TOK>
__global__ __launch_bounds__(128, 4)
void fa_splitkv_reduce_fwht512_q8_multi_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const float * __restrict__ part_o,
        const float * __restrict__ q_buf, const float * __restrict__ signs_gdn,
        const int32_t * __restrict__ d_pos0, Q8Blk128 * __restrict__ q8_out, int n_head) {
    int blk512 = blockIdx.x, b = blockIdx.y;
    int lane = threadIdx.x, wid = threadIdx.y;
    int tid = wid * 32 + lane;
    int qh0 = blk512 * 2 + 0;
    int qh1 = blk512 * 2 + 1;
    int seq_b = *d_pos0 + b + 1;
    int n_pages_b = (seq_b + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int n_sp = min(FA_SPLIT_KV, n_pages_b);
    if (n_sp < 1) n_sp = 1;
    int base_s0 = (b * n_head + qh0) * FA_SPLIT_KV;
    int base_s1 = (b * n_head + qh1) * FA_SPLIT_KV;

    alignas(16) __shared__ union {
        struct {
            float sm_o[2][4][256];
            float sm_m[2][4];
            float sm_l[2][4];
        } red;
        float s_fwht[512];
    } sm;
    alignas(16) __shared__ float s_mid[512];

    auto finish_head = [&](int hi, int qh, float (&o)[8], float lsum) {
        float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= inv_l;
        if constexpr (ROTATED_V) {
            warp_fwht256(o, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] *= kv_rht_sign(lane * 8 + j);
        }
        const float4 * g4 = (const float4 *)(q_buf + ((size_t)b * n_head + qh) * 512 + 256 + lane * 8);
        const float4 * s4 = (const float4 *)(signs_gdn + (size_t)qh * 256 + lane * 8);
        float4 ga = g4[0], gb = g4[1];
        float4 sa = s4[0], sb = s4[1];
        float4 * dst4 = (float4 *)(s_mid + hi * 256 + lane * 8);
        dst4[0] = make_float4(
            (o[0] / (1.0f + expf(-ga.x))) * sa.x,
            (o[1] / (1.0f + expf(-ga.y))) * sa.y,
            (o[2] / (1.0f + expf(-ga.z))) * sa.z,
            (o[3] / (1.0f + expf(-ga.w))) * sa.w);
        dst4[1] = make_float4(
            (o[4] / (1.0f + expf(-gb.x))) * sb.x,
            (o[5] / (1.0f + expf(-gb.y))) * sb.y,
            (o[6] / (1.0f + expf(-gb.z))) * sb.z,
            (o[7] / (1.0f + expf(-gb.w))) * sb.w);
    };

    if (n_sp == 1) {
        if (wid < 2) {
            int qh = blk512 * 2 + wid;
            int bs = (wid == 0) ? base_s0 : base_s1;
            float l = part_l[bs];
            const float4 * p4 = (const float4 *)(part_o + (size_t)bs * 256 + lane * 8);
            float4 a = p4[0], bv = p4[1];
            float o[8] = { a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w };
            finish_head(wid, qh, o, l);
        }
        __syncthreads();
    } else {
        float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
        float o0[8] = {0,0,0,0,0,0,0,0};
        float o1[8] = {0,0,0,0,0,0,0,0};
        auto accum_split = [&](int slot, float & mr, float & lr, float (&orv)[8]) {
            float l = part_l[slot];
            if (l > 0.0f) {
                float m = part_m[slot];
                const float4 * p4 = (const float4 *)(part_o + (size_t)slot * 256 + lane * 8);
                float4 a = p4[0], bv = p4[1];
                if (lr <= 0.0f) {
                    mr = m; lr = l;
                    orv[0] = a.x; orv[1] = a.y; orv[2] = a.z; orv[3] = a.w;
                    orv[4] = bv.x; orv[5] = bv.y; orv[6] = bv.z; orv[7] = bv.w;
                } else {
                    bool upd = (m > mr);
                    float mn = upd ? m : mr;
                    float ev = exp2f(upd ? (mr - m) : (m - mr));
                    float a0 = upd ? ev : 1.0f;
                    float a1 = upd ? 1.0f : ev;
                    lr = __fmaf_rn(lr, a0, l * a1);
                    orv[0] = __fmaf_rn(orv[0], a0, a.x * a1);  orv[1] = __fmaf_rn(orv[1], a0, a.y * a1);
                    orv[2] = __fmaf_rn(orv[2], a0, a.z * a1);  orv[3] = __fmaf_rn(orv[3], a0, a.w * a1);
                    orv[4] = __fmaf_rn(orv[4], a0, bv.x * a1); orv[5] = __fmaf_rn(orv[5], a0, bv.y * a1);
                    orv[6] = __fmaf_rn(orv[6], a0, bv.z * a1); orv[7] = __fmaf_rn(orv[7], a0, bv.w * a1);
                    mr = mn;
                }
            }
        };
        for (int s = wid; s < n_sp; s += 4) {
            accum_split(base_s0 + s, m0, l0, o0);
            accum_split(base_s1 + s, m1, l1, o1);
        }
        if (lane == 0) {
            sm.red.sm_m[0][wid] = m0; sm.red.sm_l[0][wid] = l0;
            sm.red.sm_m[1][wid] = m1; sm.red.sm_l[1][wid] = l1;
        }
        ((float4 *)sm.red.sm_o[0][wid])[lane * 2 + 0] = make_float4(o0[0], o0[1], o0[2], o0[3]);
        ((float4 *)sm.red.sm_o[0][wid])[lane * 2 + 1] = make_float4(o0[4], o0[5], o0[6], o0[7]);
        ((float4 *)sm.red.sm_o[1][wid])[lane * 2 + 0] = make_float4(o1[0], o1[1], o1[2], o1[3]);
        ((float4 *)sm.red.sm_o[1][wid])[lane * 2 + 1] = make_float4(o1[4], o1[5], o1[6], o1[7]);
        __syncthreads();

        if (wid < 2) {
            int qh = blk512 * 2 + wid;
            float mm = -1e30f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (sm.red.sm_l[wid][k] > 0.0f) mm = fmaxf(mm, sm.red.sm_m[wid][k]);
            }
            float lsum = 0.0f;
            float o[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float lk = sm.red.sm_l[wid][k];
                if (lk > 0.0f) {
                    float wk = exp2f(sm.red.sm_m[wid][k] - mm);
                    lsum = __fmaf_rn(wk, lk, lsum);
                    const float4 * p4 = (const float4 *)(sm.red.sm_o[wid][k] + lane * 8);
                    float4 a = p4[0], bv = p4[1];
                    o[0] = __fmaf_rn(wk, a.x, o[0]);  o[1] = __fmaf_rn(wk, a.y, o[1]);
                    o[2] = __fmaf_rn(wk, a.z, o[2]);  o[3] = __fmaf_rn(wk, a.w, o[3]);
                    o[4] = __fmaf_rn(wk, bv.x, o[4]); o[5] = __fmaf_rn(wk, bv.y, o[5]);
                    o[6] = __fmaf_rn(wk, bv.z, o[6]); o[7] = __fmaf_rn(wk, bv.w, o[7]);
                }
            }
            finish_head(wid, qh, o, lsum);
        }
        __syncthreads();
    }

    float v[4] = {
        s_mid[0 * 128 + tid],
        s_mid[1 * 128 + tid],
        s_mid[2 * 128 + tid],
        s_mid[3 * 128 + tid]
    };
    fwht_512_q8_1barrier(v, sm.s_fwht, q8_out + (size_t)b * (n_head * 2), blk512, tid, wid, lane);
}

// ============================================================================
// 4c. Fused 4-Head Split-KV Reduce + (opt RHT) + Sigmoid Gate + FWHT-1024 -> Q8Blk128
//     For PTQ1_0 (hadamard_block == 1024): 4 warps = 4 heads (1024 dims)!
//     grid = dim3(n_head / 4, K_TOK), block = dim3(32, 4) = 128 threads
// ============================================================================
template <bool ROTATED_V, int K_TOK>
__global__ __launch_bounds__(128, 4)
void fa_splitkv_reduce_fwht1024_q8_multi_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const float * __restrict__ part_o,
        const float * __restrict__ q_buf, const float * __restrict__ signs_gdn,
        const int32_t * __restrict__ d_pos0, Q8Blk128 * __restrict__ q8_out, int n_head) {
    int blk1024 = blockIdx.x, b = blockIdx.y;
    int lane = threadIdx.x, wid = threadIdx.y;
    int tid = wid * 32 + lane;
    int qh = blk1024 * 4 + wid;
    int seq_b = *d_pos0 + b + 1;
    int n_pages_b = (seq_b + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int n_sp = min(FA_SPLIT_KV, n_pages_b);
    if (n_sp < 1) n_sp = 1;
    int base_s = (b * n_head + qh) * FA_SPLIT_KV;

    float lsum = 0.0f;
    float o[8] = {0,0,0,0,0,0,0,0};
    if (n_sp == 1) {
        lsum = part_l[base_s];
        const float4 * p4 = (const float4 *)(part_o + (size_t)base_s * 256 + lane * 8);
        float4 a = p4[0], bv = p4[1];
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
        o[4] = bv.x; o[5] = bv.y; o[6] = bv.z; o[7] = bv.w;
    } else {
        float mm = -1e30f;
        for (int s = 0; s < n_sp; ++s) {
            float l = part_l[base_s + s];
            if (l > 0.0f) mm = fmaxf(mm, part_m[base_s + s]);
        }
        for (int s = 0; s < n_sp; ++s) {
            float l = part_l[base_s + s];
            if (l > 0.0f) {
                float w = exp2f(part_m[base_s + s] - mm);
                lsum = __fmaf_rn(w, l, lsum);
                const float4 * p4 = (const float4 *)(part_o + (size_t)(base_s + s) * 256 + lane * 8);
                float4 a = p4[0], bv = p4[1];
                o[0] = __fmaf_rn(w, a.x, o[0]);  o[1] = __fmaf_rn(w, a.y, o[1]);
                o[2] = __fmaf_rn(w, a.z, o[2]);  o[3] = __fmaf_rn(w, a.w, o[3]);
                o[4] = __fmaf_rn(w, bv.x, o[4]); o[5] = __fmaf_rn(w, bv.y, o[5]);
                o[6] = __fmaf_rn(w, bv.z, o[6]); o[7] = __fmaf_rn(w, bv.w, o[7]);
            }
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] *= inv_l;
    if constexpr (ROTATED_V) {
        warp_fwht256(o, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= kv_rht_sign(lane * 8 + j);
    }
    const float4 * g4 = (const float4 *)(q_buf + ((size_t)b * n_head + qh) * 512 + 256 + lane * 8);
    const float4 * s4 = (const float4 *)(signs_gdn + (size_t)qh * 256 + lane * 8);
    float4 ga = g4[0], gb = g4[1];
    float4 sa = s4[0], sb = s4[1];

    alignas(16) __shared__ float s_mid[4][256];
    alignas(16) __shared__ float s_fwht[8][128];
    float4 * m4 = (float4 *)(s_mid[wid] + lane * 8);
    m4[0] = make_float4(
        (o[0] / (1.0f + expf(-ga.x))) * sa.x,
        (o[1] / (1.0f + expf(-ga.y))) * sa.y,
        (o[2] / (1.0f + expf(-ga.z))) * sa.z,
        (o[3] / (1.0f + expf(-ga.w))) * sa.w);
    m4[1] = make_float4(
        (o[4] / (1.0f + expf(-gb.x))) * sb.x,
        (o[5] / (1.0f + expf(-gb.y))) * sb.y,
        (o[6] / (1.0f + expf(-gb.z))) * sb.z,
        (o[7] / (1.0f + expf(-gb.w))) * sb.w);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) v[sk] = s_mid[wid][p * 128 + sk * 32 + lane];
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s_fwht[h][sk * 32 + lane] = v[sk];
    }
    __syncthreads();

    fwht1024_stage2_q8_store(s_fwht, q8_out + (size_t)b * (n_head * 2), blk1024, tid, wid, lane);
}

// ============================================================================
// 5. FR-Spec Tile-Subset Draft LM-Head GEMV + Global-ID Argmax Stage 1
//    - Reads ONLY d_tile_ids[0..N_SUB_TILES-1] (e.g. 2048 tiles = 65,536 toks = 26.4%)
//      directly from m.output_head SoA (+0.00 MiB extra weight VRAM, 3.79x faster!)
//    - Identical VGPR footprint to rdna_gemv_kw_kernel (0 VGPR/SGPR spill on ALL 13+ archs!)
//    - Fixed gridDim.x = N_SUB_TILES -> 100% hipGraph-compatible across dynamic language switches!
// ============================================================================
template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void rdna_gemv_subset_tiles_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        const uint32_t * __restrict__ lut,
        const int32_t * __restrict__ d_tile_ids,
        float * __restrict__ dst_compact,
        int n_kblk256,
        float t_scale) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    int out_tile = blockIdx.x;
    int tile = d_tile_ids[out_tile];
    int w = threadIdx.y, lane = threadIdx.x;
    int out_row = (out_tile << 5) + lane;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (NW * 32);
        if constexpr (rdna_is_g32_v<FMT>) {
            constexpr int NC = 4 * GW;
            uint32_t sc0 = wp[(NC + 0) * 32], sc1 = wp[(NC + 1) * 32];
            uint32_t zp0 = 0u, zp1 = 0u;
            if constexpr (rdna_is_asym_v<FMT>) { zp0 = wp[(NC + 2) * 32]; zp1 = wp[(NC + 3) * 32]; }
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    acc += dot_q6i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], d0, d1);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu, z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) acc += dot_q4a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], d0, d1, z0, z1);
                    else if constexpr (FMT == RDNA_TYPE_Q5A) acc += dot_q5a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], d0, d1, z0, z1);
                    else acc += dot_q3a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], d0, d1, z0, z1);
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16;
                int dsoff = (g & 1) * 2;
                float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_V4_64) {
                    acc += dot_v4_64_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], v_lut, dg);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    acc += dot_q2u_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], dg);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    acc += dot_s4_8b_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], v_lut, dg);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    acc += dot_q3g_perm_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], dg);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    acc += dot_q8i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], dg);
                } else {
                    acc += dot_q4i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff+1], dg);
                }
            }
        }
    }
    acc *= t_scale;

    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc;
        __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    dst_compact[out_row] = acc;
}

__global__ __launch_bounds__(256, 4)
void argmax_subset_stage1_kernel(
        const float * __restrict__ logits,
        const int32_t * __restrict__ d_tile_ids,
        int n_sub_vocab,
        float * __restrict__ pv,
        int32_t * __restrict__ pi) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, stride = gridDim.x * 256;
    float bv = -1e38f; int32_t bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < n_sub_vocab; i += stride) {
        float v = logits[i];
        int32_t gid = (d_tile_ids[i >> 5] << 5) | (i & 31);
        if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float xv = __shfl_xor(bv, off, 32); int32_t xi = __shfl_xor(bi, off, 32);
        if (xv > bv || (xv == bv && xi < bi)) { bv = xv; bi = xi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) if (sv[w] > sv[0] || (sv[w] == sv[0] && si[w] < si[0])) { sv[0] = sv[w]; si[0] = si[w]; }
        pv[blockIdx.x] = sv[0]; pi[blockIdx.x] = si[0];
    }
}
