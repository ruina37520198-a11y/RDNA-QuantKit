#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_wmma_i8.cuh"

// ============================================================================
// PrismML PTQ1_0 (1.750 bpw Base-3 Ternary, 128w/28B) + 1-Barrier FWHT-1024
// + Lossless GGML Q4_0 (36 u32/256w SoA) for Embedded MTP (blk.64)
//
// Hardware-Limit Design (RX 9070 gfx1201, 0 VGPR/SGPR Spill across all 7 RDNA gens):
//   1. 1-cycle full-rate `v + (v << 1)` (v_lshl_add_u32) replaces 4-cycle `v * 3u`.
//   2. 1-Barrier 128-thread H_1024 = H_8 (x) H_4 (x) H_32:
//      - Fused GDN Gated-RMSNorm + gdn_v_grouped head-perm + signs + FWHT-1024 + Q8
//        eliminates intermediate d_gdn_norm_out and cuts ~1.2+ ms/token!
//      - Unified 1-barrier RMSNorm+FWHT-1024+Q8 and Hadamard-1024+Q8 (K=1/2/3).
//   3. Strict 0-ULP K=1 == K=2 == K=3 dot products (identical FMA order & deterministic SPLIT_K).
//   4. Fused PTQ1_0 Dual-QKV (attn_qkv+attn_gate), Triple-QKV (attn_q+k+v),
//      Fused Gate+Up+SwiGLU (K=1/2/3), and FR-Spec 65K Subset LM Head.
//   5. Exact 0-loss GGML Q4_0 -> 36 u32 / 256w Wave32 SoA (32 nibble words + 4 half2 scales).
// ============================================================================

// Note: BlockPTQ1_0, repack_ptq1_0_to_soa_kernel, and repack_q4_0_to_soa_kernel
// live in rdna_gguf_loader.hpp so the GGUF loader and MTP loader can invoke them directly.

// ============================================================================
// 2. 1-Barrier 128-Thread H_1024 = H_8 (x) H_4 (x) H_32 Building Blocks
// ============================================================================

// In-register 128-pt FWHT on 1 warp (4 elements per lane: sk*32 + lane, sk=0..3)
__device__ __forceinline__ void warp_fwht128_4(float (&v)[4], int lane) {
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = v[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) {
            float pr = __shfl_xor(val, st, 32);
            val = (lane & st) ? (pr - val) : (val + pr);
        }
        v[sk] = val;
    }
    float t0 = v[0] + v[2], t2 = v[0] - v[2];
    float t1 = v[1] + v[3], t3 = v[1] - v[3];
    v[0] = t0 + t1; v[1] = t0 - t1;
    v[2] = t2 + t3; v[3] = t2 - t3;
}

// In-register 8-pt FWHT scaled by 1/32 (1/sqrt(1024)) across 8 heads a[0..7]
__device__ __forceinline__ void reg_fwht8_scale1024(float (&a)[8]) {
    float b0 = a[0] + a[4], b4 = a[0] - a[4];
    float b1 = a[1] + a[5], b5 = a[1] - a[5];
    float b2 = a[2] + a[6], b6 = a[2] - a[6];
    float b3 = a[3] + a[7], b7 = a[3] - a[7];
    float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
    float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
    constexpr float INV32 = 1.0f / 32.0f;
    a[0] = (c0 + c1) * INV32; a[1] = (c0 - c1) * INV32;
    a[2] = (c2 + c3) * INV32; a[3] = (c2 - c3) * INV32;
    a[4] = (c4 + c5) * INV32; a[5] = (c4 - c5) * INV32;
    a[6] = (c6 + c7) * INV32; a[7] = (c6 - c7) * INV32;
}

// Complete Stage-2 (H_8 + Q8Blk128 store) after 1 barrier on s[8][128] (4 warps = 128 threads!)
// Each warp wid (0..3) owns sub-block sub_k = wid across ALL 8 Q8Blk128s (blk1024*8 + 0..7)!
__device__ __forceinline__ void fwht1024_stage2_q8_store(
        const float s[8][128], Q8Blk128 * __restrict__ q8_out,
        int blk1024, int tid, int wid, int lane) {
    float a[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = s[h][tid];
    reg_fwht8_scale1024(a);

    int kb_base = blk1024 * 8;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float val = a[h];
        float amax = warp_reduce_max32(fabsf(val));
        float d8 = amax * (1.0f / 127.0f);
        int q = (amax == 0.0f) ? 0 : (int)roundf(val / d8);
        int isum = warp_reduce_sum32_i(q);
        uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;
        uint32_t b0 = __shfl(qb, (lane & ~3) + 0, 32);
        uint32_t b1 = __shfl(qb, (lane & ~3) + 1, 32);
        uint32_t b2 = __shfl(qb, (lane & ~3) + 2, 32);
        uint32_t b3 = __shfl(qb, (lane & ~3) + 3, 32);
        if ((lane & 3) == 0) {
            q8_out[kb_base + h].q[wid * 8 + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0) {
            q8_out[kb_base + h].ds[wid] = __halves2half2(__float2half(d8), __short_as_half((short)isum));
        }
    }
}

// ============================================================================
// 3. PTQ1_0 Token Embedding Lookup + Inverse FWHT-1024 (Unified K=1 / K=2 / K=3 / Prefill N!)
//    grid = dim3(n_embd / 1024, batch), block = 128 (4 warps, 2 barriers total!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void embed_ptq1_0_inv_fwht1024_kernel(
        const uint32_t * __restrict__ emb_raw_u32, // row-major [n_vocab, n_embd/128, 7] (GPU or mapped Host RAM)
        int n_embd,
        const int32_t * __restrict__ d_toks,
        const float * __restrict__ signs,
        float * __restrict__ x_out) {
    int blk1024 = blockIdx.x;
    int b       = blockIdx.y;
    int tid     = threadIdx.x; // 0..127
    int wid     = tid >> 5;    // 0..3
    int lane    = tid & 31;    // 0..31

    int tok = d_toks[b];
    int n128_row = n_embd >> 7;
    const BlockPTQ1_0 * row_ptq = (const BlockPTQ1_0 *)(emb_raw_u32 + ((size_t)tok * n128_row + (size_t)blk1024 * 8) * 7);

    __shared__ float s[8][128];

    // Each warp decodes 2 PTQ1_0 blocks (128 weights each) into s[h][0..127]
    const uint8_t pow3_5[5] = {1, 3, 9, 27, 81};
    const uint8_t pow3_4[4] = {1, 3, 9, 27};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        const BlockPTQ1_0 & blk = row_ptq[h];
        float d = __half2float(*reinterpret_cast<const __half *>(&blk.d_bits));
        if (lane < 16) {
            uint8_t q = blk.qs[lane];
#pragma unroll
            for (int n = 0; n < 5; ++n) {
                uint8_t qn = (uint8_t)(q * pow3_5[n]);
                int xi = ((uint16_t)qn * 3) >> 8;
                s[h][n * 16 + lane] = (float)(xi - 1) * d;
            }
        }
        if (lane < 8) {
            uint8_t q = blk.qs[16 + lane];
#pragma unroll
            for (int n = 0; n < 5; ++n) {
                uint8_t qn = (uint8_t)(q * pow3_5[n]);
                int xi = ((uint16_t)qn * 3) >> 8;
                s[h][80 + n * 8 + lane] = (float)(xi - 1) * d;
            }
        }
        if (lane < 2) {
            uint8_t q = blk.qh[lane];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint8_t qn = (uint8_t)(q * pow3_4[n]);
                int xi = ((uint16_t)qn * 3) >> 8;
                s[h][120 + n * 2 + lane] = (float)(xi - 1) * d;
            }
        }
    }
    __syncthreads();

    // Stage 1: H_128 per head in registers (each warp handles its 2 heads)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4] = { s[h][0*32 + lane], s[h][1*32 + lane], s[h][2*32 + lane], s[h][3*32 + lane] };
        warp_fwht128_4(v, lane);
        s[h][0*32 + lane] = v[0]; s[h][1*32 + lane] = v[1];
        s[h][2*32 + lane] = v[2]; s[h][3*32 + lane] = v[3];
    }
    __syncthreads();

    // Stage 2: H_8 across heads + scale 1/32 + signs (inverse Hadamard: FWHT first, THEN signs!)
    float a[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = s[h][tid];
    reg_fwht8_scale1024(a);

    float * dst_row = x_out + (size_t)b * n_embd + blk1024 * 1024;
    const float * sg = signs + blk1024 * 1024;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        int idx = h * 128 + tid;
        dst_row[idx] = a[h] * sg[idx];
    }
}

// ============================================================================
// 4. 1-Barrier RMSNorm + Signs + FWHT-1024 + Q8Blk128 (Unified K=1 / K=2 / K=3!)
//    grid = dim3(width / 1024, batch), block = 128 (4 warps, 1 barrier!)
// ============================================================================
template <bool FROM_X_NORM>
__global__ __launch_bounds__(128, 8)
void rmsnorm_fwht1024_q8_batched_kernel(
        const float * __restrict__ src_x,
        const float * __restrict__ norm_w,
        const float * __restrict__ signs,
        const float * __restrict__ d_rms_scales,
        Q8Blk128 * __restrict__ q8_out,
        int width) {
    int blk1024 = blockIdx.x;
    int b       = blockIdx.y;
    int tid     = threadIdx.x; // 0..127
    int wid     = tid >> 5;    // 0..3
    int lane    = tid & 31;    // 0..31

    const float * xr = src_x + (size_t)b * width + blk1024 * 1024;
    const float * nw = FROM_X_NORM ? nullptr : (norm_w + blk1024 * 1024);
    const float * sg = signs + blk1024 * 1024;
    float sc = FROM_X_NORM ? 1.0f : d_rms_scales[b];

    __shared__ float s[8][128];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = h * 128 + sk * 32 + lane;
            v[sk] = FROM_X_NORM ? (xr[c] * sg[c]) : (xr[c] * sc * nw[c] * sg[c]);
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h][sk * 32 + lane] = v[sk];
    }
    __syncthreads();

    fwht1024_stage2_q8_store(s, q8_out + (size_t)b * (width >> 7), blk1024, tid, wid, lane);
}

// Single-CTA Fused RMSNorm + Optional Save x_norm + Signs + 1-Barrier FWHT-1024 + Q8Blk128!
// Eliminates 129 rmsnorm_scale launches + 129 duplicate reads of x per token (0-ULP K1==K2==K3)!
// Requires width <= 8192 && (width % 1024) == 0. grid = dim3(1, batch), block = (width/1024)*128, smem = width*4.
template <bool SAVE_NORM>
__global__ __launch_bounds__(1024, 1)
void rmsnorm_fwht1024_q8_fused_kernel(
        const float * __restrict__ src_x,
        const float * __restrict__ norm_w,
        const float * __restrict__ signs,
        float * __restrict__ x_norm_out,
        Q8Blk128 * __restrict__ q8_out,
        int width, float eps) {
    int b       = blockIdx.y;
    int gtid    = threadIdx.x;
    int blk1024 = gtid >> 7;
    int tid     = gtid & 127;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int gw      = gtid >> 5;
    int n_warps = blockDim.x >> 5;

    const float * xr = src_x + (size_t)b * width + blk1024 * 1024;
    const float * nw = norm_w + blk1024 * 1024;
    const float * sg = signs + blk1024 * 1024;
    float * xno      = SAVE_NORM ? (x_norm_out + (size_t)b * width + blk1024 * 1024) : nullptr;

    float xreg[2][4];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = h * 128 + sk * 32 + lane;
            float xv = xr[c];
            xreg[p][sk] = xv;
            ss = __fmaf_rn(xv, xv, ss);
        }
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float wsum[32];
    if (lane == 0) wsum[gw] = ss;
    __syncthreads();

    float tot = warp_reduce_sum32((lane < n_warps) ? wsum[lane] : 0.0f);
    float sc = rsqrtf(tot / (float)width + eps);

    extern __shared__ float s_all[];
    float (*s)[128] = reinterpret_cast<float (*)[128]>(s_all + blk1024 * 1024);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = h * 128 + sk * 32 + lane;
            float xn = xreg[p][sk] * sc * nw[c];
            if constexpr (SAVE_NORM) xno[c] = xn;
            v[sk] = xn * sg[c];
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h][sk * 32 + lane] = v[sk];
    }
    __syncthreads();

    fwht1024_stage2_q8_store(s, q8_out + (size_t)b * (width >> 7), blk1024, tid, wid, lane);
}

// ============================================================================
// 5. FUSED 1-Barrier GDN Gated-RMSNorm + Head-Permute + Signs + FWHT-1024 + Q8!
//    Replaces BOTH gdn_norm_gate_perm_kernel AND hadamard_q8_1024_kernel!
//    Eliminates d_gdn_norm_out global memory traffic & cuts ~1.2+ ms/token!
//    grid = dim3(d_inner / 1024, batch), block = 128 (4 warps, 1 barrier!)
// ============================================================================
template <bool PERM_GROUPED>
__global__ __launch_bounds__(128, 8)
void gdn_norm_gate_fwht1024_q8_kernel(
        const float * __restrict__ s_out_raw, // [batch, n_v_heads * 128]
        const float * __restrict__ z_gate,    // [batch, n_v_heads * 128]
        const float * __restrict__ ssm_norm,  // [128]
        const float * __restrict__ signs_gdn, // [d_inner]
        Q8Blk128 * __restrict__ q8_out,       // [batch, d_inner / 128]
        int n_k_heads, int n_v_heads, float eps) {
    int blk1024 = blockIdx.x;
    int b       = blockIdx.y;
    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;

    int d_inner = n_v_heads * 128;
    int rep     = n_v_heads / n_k_heads;
    const float * sr_b = s_out_raw + (size_t)b * d_inner;
    const float * zg_b = z_gate    + (size_t)b * d_inner;
    const float * sg_b = signs_gdn + blk1024 * 1024;

    __shared__ float s[8][128];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h_loc = wid * 2 + p;
        int h_out = blk1024 * 8 + h_loc;
        // Inverse of h_out = (h_in / n_k_heads) + rep * (h_in % n_k_heads)
        int h_in  = PERM_GROUPED ? ((h_out % rep) * n_k_heads + (h_out / rep)) : h_out;

        const float * ov_p = sr_b + (size_t)h_in * 128;
        const float * zv_p = zg_b + (size_t)h_in * 128;
        float ov[4];
        float ss = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = sk * 32 + lane;
            float x = ov_p[c];
            ov[sk] = x;
            ss = __fmaf_rn(x, x, ss);
        }
        float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 128.0f) + eps);
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = sk * 32 + lane;
            float z = zv_p[c];
            v[sk] = ov[sk] * inv_rms * ssm_norm[c] * silu_f(z) * sg_b[h_loc * 128 + c];
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h_loc][sk * 32 + lane] = v[sk];
    }
    __syncthreads();

    fwht1024_stage2_q8_store(s, q8_out + (size_t)b * (d_inner >> 7), blk1024, tid, wid, lane);
}

// Standalone batched GDN norm+gate with optional gdn_v_grouped head permute (for FP16/Native prefill fallback)
template <bool PERM_GROUPED>
__global__ __launch_bounds__(128, 4)
void batched_gdn_norm_gate_perm_kernel(
        const float * __restrict__ s_out_raw,
        const float * __restrict__ z_gate,
        const float * __restrict__ ssm_norm,
        float * __restrict__ out,
        int n_k_heads, int n_v_heads, float eps) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int d_inner = n_v_heads * 128;
    int rep     = n_v_heads / n_k_heads;
    int off_in  = t * d_inner + h * 128 + tid;
    float ov = s_out_raw[off_in];
    float ss = warp_reduce_sum32(ov * ov);
    __shared__ float wr[4];
    if (lane == 0) wr[wid] = ss;
    __syncthreads();
    if (tid == 0) wr[0] = rsqrtf((wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    int h_out = PERM_GROUPED ? ((h / n_k_heads) + rep * (h % n_k_heads)) : h;
    out[(size_t)t * d_inner + h_out * 128 + tid] = ov * wr[0] * ssm_norm[tid] * silu_f(z_gate[off_in]);
}

// ============================================================================
// 6. PTQ1_0 1-Cycle Trit Unpacker + Strict 0-ULP K=1 / K=2 / K=3 Dot Products
// ============================================================================

// Full-rate 1-cycle v_lshl_add_u32 (v + (v << 1)) replaces quarter-rate 4-cycle v_mul_lo_u32!
// Guaranteed zero carry across 16-bit halves because each byte <= 255 -> 3 * 255 = 765 < 65536.
__device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    uint32_t wlo = vlo + (vlo << 1);
    uint32_t whi = vhi + (vhi << 1);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __builtin_amdgcn_perm(whi, wlo, 0x07050301u);
}

__device__ __forceinline__ uint32_t ptq1_0_qh_step(uint32_t & vh) {
    uint32_t w0 = vh + (vh << 1);
    vh = w0 & 0x00FF00FFu;
    uint32_t w1 = vh + (vh << 1);
    vh = w1 & 0x00FF00FFu;
    return __builtin_amdgcn_perm(w1, w0, 0x07050301u);
}

// K=1 dot product on 1 Wave32-lane PTQ1_0 block (7 uint32_t words) x Q8Blk128
__device__ __forceinline__ float ptq1_0_dot_soa_blk(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 & xb) {
    uint32_t qs0 = w_soa[0 * 32], qs1 = w_soa[1 * 32], qs2 = w_soa[2 * 32], qs3 = w_soa[3 * 32];
    uint32_t qs4 = w_soa[4 * 32], qs5 = w_soa[5 * 32], wd6 = w_soa[6 * 32];

    float acc = 0.0f;
    int sumi = 0;
    int4 dsraw = *(const int4 *)xb.ds;
    auto fold = [&](int k) {
        __half2 ds = ((const __half2 *)&dsraw)[k];
        float d8 = __low2float(ds);
        int isum = (int)__half_as_short(__high2half(ds));
        acc = __fmaf_rn(d8, (float)(sumi - isum), acc);
        sumi = 0;
    };

    uint32_t vlo[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
        __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
    };
    uint32_t vhi[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
        __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
    };

#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int4 qv = *(const int4 *)(&xb.q[4 * t]);
        sumi = dp4a_us(ptq1_0_trit_step(vlo[0], vhi[0]), qv.x, sumi);
        sumi = dp4a_us(ptq1_0_trit_step(vlo[1], vhi[1]), qv.y, sumi);
        sumi = dp4a_us(ptq1_0_trit_step(vlo[2], vhi[2]), qv.z, sumi);
        sumi = dp4a_us(ptq1_0_trit_step(vlo[3], vhi[3]), qv.w, sumi);
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
    uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
    int4 qv5 = *(const int4 *)(&xb.q[20]);
    int4 qv6 = *(const int4 *)(&xb.q[24]);
    int4 qv7 = *(const int4 *)(&xb.q[28]);

    sumi = dp4a_us(ptq1_0_trit_step(vlo2[0], vhi2[0]), qv5.x, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[1], vhi2[1]), qv5.y, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[0], vhi2[0]), qv5.z, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[1], vhi2[1]), qv5.w, sumi);
    fold(2);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[0], vhi2[0]), qv6.x, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[1], vhi2[1]), qv6.y, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[0], vhi2[0]), qv6.z, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[1], vhi2[1]), qv6.w, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[0], vhi2[0]), qv7.x, sumi);
    sumi = dp4a_us(ptq1_0_trit_step(vlo2[1], vhi2[1]), qv7.y, sumi);

    uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
    sumi = dp4a_us(ptq1_0_qh_step(vh), qv7.z, sumi);
    sumi = dp4a_us(ptq1_0_qh_step(vh), qv7.w, sumi);
    fold(3);

    uint16_t d_bits = (uint16_t)(wd6 >> 16);
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    return d * acc;
}

// K=2 single-weight-read dot product (0-ULP bit-identical to ptq1_0_dot_soa_blk!, <=96 VGPRs -> 16 waves/SIMD!)
__device__ __forceinline__ void ptq1_0_dot_soa_blk_k2(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 & xb0, const Q8Blk128 & xb1,
        float & out0, float & out1) {
    uint32_t qs0 = w_soa[0 * 32], qs1 = w_soa[1 * 32], qs2 = w_soa[2 * 32], qs3 = w_soa[3 * 32];

    float acc0 = 0.0f, acc1 = 0.0f;
    int s0 = 0, s1 = 0;
    auto fold2 = [&](int k) {
        __half2 ds0 = xb0.ds[k], ds1 = xb1.ds[k];
        acc0 = __fmaf_rn(__low2float(ds0), (float)(s0 - (int)__half_as_short(__high2half(ds0))), acc0);
        acc1 = __fmaf_rn(__low2float(ds1), (float)(s1 - (int)__half_as_short(__high2half(ds1))), acc1);
        s0 = 0; s1 = 0;
    };

    uint32_t vlo[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
        __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
    };
    uint32_t vhi[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
        __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
    };

#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int4 p = *(const int4 *)(&xb0.q[4 * t]);
        int4 q = *(const int4 *)(&xb1.q[4 * t]);
        uint32_t w0 = ptq1_0_trit_step(vlo[0], vhi[0]); s0 = dp4a_us(w0, p.x, s0); s1 = dp4a_us(w0, q.x, s1);
        uint32_t w1 = ptq1_0_trit_step(vlo[1], vhi[1]); s0 = dp4a_us(w1, p.y, s0); s1 = dp4a_us(w1, q.y, s1);
        uint32_t w2 = ptq1_0_trit_step(vlo[2], vhi[2]); s0 = dp4a_us(w2, p.z, s0); s1 = dp4a_us(w2, q.z, s1);
        uint32_t w3 = ptq1_0_trit_step(vlo[3], vhi[3]); s0 = dp4a_us(w3, p.w, s0); s1 = dp4a_us(w3, q.w, s1);
        if (t == 1) { fold2(0); __builtin_amdgcn_sched_barrier(0); }
        if (t == 3) { fold2(1); __builtin_amdgcn_sched_barrier(0); }
    }

    uint32_t qs4 = w_soa[4 * 32], qs5 = w_soa[5 * 32], wd6 = w_soa[6 * 32];
    uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
    uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
    {
        int4 p5 = *(const int4 *)(&xb0.q[20]), q5 = *(const int4 *)(&xb1.q[20]);
        uint32_t w0 = ptq1_0_trit_step(vlo2[0], vhi2[0]); s0 = dp4a_us(w0, p5.x, s0); s1 = dp4a_us(w0, q5.x, s1);
        uint32_t w1 = ptq1_0_trit_step(vlo2[1], vhi2[1]); s0 = dp4a_us(w1, p5.y, s0); s1 = dp4a_us(w1, q5.y, s1);
        uint32_t w2 = ptq1_0_trit_step(vlo2[0], vhi2[0]); s0 = dp4a_us(w2, p5.z, s0); s1 = dp4a_us(w2, q5.z, s1);
        uint32_t w3 = ptq1_0_trit_step(vlo2[1], vhi2[1]); s0 = dp4a_us(w3, p5.w, s0); s1 = dp4a_us(w3, q5.w, s1);
        fold2(2);
        __builtin_amdgcn_sched_barrier(0);
    }
    {
        int4 p6 = *(const int4 *)(&xb0.q[24]), q6 = *(const int4 *)(&xb1.q[24]);
        uint32_t w0 = ptq1_0_trit_step(vlo2[0], vhi2[0]); s0 = dp4a_us(w0, p6.x, s0); s1 = dp4a_us(w0, q6.x, s1);
        uint32_t w1 = ptq1_0_trit_step(vlo2[1], vhi2[1]); s0 = dp4a_us(w1, p6.y, s0); s1 = dp4a_us(w1, q6.y, s1);
        uint32_t w2 = ptq1_0_trit_step(vlo2[0], vhi2[0]); s0 = dp4a_us(w2, p6.z, s0); s1 = dp4a_us(w2, q6.z, s1);
        uint32_t w3 = ptq1_0_trit_step(vlo2[1], vhi2[1]); s0 = dp4a_us(w3, p6.w, s0); s1 = dp4a_us(w3, q6.w, s1);
    }
    {
        int4 p7 = *(const int4 *)(&xb0.q[28]), q7 = *(const int4 *)(&xb1.q[28]);
        uint32_t w0 = ptq1_0_trit_step(vlo2[0], vhi2[0]); s0 = dp4a_us(w0, p7.x, s0); s1 = dp4a_us(w0, q7.x, s1);
        uint32_t w1 = ptq1_0_trit_step(vlo2[1], vhi2[1]); s0 = dp4a_us(w1, p7.y, s0); s1 = dp4a_us(w1, q7.y, s1);
        uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
        uint32_t w2 = ptq1_0_qh_step(vh); s0 = dp4a_us(w2, p7.z, s0); s1 = dp4a_us(w2, q7.z, s1);
        uint32_t w3 = ptq1_0_qh_step(vh); s0 = dp4a_us(w3, p7.w, s0); s1 = dp4a_us(w3, q7.w, s1);
        fold2(3);
    }

    uint16_t d_bits = (uint16_t)(wd6 >> 16);
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    out0 += d * acc0;
    out1 += d * acc1;
}

// K=3 single-weight-read dot product (0-ULP bit-identical to K=1 & K=2, <=96 VGPRs -> 16 waves/SIMD, 0 spills!)
__device__ __forceinline__ void ptq1_0_dot_soa_blk_k3(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 & xb0, const Q8Blk128 & xb1, const Q8Blk128 & xb2,
        float & out0, float & out1, float & out2) {
    uint32_t qs0 = w_soa[0 * 32], qs1 = w_soa[1 * 32], qs2 = w_soa[2 * 32], qs3 = w_soa[3 * 32];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    int s0 = 0, s1 = 0, s2 = 0;
    auto fold3 = [&](int k) {
        __half2 ds0 = xb0.ds[k], ds1 = xb1.ds[k], ds2 = xb2.ds[k];
        acc0 = __fmaf_rn(__low2float(ds0), (float)(s0 - (int)__half_as_short(__high2half(ds0))), acc0);
        acc1 = __fmaf_rn(__low2float(ds1), (float)(s1 - (int)__half_as_short(__high2half(ds1))), acc1);
        acc2 = __fmaf_rn(__low2float(ds2), (float)(s2 - (int)__half_as_short(__high2half(ds2))), acc2);
        s0 = 0; s1 = 0; s2 = 0;
    };

    uint32_t vlo[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
        __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
    };
    uint32_t vhi[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
        __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
    };

#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int b = 4 * t;
        uint32_t w0 = ptq1_0_trit_step(vlo[0], vhi[0]);
        s0 = dp4a_us(w0, xb0.q[b+0], s0); s1 = dp4a_us(w0, xb1.q[b+0], s1); s2 = dp4a_us(w0, xb2.q[b+0], s2);
        uint32_t w1 = ptq1_0_trit_step(vlo[1], vhi[1]);
        s0 = dp4a_us(w1, xb0.q[b+1], s0); s1 = dp4a_us(w1, xb1.q[b+1], s1); s2 = dp4a_us(w1, xb2.q[b+1], s2);
        uint32_t w2 = ptq1_0_trit_step(vlo[2], vhi[2]);
        s0 = dp4a_us(w2, xb0.q[b+2], s0); s1 = dp4a_us(w2, xb1.q[b+2], s1); s2 = dp4a_us(w2, xb2.q[b+2], s2);
        uint32_t w3 = ptq1_0_trit_step(vlo[3], vhi[3]);
        s0 = dp4a_us(w3, xb0.q[b+3], s0); s1 = dp4a_us(w3, xb1.q[b+3], s1); s2 = dp4a_us(w3, xb2.q[b+3], s2);
        if (t == 1) { fold3(0); __builtin_amdgcn_sched_barrier(0); }
        if (t == 3) { fold3(1); __builtin_amdgcn_sched_barrier(0); }
    }
    __builtin_amdgcn_sched_barrier(0);

    uint32_t qs4 = w_soa[4 * 32], qs5 = w_soa[5 * 32];
    uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
    uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
    auto step3 = [&](uint32_t w, int idx) {
        s0 = dp4a_us(w, xb0.q[idx], s0);
        s1 = dp4a_us(w, xb1.q[idx], s1);
        s2 = dp4a_us(w, xb2.q[idx], s2);
    };
    step3(ptq1_0_trit_step(vlo2[0], vhi2[0]), 20);
    step3(ptq1_0_trit_step(vlo2[1], vhi2[1]), 21);
    step3(ptq1_0_trit_step(vlo2[0], vhi2[0]), 22);
    step3(ptq1_0_trit_step(vlo2[1], vhi2[1]), 23);
    fold3(2);
    __builtin_amdgcn_sched_barrier(0);
    step3(ptq1_0_trit_step(vlo2[0], vhi2[0]), 24);
    step3(ptq1_0_trit_step(vlo2[1], vhi2[1]), 25);
    step3(ptq1_0_trit_step(vlo2[0], vhi2[0]), 26);
    step3(ptq1_0_trit_step(vlo2[1], vhi2[1]), 27);
    step3(ptq1_0_trit_step(vlo2[0], vhi2[0]), 28);
    step3(ptq1_0_trit_step(vlo2[1], vhi2[1]), 29);

    uint32_t wd6 = w_soa[6 * 32];
    uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
    step3(ptq1_0_qh_step(vh), 30);
    step3(ptq1_0_qh_step(vh), 31);
    fold3(3);

    uint16_t d_bits = (uint16_t)(wd6 >> 16);
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    out0 += d * acc0;
    out1 += d * acc1;
    out2 += d * acc2;
}

// ============================================================================
// 7. PTQ1_0 GEMV Kernels: K=1, K=2, K=3, Subset (FR-Spec 65K),
//    Fused Gate+Up+SwiGLU (K=1/2/3), Fused Dual/Triple QKV (K=1/2/3)!
// ============================================================================

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_kw_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        float * __restrict__ dst,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk128;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk128 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk;
        kb_end   = min(n_kblk128, kb_start + chunk);
    }
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        acc += ptq1_0_dot_soa_blk(w_soa + tile_base + (size_t)kb * (7 * 32), x_q8[kb]);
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

// FR-Spec Subset-Tile PTQ1_0 LM Head (0-ULP identical to ptq1_0_gemv_kw_kernel<K_WARPS, GEMV_STORE, 1>!)
template <int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_subset_tiles_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        const int32_t  * __restrict__ tile_ids,
        float * __restrict__ dst_compact,
        int n_kblk128) {
    int out_tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    int tile = tile_ids[out_tile];
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        acc += ptq1_0_dot_soa_blk(w_soa + tile_base + (size_t)kb * (7 * 32), x_q8[kb]);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc; __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    dst_compact[(out_tile << 5) + lane] = acc;
}

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_k2_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8,
        float * __restrict__ dst0, float * __restrict__ dst1,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk128;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk128 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk;
        kb_end   = min(n_kblk128, kb_start + chunk);
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k2(w_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], acc0, acc1);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; }
    } else {
        size_t off = (size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row;
        dst0[off] = acc0; dst1[off] = acc1;
    }
}

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_k3_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        float * __restrict__ dst0, float * __restrict__ dst1, float * __restrict__ dst2,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk128;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk128 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk;
        kb_end   = min(n_kblk128, kb_start + chunk);
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k3(w_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], x2_q8[kb], acc0, acc1, acc2);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32], r2[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; r2[w][lane] = acc2; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; acc2 += r2[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; dst2[row] += acc2; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; dst2[row]  = acc2; }
    } else {
        size_t off = (size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row;
        dst0[off] = acc0; dst1[off] = acc1; dst2[off] = acc2;
    }
}

// Fused PTQ1_0 FFN Gate + Up + SwiGLU GEMV (K=1, K=2, K=3 — 0-ULP identical across K=1/2/3!)
// Eliminates 128 kernel launches + 8.9 MB DRAM intermediate per token on 27B!
template <int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void ptq1_0_ffn_swiglu_kw_kernel(
        const uint32_t * __restrict__ w_gate_soa,
        const uint32_t * __restrict__ w_up_soa,
        const Q8Blk128 * __restrict__ x_q8,
        float * __restrict__ out,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
    float acc_g = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        acc_g += ptq1_0_dot_soa_blk(w_gate_soa + tile_base + (size_t)kb * (7 * 32), x_q8[kb]);
    }
    float acc_u = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        acc_u += ptq1_0_dot_soa_blk(w_up_soa + tile_base + (size_t)kb * (7 * 32), x_q8[kb]);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float rg[K_WARPS][32], ru[K_WARPS][32];
        rg[w][lane] = acc_g; ru[w][lane] = acc_u; __syncthreads();
        if (w != 0) return;
        acc_g = 0.0f; acc_u = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc_g += rg[k][lane]; acc_u += ru[k][lane]; }
    }
    out[row] = silu_f(acc_g) * acc_u;
}

template <int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_ffn_swiglu_k2_kernel(
        const uint32_t * __restrict__ w_gate_soa,
        const uint32_t * __restrict__ w_up_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8,
        float * __restrict__ out0, float * __restrict__ out1,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
    float g0 = 0.0f, g1 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k2(w_gate_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], g0, g1);
    }
    float u0 = 0.0f, u1 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k2(w_up_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], u0, u1);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float rg0[K_WARPS][32], rg1[K_WARPS][32], ru0[K_WARPS][32], ru1[K_WARPS][32];
        rg0[w][lane] = g0; rg1[w][lane] = g1; ru0[w][lane] = u0; ru1[w][lane] = u1; __syncthreads();
        if (w != 0) return;
        g0 = 0.0f; g1 = 0.0f; u0 = 0.0f; u1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) {
            g0 += rg0[k][lane]; g1 += rg1[k][lane];
            u0 += ru0[k][lane]; u1 += ru1[k][lane];
        }
    }
    out0[row] = silu_f(g0) * u0;
    out1[row] = silu_f(g1) * u1;
}

template <int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_ffn_swiglu_k3_kernel(
        const uint32_t * __restrict__ w_gate_soa,
        const uint32_t * __restrict__ w_up_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        float * __restrict__ out0, float * __restrict__ out1, float * __restrict__ out2,
        int n_kblk128) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k3(w_gate_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], x2_q8[kb], g0, g1, g2);
    }
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k3(w_up_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], x2_q8[kb], u0, u1, u2);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float s0[K_WARPS][32], s1[K_WARPS][32], s2[K_WARPS][32];
        s0[w][lane] = g0; s1[w][lane] = g1; s2[w][lane] = g2; __syncthreads();
        if (w == 0) {
            g0 = 0.0f; g1 = 0.0f; g2 = 0.0f;
#pragma unroll
            for (int k = 0; k < K_WARPS; ++k) { g0 += s0[k][lane]; g1 += s1[k][lane]; g2 += s2[k][lane]; }
        }
        __syncthreads();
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

// Fused Multi-Matrix PTQ1_0 GEMV (2-way GDN QKV+Gate & 3-way FA Q+K+V, K=1/2/3):
// Zero weight duplication, eliminates 80 kernel launches/token, runs K/V concurrently with Q on all 56 CUs!
template <int K_WARPS, int N_MATS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_multi_kw_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0, float * __restrict__ d1, float * __restrict__ d2,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x_q8, int n_kblk128) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    const uint32_t * w_soa;
    float * dst;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; dst = d0; tile = gtile;
    } else if (N_MATS == 2 || gtile < tiles0 + tiles1) {
        w_soa = w1; dst = d1; tile = gtile - tiles0;
    } else {
        w_soa = w2; dst = d2; tile = gtile - tiles0 - tiles1;
    }
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        acc += ptq1_0_dot_soa_blk(w_soa + tile_base + (size_t)kb * (7 * 32), x_q8[kb]);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc; __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    dst[(tile << 5) + lane] = acc;
}

template <int K_WARPS, int N_MATS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_multi_k2_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0a, float * __restrict__ d0b,
        float * __restrict__ d1a, float * __restrict__ d1b,
        float * __restrict__ d2a, float * __restrict__ d2b,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, int n_kblk128) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    const uint32_t * w_soa;
    float * da, * db;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; da = d0a; db = d0b; tile = gtile;
    } else if (N_MATS == 2 || gtile < tiles0 + tiles1) {
        w_soa = w1; da = d1a; db = d1b; tile = gtile - tiles0;
    } else {
        w_soa = w2; da = d2a; db = d2b; tile = gtile - tiles0 - tiles1;
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k2(w_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], acc0, acc1);
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; }
    }
    int row = (tile << 5) + lane;
    da[row] = acc0; db[row] = acc1;
}

template <int K_WARPS, int N_MATS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_PTQ1_K3_LAUNCH_MIN_WAVES)
void ptq1_0_gemv_multi_k3_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0a, float * __restrict__ d0b, float * __restrict__ d0c,
        float * __restrict__ d1a, float * __restrict__ d1b, float * __restrict__ d1c,
        float * __restrict__ d2a, float * __restrict__ d2b, float * __restrict__ d2c,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8, int n_kblk128) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    const uint32_t * w_soa;
    float * da, * db, * dc;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; da = d0a; db = d0b; dc = d0c; tile = gtile;
    } else if (N_MATS == 2 || gtile < tiles0 + tiles1) {
        w_soa = w1; da = d1a; db = d1b; dc = d1c; tile = gtile - tiles0;
    } else {
        w_soa = w2; da = d2a; db = d2b; dc = d2c; tile = gtile - tiles0 - tiles1;
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk128 * (7 * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk128; kb += K_WARPS) {
        ptq1_0_dot_soa_blk_k3(w_soa + tile_base + (size_t)kb * (7 * 32), x0_q8[kb], x1_q8[kb], x2_q8[kb], acc0, acc1, acc2);
    }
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

// ============================================================================
// 8. Exact Lossless GGML Q4_0 SoA (36 u32 / 256w) K=1 / K=2 / K=3 GEMV
//    (Used by Embedded blk.64 MTP — 0.00% quantization error vs raw Q4_0!)
// ============================================================================

__device__ __forceinline__ float dot_q4_0_g64(
        const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq,
        __half2 ds0, __half2 ds1, float dw0, float dw1) {
    int s0 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv = *(const int4 *)(xq + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        s0 = dp4a_us( p0       & 0x0F0F0F0Fu, qv.x, s0);
        s0 = dp4a_us((p0 >> 4) & 0x0F0F0F0Fu, qv.y, s0);
        s0 = dp4a_us( p1       & 0x0F0F0F0Fu, qv.z, s0);
        s0 = dp4a_us((p1 >> 4) & 0x0F0F0F0Fu, qv.w, s0);
    }
    float acc = (dw0 * __low2float(ds0)) * (float)(s0 - 8 * (int)__half_as_short(__high2half(ds0)));
    int s1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv = *(const int4 *)(xq + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        s1 = dp4a_us( p0       & 0x0F0F0F0Fu, qv.x, s1);
        s1 = dp4a_us((p0 >> 4) & 0x0F0F0F0Fu, qv.y, s1);
        s1 = dp4a_us( p1       & 0x0F0F0F0Fu, qv.z, s1);
        s1 = dp4a_us((p1 >> 4) & 0x0F0F0F0Fu, qv.w, s1);
    }
    return __fmaf_rn(dw1 * __low2float(ds1), (float)(s1 - 8 * (int)__half_as_short(__high2half(ds1))), acc);
}

__device__ __forceinline__ void dot_q4_0_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw0, float dw1, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 p = *(const int4 *)(x0q + k * 4), q = *(const int4 *)(x1q + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, p.x, a0); a1 = dp4a_us(m0, q.x, a1);
        a0 = dp4a_us(m1, p.y, a0); a1 = dp4a_us(m1, q.y, a1);
        a0 = dp4a_us(m2, p.z, a0); a1 = dp4a_us(m2, q.z, a1);
        a0 = dp4a_us(m3, p.w, a0); a1 = dp4a_us(m3, q.w, a1);
    }
    float f0 = (dw0 * __low2float(ds00)) * (float)(a0 - 8 * (int)__half_as_short(__high2half(ds00)));
    float f1 = (dw0 * __low2float(ds10)) * (float)(a1 - 8 * (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 p = *(const int4 *)(x0q + 8 + k * 4), q = *(const int4 *)(x1q + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, p.x, a0); a1 = dp4a_us(m0, q.x, a1);
        a0 = dp4a_us(m1, p.y, a0); a1 = dp4a_us(m1, q.y, a1);
        a0 = dp4a_us(m2, p.z, a0); a1 = dp4a_us(m2, q.z, a1);
        a0 = dp4a_us(m3, p.w, a0); a1 = dp4a_us(m3, q.w, a1);
    }
    out0 += __fmaf_rn(dw1 * __low2float(ds01), (float)(a0 - 8 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), (float)(a1 - 8 * (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void dot_q4_0_g64_k3(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        const int32_t * __restrict__ x2q, __half2 ds20, __half2 ds21,
        float dw0, float dw1, float & out0, float & out1, float & out2) {
    int a0 = 0, a1 = 0, a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int b = k * 4;
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, x0q[b+0], a0); a1 = dp4a_us(m0, x1q[b+0], a1); a2 = dp4a_us(m0, x2q[b+0], a2);
        a0 = dp4a_us(m1, x0q[b+1], a0); a1 = dp4a_us(m1, x1q[b+1], a1); a2 = dp4a_us(m1, x2q[b+1], a2);
        a0 = dp4a_us(m2, x0q[b+2], a0); a1 = dp4a_us(m2, x1q[b+2], a1); a2 = dp4a_us(m2, x2q[b+2], a2);
        a0 = dp4a_us(m3, x0q[b+3], a0); a1 = dp4a_us(m3, x1q[b+3], a1); a2 = dp4a_us(m3, x2q[b+3], a2);
    }
    float f0 = (dw0 * __low2float(ds00)) * (float)(a0 - 8 * (int)__half_as_short(__high2half(ds00)));
    float f1 = (dw0 * __low2float(ds10)) * (float)(a1 - 8 * (int)__half_as_short(__high2half(ds10)));
    float f2 = (dw0 * __low2float(ds20)) * (float)(a2 - 8 * (int)__half_as_short(__high2half(ds20)));
    a0 = 0; a1 = 0; a2 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int b = 8 + k * 4;
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, x0q[b+0], a0); a1 = dp4a_us(m0, x1q[b+0], a1); a2 = dp4a_us(m0, x2q[b+0], a2);
        a0 = dp4a_us(m1, x0q[b+1], a0); a1 = dp4a_us(m1, x1q[b+1], a1); a2 = dp4a_us(m1, x2q[b+1], a2);
        a0 = dp4a_us(m2, x0q[b+2], a0); a1 = dp4a_us(m2, x1q[b+2], a1); a2 = dp4a_us(m2, x2q[b+2], a2);
        a0 = dp4a_us(m3, x0q[b+3], a0); a1 = dp4a_us(m3, x1q[b+3], a1); a2 = dp4a_us(m3, x2q[b+3], a2);
    }
    out0 += __fmaf_rn(dw1 * __low2float(ds01), (float)(a0 - 8 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), (float)(a1 - 8 * (int)__half_as_short(__high2half(ds11))), f1);
    out2 += __fmaf_rn(dw1 * __low2float(ds21), (float)(a2 - 8 * (int)__half_as_short(__high2half(ds21))), f2);
}

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void q4_0_gemv_kw_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        float * __restrict__ dst,
        int n_kblk256) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk; kb_end = min(n_kblk256, kb_start + chunk);
    }
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (36 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (36 * 32);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
            uint32_t dp = wp[(32 + g) * 32];
            __half2 h2 = *reinterpret_cast<const __half2 *>(&dp);
            acc += dot_q4_0_g64(wp + g * 8 * 32, xb.q + (g & 1) * 16,
                                xb.ds[(g & 1) * 2], xb.ds[(g & 1) * 2 + 1],
                                __low2float(h2), __high2float(h2));
        }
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

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_Q4_0_K2_LAUNCH_MIN_WAVES)
void q4_0_gemv_k2_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8,
        float * __restrict__ dst0, float * __restrict__ dst1,
        int n_kblk256) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk; kb_end = min(n_kblk256, kb_start + chunk);
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (36 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (36 * 32);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
            const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
            int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
            uint32_t dp = wp[(32 + g) * 32];
            __half2 h2 = *reinterpret_cast<const __half2 *>(&dp);
            dot_q4_0_g64_k2(wp + g * 8 * 32,
                            xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff + 1],
                            xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff + 1],
                            __low2float(h2), __high2float(h2), acc0, acc1);
        }
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; }
    } else {
        size_t off = (size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row;
        dst0[off] = acc0; dst1[off] = acc1;
    }
}

template <int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_Q4_0_K3_LAUNCH_MIN_WAVES)
void q4_0_gemv_k3_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8, const Q8Blk128 * __restrict__ x2_q8,
        float * __restrict__ dst0, float * __restrict__ dst1, float * __restrict__ dst2,
        int n_kblk256) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    int kb_start = 0, kb_end = n_kblk256;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n_kblk256 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.y * chunk; kb_end = min(n_kblk256, kb_start + chunk);
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (36 * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (36 * 32);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
            const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
            const Q8Blk128 & xb2 = x2_q8[kb * 2 + (g >> 1)];
            int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
            uint32_t dp = wp[(32 + g) * 32];
            __half2 h2 = *reinterpret_cast<const __half2 *>(&dp);
            dot_q4_0_g64_k3(wp + g * 8 * 32,
                            xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff + 1],
                            xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff + 1],
                            xb2.q + qoff, xb2.ds[dsoff], xb2.ds[dsoff + 1],
                            __low2float(h2), __high2float(h2), acc0, acc1, acc2);
        }
    }
    if constexpr (K_WARPS > 1) {
        __shared__ float r0[K_WARPS][32], r1[K_WARPS][32], r2[K_WARPS][32];
        r0[w][lane] = acc0; r1[w][lane] = acc1; r2[w][lane] = acc2; __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += r0[k][lane]; acc1 += r1[k][lane]; acc2 += r2[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; dst2[row] += acc2; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; dst2[row]  = acc2; }
    } else {
        size_t off = (size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row;
        dst0[off] = acc0; dst1[off] = acc1; dst2[off] = acc2;
    }
}

// ============================================================================
// 9. Prefill Helpers for PTQ1_0 & Q4_0:
//    - 1-Barrier Batched FWHT-1024 -> X_i8 [N, W] + X_sc [W/128, N] (ZERO FP16 buf, ZERO atomicMax!)
//    - 1-Barrier Batched GDN Norm+Gate+Perm+FWHT-1024 -> X_i8 + X_sc (ZERO intermediate!)
//    - 1-Barrier Batched SwiGLU+FWHT-1024 -> X_i8 + X_sc
//    - Portable FP16 Dequantizers for PTQ1_0 & Q4_0 (fallback for RDNA 1/2/3/3.5 & --pp-mode fp16/native)
// ============================================================================

// Shared Stage-2 for batched FWHT-1024 -> Per-128-Block INT8 [N, width] + X_sc [width/128, N]
// Also supports coalesced FP16 write when TO_F16 == true!
template <bool TO_F16>
__device__ __forceinline__ void fwht1024_stage2_prefill_store(
        const float s[8][128], int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc,
        __half * __restrict__ dst_f16, int blk1024, int t, int width, int N,
        int tid, int wid, int lane) {
    float a[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = s[h][tid];
    reg_fwht8_scale1024(a);

    if constexpr (TO_F16) {
        __half * yr = dst_f16 + (size_t)t * width + blk1024 * 1024;
#pragma unroll
        for (int h = 0; h < 8; ++h) yr[h * 128 + tid] = __float2half(a[h]);
    } else {
        // Compute per-128-element amax across all 4 warps (wid=0..3) via tiny 128-byte LDS table!
        __shared__ float wmax[8][4];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float wm = warp_reduce_max32(fabsf(a[h]));
            if (lane == 0) wmax[h][wid] = wm;
        }
        __syncthreads();

        int8_t * yr = dst_i8 + (size_t)t * width + blk1024 * 1024;
        int kb_base = blk1024 * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float amax = fmaxf(fmaxf(wmax[h][0], wmax[h][1]), fmaxf(wmax[h][2], wmax[h][3]));
            float d = amax * (1.0f / 127.0f);
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            yr[h * 128 + tid] = (int8_t)max(-127, min(127, (int)rintf(a[h] * inv)));
            if (tid == 0) dst_sc[(size_t)(kb_base + h) * N + t] = d;
        }
    }
}

template <bool APPLY_NORM, bool TO_F16 = false>
__global__ __launch_bounds__(128, 8)
void batched_fwht1024_prefill_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scales,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, __half * __restrict__ dst_f16,
        int width, int N) {
    int blk1024 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float * xr = src_x + (size_t)t * width + blk1024 * 1024;
    const float * nw = APPLY_NORM ? (norm_w + blk1024 * 1024) : nullptr;
    const float * sg = signs + blk1024 * 1024;
    float sc = APPLY_NORM ? d_rms_scales[t] : 1.0f;

    __shared__ float s[8][128];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = h * 128 + sk * 32 + lane;
            v[sk] = APPLY_NORM ? (xr[c] * sc * nw[c] * sg[c]) : (xr[c] * sg[c]);
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h][sk * 32 + lane] = v[sk];
    }
    __syncthreads();
    fwht1024_stage2_prefill_store<TO_F16>(s, dst_i8, dst_sc, dst_f16, blk1024, t, width, N, tid, wid, lane);
}

template <bool PERM_GROUPED, bool TO_F16 = false>
__global__ __launch_bounds__(128, 8)
void batched_gdn_norm_gate_fwht1024_prefill_kernel(
        const float * __restrict__ s_out_raw, const float * __restrict__ z_gate,
        const float * __restrict__ ssm_norm, const float * __restrict__ signs_gdn,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, __half * __restrict__ dst_f16,
        int n_k_heads, int n_v_heads, int N, float eps) {
    int blk1024 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int d_inner = n_v_heads * 128;
    int rep     = n_v_heads / n_k_heads;
    const float * sr_t = s_out_raw + (size_t)t * d_inner;
    const float * zg_t = z_gate    + (size_t)t * d_inner;
    const float * sg_b = signs_gdn + blk1024 * 1024;

    __shared__ float s[8][128];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h_loc = wid * 2 + p;
        int h_out = blk1024 * 8 + h_loc;
        int h_in  = PERM_GROUPED ? ((h_out % rep) * n_k_heads + (h_out / rep)) : h_out;
        const float * ov_p = sr_t + (size_t)h_in * 128;
        const float * zv_p = zg_t + (size_t)h_in * 128;
        float ov[4], ss = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = sk * 32 + lane;
            float x = ov_p[c]; ov[sk] = x; ss = __fmaf_rn(x, x, ss);
        }
        float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 128.0f) + eps);
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = sk * 32 + lane;
            v[sk] = ov[sk] * inv_rms * ssm_norm[c] * silu_f(zv_p[c]) * sg_b[h_loc * 128 + c];
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h_loc][sk * 32 + lane] = v[sk];
    }
    __syncthreads();
    fwht1024_stage2_prefill_store<TO_F16>(s, dst_i8, dst_sc, dst_f16, blk1024, t, d_inner, N, tid, wid, lane);
}

template <bool TO_F16 = false>
__global__ __launch_bounds__(128, 8)
void batched_swiglu_fwht1024_prefill_kernel(
        const float * __restrict__ src_gate, const float * __restrict__ src_up,
        const float * __restrict__ signs,
        int8_t * __restrict__ dst_i8, float * __restrict__ dst_sc, __half * __restrict__ dst_f16,
        int width, int N) {
    int blk1024 = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float * gr = src_gate + (size_t)t * width + blk1024 * 1024;
    const float * ur = src_up   + (size_t)t * width + blk1024 * 1024;
    const float * sg = signs + blk1024 * 1024;

    __shared__ float s[8][128];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = wid * 2 + p;
        float v[4];
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
            int c = h * 128 + sk * 32 + lane;
            v[sk] = silu_f(gr[c]) * ur[c] * sg[c];
        }
        warp_fwht128_4(v, lane);
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) s[h][sk * 32 + lane] = v[sk];
    }
    __syncthreads();
    fwht1024_stage2_prefill_store<TO_F16>(s, dst_i8, dst_sc, dst_f16, blk1024, t, width, N, tid, wid, lane);
}

// Portable FP16 Dequantizer for PTQ1_0 SoA [M/32, K/128, 7, 32] -> row-major FP16 [M, K]
// grid = dim3(mc / 32, K / 128), block = 32 (1 warp per 32 rows x 128 cols!)
__global__ __launch_bounds__(32, 8)
void dequant_ptq1_0_soa_to_f16_kernel(
        const uint32_t * __restrict__ w_soa,
        __half * __restrict__ dst_f16,
        int M_strip, int K, int tile0) {
    int tile = blockIdx.x, kb = blockIdx.y, lane = threadIdx.x;
    int row = (tile << 5) + lane;
    int n128 = K >> 7;
    const uint32_t * wp = w_soa + ((size_t)(tile0 + tile) * n128 + kb) * (7 * 32) + lane;
    uint32_t qs0 = wp[0*32], qs1 = wp[1*32], qs2 = wp[2*32], qs3 = wp[3*32];
    uint32_t qs4 = wp[4*32], qs5 = wp[5*32], wd6 = wp[6*32];
    uint16_t d_bits = (uint16_t)(wd6 >> 16);
    float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));

    __half2 * out2 = (__half2 *)(dst_f16 + (size_t)row * K + kb * 128);
    auto emit4 = [&](int q_idx, uint32_t u4) {
        float f0 = (float)((int)( u4        & 0xFFu) - 1) * d;
        float f1 = (float)((int)((u4 >>  8) & 0xFFu) - 1) * d;
        float f2 = (float)((int)((u4 >> 16) & 0xFFu) - 1) * d;
        float f3 = (float)((int)((u4 >> 24) & 0xFFu) - 1) * d;
        out2[q_idx * 2 + 0] = __floats2half2_rn(f0, f1);
        out2[q_idx * 2 + 1] = __floats2half2_rn(f2, f3);
    };

    uint32_t vlo[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
        __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
    };
    uint32_t vhi[4] = {
        __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
        __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
    };
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        emit4(4*t + 0, ptq1_0_trit_step(vlo[0], vhi[0]));
        emit4(4*t + 1, ptq1_0_trit_step(vlo[1], vhi[1]));
        emit4(4*t + 2, ptq1_0_trit_step(vlo[2], vhi[2]));
        emit4(4*t + 3, ptq1_0_trit_step(vlo[3], vhi[3]));
    }
    uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
    uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        emit4(20 + 2*t + 0, ptq1_0_trit_step(vlo2[0], vhi2[0]));
        emit4(20 + 2*t + 1, ptq1_0_trit_step(vlo2[1], vhi2[1]));
    }
    uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
    emit4(30, ptq1_0_qh_step(vh));
    emit4(31, ptq1_0_qh_step(vh));
}

// ============================================================================
// 10. D1 Hardware-Limit Fused PTQ1_0 -> VGPR Exact Signed INT8 {-1,0,+1} WMMA!
//     (RDNA 4 gfx1200/gfx1201: 128M x 64N GEMM (+ Split-K=2 & Multi-Mat 2/3) + 64M x 64N SwiGLU + 32M x 16N!)
//     - 190..191 VGPRs -> 8 waves/SIMD, 0 VGPR/SGPR Spills, 1 single epilogue per 128K!
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8

static constexpr uint32_t PTQ1_TRIT_TO_I8_LUT = 0x000100FFu; // {0->-1 (0xFF), 1->0 (0x00), 2->+1 (0x01)}

static __device__ __forceinline__ uint32_t ptq1_0_trit_to_i8(uint32_t u4) {
    return __builtin_amdgcn_perm(0u, PTQ1_TRIT_TO_I8_LUT, u4);
}

static __device__ __forceinline__ void ptq1_make_vw_pair(
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        int ln_k, rdna_v2i & vw_top, rdna_v2i & vw_bot) {
    uint32_t a0 = (ln_k == 0) ? c0 : c2;
    uint32_t a1 = (ln_k == 0) ? c1 : c3;
    uint32_t b0 = (ln_k == 0) ? c2 : c0;
    uint32_t b1 = (ln_k == 0) ? c3 : c1;
    uint32_t p0 = __shfl_xor(b0, 16, 32);
    uint32_t p1 = __shfl_xor(b1, 16, 32);
    vw_top = {(int)((ln_k == 0) ? a0 : p0), (int)((ln_k == 0) ? a1 : p1)};
    vw_bot = {(int)((ln_k == 0) ? p0 : a0), (int)((ln_k == 0) ? p1 : a1)};
}

static __device__ __forceinline__ void ptq1_unpack16_qs03(
        uint32_t (&vlo)[4], uint32_t (&vhi)[4], int ln_k,
        rdna_v2i & vw_top, rdna_v2i & vw_bot) {
    uint32_t c0 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo[0], vhi[0]));
    uint32_t c1 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo[1], vhi[1]));
    uint32_t c2 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo[2], vhi[2]));
    uint32_t c3 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo[3], vhi[3]));
    ptq1_make_vw_pair(c0, c1, c2, c3, ln_k, vw_top, vw_bot);
}

static __device__ __forceinline__ void ptq1_unpack16_qs45(
        uint32_t (&vlo2)[2], uint32_t (&vhi2)[2], int ln_k,
        rdna_v2i & vw_top, rdna_v2i & vw_bot) {
    uint32_t c0 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[0], vhi2[0]));
    uint32_t c1 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[1], vhi2[1]));
    uint32_t c2 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[0], vhi2[0]));
    uint32_t c3 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[1], vhi2[1]));
    ptq1_make_vw_pair(c0, c1, c2, c3, ln_k, vw_top, vw_bot);
}

static __device__ __forceinline__ void ptq1_unpack16_qs45_qh(
        uint32_t (&vlo2)[2], uint32_t (&vhi2)[2], uint32_t & vh, int ln_k,
        rdna_v2i & vw_top, rdna_v2i & vw_bot) {
    uint32_t c0 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[0], vhi2[0]));
    uint32_t c1 = ptq1_0_trit_to_i8(ptq1_0_trit_step(vlo2[1], vhi2[1]));
    uint32_t c2 = ptq1_0_trit_to_i8(ptq1_0_qh_step(vh));
    uint32_t c3 = ptq1_0_trit_to_i8(ptq1_0_qh_step(vh));
    ptq1_make_vw_pair(c0, c1, c2, c3, ln_k, vw_top, vw_bot);
}
#endif

// Vectorized float4 Split-K=2 deterministic epilogue reducer for prefill GEMM (0.05 ms on 512x5120!)
__global__ __launch_bounds__(256, 8)
void prefill_splitk2_reduce_f32_kernel(
        const float * __restrict__ P_parts, // [2, N * M]
        float       * __restrict__ Y_f32,   // [N * M]
        size_t n_elems, bool add_residual) {
    size_t idx4 = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t n4   = n_elems >> 2;
    if (idx4 >= n4) return;
    float4 a = ((const float4 *)P_parts)[idx4];
    float4 b = ((const float4 *)(P_parts + n_elems))[idx4];
    float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    float4 * dst = (float4 *)Y_f32;
    if (add_residual) {
        float4 c = dst[idx4];
        dst[idx4] = make_float4(c.x + s.x, c.y + s.y, c.z + s.z, c.w + s.w);
    } else {
        dst[idx4] = s;
    }
}

// D1 Fused PTQ1_0 -> Signed INT8 {-1,0,+1} WMMA GEMM (128M x 64N x 128K, 4 waves, 190 VGPR -> 8 waves/SIMD, 0 spills!)
// Supports SPLIT_K=1/2 (for M=5120 tail-wave elimination) AND N_MAT=1/2/3 (fused QKV+Gate / Q+K+V)!
template <int SPLIT_K = 1, int N_MAT = 1>
__global__ __launch_bounds__(128, 8)
void fused_ptq1_wmma_i8_gemm_kernel(
        const uint32_t * __restrict__ W0_soa, const uint32_t * __restrict__ W1_soa, const uint32_t * __restrict__ W2_soa,
        const int8_t   * __restrict__ X_i8,   // [N, K]
        const float    * __restrict__ X_sc,   // [K/128, N]
        float          * __restrict__ Y0_f32, float * __restrict__ Y1_f32, float * __restrict__ Y2_f32,
        int M0, int M1, int M2, int N, int K, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    const uint32_t * W_soa = W0_soa;
    float * Y_f32 = Y0_f32;
    int M = M0;
    int m_blk_loc = bx;
    if constexpr (N_MAT >= 2) {
        int b0 = M0 >> 7;
        if (bx >= b0) {
            if constexpr (N_MAT == 3) {
                int b1 = M1 >> 7;
                if (bx < b0 + b1) { W_soa = W1_soa; Y_f32 = Y1_f32; M = M1; m_blk_loc = bx - b0; }
                else              { W_soa = W2_soa; Y_f32 = Y2_f32; M = M2; m_blk_loc = bx - b0 - b1; }
            } else {
                W_soa = W1_soa; Y_f32 = Y1_f32; M = M1; m_blk_loc = bx - b0;
            }
        }
    }

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    int m_tile32      = m_blk_loc * 4 + wid;
    int n_blk         = by * N_BLK;
    int max_m_tile32  = (M >> 5) - 1;
    bool m_valid      = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc_top[nt] = {0,0,0,0,0,0,0,0};
        acc_bot[nt] = {0,0,0,0,0,0,0,0};
    }

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    alignas(16) __shared__ float s_xsc[2][N_BLK];

    int n128     = K >> 7;
    int kb_start = 0, kb_end = n128;
    if constexpr (SPLIT_K > 1) {
        int chunk = (n128 + SPLIT_K - 1) / SPLIT_K;
        kb_start = blockIdx.z * chunk;
        kb_end   = min(n128, kb_start + chunk);
    }

    int ln_m     = lane & 15;
    int ln_k     = lane >> 4;
    int col_base = ln_k * 2;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);
    int n_off    = ln_k * 8;

    int x_nr     = tid >> 1;
    int half_k   = tid & 1;
    int swz_st   = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0   = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
    bool xsc_valid = (tid < N_BLK) && (n_blk + tid < N);

    if (kb_start < kb_end) {
        int off0 = kb_start * 128;
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 + off0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + off0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
        if (tid < N_BLK) s_xsc[0][tid] = xsc_valid ? X_sc[(size_t)kb_start * N + n_blk + tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t * w_tile_base = W_soa + ((size_t)safe_m_tile32 * n128) * (7 * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int kb = kb_start; kb < kb_end; ++kb) {
        const uint32_t * wp = w_tile_base + (size_t)kb * (7 * 32);
        uint32_t qs0 = wp[0*32], qs1 = wp[1*32], qs2 = wp[2*32], qs3 = wp[3*32];

        // Prefetch half-1 of current kb (bytes 64..127)
        uint4 x_p0 = make_uint4(0,0,0,0), x_p1 = make_uint4(0,0,0,0);
        if (x_valid0) {
            int off1 = kb * 128 + 64;
            x_p0 = *(const uint4 *)(x_ptr0 + off1 +  0);
            x_p1 = *(const uint4 *)(x_ptr0 + off1 + 16);
        }

        uint32_t vlo[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
            __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
        };
        uint32_t vhi[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
            __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
        };

        rdna_v8i it[NT], ib[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { it[nt] = z; ib[nt] = z; }

        // Half-0 (K=0..63): streamed 32K at a time (190 VGPRs -> 8 waves/SIMD, 0 spills!)
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt0, vwb0);
            ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt1, vwb1);
            int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = s_x[0][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = s_x[0][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt0, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb0, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt0, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb0, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        rdna_v2i vwt4, vwb4;
        ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt4, vwb4);

        s_x[1][x_nr][(0 + half_k) ^ swz_st] = make_uint4(x_p0.x, x_p0.y, x_p1.x, x_p1.y);
        s_x[1][x_nr][(2 + half_k) ^ swz_st] = make_uint4(x_p0.z, x_p0.w, x_p1.z, x_p1.w);
        __syncthreads();

        uint4 xn0 = make_uint4(0,0,0,0), xn1 = make_uint4(0,0,0,0);
        float xsc_next = 0.0f;
        if (kb + 1 < kb_end) {
            if (x_valid0) {
                int offn = (kb + 1) * 128;
                xn0 = *(const uint4 *)(x_ptr0 + offn +  0);
                xn1 = *(const uint4 *)(x_ptr0 + offn + 16);
            }
            if (xsc_valid) xsc_next = X_sc[(size_t)(kb + 1) * N + n_blk + tid];
        }

        uint32_t qs4 = wp[4*32], qs5 = wp[5*32];
        uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
        uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
        {
            rdna_v2i vwt1, vwb1;
            ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vwt1, vwb1);
            int col_p = (col_base + 0) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = s_x[1][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = s_x[1][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt4, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb4, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt4, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb4, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        uint32_t wd6 = wp[6*32];
        {
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vwt0, vwb0);
            uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
            ptq1_unpack16_qs45_qh(vlo2, vhi2, vh, ln_k, vwt1, vwb1);
            int col_p = (col_base + 1) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = s_x[1][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = s_x[1][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt0, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb0, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt0, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb0, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        uint16_t d_bits = (uint16_t)(wd6 >> 16);
        float dw = __half2float(*reinterpret_cast<const __half *>(&d_bits));
        float dw_peer = __shfl_xor(dw, 16, 32);
        float dw_top = (ln_k == 0) ? dw : dw_peer;
        float dw_bot = (ln_k == 0) ? dw_peer : dw;
        int sc_buf = (kb - kb_start) & 1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float4 * xsc4 = (const float4 *)(&s_xsc[sc_buf][nt * 16 + n_off]);
            float4 s0 = xsc4[0], s1 = xsc4[1];
            const float sc[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_top[nt][i] = __fmaf_rn((float)it[nt][i], dw_top * sc[i], acc_top[nt][i]);
                acc_bot[nt][i] = __fmaf_rn((float)ib[nt][i], dw_bot * sc[i], acc_bot[nt][i]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        if (kb + 1 < kb_end) {
            s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(xn0.x, xn0.y, xn1.x, xn1.y);
            s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(xn0.z, xn0.w, xn1.z, xn1.w);
            if (tid < N_BLK) s_xsc[sc_buf ^ 1][tid] = xsc_next;
        }
        __syncthreads();
    }

    if (!m_valid) return;
    int m0 = m_tile32 * 32 + ln_m;
    int m1 = m0 + 16;
    float * y_base = (SPLIT_K > 1) ? (Y_f32 + (size_t)blockIdx.z * ((size_t)N * M)) : Y_f32;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n_base = n_blk + nt * 16 + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gn = n_base + i;
            if (gn < N) {
                float * y_row = y_base + (size_t)gn * M;
                if constexpr (SPLIT_K > 1) {
                    y_row[m0] = acc_top[nt][i]; y_row[m1] = acc_bot[nt][i];
                } else {
                    if (add_residual) { y_row[m0] += acc_top[nt][i]; y_row[m1] += acc_bot[nt][i]; }
                    else              { y_row[m0]  = acc_top[nt][i]; y_row[m1]  = acc_bot[nt][i]; }
                }
            }
        }
    }
#endif
}

// D1 Fused PTQ1_0 Gate + Up -> SwiGLU Exact Signed INT8 WMMA Kernel (64M x 64N x 128K, 4 waves, 191 VGPR -> 8 waves/SIMD, 0 spills!)
// grid = dim3((M + 63) / 64, (N + 63) / 64), block = 128
__global__ __launch_bounds__(128, 8)
void fused_ptq1_wmma_i8_swiglu_kernel(
        const uint32_t * __restrict__ W_gate_soa,
        const uint32_t * __restrict__ W_up_soa,
        const int8_t   * __restrict__ X_i8,
        const float    * __restrict__ X_sc,     // [K/128, N]
        float          * __restrict__ Y_mid_f32,// [N, M]
        int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    int tid   = threadIdx.x;
    int wid   = tid >> 5;
    int is_up = wid >> 1; // 0 = gate, 1 = up
    int wm    = wid & 1;  // 0..1
    int lane  = tid & 31;

    int m_tile32      = bx * 2 + wm;
    int n_blk         = by * N_BLK;
    int max_m_tile32  = (M >> 5) - 1;
    bool m_valid      = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc_top[nt] = {0,0,0,0,0,0,0,0};
        acc_bot[nt] = {0,0,0,0,0,0,0,0};
    }

    alignas(16) __shared__ union {
        struct {
            uint4 s_x[2][N_BLK][4];
            float s_xsc[2][N_BLK];
        } kloop;
        float s_gate[2][16][33];
    } smem;

    int n128     = K >> 7;
    int ln_m     = lane & 15;
    int ln_k     = lane >> 4;
    int col_base = ln_k * 2;
    int swz_ld   = (ln_m & 2) | ((ln_m >> 2) & 1);
    int n_off    = ln_k * 8;

    int x_nr     = tid >> 1;
    int half_k   = tid & 1;
    int swz_st   = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0   = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;

    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        smem.kloop.s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        smem.kloop.s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
    }
    bool xsc_valid = (tid < N_BLK) && (n_blk + tid < N);
    if (tid < N_BLK) smem.kloop.s_xsc[0][tid] = xsc_valid ? X_sc[n_blk + tid] : 0.0f;
    __syncthreads();

    const uint32_t * W_my = (is_up == 0) ? W_gate_soa : W_up_soa;
    const uint32_t * w_tile_base = W_my + ((size_t)safe_m_tile32 * n128) * (7 * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int kb = 0; kb < n128; ++kb) {
        const uint32_t * wp = w_tile_base + (size_t)kb * (7 * 32);
        uint32_t qs0 = wp[0*32], qs1 = wp[1*32], qs2 = wp[2*32], qs3 = wp[3*32];

        uint4 x_p0 = make_uint4(0,0,0,0), x_p1 = make_uint4(0,0,0,0);
        if (x_valid0) {
            int off1 = kb * 128 + 64;
            x_p0 = *(const uint4 *)(x_ptr0 + off1 +  0);
            x_p1 = *(const uint4 *)(x_ptr0 + off1 + 16);
        }

        uint32_t vlo[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
            __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
        };
        uint32_t vhi[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
            __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
        };

        rdna_v8i it[NT], ib[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { it[nt] = z; ib[nt] = z; }

#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt0, vwb0);
            ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt1, vwb1);
            int col_p = (col_base + kp) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = smem.kloop.s_x[0][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = smem.kloop.s_x[0][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt0, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb0, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt0, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb0, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        rdna_v2i vwt4, vwb4;
        ptq1_unpack16_qs03(vlo, vhi, ln_k, vwt4, vwb4);

        smem.kloop.s_x[1][x_nr][(0 + half_k) ^ swz_st] = make_uint4(x_p0.x, x_p0.y, x_p1.x, x_p1.y);
        smem.kloop.s_x[1][x_nr][(2 + half_k) ^ swz_st] = make_uint4(x_p0.z, x_p0.w, x_p1.z, x_p1.w);
        __syncthreads();

        uint4 xn0 = make_uint4(0,0,0,0), xn1 = make_uint4(0,0,0,0);
        float xsc_next = 0.0f;
        if (kb + 1 < n128) {
            if (x_valid0) {
                int offn = (kb + 1) * 128;
                xn0 = *(const uint4 *)(x_ptr0 + offn +  0);
                xn1 = *(const uint4 *)(x_ptr0 + offn + 16);
            }
            if (xsc_valid) xsc_next = X_sc[(size_t)(kb + 1) * N + n_blk + tid];
        }

        uint32_t qs4 = wp[4*32], qs5 = wp[5*32];
        uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
        uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
        {
            rdna_v2i vwt1, vwb1;
            ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vwt1, vwb1);
            int col_p = (col_base + 0) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = smem.kloop.s_x[1][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = smem.kloop.s_x[1][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt4, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb4, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt4, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb4, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        uint32_t wd6 = wp[6*32];
        {
            rdna_v2i vwt0, vwb0, vwt1, vwb1;
            ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vwt0, vwb0);
            uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
            ptq1_unpack16_qs45_qh(vlo2, vhi2, vh, ln_k, vwt1, vwb1);
            int col_p = (col_base + 1) ^ swz_ld;
#pragma unroll
            for (int nb = 0; nb < NT; nb += 2) {
                uint4 x0 = smem.kloop.s_x[1][(nb + 0) * 16 + ln_m][col_p];
                uint4 x1 = smem.kloop.s_x[1][(nb + 1) * 16 + ln_m][col_p];
                rdna_v2i vx0a = {(int)x0.x, (int)x0.y}, vx1a = {(int)x1.x, (int)x1.y};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwt0, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vwb0, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwt0, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vwb0, ib[nb+1], false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                it[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwt1, it[nb+0], false);
                ib[nb+0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vwb1, ib[nb+0], false);
                it[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwt1, it[nb+1], false);
                ib[nb+1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vwb1, ib[nb+1], false);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        uint16_t d_bits = (uint16_t)(wd6 >> 16);
        float dw = __half2float(*reinterpret_cast<const __half *>(&d_bits));
        float dw_peer = __shfl_xor(dw, 16, 32);
        float dw_top = (ln_k == 0) ? dw : dw_peer;
        float dw_bot = (ln_k == 0) ? dw_peer : dw;
        int sc_buf = kb & 1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float4 * xsc4 = (const float4 *)(&smem.kloop.s_xsc[sc_buf][nt * 16 + n_off]);
            float4 s0 = xsc4[0], s1 = xsc4[1];
            const float sc[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_top[nt][i] = __fmaf_rn((float)it[nt][i], dw_top * sc[i], acc_top[nt][i]);
                acc_bot[nt][i] = __fmaf_rn((float)ib[nt][i], dw_bot * sc[i], acc_bot[nt][i]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        if (kb + 1 < n128) {
            smem.kloop.s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(xn0.x, xn0.y, xn1.x, xn1.y);
            smem.kloop.s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(xn0.z, xn0.w, xn1.z, xn1.w);
            if (tid < N_BLK) smem.kloop.s_xsc[sc_buf ^ 1][tid] = xsc_next;
        }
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
                    float g0 = smem.s_gate[wm][n_off + i][ln_m];
                    float g1 = smem.s_gate[wm][n_off + i][ln_m + 16];
                    float * y_row = Y_mid_f32 + (size_t)gn * M;
                    y_row[m0] = silu_f(g0) * acc_top[nt][i];
                    y_row[m1] = silu_f(g1) * acc_bot[nt][i];
                }
            }
        }
        if (nt + 1 < NT) __syncthreads();
    }
#endif
}

// Small-Batch (N <= 16) 32M x 16N 4-Wave Split-K PTQ1_0 Exact INT8 WMMA GEMM (0 CTA barriers in K-loop!)
// grid = dim3(M / 32, 1), block = 128
__global__ __launch_bounds__(128, 6)
void fused_ptq1_wmma_i8_gemm_n16_kernel(
        const uint32_t * __restrict__ W_soa,
        const int8_t   * __restrict__ X_i8,
        const float    * __restrict__ X_sc,     // [K/128, N]
        float          * __restrict__ Y_f32,
        int M, int N, int K, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    int m_tile32 = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    rdna_v8f acc_top = {0,0,0,0,0,0,0,0};
    rdna_v8f acc_bot = {0,0,0,0,0,0,0,0};

    alignas(16) __shared__ union {
        uint4 s_x[4][16][4];     // private 16x64 tile per wave -> 0 CTA barriers in K-loop!
        float s_red[4][16][32];
    } smem;

    int n128 = K >> 7;
    int ln_m = lane & 15, ln_k = lane >> 4;
    int col_base = ln_k * 2, n_off = ln_k * 8;
    int swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1);
    int x_nr = lane >> 1, half_k = lane & 1;
    int swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    bool x_valid = (x_nr < N);
    const int8_t * x_ptr = X_i8 + (size_t)(x_valid ? x_nr : 0) * K + half_k * 32;
    const uint32_t * w_tile_base = W_soa + ((size_t)m_tile32 * n128) * (7 * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int kb = wid; kb < n128; kb += 4) {
        const uint32_t * wp = w_tile_base + (size_t)kb * (7 * 32);
        uint32_t qs0 = wp[0*32], qs1 = wp[1*32], qs2 = wp[2*32], qs3 = wp[3*32];
        uint32_t qs4 = wp[4*32], qs5 = wp[5*32], wd6 = wp[6*32];

        {
            int k0 = kb * 128;
            uint4 v0 = x_valid ? *(const uint4 *)(x_ptr + k0 +  0) : make_uint4(0,0,0,0);
            uint4 v1 = x_valid ? *(const uint4 *)(x_ptr + k0 + 16) : make_uint4(0,0,0,0);
            smem.s_x[wid][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
            smem.s_x[wid][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
            __builtin_amdgcn_wave_barrier();
        }
        uint32_t vlo[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04010400u), __builtin_amdgcn_perm(0, qs1, 0x04010400u),
            __builtin_amdgcn_perm(0, qs2, 0x04010400u), __builtin_amdgcn_perm(0, qs3, 0x04010400u)
        };
        uint32_t vhi[4] = {
            __builtin_amdgcn_perm(0, qs0, 0x04030402u), __builtin_amdgcn_perm(0, qs1, 0x04030402u),
            __builtin_amdgcn_perm(0, qs2, 0x04030402u), __builtin_amdgcn_perm(0, qs3, 0x04030402u)
        };
        rdna_v2i vw_t[4], vw_b[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) ptq1_unpack16_qs03(vlo, vhi, ln_k, vw_t[t], vw_b[t]);
        rdna_v8i gt = z, gb = z;
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
            rdna_v2i vxa = {(int)x0.x, (int)x0.y}, vxb = {(int)x0.z, (int)x0.w};
            gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_t[kp*2+0], gt, false);
            gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_b[kp*2+0], gb, false);
            gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_t[kp*2+1], gt, false);
            gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_b[kp*2+1], gb, false);
        }
        __builtin_amdgcn_wave_barrier();

        {
            int k1 = kb * 128 + 64;
            uint4 v0 = x_valid ? *(const uint4 *)(x_ptr + k1 +  0) : make_uint4(0,0,0,0);
            uint4 v1 = x_valid ? *(const uint4 *)(x_ptr + k1 + 16) : make_uint4(0,0,0,0);
            smem.s_x[wid][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
            smem.s_x[wid][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
            __builtin_amdgcn_wave_barrier();
        }
        ptq1_unpack16_qs03(vlo, vhi, ln_k, vw_t[0], vw_b[0]);
        uint32_t vlo2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04010400u), __builtin_amdgcn_perm(0, qs5, 0x04010400u) };
        uint32_t vhi2[2] = { __builtin_amdgcn_perm(0, qs4, 0x04030402u), __builtin_amdgcn_perm(0, qs5, 0x04030402u) };
        ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vw_t[1], vw_b[1]);
        ptq1_unpack16_qs45(vlo2, vhi2, ln_k, vw_t[2], vw_b[2]);
        uint32_t vh = (wd6 & 0x00FFu) | ((wd6 & 0xFF00u) << 8);
        ptq1_unpack16_qs45_qh(vlo2, vhi2, vh, ln_k, vw_t[3], vw_b[3]);
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            uint4 x0 = smem.s_x[wid][ln_m][(col_base + kp) ^ swz_ld];
            rdna_v2i vxa = {(int)x0.x, (int)x0.y}, vxb = {(int)x0.z, (int)x0.w};
            gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_t[kp*2+0], gt, false);
            gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxa, true, vw_b[kp*2+0], gb, false);
            gt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_t[kp*2+1], gt, false);
            gb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vxb, true, vw_b[kp*2+1], gb, false);
        }

        uint16_t d_bits = (uint16_t)(wd6 >> 16);
        float dw = __half2float(*reinterpret_cast<const __half *>(&d_bits));
        float dw_peer = __shfl_xor(dw, 16, 32);
        float dw_top = (ln_k == 0) ? dw : dw_peer;
        float dw_bot = (ln_k == 0) ? dw_peer : dw;
        const float * xsc = X_sc + (size_t)kb * N + n_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sc_i = (n_off + i < N) ? xsc[i] : 0.0f;
            acc_top[i] = __fmaf_rn((float)gt[i], dw_top * sc_i, acc_top[i]);
            acc_bot[i] = __fmaf_rn((float)gb[i], dw_bot * sc_i, acc_bot[i]);
        }
        __builtin_amdgcn_wave_barrier();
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
            float sum = (smem.s_red[0][gn][lane] + smem.s_red[1][gn][lane])
                      + (smem.s_red[2][gn][lane] + smem.s_red[3][gn][lane]);
            float * dst = Y_f32 + (size_t)gn * M + m_tile32 * 32 + lane;
            if (add_residual) *dst += sum; else *dst = sum;
        }
    }
#endif
}

// ============================================================================
// 11. Exact Fused GGML Q4_0 -> VGPR INT8 WMMA GEMM (128M x 64N, per-group-64 X_sc)
//     Accelerates Embedded blk.64 MTP KV Prefill Warmup (~0.7 ms / 512 tokens!)
// ============================================================================
__global__ __launch_bounds__(128, 3)
void fused_q4_0_wmma_i8_gemm_kernel(
        const uint32_t * __restrict__ W_soa,  // [M/32, K/256, 36, 32]
        const int8_t   * __restrict__ X_i8,   // [N, K]
        const float    * __restrict__ X_sc,   // [K/64, N]
        float          * __restrict__ Y_f32,  // [N, M]
        int M, int N, int K, bool add_residual) {
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_HAS_HW_FP8
    constexpr int NT = 4;
    constexpr int N_BLK = 64;

    int bx = blockIdx.x, by = blockIdx.y;
    rdna_swizzle_tile_mn(bx, by);

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int m_tile32 = bx * 4 + wid, n_blk = by * N_BLK;
    int max_m_tile32 = (M >> 5) - 1;
    bool m_valid = (m_tile32 <= max_m_tile32);
    int safe_m_tile32 = m_valid ? m_tile32 : max_m_tile32;

    rdna_v8f acc_top[NT], acc_bot[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc_top[nt] = {0,0,0,0,0,0,0,0}; acc_bot[nt] = {0,0,0,0,0,0,0,0}; }

    alignas(16) __shared__ uint4 s_x[2][N_BLK][4];
    __shared__ float s_xsc[2][N_BLK];

    int n256 = K >> 8;
    int ln_m = lane & 15, ln_k = lane >> 4;
    int col_base = ln_k * 2, swz_ld = (ln_m & 2) | ((ln_m >> 2) & 1), n_off = ln_k * 8;
    int x_nr = tid >> 1, half_k = tid & 1, swz_st = (x_nr & 2) | ((x_nr >> 2) & 1);
    int gn_ld0 = n_blk + x_nr;
    bool x_valid0 = (gn_ld0 < N);
    const int8_t * x_ptr0 = X_i8 + (size_t)(x_valid0 ? gn_ld0 : 0) * K + half_k * 32;
    {
        uint4 v0 = x_valid0 ? *(const uint4 *)(x_ptr0 +  0) : make_uint4(0,0,0,0);
        uint4 v1 = x_valid0 ? *(const uint4 *)(x_ptr0 + 16) : make_uint4(0,0,0,0);
        s_x[0][x_nr][(0 + half_k) ^ swz_st] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        s_x[0][x_nr][(2 + half_k) ^ swz_st] = make_uint4(v0.z, v0.w, v1.z, v1.w);
    }
    bool xsc_valid = (tid < N_BLK) && (n_blk + tid < N);
    if (tid < N_BLK) s_xsc[0][tid] = xsc_valid ? X_sc[n_blk + tid] : 0.0f;
    __syncthreads();

    int total_g = n256 * 4;
    int buf = 0;
    const uint32_t * w_tile_base = W_soa + ((size_t)safe_m_tile32 * n256) * (36 * 32) + lane;
    const rdna_v8i z = {0,0,0,0,0,0,0,0};

#pragma nounroll
    for (int gi = 0; gi < total_g; ++gi) {
        int kb = gi >> 2, g = gi & 3;
        uint4 xp0 = make_uint4(0,0,0,0), xp1 = make_uint4(0,0,0,0);
        float xsc_p = 0.0f;
        if (gi + 1 < total_g) {
            int next_k = (gi + 1) * 64;
            if (x_valid0) {
                xp0 = *(const uint4 *)(x_ptr0 + next_k +  0);
                xp1 = *(const uint4 *)(x_ptr0 + next_k + 16);
            }
            if (xsc_valid) xsc_p = X_sc[(size_t)(gi + 1) * N + n_blk + tid];
        }

        const uint32_t * wp = w_tile_base + (size_t)kb * (36 * 32) + g * (8 * 32);
        rdna_v2i vw_t[4], vw_b[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t p0 = wp[(ks * 2 + 0) * 32], p1 = wp[(ks * 2 + 1) * 32];
            ptq1_make_vw_pair(
                rdna_unpack_q4i_4_to_i8( p0       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8((p0 >> 4) & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8( p1       & 0x0F0F0F0Fu),
                rdna_unpack_q4i_4_to_i8((p1 >> 4) & 0x0F0F0F0Fu),
                ln_k, vw_t[ks], vw_b[ks]);
        }

        uint32_t dp = w_tile_base[(size_t)kb * (36 * 32) + (32 + g) * 32];
        __half2 h2 = *reinterpret_cast<const __half2 *>(&dp);
        float dw0 = __low2float(h2), dw1 = __high2float(h2);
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
                gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_t[kp*2+0], gt0, false);
                gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0a, true, vw_b[kp*2+0], gb0, false);
                gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_t[kp*2+0], gt1, false);
                gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1a, true, vw_b[kp*2+0], gb1, false);
                rdna_v2i vx0b = {(int)x0.z, (int)x0.w}, vx1b = {(int)x1.z, (int)x1.w};
                gt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_t[kp*2+1], gt0, false);
                gb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0b, true, vw_b[kp*2+1], gb0, false);
                gt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_t[kp*2+1], gt1, false);
                gb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1b, true, vw_b[kp*2+1], gb1, false);
                float dwt = (kp == 0) ? dw_t0 : dw_t1;
                float dwb = (kp == 0) ? dw_b0 : dw_b1;
                const float * xsc0 = &s_xsc[buf][(nb + 0) * 16 + n_off];
                const float * xsc1 = &s_xsc[buf][(nb + 1) * 16 + n_off];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float s0 = xsc0[i], s1 = xsc1[i];
                    acc_top[nb+0][i] = __fmaf_rn((float)gt0[i], dwt * s0, acc_top[nb+0][i]);
                    acc_bot[nb+0][i] = __fmaf_rn((float)gb0[i], dwb * s0, acc_bot[nb+0][i]);
                    acc_top[nb+1][i] = __fmaf_rn((float)gt1[i], dwt * s1, acc_top[nb+1][i]);
                    acc_bot[nb+1][i] = __fmaf_rn((float)gb1[i], dwb * s1, acc_bot[nb+1][i]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (gi + 1 < total_g) {
            int nbuf = buf ^ 1;
            s_x[nbuf][x_nr][(0 + half_k) ^ swz_st] = make_uint4(xp0.x, xp0.y, xp1.x, xp1.y);
            s_x[nbuf][x_nr][(2 + half_k) ^ swz_st] = make_uint4(xp0.z, xp0.w, xp1.z, xp1.w);
            if (tid < N_BLK) s_xsc[nbuf][tid] = xsc_p;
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
                if (add_residual) { y_row[m0] += acc_top[nt][i]; y_row[m1] += acc_bot[nt][i]; }
                else              { y_row[m0]  = acc_top[nt][i]; y_row[m1]  = acc_bot[nt][i]; }
            }
        }
    }
#endif
}
