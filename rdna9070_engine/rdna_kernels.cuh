#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"

struct __align__(16) Q8Blk128 {
    int32_t q[32];
    __half2 ds[4];
};
static_assert(sizeof(Q8Blk128) == 144, "Q8Blk128 must be 144 bytes");

static constexpr int KV_PAGE_SIZE = 16;
static constexpr int FA_SPLIT_KV  = 64;
static constexpr int RDNA_MAX_FOCUS_SPANS = 16;

enum KVMode { KV_Q8_0 = 0, KV_RDNA2 = 1, KV_RDNA2_K4 = 2 };

// Inference-time PASTA Attention Steering table (read-time additive logit bias on selected FA layers).
// Strictly applies ONLY when q_pos >= max(span.end, span.min_q_pos) && span.start <= k_pos < span.end
// so KV cache entries strictly preceding min(min_q_pos) (e.g., the shared System Prompt prefix including
// ChatML footer tokens) are NEVER mutated and Host-RAM checkpoints at pos <= min(min_q_pos) remain
// bit-exact across boost values (checkpoints beyond min_q_pos are keyed by causally active focus spans).
// Stored in fixed device scratch -> HIP-Graph safe!
struct __align__(16) AttnFocusSpan {
    int32_t start;       // inclusive KV token index (skip pos 0..3 Attention Sink!)
    int32_t end;         // exclusive KV token index (end > start)
    float   boost_log2;  // additive logit bias in base-2 log space (= boost_ln * LOG2E)
    int32_t min_q_pos;   // minimum query position where this span activates (>= end; 0/legacy -> end)
};
static_assert(sizeof(AttnFocusSpan) == 16, "AttnFocusSpan must be 16 bytes");

struct __align__(16) AttnFocusTable {
    int32_t  n_spans;           // 0..RDNA_MAX_FOCUS_SPANS (0 = disabled -> 0.00% overhead!)
    uint32_t layer_mask_lo;     // bit i = apply at FA layer index i (0..31)
    uint32_t layer_mask_hi;     // bit (i-32) = apply at FA layer index i (32..63)
    float    len_comp_gamma_ln; // optional length-dilution slope gamma (natural-log units; * log2(L/L0) == gamma*LOG2E*ln(L/L0)!)
    float    ref_len;           // reference sequence length L0 (>= 1.0f, default 1024.0f)
    float    max_boost_log2;    // hard upper clamp in base-2 log space (= max_boost_ln * LOG2E)
    int32_t  _pad0;
    int32_t  _pad1;
    AttnFocusSpan spans[RDNA_MAX_FOCUS_SPANS];
};
static_assert(sizeof(AttnFocusTable) == 288, "AttnFocusTable must be 288 bytes");

__device__ __forceinline__ bool attn_focus_layer_active(
        const AttnFocusTable * __restrict__ f, int fa_layer_idx) {
    if (f == nullptr) return false;
    if (f->n_spans <= 0) return false;
    if (fa_layer_idx < 0 || fa_layer_idx >= 64) return false;
    uint32_t mask = (fa_layer_idx < 32) ? f->layer_mask_lo : f->layer_mask_hi;
    return ((mask >> (fa_layer_idx & 31)) & 1u) != 0u;
}

__device__ __forceinline__ bool attn_focus_page_active(
        const AttnFocusTable * __restrict__ f, int pg_pos0, int pg_pos1, int query_pos_max) {
    int n = f->n_spans;
    if (n > RDNA_MAX_FOCUS_SPANS) n = RDNA_MAX_FOCUS_SPANS;
    for (int i = 0; i < n; ++i) {
        int s0 = f->spans[i].start;
        int s1 = f->spans[i].end;
        int mq = (f->spans[i].min_q_pos > s1) ? f->spans[i].min_q_pos : s1;
        if (s0 < pg_pos1 && s1 > pg_pos0 && query_pos_max >= mq) return true;
    }
    return false;
}

__device__ __forceinline__ float attn_focus_bias_log2(
        const AttnFocusTable * __restrict__ f, int k_pos, int q_pos) {
    int n = f->n_spans;
    if (n > RDNA_MAX_FOCUS_SPANS) n = RDNA_MAX_FOCUS_SPANS;
    float best = 0.0f;
    bool hit = false;
    for (int i = 0; i < n; ++i) {
        int s0 = f->spans[i].start;
        int s1 = f->spans[i].end;
        int mq = (f->spans[i].min_q_pos > s1) ? f->spans[i].min_q_pos : s1;
        if (q_pos >= mq && k_pos >= s0 && k_pos < s1) {
            float b = f->spans[i].boost_log2;
            if (!hit || b > best) { best = b; hit = true; }
        }
    }
    if (!hit || best <= 0.0f) return 0.0f;
    float gamma = f->len_comp_gamma_ln;
    if (gamma > 0.0f) {
        float ref = fmaxf(1.0f, f->ref_len);
        float ratio = (float)(q_pos + 1) / ref;
        if (ratio > 1.0f) {
            // Exact identity: (gamma_ln * ln(ratio)) * log2(e) == gamma_ln * log2(ratio)
            best += gamma * log2f(ratio);
        }
    }
    float cap = f->max_boost_log2;
    if (cap > 0.0f && best > cap) best = cap;
    return best;
}

struct __align__(16) KVQ8HeadTok {
    int8_t qs[256];
    __half d[8];
};
static_assert(sizeof(KVQ8HeadTok) == 272, "KVQ8HeadTok must be 272 bytes");

// RDNA-KV2 (Rotated Lloyd-Max Gaussian 2-bit, g=64): 72 bytes / head-tok (2.25 bpe, 3.78x < Q8_0, 7.11x < FP16!)
// Each lane holds 8 dims [lane*8..lane*8+7] packed in 1 uint16_t -> single coalesced 64B cacheline load across Wave32!
struct __align__(8) KVRDNA2HeadTok {
    uint16_t qs[32];
    __half   d[4];
};
static_assert(sizeof(KVRDNA2HeadTok) == 72, "KVRDNA2HeadTok must be 72 bytes");

// RDNA-KV4 (Rotated Symmetric Signed 4-bit {-7..+7}, g=64): 136 bytes / head-tok (4.25 bpe)
// Used for Keys in --kv rdna2_k4 (avg K+V = 104 B = 3.25 bpe, 2.62x < Q8_0, near-FP16 attention fidelity!)
struct __align__(8) KVRDNA4HeadTok {
    uint32_t qs[32];
    __half   d[4];
};
static_assert(sizeof(KVRDNA4HeadTok) == 136, "KVRDNA4HeadTok must be 136 bytes");

static constexpr float LM2_LO = 0.45278003f;
static constexpr float LM2_HI = 1.51041761f;
static constexpr float LM2_TH = 0.98159882f;

__device__ __host__ __forceinline__ float kv_rht_sign(int d) {
    uint32_t h = (uint32_t)(d + 1) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float grp8_reduce_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}
__device__ __forceinline__ float grp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// Zero-barrier, zero-LDS in-register 256-point normalized FWHT on 1 Wave32 warp (8 elems/lane)!
__device__ __forceinline__ void warp_fwht256(float (&v)[8], int lane) {
    float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
    float t4 = v[4] + v[5], t5 = v[4] - v[5], t6 = v[6] + v[7], t7 = v[6] - v[7];
    float u0 = t0 + t2, u2 = t0 - t2, u1 = t1 + t3, u3 = t1 - t3;
    float u4 = t4 + t6, u6 = t4 - t6, u5 = t5 + t7, u7 = t5 - t7;
    v[0] = u0 + u4; v[4] = u0 - u4; v[1] = u1 + u5; v[5] = u1 - u5;
    v[2] = u2 + u6; v[6] = u2 - u6; v[3] = u3 + u7; v[7] = u3 - u7;
#pragma unroll
    for (int lb = 1; lb <= 16; lb <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float pr = __shfl_xor(v[j], lb, 32);
            v[j] = (lane & lb) ? (pr - v[j]) : (v[j] + pr);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

__device__ __forceinline__ void quant_store_rdna2(const float (&x)[8], int lane, KVRDNA2HeadTok & dst) {
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = __fmaf_rn(x[j], x[j], ss);
    float rms = sqrtf(grp8_reduce_sum(ss) * (1.0f / 64.0f));
    if (rms < 1e-12f) {
        dst.qs[lane] = 0;
        if ((lane & 7) == 0) dst.d[lane >> 3] = __float2half(0.0f);
        return;
    }
    // 2-iteration exact alternating Lloyd-Max per 64-dim group (0 barriers, ~20 cycles!)
    float d_opt = rms;
    uint32_t code = 0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        float th = LM2_TH * d_opt;
        float num = 0.0f, den = 0.0f;
        code = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float ax = fabsf(x[j]);
            uint32_t sgn = (x[j] < 0.0f) ? 1u : 0u;
            uint32_t mag = (ax >= th) ? 1u : 0u;
            code |= (((sgn << 1) | mag) << (2 * j));
            float c = mag ? LM2_HI : LM2_LO;
            num = __fmaf_rn(ax, c, num);
            den = __fmaf_rn(c, c, den);
        }
        d_opt = grp8_reduce_sum(num) / grp8_reduce_sum(den);
    }
    dst.qs[lane] = (uint16_t)code;
    if ((lane & 7) == 0) dst.d[lane >> 3] = __float2half(d_opt);
}

__device__ __forceinline__ void quant_store_rdna4(const float (&x)[8], int lane, KVRDNA4HeadTok & dst) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[j]));
    amax = grp8_reduce_max(amax);
    if (amax < 1e-12f) {
        dst.qs[lane] = 0x88888888u; // all zeros (q=0 -> 0+8=8)
        if ((lane & 7) == 0) dst.d[lane >> 3] = __float2half(0.0f);
        return;
    }
    float d = amax * (1.0f / 7.0f);
    float inv_d = 7.0f / amax;
    // Byte-interleaved nibble packing: byte b holds (q[b]+8) in low nibble and (q[4+b]+8) in high nibble!
    // Enables 1-cycle (kb & 0x0F0F0F0F) / ((kb >> 4) & 0x0F0F0F0F) + sudot4 in Split-KV decode!
    uint32_t code = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = max(-7, min(7, (int)rintf(x[j] * inv_d)));
        int q1 = max(-7, min(7, (int)rintf(x[j + 4] * inv_d)));
        code |= ((uint32_t)((q0 + 8) | ((q1 + 8) << 4)) << (8 * j));
    }
    dst.qs[lane] = code;
    if ((lane & 7) == 0) dst.d[lane >> 3] = __float2half(d);
}

__device__ __forceinline__ float warp_reduce_sum32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
__device__ __forceinline__ int warp_reduce_sum32_i(int v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
__device__ __forceinline__ float warp_reduce_max32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
// dp4a_us and dp4a_ss are provided by rdna_isa.cuh (sudot4 on RDNA 3/3.5/4, 1-cycle sdot4 on RDNA 2, scalar on RDNA 1)
__device__ __forceinline__ float decode_e4m4_rel(uint32_t sc_byte) {
    // E4M4 bias=8 -> FP32 exp bias 127 - 8 = 119 -> exact bit-match with Python quantize_e4m4_tensor!
    return (sc_byte == 0u) ? 0.0f : __uint_as_float((sc_byte << 19) + (119u << 23));
}
__device__ __forceinline__ uint32_t sign4_to_xormask(uint32_t sgn4) {
    // Zero quarter-rate v_mul_lo_u32: 1 full-rate v_mul_u32_u24 + shift/sub (exact for all sgn4 in 0..15!)
    uint32_t b = __umul24(sgn4, 0x00204081u) & 0x01010101u;
    return (b << 8) - b;
}

// ============================================================================
// 1. Token Embedding Lookup (supports ALL 4 RDNA formats!) + Inv FWHT-512 + signs
// grid = n_embd / 512 CTAs of 128 threads (4 warps; each warp handles 128 elems!)
// ============================================================================
__global__ __launch_bounds__(128, 8)
void embed_rdna_inv_fwht512_kernel(
        const uint32_t * __restrict__ emb_raw,
        uint32_t emb_type,
        float t_scale,
        int n_embd,
        const int32_t * __restrict__ d_tok,
        const float * __restrict__ signs,
        const uint32_t * __restrict__ lut32,
        const uint32_t * __restrict__ shape16,
        float * __restrict__ x_out) {
    int blk512 = blockIdx.x;
    int tid = threadIdx.x;    // 0..127 (4 warps)
    int warp_id = tid >> 5;   // 0..3
    int lane = tid & 31;      // 0..31

    int tok = *d_tok;
    int nw = rdna_words_per_256(emb_type);
    int n256_row = n_embd / 256;
    const uint32_t * row_base = emb_raw + ((size_t)tok * n256_row + blk512 * 2) * nw;

    // Decode 512 elements into shared memory s[0..511]:
    // 2 blocks of 256 -> block b256 = warp_id >> 1 (0 or 1), half128 = warp_id & 1 (0 or 1)
    // Within each half128 (2 groups of 64): lane 0..15 handles group g0 (4 elems/lane), lane 16..31 handles group g1 (4 elems/lane)!
    __shared__ float s[512];
    int b256 = warp_id >> 1;
    int grp64 = (warp_id & 1) * 2 + (lane >> 4); // 0..3 within this 256-blk
    int c16 = lane & 15;                         // 0..15 (16 x 4-weight groups = 64 weights)
    const uint32_t * blk = row_base + (size_t)b256 * nw;
    int out_off = b256 * 256 + grp64 * 64 + c16 * 4;

    if (emb_type >= RDNA_TYPE_Q4A && emb_type <= RDNA_TYPE_Q3A) {
        int half32 = c16 >> 3;           // 0 or 1 inside grp64
        int q8     = c16 & 7;            // 0..7 quads inside 32w sub-block
        int h8     = grp64 * 2 + half32; // 0..7 sub-blocks inside 256w block
        int nc = (emb_type == RDNA_TYPE_Q4A) ? 32 : (emb_type == RDNA_TYPE_Q6I ? 48 : (emb_type == RDNA_TYPE_Q5A ? 40 : 24));
        uint32_t sc_w = blk[nc + (h8 >> 2)];
        float dw32 = decode_e4m4_rel((sc_w >> ((h8 & 3) * 8)) & 0xFFu) * t_scale;
        if (emb_type == RDNA_TYPE_Q6I) {
            int base = grp64 * 12 + half32 * 6;
            uint32_t lo = blk[base + (q8 >> 1)];
            uint32_t hi = blk[base + 4 + (q8 >> 2)];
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
                uint32_t p = blk[grp64 * 8 + (c16 >> 1)];
                int qidx = c16 & 1;
                float zf = (float)z_u8 * 0.125f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t q = (p >> (j * 8 + qidx * 4)) & 0xFu;
                    s[out_off + j] = ((float)q - zf) * dw32;
                }
            } else if (emb_type == RDNA_TYPE_Q5A) {
                int base = grp64 * 10 + half32 * 5;
                uint32_t lo = blk[base + (q8 >> 1)];
                uint32_t hi = blk[base + 4];
                int lo_sh = (q8 & 1) * 4;
                float zf = (float)z_u8 * 0.25f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u5 = ((lo >> (j * 8 + lo_sh)) & 0xFu) | (((hi >> (j * 8 + q8)) & 0x1u) << 4);
                    s[out_off + j] = ((float)u5 - zf) * dw32;
                }
            } else { // RDNA_TYPE_Q3A
                int base = grp64 * 6 + half32 * 3;
                uint32_t A = blk[base + 0], B = blk[base + 1], C = blk[base + 2];
                uint32_t sel;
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
                for (int j = 0; j < 4; ++j) {
                    uint32_t u3 = (sel >> (j * 8)) & 0x7u;
                    s[out_off + j] = ((float)u3 - zf) * dw32;
                }
            }
        }
    } else {
    uint32_t sc4 = blk[nw - 1];
    float dw = decode_e4m4_rel((sc4 >> (grp64 * 8)) & 0xFFu) * t_scale;

    if (emb_type == RDNA_TYPE_V4_64) {
        uint32_t w0 = blk[grp64 * 3 + 0], w1 = blk[grp64 * 3 + 1], w2 = blk[grp64 * 3 + 2];
        uint32_t idx = (c16 < 6) ? ((w0 >> (5 * c16)) & 31u)
                     : (c16 < 12) ? ((w1 >> (5 * (c16 - 6))) & 31u)
                                  : ((w2 >> (5 * (c16 - 12))) & 31u);
        uint32_t sgn = (c16 < 12) ? ((w2 >> (20 + c16)) & 1u)
                     : (c16 < 14) ? ((w0 >> (30 + (c16 - 12))) & 1u)
                                  : ((w1 >> (30 + (c16 - 14))) & 1u);
        uint32_t b4 = lut32[idx];
        float sf = sgn ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int8_t bv = (int8_t)((b4 >> (8 * j)) & 0xFFu);
            s[out_off + j] = sf * (2.0f * (float)bv + 1.0f) * dw;
        }
    } else if (emb_type == RDNA_TYPE_Q2U) {
        uint32_t p = blk[grp64 * 4 + (c16 >> 2)];
        int qidx = c16 & 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q = (p >> (j * 8 + qidx * 2)) & 3u;
            s[out_off + j] = (2.0f * (float)q - 3.0f) * dw;
        }
    } else if (emb_type == RDNA_TYPE_S4_8B) {
        uint32_t p = blk[grp64 * 4 + (c16 >> 2)];
        uint32_t code = (p >> ((c16 & 3) * 8)) & 0xFFu;
        uint32_t sh4 = shape16[code & 0xFu];
        uint32_t sgn4 = code >> 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t bv = (uint8_t)((sh4 >> (8 * j)) & 0xFFu);
            float sf = ((sgn4 >> j) & 1u) ? -1.0f : 1.0f;
            s[out_off + j] = sf * (2.0f * (float)bv + 1.0f) * dw;
        }
    } else if (emb_type == RDNA_TYPE_Q3G_PERM) {
        // 8-level symmetric Gaussian Lloyd-Max int8 LUT {-127,-79,-45,-15,+15,+45,+79,+127} via 1-cycle v_perm_b32!
        constexpr uint32_t Q3G_LO = 0xF1D3B181u;
        constexpr uint32_t Q3G_HI = 0x7F4F2D0Fu;
        int half = c16 >> 3;        // 0 or 1 (32 weights per half, packed in 3 u32: A, B, C)
        int q8   = c16 & 7;         // 0..7 (8 quads per 32 weights)
        uint32_t A = blk[grp64 * 6 + half * 3 + 0];
        uint32_t B = blk[grp64 * 6 + half * 3 + 1];
        uint32_t C = blk[grp64 * 6 + half * 3 + 2];
        uint32_t sel;
        if      (q8 == 0) sel =  A       & 0x07070707u;
        else if (q8 == 1) sel = (A >> 3) & 0x07070707u;
        else if (q8 == 2) sel =  B       & 0x07070707u;
        else if (q8 == 3) sel = (B >> 3) & 0x07070707u;
        else if (q8 == 4) sel =  C       & 0x07070707u;
        else if (q8 == 5) sel = (C >> 3) & 0x07070707u;
        else if (q8 == 6) sel = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
        else              sel = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
        uint32_t w4 = __builtin_amdgcn_perm(Q3G_HI, Q3G_LO, sel);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[out_off + j] = (float)(int8_t)((w4 >> (8 * j)) & 0xFFu) * dw;
        }
    } else if (emb_type == RDNA_TYPE_Q8I) {
        uint32_t w4 = blk[grp64 * 16 + c16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[out_off + j] = (float)(int8_t)((w4 >> (8 * j)) & 0xFFu) * dw;
        }
    } else { // RDNA_TYPE_Q4I
        uint32_t p = blk[grp64 * 8 + (c16 >> 1)];
        int qidx = c16 & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q = (p >> (j * 8 + qidx * 4)) & 0xFu;
            s[out_off + j] = ((float)q - 8.0f) * dw;
        }
    }
    }
    __syncthreads();

    // Normalized 512-pt FWHT in 1 extra barrier!
    float v0 = s[0 * 128 + tid], v1 = s[1 * 128 + tid], v2 = s[2 * 128 + tid], v3 = s[3 * 128 + tid];
    float x0 = v0 + v2, x2 = v0 - v2, x1 = v1 + v3, x3 = v1 - v3;
    s[0 * 128 + tid] = x0 + x1; s[1 * 128 + tid] = x0 - x1;
    s[2 * 128 + tid] = x2 + x3; s[3 * 128 + tid] = x2 - x3;
    __syncthreads();

    float u0 = s[warp_id * 128 + 0 * 32 + lane], u1 = s[warp_id * 128 + 1 * 32 + lane];
    float u2 = s[warp_id * 128 + 2 * 32 + lane], u3 = s[warp_id * 128 + 3 * 32 + lane];
    float t0 = u0 + u2, t2 = u0 - u2, t1 = u1 + u3, t3 = u1 - u3;
    float sub[4] = { t0 + t1, t0 - t1, t2 + t3, t2 - t3 };
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) {
            float pr = __shfl_xor(val, st, 32);
            val = (lane & st) ? (pr - val) : (val + pr);
        }
        int gidx = blk512 * 512 + warp_id * 128 + sk * 32 + lane;
        x_out[gidx] = val * 0.044194173824159216f * signs[gidx];
    }
}

// ============================================================================
// 2. Generic RMSNorm + 1-Barrier 512-pt FWHT + Q8_1 Quantize (any n_embd % 512 == 0!)
// ============================================================================
__device__ __forceinline__ void fwht_512_q8_1barrier(
        float (&v)[4], float * s, Q8Blk128 * __restrict__ q8_out, int blk512, int tid, int warp_id, int lane) {
    float x0 = v[0] + v[2], x2 = v[0] - v[2], x1 = v[1] + v[3], x3 = v[1] - v[3];
    s[0 * 128 + tid] = x0 + x1; s[1 * 128 + tid] = x0 - x1;
    s[2 * 128 + tid] = x2 + x3; s[3 * 128 + tid] = x2 - x3;
    __syncthreads();
    float u0 = s[warp_id * 128 + 0 * 32 + lane], u1 = s[warp_id * 128 + 1 * 32 + lane];
    float u2 = s[warp_id * 128 + 2 * 32 + lane], u3 = s[warp_id * 128 + 3 * 32 + lane];
    float t0 = u0 + u2, t2 = u0 - u2, t1 = u1 + u3, t3 = u1 - u3;
    float sub[4] = { t0 + t1, t0 - t1, t2 + t3, t2 - t3 };
    int kb = blk512 * 4 + warp_id;
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) {
            float pr = __shfl_xor(val, st, 32);
            val = (lane & st) ? (pr - val) : (val + pr);
        }
        val *= 0.044194173824159216f;
        float amax = warp_reduce_max32(fabsf(val));
        float d8 = amax * (1.0f / 127.0f);
        int q = (amax == 0.0f) ? 0 : (int)roundf(val / d8);
        int isum = warp_reduce_sum32_i(q);
        uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;
        uint32_t b0 = __shfl(qb, (lane & ~3) + 0, 32), b1 = __shfl(qb, (lane & ~3) + 1, 32);
        uint32_t b2 = __shfl(qb, (lane & ~3) + 2, 32), b3 = __shfl(qb, (lane & ~3) + 3, 32);
        if ((lane & 3) == 0) q8_out[kb].q[sk * 8 + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane == 0) q8_out[kb].ds[sk] = __halves2half2(__float2half(d8), __short_as_half((short)isum));
    }
}

template <bool SAVE_NORM>
__global__ __launch_bounds__(256, 2)
void rmsnorm_scale_generic_kernel(
        const float * __restrict__ x, const float * __restrict__ norm_w,
        float * __restrict__ x_norm_out, float * __restrict__ d_rms_scale, int n_embd, float eps) {
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int n4 = n_embd >> 2;
    const float4 * x4 = (const float4 *)x;
    float sumsq = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        sumsq = __fmaf_rn(v.x, v.x, __fmaf_rn(v.y, v.y, __fmaf_rn(v.z, v.z, __fmaf_rn(v.w, v.w, sumsq))));
    }
    sumsq = warp_reduce_sum32(sumsq);
    __shared__ float wr[8];
    if (lane == 0) wr[warp_id] = sumsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += wr[w];
        float sc = rsqrtf(tot / (float)n_embd + eps);
        wr[0] = sc;
        *d_rms_scale = sc;
    }
    if constexpr (SAVE_NORM) {
        __syncthreads();
        float sc = wr[0];
        const float4 * nw4 = (const float4 *)norm_w;
        float4 * xo4 = (float4 *)x_norm_out;
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], w = nw4[i];
            xo4[i] = make_float4(v.x * sc * w.x, v.y * sc * w.y, v.z * sc * w.z, v.w * sc * w.w);
        }
    }
}

template <bool FROM_X_NORM>
__global__ __launch_bounds__(128, 8)
void rmsnorm_fwht512_q8_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scale,
        Q8Blk128 * __restrict__ q8_out) {
    int blk512 = blockIdx.x, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    float sc = FROM_X_NORM ? 1.0f : (*d_rms_scale);
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = FROM_X_NORM ? (src_x[idx] * signs[idx]) : (src_x[idx] * sc * norm_w[idx] * signs[idx]);
    }
    __shared__ float s[512];
    fwht_512_q8_1barrier(v, s, q8_out, blk512, tid, warp_id, lane);
}

// ============================================================================
// 3. Unified RDNA4 Dot-Product Primitives for ALL 4 Formats (150, 151, 152, 153)
// ============================================================================
enum GemvOutMode { GEMV_STORE = 0, GEMV_ADD_RESIDUAL = 1 };

// --- 150: RDNA-V4-64 (1.625 bpw, 13 u32 / 256w) ---
__device__ __forceinline__ int v4_64_step(uint32_t w_idx, int bp, uint32_t w_sgn, int sp, uint32_t v_lut, int x4, int sumi) {
    uint32_t idx = __builtin_amdgcn_ubfe(w_idx, bp, 5);
    uint32_t b4  = (uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut);
    uint32_t xm  = (uint32_t)__builtin_amdgcn_sbfe((int)w_sgn, sp, 1);
    return dp4a_ss((int)(b4 ^ xm), x4, sumi);
}
__device__ __forceinline__ float dot_v4_64_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, uint32_t v_lut, float dw) {
    uint32_t w0 = wp[0*32], w1 = wp[1*32], w2 = wp[2*32];
    int4 q0 = *(const int4 *)(xq + 0); int s0 = 0;
    s0 = v4_64_step(w0,  0, w2, 20, v_lut, q0.x, s0); s0 = v4_64_step(w0,  5, w2, 21, v_lut, q0.y, s0);
    s0 = v4_64_step(w0, 10, w2, 22, v_lut, q0.z, s0); s0 = v4_64_step(w0, 15, w2, 23, v_lut, q0.w, s0);
    int4 q1 = *(const int4 *)(xq + 4);
    s0 = v4_64_step(w0, 20, w2, 24, v_lut, q1.x, s0); s0 = v4_64_step(w0, 25, w2, 25, v_lut, q1.y, s0);
    s0 = v4_64_step(w1,  0, w2, 26, v_lut, q1.z, s0); s0 = v4_64_step(w1,  5, w2, 27, v_lut, q1.w, s0);
    float acc = __low2float(ds0) * (float)(2 * s0 + (int)__half_as_short(__high2half(ds0)));
    int4 q2 = *(const int4 *)(xq + 8); int s1 = 0;
    s1 = v4_64_step(w1, 10, w2, 28, v_lut, q2.x, s1); s1 = v4_64_step(w1, 15, w2, 29, v_lut, q2.y, s1);
    s1 = v4_64_step(w1, 20, w2, 30, v_lut, q2.z, s1); s1 = v4_64_step(w1, 25, w2, 31, v_lut, q2.w, s1);
    int4 q3 = *(const int4 *)(xq + 12);
    s1 = v4_64_step(w2,  0, w0, 30, v_lut, q3.x, s1); s1 = v4_64_step(w2,  5, w0, 31, v_lut, q3.y, s1);
    s1 = v4_64_step(w2, 10, w1, 30, v_lut, q3.z, s1); s1 = v4_64_step(w2, 15, w1, 31, v_lut, q3.w, s1);
    return dw * __fmaf_rn(__low2float(ds1), (float)(2 * s1 + (int)__half_as_short(__high2half(ds1))), acc);
}

// --- 151: RDNA-Q2U (2.125 bpw, 17 u32 / 256w) ---
__device__ __forceinline__ int q2u_w(uint32_t p, int4 qv, int s) {
    s = dp4a_us( p       & 0x03030303u, qv.x, s); s = dp4a_us((p >> 2) & 0x03030303u, qv.y, s);
    s = dp4a_us((p >> 4) & 0x03030303u, qv.z, s); s = dp4a_us((p >> 6) & 0x03030303u, qv.w, s);
    return s;
}
__device__ __forceinline__ float dot_q2u_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, float dw) {
    int s0 = q2u_w(wp[1*32], *(const int4 *)(xq + 4), q2u_w(wp[0*32], *(const int4 *)(xq + 0), 0));
    float acc = __low2float(ds0) * (float)(2 * s0 - 3 * (int)__half_as_short(__high2half(ds0)));
    int s1 = q2u_w(wp[3*32], *(const int4 *)(xq + 12), q2u_w(wp[2*32], *(const int4 *)(xq + 8), 0));
    return dw * __fmaf_rn(__low2float(ds1), (float)(2 * s1 - 3 * (int)__half_as_short(__high2half(ds1))), acc);
}

// --- 152: RDNA-S4-8b (2.125 bpw, 17 u32 / 256w, 10.03 dB) ---
__device__ __forceinline__ int s4_8b_w(uint32_t p, int4 qv, uint32_t v_sh, int s) {
    s = dp4a_ss((int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)((p & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 4) & 0x0Fu)), qv.x, s);
    s = dp4a_ss((int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 8) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 12) & 0x0Fu)), qv.y, s);
    s = dp4a_ss((int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 16) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 20) & 0x0Fu)), qv.z, s);
    s = dp4a_ss((int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 24) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask(p >> 28)), qv.w, s);
    return s;
}
__device__ __forceinline__ float dot_s4_8b_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, uint32_t v_sh, float dw) {
    int s0 = s4_8b_w(wp[1*32], *(const int4 *)(xq + 4), v_sh, s4_8b_w(wp[0*32], *(const int4 *)(xq + 0), v_sh, 0));
    float acc = __low2float(ds0) * (float)(2 * s0 + (int)__half_as_short(__high2half(ds0)));
    int s1 = s4_8b_w(wp[3*32], *(const int4 *)(xq + 12), v_sh, s4_8b_w(wp[2*32], *(const int4 *)(xq + 8), v_sh, 0));
    return dw * __fmaf_rn(__low2float(ds1), (float)(2 * s1 + (int)__half_as_short(__high2half(ds1))), acc);
}

// --- 153: RDNA-Q4I (4.125 bpw, 33 u32 / 256w, 640+ GB/s!) ---
__device__ __forceinline__ float dot_q4i_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, float dw) {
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
    float acc = __low2float(ds0) * (float)(s0 - 8 * (int)__half_as_short(__high2half(ds0)));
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
    return dw * __fmaf_rn(__low2float(ds1), (float)(s1 - 8 * (int)__half_as_short(__high2half(ds1))), acc);
}

// --- 154: RDNA-Q3G_PERM (3.125 bpw, 25 u32 / 256w, 1-cycle v_perm_b32 8-level Gaussian + g=64 E4M4!) ---
static constexpr uint32_t Q3G_LUT_LO = 0xF1D3B181u; // {-127, -79, -45, -15}
static constexpr uint32_t Q3G_LUT_HI = 0x7F4F2D0Fu; // {+15, +45, +79, +127}

__device__ __forceinline__ int q3g_perm_32(uint32_t A, uint32_t B, uint32_t C, const int32_t * __restrict__ xq) {
    int4 q0 = *(const int4 *)(xq + 0);
    int4 q1 = *(const int4 *)(xq + 4);
    int s = 0;
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  A       & 0x07070707u), q0.x, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (A >> 3) & 0x07070707u), q0.y, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  B       & 0x07070707u), q0.z, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (B >> 3) & 0x07070707u), q0.w, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  C       & 0x07070707u), q1.x, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (C >> 3) & 0x07070707u), q1.y, s);
    uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
    uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s6), q1.z, s);
    s = dp4a_ss((int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s7), q1.w, s);
    return s;
}
__device__ __forceinline__ float dot_q3g_perm_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, float dw) {
    int s0 = q3g_perm_32(wp[0*32], wp[1*32], wp[2*32], xq + 0);
    float acc = __low2float(ds0) * (float)s0;
    int s1 = q3g_perm_32(wp[3*32], wp[4*32], wp[5*32], xq + 8);
    return dw * __fmaf_rn(__low2float(ds1), (float)s1, acc);
}

// --- 155: RDNA-Q8I (8.125 bpw, 65 u32 / 256w, pure int8 dp4a_ss, 0 bit-unpacking!) ---
__device__ __forceinline__ float dot_q8i_g64(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq, __half2 ds0, __half2 ds1, float dw) {
    int s0 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv = *(const int4 *)(xq + k * 4);
        s0 = dp4a_ss((int)wp[(k * 4 + 0) * 32], qv.x, s0);
        s0 = dp4a_ss((int)wp[(k * 4 + 1) * 32], qv.y, s0);
        s0 = dp4a_ss((int)wp[(k * 4 + 2) * 32], qv.z, s0);
        s0 = dp4a_ss((int)wp[(k * 4 + 3) * 32], qv.w, s0);
    }
    float acc = __low2float(ds0) * (float)s0;
    int s1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv = *(const int4 *)(xq + 8 + k * 4);
        s1 = dp4a_ss((int)wp[(8 + k * 4 + 0) * 32], qv.x, s1);
        s1 = dp4a_ss((int)wp[(8 + k * 4 + 1) * 32], qv.y, s1);
        s1 = dp4a_ss((int)wp[(8 + k * 4 + 2) * 32], qv.z, s1);
        s1 = dp4a_ss((int)wp[(8 + k * 4 + 3) * 32], qv.w, s1);
    }
    return dw * __fmaf_rn(__low2float(ds1), (float)s1, acc);
}

// Branchless SWAR 4x unsigned [0..127] bytewise subtraction -> exact signed int8x4 in [-127..+127] (0 cross-byte borrow!)
__device__ __forceinline__ uint32_t swar_sub_u7_to_i8(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - b) ^ 0x80808080u;
}

// --- 156: RDNA-Q4A (4.500 bpw, 36 u32 / 256w, g=32 asym [0..15] + E4M4 d + z_u8/8) ---
__device__ __forceinline__ float dot_q4a_g64(
        const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq,
        __half2 ds0, __half2 ds1, float dw0, float dw1, uint32_t z0, uint32_t z1) {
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
    float acc = (dw0 * __low2float(ds0)) * __fmaf_rn(-(float)z0 * 0.125f, (float)(int)__half_as_short(__high2half(ds0)), (float)s0);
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
    return __fmaf_rn(dw1 * __low2float(ds1), __fmaf_rn(-(float)z1 * 0.125f, (float)(int)__half_as_short(__high2half(ds1)), (float)s1), acc);
}

// --- 157: RDNA-Q6I (6.250 bpw, 50 u32 / 256w, g=32 sym [-32..31], 4b lo + 2b hi -> pure dp4a_us) ---
__device__ __forceinline__ int q6i_half32(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq) {
    int s = 0;
    uint32_t lo0 = wp[0*32], lo1 = wp[1*32], hi0 = wp[4*32];
    int4 q0 = *(const int4 *)(xq + 0);
    s = dp4a_us(( lo0       & 0x0F0F0F0Fu) | (( hi0       & 0x03030303u) << 4), q0.x, s);
    s = dp4a_us(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 2) & 0x03030303u) << 4), q0.y, s);
    s = dp4a_us(( lo1       & 0x0F0F0F0Fu) | (((hi0 >> 4) & 0x03030303u) << 4), q0.z, s);
    s = dp4a_us(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi0 >> 6) & 0x03030303u) << 4), q0.w, s);
    uint32_t lo2 = wp[2*32], lo3 = wp[3*32], hi1 = wp[5*32];
    int4 q1 = *(const int4 *)(xq + 4);
    s = dp4a_us(( lo2       & 0x0F0F0F0Fu) | (( hi1       & 0x03030303u) << 4), q1.x, s);
    s = dp4a_us(((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 2) & 0x03030303u) << 4), q1.y, s);
    s = dp4a_us(( lo3       & 0x0F0F0F0Fu) | (((hi1 >> 4) & 0x03030303u) << 4), q1.z, s);
    s = dp4a_us(((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi1 >> 6) & 0x03030303u) << 4), q1.w, s);
    return s;
}
__device__ __forceinline__ float dot_q6i_g64(
        const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq,
        __half2 ds0, __half2 ds1, float dw0, float dw1) {
    int s0 = q6i_half32(wp + 0*32, xq + 0);
    float acc = (dw0 * __low2float(ds0)) * (float)(s0 - 32 * (int)__half_as_short(__high2half(ds0)));
    int s1 = q6i_half32(wp + 6*32, xq + 8);
    return __fmaf_rn(dw1 * __low2float(ds1), (float)(s1 - 32 * (int)__half_as_short(__high2half(ds1))), acc);
}

// --- 158: RDNA-Q5A (5.500 bpw, 44 u32 / 256w, g=32 asym [0..31], 4b lo + 1b hi + E4M4 d + z_u8/4) ---
__device__ __forceinline__ int q5a_half32(const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq) {
    int s = 0;
    uint32_t hi = wp[4*32];
    uint32_t lo0 = wp[0*32], lo1 = wp[1*32];
    int4 q0 = *(const int4 *)(xq + 0);
    s = dp4a_us(( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x01010101u) << 4), q0.x, s);
    s = dp4a_us(((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 1) & 0x01010101u) << 4), q0.y, s);
    s = dp4a_us(( lo1       & 0x0F0F0F0Fu) | (((hi >> 2) & 0x01010101u) << 4), q0.z, s);
    s = dp4a_us(((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 3) & 0x01010101u) << 4), q0.w, s);
    uint32_t lo2 = wp[2*32], lo3 = wp[3*32];
    int4 q1 = *(const int4 *)(xq + 4);
    s = dp4a_us(( lo2       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x01010101u) << 4), q1.x, s);
    s = dp4a_us(((lo2 >> 4) & 0x0F0F0F0Fu) | (((hi >> 5) & 0x01010101u) << 4), q1.y, s);
    s = dp4a_us(( lo3       & 0x0F0F0F0Fu) | (((hi >> 6) & 0x01010101u) << 4), q1.z, s);
    s = dp4a_us(((lo3 >> 4) & 0x0F0F0F0Fu) | (((hi >> 7) & 0x01010101u) << 4), q1.w, s);
    return s;
}
__device__ __forceinline__ float dot_q5a_g64(
        const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq,
        __half2 ds0, __half2 ds1, float dw0, float dw1, uint32_t z0, uint32_t z1) {
    int s0 = q5a_half32(wp + 0*32, xq + 0);
    float acc = (dw0 * __low2float(ds0)) * __fmaf_rn(-(float)z0 * 0.25f, (float)(int)__half_as_short(__high2half(ds0)), (float)s0);
    int s1 = q5a_half32(wp + 5*32, xq + 8);
    return __fmaf_rn(dw1 * __low2float(ds1), __fmaf_rn(-(float)z1 * 0.25f, (float)(int)__half_as_short(__high2half(ds1)), (float)s1), acc);
}

// --- 159: RDNA-Q3A (3.500 bpw, 28 u32 / 256w, g=32 asym [0..7] + E4M4 d + z_u8/16, pure dp4a_us) ---
__device__ __forceinline__ int q3a_half32(uint32_t A, uint32_t B, uint32_t C, const int32_t * __restrict__ xq) {
    int4 q0 = *(const int4 *)(xq + 0);
    int4 q1 = *(const int4 *)(xq + 4);
    int s = 0;
    s = dp4a_us( A       & 0x07070707u, q0.x, s);
    s = dp4a_us((A >> 3) & 0x07070707u, q0.y, s);
    s = dp4a_us( B       & 0x07070707u, q0.z, s);
    s = dp4a_us((B >> 3) & 0x07070707u, q0.w, s);
    s = dp4a_us( C       & 0x07070707u, q1.x, s);
    s = dp4a_us((C >> 3) & 0x07070707u, q1.y, s);
    uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
    uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
    s = dp4a_us(s6, q1.z, s);
    s = dp4a_us(s7, q1.w, s);
    return s;
}
__device__ __forceinline__ float dot_q3a_g64(
        const uint32_t * __restrict__ wp, const int32_t * __restrict__ xq,
        __half2 ds0, __half2 ds1, float dw0, float dw1, uint32_t z0, uint32_t z1) {
    int s0 = q3a_half32(wp[0*32], wp[1*32], wp[2*32], xq + 0);
    float acc = (dw0 * __low2float(ds0)) * __fmaf_rn(-(float)z0 * 0.0625f, (float)(int)__half_as_short(__high2half(ds0)), (float)s0);
    int s1 = q3a_half32(wp[3*32], wp[4*32], wp[5*32], xq + 8);
    return __fmaf_rn(dw1 * __low2float(ds1), __fmaf_rn(-(float)z1 * 0.0625f, (float)(int)__half_as_short(__high2half(ds1)), (float)s1), acc);
}

// ============================================================================
// 4. Unified Templated RDNA4 GEMV Kernel (ALL Formats 150..159)
// ============================================================================
template <uint32_t FMT, int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void rdna_gemv_kw_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ dst,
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

    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = kb_start + w; kb < kb_end; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (NW * 32);
        if constexpr (rdna_is_g32_v<FMT>) {
            constexpr int NC = 4 * GW;
            uint32_t sc0 = wp[(NC + 0) * 32], sc1 = wp[(NC + 1) * 32];
            uint32_t zp0 = 0u, zp1 = 0u;
            if constexpr (rdna_is_asym_v<FMT>) {
                zp0 = wp[(NC + 2) * 32];
                zp1 = wp[(NC + 3) * 32];
            }
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16;
                int dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    acc += dot_q6i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu;
                    uint32_t z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        acc += dot_q4a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        acc += dot_q5a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    } else {
                        acc += dot_q3a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    }
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
            if constexpr (FMT == RDNA_TYPE_V4_64) {
                const Q8Blk128 & xb0 = x_q8[kb * 2 + 0];
                const Q8Blk128 & xb1 = x_q8[kb * 2 + 1];
                float d0 = decode_e4m4_rel(sc4 & 0xFFu), d1 = decode_e4m4_rel((sc4 >> 8) & 0xFFu);
                float d2 = decode_e4m4_rel((sc4 >> 16) & 0xFFu), d3 = decode_e4m4_rel(sc4 >> 24);
                acc += dot_v4_64_g64(wp + 0*GW*32, xb0.q +  0, xb0.ds[0], xb0.ds[1], v_lut, d0);
                acc += dot_v4_64_g64(wp + 1*GW*32, xb0.q + 16, xb0.ds[2], xb0.ds[3], v_lut, d1);
                acc += dot_v4_64_g64(wp + 2*GW*32, xb1.q +  0, xb1.ds[0], xb1.ds[1], v_lut, d2);
                acc += dot_v4_64_g64(wp + 3*GW*32, xb1.q + 16, xb1.ds[2], xb1.ds[3], v_lut, d3);
            } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                const Q8Blk128 & xb0 = x_q8[kb * 2 + 0];
                const Q8Blk128 & xb1 = x_q8[kb * 2 + 1];
                float d0 = decode_e4m4_rel(sc4 & 0xFFu), d1 = decode_e4m4_rel((sc4 >> 8) & 0xFFu);
                float d2 = decode_e4m4_rel((sc4 >> 16) & 0xFFu), d3 = decode_e4m4_rel(sc4 >> 24);
                acc += dot_q2u_g64(wp + 0*GW*32, xb0.q +  0, xb0.ds[0], xb0.ds[1], d0);
                acc += dot_q2u_g64(wp + 1*GW*32, xb0.q + 16, xb0.ds[2], xb0.ds[3], d1);
                acc += dot_q2u_g64(wp + 2*GW*32, xb1.q +  0, xb1.ds[0], xb1.ds[1], d2);
                acc += dot_q2u_g64(wp + 3*GW*32, xb1.q + 16, xb1.ds[2], xb1.ds[3], d3);
            } else {
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
                    int qoff = (g & 1) * 16;
                    int dsoff = (g & 1) * 2;
                    float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                    if constexpr (FMT == RDNA_TYPE_S4_8B) {
                        acc += dot_s4_8b_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], v_lut, dg);
                    } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                        acc += dot_q3g_perm_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                    } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                        acc += dot_q8i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                    } else {
                        acc += dot_q4i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                    }
                }
            }
        }
    }
    acc *= t_scale;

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
        // Deterministic partial-sum store (0 atomicAdd non-determinism -> 100% bit-exact K=1 == K=2!)
        dst[(size_t)blockIdx.y * ((size_t)gridDim.x << 5) + row] = acc;
    }
}

template <int SPLIT_K, int OUT_MODE>
__global__ __launch_bounds__(256, 4)
void splitk_reduce_kernel(const float * __restrict__ part, float * __restrict__ dst, int M) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= M) return;
    float s = part[r];
#pragma unroll
    for (int k = 1; k < SPLIT_K; ++k) s += part[(size_t)k * M + r];
    if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) dst[r] += s; else dst[r] = s;
}

// Elementwise SwiGLU epilogue: out[i] = silu(gate[i]) * up[i]
__global__ __launch_bounds__(256, 4)
void swiglu_mul_kernel(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = silu_f(gate[i]) * up[i];
}

// ============================================================================
// 4b. Fused Multi-Matrix (QKV / QKV+Gate) & Fused (Gate, Up)+SwiGLU Decode Kernels
//     ALL Formats 150..159, ZERO GGUF changes, 0-ULP K1==K2==K3, 0 VGPR/SGPR spills!
// ============================================================================
template <uint32_t FMT, int K_WARPS>
__device__ __forceinline__ float rdna_gemv_k1_loop(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x_q8,
        uint32_t v_lut,
        int tile, int w, int lane, int n_kblk256, float t_scale) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kblk256 * (NW * 32) + lane;
#pragma unroll 1
    for (int kb = w; kb < n_kblk256; kb += K_WARPS) {
        const uint32_t * wp = w_soa + tile_base + (size_t)kb * (NW * 32);
        if constexpr (rdna_is_g32_v<FMT>) {
            constexpr int NC = 4 * GW;
            uint32_t sc0 = wp[(NC + 0) * 32], sc1 = wp[(NC + 1) * 32];
            uint32_t zp0 = 0u, zp1 = 0u;
            if constexpr (rdna_is_asym_v<FMT>) {
                zp0 = wp[(NC + 2) * 32];
                zp1 = wp[(NC + 3) * 32];
            }
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb = x_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16;
                int dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    acc += dot_q6i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu;
                    uint32_t z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        acc += dot_q4a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        acc += dot_q5a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    } else {
                        acc += dot_q3a_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], d0, d1, z0, z1);
                    }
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
                    acc += dot_v4_64_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], v_lut, dg);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    acc += dot_q2u_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    acc += dot_s4_8b_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], v_lut, dg);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    acc += dot_q3g_perm_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    acc += dot_q8i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                } else {
                    acc += dot_q4i_g64(wp + g*GW*32, xb.q + qoff, xb.ds[dsoff], xb.ds[dsoff + 1], dg);
                }
            }
        }
    }
    return acc * t_scale;
}

// Multi-pointer 2-way (GDN QKV+Gate) & 3-way (FA Q+K+V) Fused K=1 GEMV (grid = t0 + t1 [+ t2], block = (32, K_WARPS))
template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void rdna_gemv_multi_kw_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0, float * __restrict__ d1, float * __restrict__ d2,
        float ts0, float ts1, float ts2,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x_q8,
        const uint32_t * __restrict__ lut,
        int n_kblk256) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    const uint32_t * w_soa;
    float * dst;
    float ts;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; dst = d0; ts = ts0; tile = gtile;
    } else if (gtile < tiles0 + tiles1) {
        w_soa = w1; dst = d1; ts = ts1; tile = gtile - tiles0;
    } else {
        w_soa = w2; dst = d2; ts = ts2; tile = gtile - tiles0 - tiles1;
    }

    float acc = rdna_gemv_k1_loop<FMT, K_WARPS>(w_soa, x_q8, v_lut, tile, w, lane, n_kblk256, ts);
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

// Fused (Gate, Up) + SwiGLU K=1 GEMV (0-ULP identical to separate Gate+Up+swiglu_mul, 0 DRAM intermediate!)
template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_LAUNCH_MIN_WAVES)
void rdna_ffn_swiglu_kw_kernel(
        const uint32_t * __restrict__ w_gate,
        const uint32_t * __restrict__ w_up,
        const Q8Blk128 * __restrict__ x_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ dst_mid,
        int n_kblk256,
        float ts_gate, float ts_up) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    float ag = rdna_gemv_k1_loop<FMT, K_WARPS>(w_gate, x_q8, v_lut, tile, w, lane, n_kblk256, ts_gate);
    float au = rdna_gemv_k1_loop<FMT, K_WARPS>(w_up,   x_q8, v_lut, tile, w, lane, n_kblk256, ts_up);
    if constexpr (K_WARPS > 1) {
        __shared__ float rg[K_WARPS][32], ru[K_WARPS][32];
        rg[w][lane] = ag; ru[w][lane] = au; __syncthreads();
        if (w != 0) return;
        ag = 0.0f; au = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { ag += rg[k][lane]; au += ru[k][lane]; }
    }
    dst_mid[row] = silu_f(ag) * au;
}

// ============================================================================
// 5. Generic GDN & Full-Attention Kernels (support BOTH 0.8B and 27B dynamically!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void gdn_alpha_beta_generic_kernel(
        const float * __restrict__ x_norm, const __half * __restrict__ w_beta, const __half * __restrict__ w_alpha,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        float * __restrict__ beta_out, float * __restrict__ g_out, int n_embd) {
    int h = blockIdx.x, kind = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int n4 = n_embd >> 2;
    const float4 * x4 = (const float4 *)x_norm;
    const __half2 * w2 = (const __half2 *)((kind == 0 ? w_beta : w_alpha) + (size_t)h * n_embd);
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float2 lo = __half22float2(w2[2 * i + 0]), hi = __half22float2(w2[2 * i + 1]);
        sum = __fmaf_rn(xv.x, lo.x, __fmaf_rn(xv.y, lo.y, __fmaf_rn(xv.z, hi.x, __fmaf_rn(xv.w, hi.y, sum))));
    }
    sum = warp_reduce_sum32(sum);
    __shared__ float wr[8];
    if (lane == 0) wr[warp_id] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += wr[w];
        if (kind == 0) beta_out[h] = 1.0f / (1.0f + expf(-tot));
        else { float u = tot + dt_bias[h]; g_out[h] = ((u > 20.0f) ? u : log1pf(expf(u))) * ssm_a[h]; }
    }
}

__global__ __launch_bounds__(128, 4)
void gdn_conv1d_silu_qk_l2_generic_kernel(
        const float * __restrict__ qkv_in, const float * __restrict__ w_conv,
        float * __restrict__ conv_state, float * __restrict__ qkv_out, int n_qk_heads, float eps) {
    int h = blockIdx.x, tid = threadIdx.x, c = h * 128 + tid;
    float * st = conv_state + (size_t)c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2], x = qkv_in[c];
    const float * wc = w_conv + (size_t)c * 4;
    float y = silu_f(s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + x * wc[3]);
    st[0] = s1; st[1] = s2; st[2] = x;
    if (h < n_qk_heads) {
        int warp_id = tid >> 5, lane = tid & 31;
        float ss = warp_reduce_sum32(y * y);
        __shared__ float wr[4];
        if (lane == 0) wr[warp_id] = ss;
        __syncthreads();
        if (tid == 0) wr[0] = rsqrtf(wr[0] + wr[1] + wr[2] + wr[3] + eps);
        __syncthreads();
        y *= wr[0];
    }
    qkv_out[c] = y;
}

// Deterministic IEEE-754 FMA helpers shared across K=1, K=2, K=3 & deferred commits (0 ULP drift!)
__device__ __forceinline__ float gdn_dot16_fma(const float4 (&a)[4], const float4 (&b)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc = __fmaf_rn(a[r].x, b[r].x, acc);
        acc = __fmaf_rn(a[r].y, b[r].y, acc);
        acc = __fmaf_rn(a[r].z, b[r].z, acc);
        acc = __fmaf_rn(a[r].w, b[r].w, acc);
    }
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    return acc;
}

__device__ __forceinline__ float gdn_delta_fma(float v_col, float ge, float kv, float beta) {
    return __fmul_rn(__fmaf_rn(-ge, kv, v_col), beta);
}

__device__ __forceinline__ void gdn_state_update_fma(float4 (&sr)[4], const float4 (&kr)[4], float ge, float delta) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        sr[r].x = __fmaf_rn(delta, kr[r].x, __fmul_rn(ge, sr[r].x));
        sr[r].y = __fmaf_rn(delta, kr[r].y, __fmul_rn(ge, sr[r].y));
        sr[r].z = __fmaf_rn(delta, kr[r].z, __fmul_rn(ge, sr[r].z));
        sr[r].w = __fmaf_rn(delta, kr[r].w, __fmul_rn(ge, sr[r].w));
    }
}

__global__ __launch_bounds__(128, 4)
void gdn_recurrence_generic_kernel(
        const float * __restrict__ qkv_conv, const float * __restrict__ g_vec, const float * __restrict__ beta_vec,
        float * __restrict__ s_state, float * __restrict__ s_out_raw,
        int n_k_heads, int n_v_heads, bool grouped_heads) {
    int h = blockIdx.x, warp_id = threadIdx.y, lane = threadIdx.x;
    int col = (blockIdx.y * 4 + warp_id) * 4 + (lane >> 3);
    int lane_in_col = lane & 7;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;

    const float4 * q4 = (const float4 *)(qkv_conv + k_head * 128);
    const float4 * k4 = (const float4 *)(qkv_conv + key_dim + k_head * 128);
    float4 qr[4], kr[4], sr[4];
    float4 * S_col = (float4 *)(s_state + ((size_t)h * 128 + col) * 128);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i4 = r * 8 + lane_in_col;
        qr[r] = q4[i4]; kr[r] = k4[i4]; sr[r] = S_col[i4];
    }
    float ge = expf(g_vec[h]), beta = beta_vec[h], v_col = qkv_conv[2 * key_dim + h * 128 + col];
    float kv = gdn_dot16_fma(sr, kr);
    float delta = gdn_delta_fma(v_col, ge, kv, beta);
    gdn_state_update_fma(sr, kr, ge, delta);
#pragma unroll
    for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r];
    float o = gdn_dot16_fma(sr, qr);
    if (lane_in_col == 0) s_out_raw[h * 128 + col] = __fmul_rn(o, 0.08838834764831843f);
}

__global__ __launch_bounds__(128, 4)
void gdn_norm_gate_generic_kernel(
        const float * __restrict__ s_out_raw, const float * __restrict__ z_gate,
        const float * __restrict__ ssm_norm, float * __restrict__ out, float eps) {
    int h = blockIdx.x, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    float ov = s_out_raw[h * 128 + tid];
    float ss = warp_reduce_sum32(ov * ov);
    __shared__ float wr[4];
    if (lane == 0) wr[warp_id] = ss;
    __syncthreads();
    if (tid == 0) wr[0] = rsqrtf((wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    out[h * 128 + tid] = ov * wr[0] * ssm_norm[tid] * silu_f(z_gate[h * 128 + tid]);
}

// Unified 32-Thread 0-LDS 0-Barrier Batched Full-Attention QK-Norm + Partial NeoX RoPE (64/256) + Paged KV Store
// Supports ALL 3 KV formats (0=q8_0, 1=rdna2, 2=rdna2_k4) and ANY K_TOK (1, 2, 3) in ONE launch (hipGraph-safe)!
// Replaces legacy 256-thread 3-barrier fa_qknorm_rope_kvstore_generic_kernel + K_TOK loop + slow powf RoPE!
template <int KV_KIND>
__global__ __launch_bounds__(32, 16)
void fa_qknorm_rope_kvstore_batch_kernel(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
        const int32_t * __restrict__ d_pos0, float * __restrict__ q_rot_out,
        uint8_t * const * __restrict__ page_table, int n_head, int n_kv, float freq_base, float eps) {
    int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int pos = *d_pos0 + b;
    int base_d = lane * 8;
    float inv_freq_step = -log2f(freq_base) * (2.0f / 64.0f);

    auto norm_rope_opt_rht = [&](const float * src, const float * nw, float (&x)[8]) {
        const float4 * s4 = (const float4 *)(src + base_d);
        const float4 * w4 = (const float4 *)(nw + base_d);
        float4 a = s4[0], vb = s4[1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = vb.x; x[5] = vb.y; x[6] = vb.z; x[7] = vb.w;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = __fmaf_rn(x[j], x[j], ss);
        float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 256.0f) + eps);
        float4 wa = w4[0], wb = w4[1];
        x[0] *= inv_rms * wa.x; x[1] *= inv_rms * wa.y; x[2] *= inv_rms * wa.z; x[3] *= inv_rms * wa.w;
        x[4] *= inv_rms * wb.x; x[5] *= inv_rms * wb.y; x[6] *= inv_rms * wb.z; x[7] *= inv_rms * wb.w;

        // Partial NeoX RoPE (dims 0..63): lane 0..3 holds 0..31, lane 4..7 holds 32..63 -> exact xor-4 partner!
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
        norm_rope_opt_rht(q_buf + ((size_t)b * n_head + h) * 512, q_norm_w, q);
        float4 * dst4 = (float4 *)(q_rot_out + ((size_t)b * n_head + h) * 256 + base_d);
        dst4[0] = make_float4(q[0], q[1], q[2], q[3]);
        dst4[1] = make_float4(q[4], q[5], q[6], q[7]);
    } else {
        int kvh = h - n_head;
        float k[8], v[8];
        norm_rope_opt_rht(k_buf + ((size_t)b * n_kv + kvh) * 256, k_norm_w, k);
        const float4 * v4 = (const float4 *)(v_buf + ((size_t)b * n_kv + kvh) * 256 + base_d);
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

// Generic Full-Attention QK-Norm + Partial NeoX RoPE (64/256) + Q8_0 Paged KV Store (legacy compatibility)
__global__ __launch_bounds__(256, 2)
void fa_qknorm_rope_kvstore_generic_kernel(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
        const int32_t * __restrict__ d_pos, float * __restrict__ q_rot_out,
        KVQ8HeadTok * const * __restrict__ page_table, int n_head, int n_kv, float freq_base, float eps) {
    int h = blockIdx.x, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int pos = *d_pos;
    __shared__ float s_x[256];
    __shared__ float wr[8];
    auto norm_rope = [&](const float * src, const float * nw) -> float {
        float x = src[tid];
        float ss = warp_reduce_sum32(x * x);
        if (lane == 0) wr[warp_id] = ss;
        __syncthreads();
        if (tid == 0) { float t = 0; for (int w = 0; w < 8; ++w) t += wr[w]; wr[0] = rsqrtf(t * (1.0f / 256.0f) + eps); }
        __syncthreads();
        s_x[tid] = x * wr[0] * nw[tid];
        __syncthreads();
        float res = s_x[tid];
        if (tid < 64) {
            int pair = tid & 31;
            float th = (float)pos * powf(freq_base, -(2.0f * (float)pair) / 64.0f);
            float ct = cosf(th), st = sinf(th);
            res = (tid < 32) ? (s_x[pair] * ct - s_x[pair + 32] * st) : (s_x[pair] * st + s_x[pair + 32] * ct);
        }
        return res;
    };
    if (h < n_head) {
        q_rot_out[h * 256 + tid] = norm_rope(q_buf + (size_t)h * 512, q_norm_w);
    } else {
        int kvh = h - n_head;
        float kv_k = norm_rope(k_buf + (size_t)kvh * 256, k_norm_w);
        float kv_v = v_buf[(size_t)kvh * 256 + tid];
        int pg_i = pos / KV_PAGE_SIZE, t_pg = pos % KV_PAGE_SIZE;
        // Page layout: [2 (K/V), n_kv, KV_PAGE_SIZE] KVQ8HeadTok!
        KVQ8HeadTok * pg = page_table[pg_i];
        KVQ8HeadTok & kh = pg[(0 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
        KVQ8HeadTok & vh = pg[(1 * n_kv + kvh) * KV_PAGE_SIZE + t_pg];
        float ak = warp_reduce_max32(fabsf(kv_k)), dk = ak * (1.0f / 127.0f);
        kh.qs[tid] = (int8_t)((ak == 0.0f) ? 0 : (int)roundf(kv_k / dk));
        float av = warp_reduce_max32(fabsf(kv_v)), dv = av * (1.0f / 127.0f);
        vh.qs[tid] = (int8_t)((av == 0.0f) ? 0 : (int)roundf(kv_v / dv));
        if (lane == 0) { kh.d[warp_id] = __float2half(dk); vh.d[warp_id] = __float2half(dv); }
    }
}

// ============================================================================
// 5b. RDNA-Native Rotated 2-bit / Asymmetric 4b-2b KV Cache (0-barrier FWHT-256!)
// ============================================================================
// Launch: grid = n_head + n_kv, block = 32 (1 Wave32 warp per head, 0 LDS, 0 barriers!)
template <bool K_4BIT>
__global__ __launch_bounds__(32, 16)
void fa_qknorm_rope_kvstore_rdna_kernel(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf, const float * __restrict__ v_buf,
        const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
        const int32_t * __restrict__ d_pos, float * __restrict__ q_rot_out,
        uint8_t * const * __restrict__ page_table, int n_head, int n_kv, float freq_base, float eps) {
    int h = blockIdx.x, lane = threadIdx.x;
    int pos = *d_pos;
    int base_d = lane * 8;

    auto norm_rope_rht = [&](const float * src, const float * nw, float (&x)[8]) {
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

        // Partial NeoX RoPE (dims 0..63): lane 0..3 holds 0..31, lane 4..7 holds 32..63 -> exact xor-4 partner!
        float inv_freq_step = -log2f(freq_base) * (2.0f / 64.0f);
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
        // Randomized Hadamard Transform: H_256 (D x)
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] *= kv_rht_sign(base_d + j);
        warp_fwht256(x, lane);
    };

    if (h < n_head) {
        float q[8];
        norm_rope_rht(q_buf + (size_t)h * 512, q_norm_w, q);
        float4 * dst4 = (float4 *)(q_rot_out + (size_t)h * 256 + base_d);
        dst4[0] = make_float4(q[0], q[1], q[2], q[3]);
        dst4[1] = make_float4(q[4], q[5], q[6], q[7]);
    } else {
        int kvh = h - n_head;
        float k[8], v[8];
        norm_rope_rht(k_buf + (size_t)kvh * 256, k_norm_w, k);
        const float4 * v4 = (const float4 *)(v_buf + (size_t)kvh * 256 + base_d);
        float4 va = v4[0], vb = v4[1];
        v[0] = va.x; v[1] = va.y; v[2] = va.z; v[3] = va.w;
        v[4] = vb.x; v[5] = vb.y; v[6] = vb.z; v[7] = vb.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= kv_rht_sign(base_d + j);
        warp_fwht256(v, lane);

        int pg_i = pos / KV_PAGE_SIZE, t_pg = pos % KV_PAGE_SIZE;
        uint8_t * pg = page_table[pg_i];
        int slot = kvh * KV_PAGE_SIZE + t_pg;
        if constexpr (K_4BIT) {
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

// Split-KV Stage 2 Reduce (grid = n_head, block = 32 -> 0 LDS, 0 barriers, dynamic n_sp from d_pos!)
template <bool ROTATED_V>
__global__ __launch_bounds__(32, 16)
void fa_splitkv_reduce_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const float * __restrict__ part_o,
        const float * __restrict__ q_buf, const int32_t * __restrict__ d_pos, float * __restrict__ out) {
    int qh = blockIdx.x, lane = threadIdx.x;
    int seq_len = *d_pos + 1;
    int n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    int n_sp = min(FA_SPLIT_KV, (n_pages + 3) >> 2);
    if (n_sp < 1) n_sp = 1;
    int base_s = qh * FA_SPLIT_KV;

    float lsum = 0.0f;
    float o[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (n_sp == 1) {
        lsum = part_l[base_s];
        const float4 * p4 = (const float4 *)(part_o + (size_t)base_s * 256 + lane * 8);
        float4 a = p4[0], b = p4[1];
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
        o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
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
                float4 a = p4[0], b = p4[1];
                o[0] = __fmaf_rn(w, a.x, o[0]); o[1] = __fmaf_rn(w, a.y, o[1]);
                o[2] = __fmaf_rn(w, a.z, o[2]); o[3] = __fmaf_rn(w, a.w, o[3]);
                o[4] = __fmaf_rn(w, b.x, o[4]); o[5] = __fmaf_rn(w, b.y, o[5]);
                o[6] = __fmaf_rn(w, b.z, o[6]); o[7] = __fmaf_rn(w, b.w, o[7]);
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
    const float4 * g4 = (const float4 *)(q_buf + (size_t)qh * 512 + 256 + lane * 8);
    float4 ga = g4[0], gb = g4[1];
    float gv[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
    float4 * dst4 = (float4 *)(out + (size_t)qh * 256 + lane * 8);
    dst4[0] = make_float4(o[0]/(1.0f+expf(-gv[0])), o[1]/(1.0f+expf(-gv[1])), o[2]/(1.0f+expf(-gv[2])), o[3]/(1.0f+expf(-gv[3])));
    dst4[1] = make_float4(o[4]/(1.0f+expf(-gv[4])), o[5]/(1.0f+expf(-gv[5])), o[6]/(1.0f+expf(-gv[6])), o[7]/(1.0f+expf(-gv[7])));
}

// Helper: Quantize 8 FP32 Q-dims on this lane into 2 int8x4 words (q_lo, q_hi) + per-group scale + 8*sum(q)
// Shrinks Q register footprint 4x (8 -> 2 VGPRs/head) and enables 1-cycle v_perm_b32 + sudot4 attention!
__device__ __forceinline__ void quantize_q_lane_i8(
        float4 a, float4 b, bool is_g32, int32_t & q_lo, int32_t & q_hi, float & d_out, int & isum8_out) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                       fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    if (is_g32) {
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    } else {
        amax = grp8_reduce_max(amax);
    }
    d_out = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, (int)rintf(a.x * inv)));
    int q1 = max(-127, min(127, (int)rintf(a.y * inv)));
    int q2 = max(-127, min(127, (int)rintf(a.z * inv)));
    int q3 = max(-127, min(127, (int)rintf(a.w * inv)));
    int q4 = max(-127, min(127, (int)rintf(b.x * inv)));
    int q5 = max(-127, min(127, (int)rintf(b.y * inv)));
    int q6 = max(-127, min(127, (int)rintf(b.z * inv)));
    int q7 = max(-127, min(127, (int)rintf(b.w * inv)));
    q_lo = (int32_t)((uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                     ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
    q_hi = (int32_t)((uint32_t)(uint8_t)(int8_t)q4 | ((uint32_t)(uint8_t)(int8_t)q5 << 8) |
                     ((uint32_t)(uint8_t)(int8_t)q6 << 16) | ((uint32_t)(uint8_t)(int8_t)q7 << 24));
    isum8_out = 8 * (q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
}

// GQA-Shared Split-KV Stage 1 Q8_0 (grid = dim3(n_head / GQA, FA_SPLIT_KV), block = dim3(32, 4))
// Uses int8 Q + sudot4 integer Q.K + hardware single-cycle exp2f (unlocks GQA=6 single-tile on 27B!)
template <int GQA>
__global__ __launch_bounds__(128, RDNA_KV_LAUNCH_MIN_BLOCKS)
void fa_decode_splitkv_q8_gqa_kernel(
        const float * __restrict__ q_rot, KVQ8HeadTok * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos, float * __restrict__ part_m, float * __restrict__ part_l,
        float * __restrict__ part_o, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, sp = blockIdx.y, warp_id = threadIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int q_pos = *d_pos;
    int seq_len = q_pos + 1, n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    if (sp * 4 >= n_pages) {
        if (warp_id == 0 && lane == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int slot = (qh_base + g) * FA_SPLIT_KV + sp;
                part_m[slot] = -1e30f; part_l[slot] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E_OVER_16 = 0.09016844005556021f; // log2(e) / sqrt(256)
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);
    int32_t q_lo[GQA], q_hi[GQA];
    float dq[GQA], ov[GQA][8], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 * q4 = (const float4 *)(q_rot + (size_t)(qh_base + g) * 256 + lane * 8);
        float d_q; int dummy_isum;
        quantize_q_lane_i8(q4[0], q4[1], true, q_lo[g], q_hi[g], d_q, dummy_isum);
        dq[g] = d_q * LOG2E_OVER_16;
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[g][j] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    int q8_bi = lane >> 2;
    for (int pg_i = sp * 4 + warp_id; pg_i < n_pages; pg_i += FA_SPLIT_KV * 4) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_len - pg_pos0);
        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos);
        const KVQ8HeadTok * pg = page_table[pg_i];
        const KVQ8HeadTok * pg_k = pg + (0 * n_kv + kv_h) * KV_PAGE_SIZE;
        const KVQ8HeadTok * pg_v = pg + (1 * n_kv + kv_h) * KV_PAGE_SIZE;
        for (int t = 0; t < t_end; ++t) {
            const KVQ8HeadTok & kh = pg_k[t];
            float dk = __half2float(kh.d[q8_bi]);
            int2 ki2 = *(const int2 *)(kh.qs + lane * 8);
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + t, q_pos) : 0.0f;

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

    __shared__ float sm_m[4], sm_l[4], sm_o[4][256];
    int tid = warp_id * 32 + lane;
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { sm_m[warp_id] = m_run[g]; sm_l[warp_id] = l_run[g]; }
        ((float4 *)sm_o[warp_id])[lane * 2 + 0] = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        ((float4 *)sm_o[warp_id])[lane * 2 + 1] = make_float4(ov[g][4], ov[g][5], ov[g][6], ov[g][7]);
        __syncthreads();
        float mm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0 ? exp2f(sm_m[0]-mm) : 0, w1 = sm_l[1] > 0 ? exp2f(sm_m[1]-mm) : 0;
        float w2 = sm_l[2] > 0 ? exp2f(sm_m[2]-mm) : 0, w3 = sm_l[3] > 0 ? exp2f(sm_m[3]-mm) : 0;
        int slot_out = (qh_base + g) * FA_SPLIT_KV + sp;
        if (tid == 0) { part_m[slot_out] = mm; part_l[slot_out] = w0*sm_l[0] + w1*sm_l[1] + w2*sm_l[2] + w3*sm_l[3]; }
        float * po = part_o + (size_t)slot_out * 256;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d = i * 128 + tid;
            po[d] = w0*sm_o[0][d] + w1*sm_o[1][d] + w2*sm_o[2][d] + w3*sm_o[3][d];
        }
        if (g + 1 < GQA) __syncthreads();
    }
}

// GQA-Shared Split-KV Stage 1 RDNA Rotated KV (grid = dim3(n_head / GQA, FA_SPLIT_KV), block = dim3(32, 4))
// Uses int8 Q (4x smaller Q VGPRs) + 1-cycle v_perm_b32 + sudot4 Q.K + single-cycle exp2f + GQA=6 single-tile!
template <bool K_4BIT, int GQA>
__global__ __launch_bounds__(128, RDNA_KV_LAUNCH_MIN_BLOCKS)
void fa_decode_splitkv_rdna_gqa_kernel(
        const float * __restrict__ q_rot, uint8_t * const * __restrict__ page_table,
        const int32_t * __restrict__ d_pos, float * __restrict__ part_m, float * __restrict__ part_l,
        float * __restrict__ part_o, int n_head, int n_kv,
        const AttnFocusTable * __restrict__ focus = nullptr, int fa_layer_idx = -1) {
    int grp = blockIdx.x, sp = blockIdx.y, warp_id = threadIdx.y, lane = threadIdx.x;
    int qh_base = grp * GQA;
    int kv_h = qh_base / (n_head / n_kv);
    int q_pos = *d_pos;
    int seq_len = q_pos + 1, n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    if (sp * 4 >= n_pages) {
        if (warp_id == 0 && lane == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int slot = (qh_base + g) * FA_SPLIT_KV + sp;
                part_m[slot] = -1e30f; part_l[slot] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E_OVER_16 = 0.09016844005556021f;
    constexpr uint32_t KV2_LUT = 0x81DA7F26u; // int8 {+38, +127, -38, -127} = (127/LM2_HI)*{+LO,+HI,-LO,-HI}
    constexpr float KV2_SCALE = LM2_HI * (1.0f / 127.0f);
    constexpr uint32_t LO_BITS = 0x3EE7D2AFu; // 0.45278003f
    constexpr uint32_t HI_BITS = 0x3FC15568u; // 1.51041761f
    constexpr size_t K_STRUCT_SZ = K_4BIT ? sizeof(KVRDNA4HeadTok) : sizeof(KVRDNA2HeadTok);
    size_t v_byte_off = (size_t)n_kv * KV_PAGE_SIZE * K_STRUCT_SZ;
    bool layer_focus = attn_focus_layer_active(focus, fa_layer_idx);

    int grp_i = lane >> 3;
    int32_t q_lo[GQA], q_hi[GQA];
    int q_isum8[GQA];
    float dq[GQA], ov[GQA][8], m_run[GQA], l_run[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float4 * q4 = (const float4 *)(q_rot + (size_t)(qh_base + g) * 256 + lane * 8);
        float d_q;
        quantize_q_lane_i8(q4[0], q4[1], false, q_lo[g], q_hi[g], d_q, q_isum8[g]);
        dq[g] = d_q * (K_4BIT ? LOG2E_OVER_16 : (LOG2E_OVER_16 * KV2_SCALE));
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[g][j] = 0.0f;
        m_run[g] = -1e30f; l_run[g] = 0.0f;
    }

    for (int pg_i = sp * 4 + warp_id; pg_i < n_pages; pg_i += FA_SPLIT_KV * 4) {
        int pg_pos0 = pg_i * KV_PAGE_SIZE;
        int t_end = min(KV_PAGE_SIZE, seq_len - pg_pos0);
        bool pg_focus = layer_focus && attn_focus_page_active(focus, pg_pos0, pg_pos0 + t_end, q_pos);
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
            float f_bias = pg_focus ? attn_focus_bias_log2(focus, pg_pos0 + t, q_pos) : 0.0f;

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

    __shared__ float sm_m[4], sm_l[4], sm_o[4][256];
    int tid = warp_id * 32 + lane;
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { sm_m[warp_id] = m_run[g]; sm_l[warp_id] = l_run[g]; }
        ((float4 *)sm_o[warp_id])[lane * 2 + 0] = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        ((float4 *)sm_o[warp_id])[lane * 2 + 1] = make_float4(ov[g][4], ov[g][5], ov[g][6], ov[g][7]);
        __syncthreads();
        float mm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0 ? exp2f(sm_m[0]-mm) : 0, w1 = sm_l[1] > 0 ? exp2f(sm_m[1]-mm) : 0;
        float w2 = sm_l[2] > 0 ? exp2f(sm_m[2]-mm) : 0, w3 = sm_l[3] > 0 ? exp2f(sm_m[3]-mm) : 0;
        int slot_out = (qh_base + g) * FA_SPLIT_KV + sp;
        if (tid == 0) { part_m[slot_out] = mm; part_l[slot_out] = w0*sm_l[0] + w1*sm_l[1] + w2*sm_l[2] + w3*sm_l[3]; }
        float * po = part_o + (size_t)slot_out * 256;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d = i * 128 + tid;
            po[d] = w0*sm_o[0][d] + w1*sm_o[1][d] + w2*sm_o[2][d] + w3*sm_o[3][d];
        }
        if (g + 1 < GQA) __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4)
void argmax_stage1_kernel(const float * __restrict__ logits, int n_vocab, float * __restrict__ pv, int32_t * __restrict__ pi) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, stride = gridDim.x * 256;
    float bv = -1e38f; int32_t bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < n_vocab; i += stride) {
        float v = logits[i]; if (v > bv) { bv = v; bi = i; }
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

__global__ __launch_bounds__(256, 1)
void argmax_stage2_kernel(const float * __restrict__ pv, const int32_t * __restrict__ pi, int np, int32_t * d_tok, int32_t * d_pos, int32_t * out_toks, int32_t * d_step, int max_out_toks = 0) {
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
        *d_tok = si[0]; *d_pos += 1;
        if (out_toks && d_step) {
            int s = *d_step;
            if (s >= 0 && s < max_out_toks) out_toks[s] = si[0];
            *d_step = s + 1;
        }
    }
}

__global__ void advance_pos_only_kernel(const int32_t * __restrict__ next_toks, int idx, int32_t * d_tok, int32_t * d_pos) {
    if (threadIdx.x == 0) { *d_tok = next_toks[idx]; *d_pos += 1; }
}
