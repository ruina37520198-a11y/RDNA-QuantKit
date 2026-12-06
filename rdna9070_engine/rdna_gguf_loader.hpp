#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#endif

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// Unified RDNA-GGUF v3 + PrismML Bonsai + Standard GGML K-Quant type IDs
enum : uint32_t {
    RDNA_TYPE_F32      = 0,
    RDNA_TYPE_F16      = 1,
    RDNA_TYPE_Q4_0     = 2,   // GGML Q4_0: 18 B / 32w -> exact 0-loss 36 u32 / 256w Wave32 SoA (for embedded MTP blk.64)
    RDNA_TYPE_Q4_K     = 12,  // GGML Q4_K: 144 B / 256w -> exact 0-loss 36 u32 / 256w Wave32 SoA (0 extra VRAM!)
    RDNA_TYPE_Q6_K     = 14,  // GGML Q6_K: 210 B / 256w -> exact 0-loss 53 u32 / 256w Wave32 SoA (+0.95% for 4B alignment)
    RDNA_TYPE_PTQ1_0   = 143, // PrismML PTQ1_0: 28 B / 128w (1.750 bpw base-3 ternary) -> 7 u32 / 128w Wave32 SoA
    RDNA_TYPE_V4_64    = 150, // 52 B / 256w = 13 u32 (1.625 bpw, legacy)
    RDNA_TYPE_Q2U      = 151, // 68 B / 256w = 17 u32 (2.125 bpw, legacy)
    RDNA_TYPE_S4_8B    = 152, // 68 B / 256w = 17 u32 (2.125 bpw, Q2 4D-VQ symmetric codebook)
    RDNA_TYPE_Q4I      = 153, // 132 B / 256w = 33 u32 (4.125 bpw, legacy/MTP symmetric g=64)
    RDNA_TYPE_Q3G_PERM = 154, // 100 B / 256w = 25 u32 (3.125 bpw, 8-level Gaussian v_perm_b32 + g=64 E4M4)
    RDNA_TYPE_Q8I      = 155, // 260 B / 256w = 65 u32 (8.125 bpw, signed int8 + g=64 E4M4, 0-unpack dp4a_ss / exact i8 WMMA)
    RDNA_TYPE_Q4A      = 156, // 144 B / 256w = 36 u32 (4.500 bpw, g=32 asym [0..15] + E4M4 d + z_u8/8, exact i8 WMMA)
    RDNA_TYPE_Q6I      = 157, // 200 B / 256w = 50 u32 (6.250 bpw, g=32 sym [-32..31] 4b+2b + E4M4 d, exact i8 WMMA)
    RDNA_TYPE_Q5A      = 158, // 176 B / 256w = 44 u32 (5.500 bpw, g=32 asym [0..31] 4b+1b + E4M4 d + z_u8/4, exact i8 WMMA)
    RDNA_TYPE_Q3A      = 159, // 112 B / 256w = 28 u32 (3.500 bpw, g=32 asym [0..7] 3b + E4M4 d + z_u8/16, exact i8 WMMA)
};

static constexpr int RDNA_Q4K_SOA_NW = 36; // 32 linearized nibble words + dm + scales[0..11] (3 u32)
static constexpr int RDNA_Q6K_SOA_NW = 53; // 48 linearized (lo0,lo1,hi) words + 4 scale words + 1 fp16 d word

struct BlockPTQ1_0 {
    uint8_t  qs[24];
    uint8_t  qh[2];
    uint16_t d_bits; // raw IEEE-754 fp16 scale
};
static_assert(sizeof(BlockPTQ1_0) == 28, "BlockPTQ1_0 must be 28 bytes");

template <uint32_t FMT>
static constexpr int rdna_nw_v =
    (FMT == RDNA_TYPE_V4_64)    ? 13 :
    (FMT == RDNA_TYPE_Q2U)      ? 17 :
    (FMT == RDNA_TYPE_S4_8B)    ? 17 :
    (FMT == RDNA_TYPE_Q3G_PERM) ? 25 :
    (FMT == RDNA_TYPE_Q3A)      ? 28 :
    (FMT == RDNA_TYPE_Q4I)      ? 33 :
    (FMT == RDNA_TYPE_Q4A)      ? 36 :
    (FMT == RDNA_TYPE_Q5A)      ? 44 :
    (FMT == RDNA_TYPE_Q6I)      ? 50 :
    (FMT == RDNA_TYPE_Q8I)      ? 65 : 0;

template <uint32_t FMT>
static constexpr int rdna_gw_v =
    (FMT == RDNA_TYPE_V4_64)    ?  3 :
    (FMT == RDNA_TYPE_Q2U)      ?  4 :
    (FMT == RDNA_TYPE_S4_8B)    ?  4 :
    (FMT == RDNA_TYPE_Q3G_PERM) ?  6 :
    (FMT == RDNA_TYPE_Q3A)      ?  6 :
    (FMT == RDNA_TYPE_Q4I)      ?  8 :
    (FMT == RDNA_TYPE_Q4A)      ?  8 :
    (FMT == RDNA_TYPE_Q5A)      ? 10 :
    (FMT == RDNA_TYPE_Q6I)      ? 12 :
    (FMT == RDNA_TYPE_Q8I)      ? 16 : 0;

template <uint32_t FMT>
static constexpr bool rdna_is_g32_v =
    (FMT == RDNA_TYPE_Q4A || FMT == RDNA_TYPE_Q6I || FMT == RDNA_TYPE_Q5A || FMT == RDNA_TYPE_Q3A);

template <uint32_t FMT>
static constexpr bool rdna_is_asym_v =
    (FMT == RDNA_TYPE_Q4A || FMT == RDNA_TYPE_Q5A || FMT == RDNA_TYPE_Q3A);

template <uint32_t FMT>
static constexpr float rdna_i8_inv_zscale_v =
    (FMT == RDNA_TYPE_Q4A) ? 0.125f  :
    (FMT == RDNA_TYPE_Q5A) ? 0.25f   :
    (FMT == RDNA_TYPE_Q3A) ? 0.0625f : 1.0f;

__host__ __device__ inline int rdna_words_per_256(uint32_t t) {
    switch (t) {
        case RDNA_TYPE_V4_64:    return 13;
        case RDNA_TYPE_Q2U:      return 17;
        case RDNA_TYPE_S4_8B:    return 17;
        case RDNA_TYPE_Q4I:      return 33;
        case RDNA_TYPE_Q3G_PERM: return 25;
        case RDNA_TYPE_Q8I:      return 65;
        case RDNA_TYPE_Q4A:      return 36;
        case RDNA_TYPE_Q6I:      return 50;
        case RDNA_TYPE_Q5A:      return 44;
        case RDNA_TYPE_Q3A:      return 28;
        default: return 0;
    }
}

// Generic Wave32 SoA repacker for ANY NW-word-per-256 format (NW = 13, 17, 33)
template <int NW>
__global__ void repack_words_to_soa_kernel(
        const uint32_t * __restrict__ src_words,
        uint32_t * __restrict__ dst_soa,
        int M, int n_kblk256) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int kb  = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || kb >= n_kblk256) return;
    int tile = row >> 5;
    int lane = row & 31;
    const uint32_t * blk = src_words + ((size_t)row * n_kblk256 + kb) * NW;
    size_t dst_base = ((size_t)tile * n_kblk256 + kb) * (NW * 32) + lane;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        dst_soa[dst_base + w * 32] = blk[w];
    }
}

// Repack [M, K/128] row-major BlockPTQ1_0 (7 u32/blk) -> Wave32 SoA [M/32, K/128, 7, 32] uint32_t
__global__ void repack_ptq1_0_to_soa_kernel(
        const uint32_t * __restrict__ src_words,
        uint32_t * __restrict__ dst_soa,
        int M, int n_kblk128) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int kb  = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || kb >= n_kblk128) return;
    int tile = row >> 5;
    int lane = row & 31;
    const uint32_t * blk = src_words + ((size_t)row * n_kblk128 + kb) * 7;
    size_t dst_base = ((size_t)tile * n_kblk128 + kb) * (7 * 32) + lane;
#pragma unroll
    for (int w = 0; w < 7; ++w) {
        dst_soa[dst_base + w * 32] = blk[w];
    }
}

// Repack [M, K/32] raw GGML Q4_0 (18 B = 9 u16 per 32w) -> exact 0-loss Wave32 SoA [M/32, K/256, 36, 32] uint32_t
__global__ void repack_q4_0_to_soa_kernel(
        const uint16_t * __restrict__ src_u16,
        uint32_t * __restrict__ dst_soa,
        int M, int n_kblk256) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int kb  = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || kb >= n_kblk256) return;
    int tile = row >> 5;
    int lane = row & 31;
    int n_kblk32 = n_kblk256 * 8;
    size_t dst_base = ((size_t)tile * n_kblk256 + kb) * (36 * 32) + lane;
    uint32_t d_pair[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const uint16_t * blk16 = src_u16 + ((size_t)row * n_kblk32 + (size_t)kb * 8 + sb) * 9;
        uint32_t d_bits = (uint32_t)blk16[0];
        if ((sb & 1) == 0) d_pair[sb >> 1]  = d_bits;
        else               d_pair[sb >> 1] |= (d_bits << 16);
        uint32_t q0 = (uint32_t)blk16[1] | ((uint32_t)blk16[2] << 16);
        uint32_t q1 = (uint32_t)blk16[3] | ((uint32_t)blk16[4] << 16);
        uint32_t q2 = (uint32_t)blk16[5] | ((uint32_t)blk16[6] << 16);
        uint32_t q3 = (uint32_t)blk16[7] | ((uint32_t)blk16[8] << 16);
        dst_soa[dst_base + (sb * 4 + 0) * 32] = ( q0       & 0x0F0F0F0Fu) | ((q1 & 0x0F0F0F0Fu) << 4);
        dst_soa[dst_base + (sb * 4 + 1) * 32] = ( q2       & 0x0F0F0F0Fu) | ((q3 & 0x0F0F0F0Fu) << 4);
        dst_soa[dst_base + (sb * 4 + 2) * 32] = ((q0 >> 4) & 0x0F0F0F0Fu) | ( q1 & 0xF0F0F0F0u);
        dst_soa[dst_base + (sb * 4 + 3) * 32] = ((q2 >> 4) & 0x0F0F0F0Fu) | ( q3 & 0xF0F0F0F0u);
    }
    dst_soa[dst_base + 32 * 32] = d_pair[0];
    dst_soa[dst_base + 33 * 32] = d_pair[1];
    dst_soa[dst_base + 34 * 32] = d_pair[2];
    dst_soa[dst_base + 35 * 32] = d_pair[3];
}

// Repack [M, K/256] raw GGML Q4_K (144 B = 36 u32 / 256w) -> exact 0-loss Wave32 SoA [M/32, K/256, 36, 32] u32
// Words 0..31: linearized 32-elem subblock nibble pairs (4 u32/subblock, matching Q8Blk128 order!)
// Words 32..35: raw dm (fp16 d | fp16 dmin<<16) + scales[0..11] (3 u32)
__global__ void repack_q4_k_to_soa_kernel(
        const uint32_t * __restrict__ src_u32,
        uint32_t * __restrict__ dst_soa,
        int M, int n_kblk256) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int kb  = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || kb >= n_kblk256) return;
    int tile = row >> 5;
    int lane = row & 31;
    const uint32_t * blk = src_u32 + ((size_t)row * n_kblk256 + kb) * 36;
    size_t dst_base = ((size_t)tile * n_kblk256 + kb) * (36 * 32) + lane;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t * qp = blk + 4 + c * 8;
        int sb0 = c * 2;
        int sb1 = c * 2 + 1;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t q0 = qp[t * 2 + 0];
            uint32_t q1 = qp[t * 2 + 1];
            dst_soa[dst_base + (sb0 * 4 + t) * 32] = ( q0       & 0x0F0F0F0Fu) | ((q1 & 0x0F0F0F0Fu) << 4);
            dst_soa[dst_base + (sb1 * 4 + t) * 32] = ((q0 >> 4) & 0x0F0F0F0Fu) | ( q1 & 0xF0F0F0F0u);
        }
    }
    dst_soa[dst_base + 32 * 32] = blk[0]; // dm
    dst_soa[dst_base + 33 * 32] = blk[1]; // scales[0..3]
    dst_soa[dst_base + 34 * 32] = blk[2]; // scales[4..7]
    dst_soa[dst_base + 35 * 32] = blk[3]; // scales[8..11]
}

// Repack [M, K/256] raw GGML Q6_K (210 B / 256w) -> exact 0-loss Wave32 SoA [M/32, K/256, 53, 32] u32
// Words 0..47: 16 linearized 16-elem subblocks x 3 u32 (lo0, lo1, hi2x4)
// Words 48..51: scales[0..15] packed as 4 int8x4 u32; Word 52: fp16 d (low 16 bits)
__global__ void repack_q6_k_to_soa_kernel(
        const uint8_t * __restrict__ src_u8,
        uint32_t * __restrict__ dst_soa,
        int M, int n_kblk256) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int kb  = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || kb >= n_kblk256) return;
    int tile = row >> 5;
    int lane = row & 31;
    const uint8_t * blk = src_u8 + ((size_t)row * n_kblk256 + kb) * 210;
    const uint8_t * ql = blk + 0;
    const uint8_t * qh = blk + 128;
    const uint8_t * sc = blk + 192;
    size_t dst_base = ((size_t)tile * n_kblk256 + kb) * (53 * 32) + lane;

#pragma unroll 1
    for (int s16 = 0; s16 < 16; ++s16) {
        int h       = s16 >> 3;        // 0 or 1 (128-elem half)
        int sb_h    = s16 & 7;         // 0..7 inside half
        int q_group = sb_h >> 1;       // 0..3 (0..31, 32..63, 64..95, 96..127)
        int l_base  = (sb_h & 1) * 16; // 0 or 16
        int ql_off  = h * 64 + (q_group & 1) * 32;
        int ql_sh   = (q_group >> 1) * 4;
        int qh_off  = h * 32;
        int qh_sh   = q_group * 2;

        uint32_t lo0 = 0u, lo1 = 0u, hiw = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int l0 = l_base + 0 + b, l1 = l_base + 4 + b, l2 = l_base + 8 + b, l3 = l_base + 12 + b;
            uint32_t v0 = (ql[ql_off + l0] >> ql_sh) & 0xFu;
            uint32_t v1 = (ql[ql_off + l1] >> ql_sh) & 0xFu;
            uint32_t v2 = (ql[ql_off + l2] >> ql_sh) & 0xFu;
            uint32_t v3 = (ql[ql_off + l3] >> ql_sh) & 0xFu;
            uint32_t h0 = (qh[qh_off + l0] >> qh_sh) & 0x3u;
            uint32_t h1 = (qh[qh_off + l1] >> qh_sh) & 0x3u;
            uint32_t h2 = (qh[qh_off + l2] >> qh_sh) & 0x3u;
            uint32_t h3 = (qh[qh_off + l3] >> qh_sh) & 0x3u;
            lo0 |= (v0 | (v1 << 4)) << (8 * b);
            lo1 |= (v2 | (v3 << 4)) << (8 * b);
            hiw |= (h0 | (h1 << 2) | (h2 << 4) | (h3 << 6)) << (8 * b);
        }
        dst_soa[dst_base + (s16 * 3 + 0) * 32] = lo0;
        dst_soa[dst_base + (s16 * 3 + 1) * 32] = lo1;
        dst_soa[dst_base + (s16 * 3 + 2) * 32] = hiw;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        dst_soa[dst_base + (48 + w) * 32] =
            (uint32_t)sc[w * 4 + 0] | ((uint32_t)sc[w * 4 + 1] << 8) |
            ((uint32_t)sc[w * 4 + 2] << 16) | ((uint32_t)sc[w * 4 + 3] << 24);
    }
    dst_soa[dst_base + 52 * 32] = (uint32_t)blk[208] | ((uint32_t)blk[209] << 8);
}

__global__ void f32_to_f16_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

struct RDNAMatrix {
    const uint32_t * soa = nullptr; // Wave32 SoA [M/32, K/256, NW, 32] (or [n_exps, M/32, K/256, NW, 32])
    uint32_t type = 0;              // RDNA 150..159, PTQ1_0=143, Q4_0=2, Q4_K=12, Q6_K=14
    int M = 0;
    int K = 0;
    float t_scale = 1.0f;
    int n_exps = 1;                 // >1 for stacked 3D MoE expert tensors
    size_t exp_stride_u32 = 0;      // uint32_t stride per expert in soa
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t  dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;

    bool n_elements_checked(size_t & out) const {
        if (n_dims == 0 || n_dims > 4) return false;
        size_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) {
            if (dims[i] <= 0) return false;
            size_t d = (size_t)dims[i];
            if (n > SIZE_MAX / d) return false;
            n *= d;
        }
        out = n;
        return true;
    }
    size_t n_elements() const {
        size_t n = 0;
        return n_elements_checked(n) ? n : 0;
    }
    bool n_bytes_checked(size_t & out) const {
        size_t ne = 0;
        if (!n_elements_checked(ne)) return false;
        if (type == RDNA_TYPE_F32) {
            if (ne > SIZE_MAX / 4) return false;
            out = ne * 4; return true;
        }
        if (type == RDNA_TYPE_F16) {
            if (ne > SIZE_MAX / 2) return false;
            out = ne * 2; return true;
        }
        if (type == RDNA_TYPE_Q4_0) {
            if ((ne % 32) != 0) return false;
            size_t nb = ne / 32;
            if (nb > SIZE_MAX / 18) return false;
            out = nb * 18; return true;
        }
        if (type == RDNA_TYPE_Q4_K) {
            if ((ne % 256) != 0) return false;
            size_t nb = ne / 256;
            if (nb > SIZE_MAX / 144) return false;
            out = nb * 144; return true;
        }
        if (type == RDNA_TYPE_Q6_K) {
            if ((ne % 256) != 0) return false;
            size_t nb = ne / 256;
            if (nb > SIZE_MAX / 210) return false;
            out = nb * 210; return true;
        }
        if (type == RDNA_TYPE_PTQ1_0) {
            if ((ne % 128) != 0) return false;
            size_t nb = ne / 128;
            if (nb > SIZE_MAX / 28) return false;
            out = nb * 28; return true;
        }
        int nw = rdna_words_per_256(type);
        if (nw > 0) {
            if ((ne % 256) != 0) return false;
            size_t nb = ne / 256;
            size_t stride = (size_t)nw * 4;
            if (nb > SIZE_MAX / stride) return false;
            out = nb * stride; return true;
        }
        return false;
    }
    size_t n_bytes() const {
        size_t nb = 0;
        return n_bytes_checked(nb) ? nb : 0;
    }
    size_t soa_bytes() const {
        if (type == RDNA_TYPE_Q6_K) {
            size_t ne = n_elements();
            return (ne / 256) * (size_t)RDNA_Q6K_SOA_NW * 4ULL;
        }
        return n_bytes();
    }
};

struct RDNALayerWeights {
    bool is_fa = false;
    bool is_moe = false;
    const float * attn_norm = nullptr;
    const float * post_attn_norm = nullptr;

    // GDN (also attn_gate is shared with MiniCPM5 gated FA!)
    RDNAMatrix attn_qkv;
    RDNAMatrix attn_gate;
    RDNAMatrix ssm_out;
    const __half * ssm_alpha_f16 = nullptr;
    const __half * ssm_beta_f16  = nullptr;
    const float  * ssm_dt_bias   = nullptr;
    const float  * ssm_a         = nullptr;
    const float  * ssm_conv1d    = nullptr;
    const float  * ssm_norm      = nullptr;

    // Full Attention
    RDNAMatrix attn_q;
    RDNAMatrix attn_k;
    RDNAMatrix attn_v;
    RDNAMatrix attn_output;
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;

    // Dense SwiGLU FFN
    RDNAMatrix ffn_gate;
    RDNAMatrix ffn_up;
    RDNAMatrix ffn_down;

    // Sparse MoE FFN (MiniCPM5-15B-A2.5B layers 1..27)
    const float * ffn_gate_inp = nullptr; // [n_expert, n_embd] F32 router weights
    const float * exp_probs_b  = nullptr; // [n_expert] F32 routing bias (e-score correction)
    RDNAMatrix ffn_gate_shexp;
    RDNAMatrix ffn_up_shexp;
    RDNAMatrix ffn_down_shexp;
    RDNAMatrix ffn_gate_exps;             // stacked [n_gpu_experts, M/32, K/256, NW, 32]
    RDNAMatrix ffn_up_exps;
    RDNAMatrix ffn_down_exps;

    // Hybrid CPU-Resident MoE Experts (all [0..n_expert-1] addressable via read-only GGUF mmap;
    // GPU VRAM holds [0..n_gpu_experts-1] physical slots mapped dynamically via d_exp_slot[n_expert])
    int n_gpu_experts = 0;
    int n_cpu_experts = 0;
    int16_t * d_exp_slot = nullptr;       // [n_expert] GPU slot index [0..n_gpu_experts-1] or -1 if CPU-only (nullptr when pure GPU/CPU)
    const uint8_t * cpu_gate_exps = nullptr;
    const uint8_t * cpu_up_exps   = nullptr;
    const uint8_t * cpu_down_exps = nullptr;
    uint32_t cpu_gate_type = 0, cpu_up_type = 0, cpu_down_type = 0;
    size_t cpu_gate_row_bytes = 0, cpu_up_row_bytes = 0, cpu_down_row_bytes = 0;
    size_t cpu_gate_exp_bytes = 0, cpu_up_exp_bytes = 0, cpu_down_exp_bytes = 0;
};

struct RDNAModel {
    int n_layer = 24;
    int n_embd = 1024;
    int n_ff = 3584;
    int n_vocab = 248320;
    int n_head = 8;
    int n_head_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    int full_attn_interval = 4;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    // GDN
    int gdn_d_inner = 2048;
    int gdn_head_dim = 128;
    int gdn_num_k_heads = 16;
    int gdn_num_v_heads = 16;
    int gdn_conv_kernel = 4;
    int gdn_conv_channels = 6144;

    // MiniCPM5 MoE
    bool  is_minicpm5_moe = false;
    int   n_expert = 0;
    int   n_expert_used = 0;
    int   n_expert_shared = 0;
    int   n_ff_exp = 0;
    int   n_layer_dense_lead = 0;
    int   expert_gating_func = 2;       // 2 = sigmoid
    bool  expert_weights_norm = true;
    float expert_weights_scale = 1.0f;
    int   moe_gpu_experts = 0;          // routed experts kept in GPU VRAM per MoE layer
    int   moe_cpu_experts = 0;          // routed experts offloaded to Host RAM & computed concurrently on CPU
    size_t total_host_moe_weights = 0;
    std::vector<void *> host_moe_allocations;
    // Read-only GGUF memory map for zero-duplication Hybrid MoE & Dynamic GPU Hot-Expert Cache
    const uint8_t * gguf_mmap_base = nullptr;
    size_t          gguf_mmap_size = 0;
    void *          gguf_mmap_hfile = nullptr;
    void *          gguf_mmap_hmap  = nullptr;
    int             gguf_mmap_fd    = -1;
    bool  has_cpu_moe_experts() const { return is_minicpm5_moe && moe_cpu_experts > 0; }
    bool  has_hybrid_moe_split() const { return is_minicpm5_moe && moe_gpu_experts > 0 && moe_cpu_experts > 0; }

    bool tied_output = true;
    bool gdn_grouped_heads = false;
    bool gdn_out_head_perm = false;   // PrismML prism.hadamard.gdn_v_grouped: permute GDN output heads before ssm_out
    bool has_embedded_mtp = false;    // Embedded blk.{n_layer}.nextn.* (e.g. Bonsai 27B blk.64 Q4_0 MTP)
    int  embedded_mtp_layer = -1;
    int hadamard_block = 512;
    int bos_token_id = -1;
    int eos_token_id = -1;
    int eot_token_id = -1;
    bool has_tokenizer_vocab = false;

    // Codebooks on GPU (raw int8/uint8 for decode dp4a + pre-encoded OCP FP8 E4M3 & odd-INT8 for fused WMMA prefill)
    const uint32_t * d_v4_64_lut32 = nullptr;       // [32]
    const uint32_t * d_s4_8b_shape16 = nullptr;     // [16]
    const uint32_t * d_v4_64_lut32_fp8 = nullptr;   // [32] OCP FP8 E4M3
    const uint32_t * d_s4_8b_shape16_fp8 = nullptr; // [16] OCP FP8 E4M3
    const uint32_t * d_v4_64_lut32_i8 = nullptr;    // [32] exact signed odd int8 (2*b+1)
    const uint32_t * d_s4_8b_shape16_i8 = nullptr;  // [16] exact signed odd int8 (2*b+1)

    // Explicit Hadamard signs keyed by width
    const float * signs_embd = nullptr;
    const float * signs_gdn  = nullptr;
    const float * signs_ff   = nullptr;

    // Global weights
    const uint32_t * token_embd_raw = nullptr; // row-major [n_vocab, n_embd/256, NW] (GPU VRAM or mapped Host RAM)
    uint32_t token_embd_type = 0;
    float token_embd_tscale = 1.0f;
    void * host_embd_alloc = nullptr;          // pinned mapped Host RAM backing token_embd_raw when --cpu-embd is set
    bool token_embd_on_host = false;
    size_t total_host_weights = 0;

    const float * output_norm = nullptr;
    RDNAMatrix output_head;

    std::vector<RDNALayerWeights> layers;
    std::vector<void *> device_allocations;
    size_t total_vram_weights = 0;

    // Exact zero-slack 64-MiB-capped GPU slab allocator:
    // Reduces ~851 WDDM hipMallocs to ~160 exact slabs (0 dead tail) while staying below AMD WDDM PAL's
    // large-allocation shared-spill threshold (~200+ MiB slabs get evicted above 9.2 GiB on fragmented Windows VRAM!).
    static constexpr size_t SLAB_ALIGN = 256;
    static constexpr size_t MAX_SLAB_BYTES = 64ULL * 1024 * 1024; // 64 MiB WDDM fragmented-Dedicated-friendly cap
    uint8_t * cur_slab = nullptr;
    size_t cur_slab_used = 0;
    size_t cur_slab_cap = 0;
    std::vector<size_t> planned_slab_caps;
    size_t next_planned_slab = 0;
    size_t plan_cur_used = 0;

    void plan_alloc(size_t bytes) {
        size_t aligned = (bytes + SLAB_ALIGN - 1) & ~(SLAB_ALIGN - 1);
        if (plan_cur_used > 0 && plan_cur_used + aligned > MAX_SLAB_BYTES) {
            planned_slab_caps.push_back(plan_cur_used);
            plan_cur_used = 0;
        }
        plan_cur_used += aligned;
    }

    void finish_slab_plan() {
        if (plan_cur_used > 0) {
            planned_slab_caps.push_back(plan_cur_used);
            plan_cur_used = 0;
        }
    }

    bool open_gguf_mmap(const char * path, uint64_t expected_size) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (gguf_mmap_base) return true;
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
        UINT cp = CP_UTF8;
        if (wlen <= 0) {
            cp = CP_ACP;
            wlen = MultiByteToWideChar(cp, 0, path, -1, nullptr, 0);
        }
        if (wlen <= 0) return false;
        std::vector<wchar_t> wpath((size_t)wlen);
        MultiByteToWideChar(cp, 0, path, -1, wpath.data(), wlen);
        HANDLE hf = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0 || (uint64_t)fsz.QuadPart < expected_size) {
            CloseHandle(hf);
            return false;
        }
        HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) { CloseHandle(hf); return false; }
        void * base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!base) { CloseHandle(hm); CloseHandle(hf); return false; }
        gguf_mmap_hfile = (void *)hf;
        gguf_mmap_hmap  = (void *)hm;
        gguf_mmap_base  = (const uint8_t *)base;
        gguf_mmap_size  = (size_t)fsz.QuadPart;
        return true;
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size < expected_size) {
            close(fd);
            return false;
        }
        void * base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { close(fd); return false; }
        gguf_mmap_fd   = fd;
        gguf_mmap_base = (const uint8_t *)base;
        gguf_mmap_size = (size_t)st.st_size;
        return true;
#endif
#else
        (void)path; (void)expected_size;
        return false;
#endif
    }

    void close_gguf_mmap() {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
        if (gguf_mmap_base)  { UnmapViewOfFile((LPCVOID)gguf_mmap_base); gguf_mmap_base = nullptr; }
        if (gguf_mmap_hmap)  { CloseHandle((HANDLE)gguf_mmap_hmap); gguf_mmap_hmap = nullptr; }
        if (gguf_mmap_hfile) { CloseHandle((HANDLE)gguf_mmap_hfile); gguf_mmap_hfile = nullptr; }
#else
        if (gguf_mmap_base && gguf_mmap_size > 0) { munmap((void *)gguf_mmap_base, gguf_mmap_size); gguf_mmap_base = nullptr; }
        if (gguf_mmap_fd >= 0) { close(gguf_mmap_fd); gguf_mmap_fd = -1; }
#endif
        gguf_mmap_size = 0;
#endif
    }

    ~RDNAModel() {
        if (host_embd_alloc) {
            (void)hipHostFree(host_embd_alloc);
            host_embd_alloc = nullptr;
        }
#if !defined(__HIP_DEVICE_COMPILE__)
        close_gguf_mmap();
        for (void * hp : host_moe_allocations) {
            if (!hp) continue;
#if defined(_WIN32)
            _aligned_free(hp);
#else
            free(hp);
#endif
        }
        host_moe_allocations.clear();
#endif
        for (void * p : device_allocations) {
            if (p) (void)hipFree(p);
        }
    }

    template <typename T>
    T * alloc_gpu(size_t count) {
        size_t bytes = count * sizeof(T);
        size_t aligned = (bytes + SLAB_ALIGN - 1) & ~(SLAB_ALIGN - 1);
        if (!cur_slab || cur_slab_used + aligned > cur_slab_cap) {
            size_t want = aligned;
            if (next_planned_slab < planned_slab_caps.size() && planned_slab_caps[next_planned_slab] >= aligned) {
                want = planned_slab_caps[next_planned_slab++];
            } else {
                want = std::max(aligned, MAX_SLAB_BYTES);
            }
            void * p = nullptr;
            HIP_CHECK(hipMalloc(&p, want));
            device_allocations.push_back(p);
            cur_slab = (uint8_t *)p;
            cur_slab_used = 0;
            cur_slab_cap = want;
        }
        T * out = (T *)(cur_slab + cur_slab_used);
        cur_slab_used += aligned;
        total_vram_weights += bytes;
        return out;
    }
};

class RDNAGGUFFile {
public:
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, float> tscales;
    std::unordered_map<int, std::vector<float>> signs_by_width;
    std::vector<uint32_t> v4_64_lut32;
    std::vector<uint32_t> s4_8b_shape16;
    uint64_t data_offset = 0;
    uint32_t alignment = 32;

    // Model hyperparams parsed from GGUF KV
    std::string arch_name;
    int n_layer = 24, n_embd = 1024, n_ff = 3584, n_head = 8, n_head_kv = 2;
    int head_dim = 256, rope_dim = 64, full_attn_interval = 4;
    int gdn_d_inner = 2048, gdn_head_dim = 128, gdn_num_k_heads = 16, gdn_num_v_heads = 16, gdn_conv_kernel = 4;
    int n_expert = 0, n_expert_used = 0, n_expert_shared = 0, n_ff_exp = 0, n_layer_dense_lead = 0;
    int expert_gating_func = 2;
    bool expert_weights_norm = true;
    float expert_weights_scale = 1.0f;
    float rope_freq_base = 10000000.0f, rms_eps = 1e-6f;
    bool tied_output = true, has_tied_output_kv = false, gdn_grouped_heads = false, gdn_out_head_perm = false;
    bool is_prism_bonsai = false;
    bool is_minicpm5_moe = false;
    int nextn_predict_layers = 0;
    int hadamard_block = 512;
    int bos_token_id = -1, eos_token_id = -1, eot_token_id = -1;
    int im_end_token_id = -1;
    bool has_tokenizer_vocab = false;
    uint64_t file_size = 0;

    static inline size_t pad_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

    bool open_and_parse(const char * path, std::string & err) {
        FILE * fp = fopen(path, "rb");
        if (!fp) { err = "Failed to open GGUF file"; return false; }
        _fseeki64(fp, 0, SEEK_END);
        long long fsz = _ftelli64(fp);
        if (fsz < 24) { fclose(fp); err = "Truncated GGUF file"; return false; }
        file_size = (uint64_t)fsz;
        _fseeki64(fp, 0, SEEK_SET);
        char magic[4];
        if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GGUF", 4) != 0) {
            fclose(fp); err = "Invalid GGUF magic"; return false;
        }
        uint32_t version = 0; uint64_t n_tensors = 0, n_kv = 0;
        fread(&version, 4, 1, fp); fread(&n_tensors, 8, 1, fp); fread(&n_kv, 8, 1, fp);

        auto read_u32 = [&]() -> uint32_t { uint32_t v=0; fread(&v, 4, 1, fp); return v; };
        auto read_f32 = [&]() -> float    { float v=0; fread(&v, 4, 1, fp); return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v=0; fread(&v, 8, 1, fp); return v; };
        auto read_u8  = [&]() -> uint8_t  { uint8_t v=0; fread(&v, 1, 1, fp); return v; };
        auto read_str = [&]() -> std::string {
            uint64_t n = read_u64();
            std::string s(n, '\0');
            if (n) fread(&s[0], 1, n, fp);
            return s;
        };
        auto scalar_size = [](uint32_t vt) -> size_t {
            switch (vt) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };

        std::vector<int32_t> sign_widths, sign_values;
        std::vector<std::string> ts_names;
        std::vector<float> ts_vals;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = read_u32();
            if (vt == 8) {
                std::string sval = read_str();
                if (key == "general.architecture") {
                    arch_name = sval;
                    if (arch_name == "minicpm5_moe") is_minicpm5_moe = true;
                }
            } else if (vt == 9) {
                uint32_t at = read_u32();
                uint64_t al = read_u64();
                if ((key == "rdnaq.sign_widths" || key == "prism.hadamard.sign_widths") && at == 5) {
                    sign_widths.resize(al); if (al) fread(sign_widths.data(), 4, al, fp);
                    if (key == "prism.hadamard.sign_widths") is_prism_bonsai = true;
                } else if ((key == "rdnaq.sign_values" || key == "prism.hadamard.sign_values") && at == 5) {
                    sign_values.resize(al); if (al) fread(sign_values.data(), 4, al, fp);
                    if (key == "prism.hadamard.sign_values") is_prism_bonsai = true;
                } else if (key == "rdnaq.v4_64_lut32" && at == 4) {
                    v4_64_lut32.resize(al); if (al) fread(v4_64_lut32.data(), 4, al, fp);
                } else if (key == "rdnaq.s4_8b_shape16" && at == 4) {
                    s4_8b_shape16.resize(al); if (al) fread(s4_8b_shape16.data(), 4, al, fp);
                } else if (key == "rdnaq.tscale_names" && at == 8) {
                    ts_names.resize(al);
                    for (uint64_t j = 0; j < al; ++j) ts_names[j] = read_str();
                } else if (key == "rdnaq.tscale_values" && at == 6) {
                    ts_vals.resize(al); if (al) fread(ts_vals.data(), 4, al, fp);
                } else {
                    bool is_vocab_toks = (key == "tokenizer.ggml.tokens" && at == 8 && al > 0);
                    if (is_vocab_toks) has_tokenizer_vocab = true;
                    if (at == 8) {
                        for (uint64_t j = 0; j < al; ++j) {
                            uint64_t sl = read_u64();
                            if (is_vocab_toks && is_minicpm5_moe && sl == 10 && im_end_token_id < 0) {
                                char tmp10[10];
                                if (fread(tmp10, 1, 10, fp) == 10 && memcmp(tmp10, "<|im_end|>", 10) == 0) {
                                    im_end_token_id = (int)j;
                                }
                            } else {
                                _fseeki64(fp, (long long)sl, SEEK_CUR);
                            }
                        }
                    } else {
                        _fseeki64(fp, (long long)(scalar_size(at) * al), SEEK_CUR);
                    }
                }
            } else {
                if      (key == "general.alignment" && vt == 4) alignment = read_u32();
                else if ((key == "qwen35.block_count" || key == "minicpm5_moe.block_count") && vt == 4) n_layer = (int)read_u32();
                else if ((key == "qwen35.embedding_length" || key == "minicpm5_moe.embedding_length") && vt == 4) n_embd = (int)read_u32();
                else if ((key == "qwen35.feed_forward_length" || key == "minicpm5_moe.feed_forward_length") && vt == 4) n_ff = (int)read_u32();
                else if ((key == "qwen35.attention.head_count" || key == "minicpm5_moe.attention.head_count") && vt == 4) n_head = (int)read_u32();
                else if ((key == "qwen35.attention.head_count_kv" || key == "minicpm5_moe.attention.head_count_kv") && vt == 4) n_head_kv = (int)read_u32();
                else if ((key == "qwen35.attention.key_length" || key == "minicpm5_moe.attention.key_length") && vt == 4) head_dim = (int)read_u32();
                else if ((key == "qwen35.rope.dimension_count" || key == "minicpm5_moe.rope.dimension_count") && vt == 4) rope_dim = (int)read_u32();
                else if ((key == "qwen35.rope.freq_base" || key == "minicpm5_moe.rope.freq_base") && vt == 6) rope_freq_base = read_f32();
                else if ((key == "qwen35.attention.layer_norm_rms_epsilon" || key == "minicpm5_moe.attention.layer_norm_rms_epsilon") && vt == 6) rms_eps = read_f32();
                else if (key == "qwen35.full_attention_interval" && vt == 4) full_attn_interval = (int)read_u32();
                else if (key == "qwen35.ssm.inner_size" && vt == 4) gdn_d_inner = (int)read_u32();
                else if (key == "qwen35.ssm.state_size" && vt == 4) gdn_head_dim = (int)read_u32();
                else if (key == "qwen35.ssm.group_count" && vt == 4) gdn_num_k_heads = (int)read_u32();
                else if (key == "qwen35.ssm.time_step_rank" && vt == 4) gdn_num_v_heads = (int)read_u32();
                else if (key == "qwen35.ssm.conv_kernel" && vt == 4) gdn_conv_kernel = (int)read_u32();
                else if (key == "minicpm5_moe.expert_count" && vt == 4) n_expert = (int)read_u32();
                else if (key == "minicpm5_moe.expert_used_count" && vt == 4) n_expert_used = (int)read_u32();
                else if (key == "minicpm5_moe.expert_shared_count" && vt == 4) n_expert_shared = (int)read_u32();
                else if (key == "minicpm5_moe.expert_feed_forward_length" && vt == 4) n_ff_exp = (int)read_u32();
                else if (key == "minicpm5_moe.leading_dense_block_count" && vt == 4) n_layer_dense_lead = (int)read_u32();
                else if (key == "minicpm5_moe.expert_gating_func" && vt == 4) expert_gating_func = (int)read_u32();
                else if (key == "minicpm5_moe.expert_weights_norm" && vt == 7) expert_weights_norm = (read_u8() != 0);
                else if (key == "minicpm5_moe.expert_weights_norm" && vt == 4) expert_weights_norm = (read_u32() != 0);
                else if (key == "minicpm5_moe.expert_weights_scale" && vt == 6) expert_weights_scale = read_f32();
                else if (key == "rdnaq.hadamard_block_size" && vt == 4) hadamard_block = (int)read_u32();
                else if (key == "prism.hadamard.block_size" && vt == 4) { hadamard_block = (int)read_u32(); is_prism_bonsai = true; }
                else if (key == "prism.hadamard.gdn_v_grouped" && vt == 7) { gdn_out_head_perm = (read_u8() != 0); is_prism_bonsai = true; }
                else if (key == "qwen35.nextn_predict_layers" && vt == 4) nextn_predict_layers = (int)read_u32();
                else if (key == "rdnaq.tied_output" && vt == 7) { tied_output = (read_u8() != 0); has_tied_output_kv = true; }
                else if (key == "rdnaq.gdn_grouped_heads" && vt == 7) gdn_grouped_heads = (read_u8() != 0);
                else if (key == "tokenizer.ggml.bos_token_id" && vt == 4) bos_token_id = (int)read_u32();
                else if (key == "tokenizer.ggml.eos_token_id" && vt == 4) eos_token_id = (int)read_u32();
                else if (key == "tokenizer.ggml.eot_token_id" && vt == 4) eot_token_id = (int)read_u32();
                else _fseeki64(fp, (long long)scalar_size(vt), SEEK_CUR);
            }
        }

        size_t off = 0;
        for (int32_t w : sign_widths) {
            if (w <= 0 || off + (size_t)w > sign_values.size()) {
                fclose(fp); err = "Invalid Hadamard sign_widths/sign_values length"; return false;
            }
            std::vector<float> v(w);
            for (int j = 0; j < w; ++j) v[j] = (float)sign_values[off + j];
            signs_by_width[w] = std::move(v);
            off += (size_t)w;
        }
        if (is_prism_bonsai && off != sign_values.size()) {
            fclose(fp); err = "PrismML sign_values length mismatch"; return false;
        }
        for (size_t i = 0; i < std::min(ts_names.size(), ts_vals.size()); ++i) {
            tscales[ts_names[i]] = ts_vals[i];
        }

        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            if (ti.n_dims == 0 || ti.n_dims > 4) {
                fclose(fp); err = "Invalid tensor rank > 4 on " + ti.name; return false;
            }
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t dv = read_u64();
                if (dv == 0 || dv > (uint64_t)INT64_MAX) {
                    fclose(fp); err = "Invalid tensor dimension on " + ti.name; return false;
                }
                ti.dims[d] = (int64_t)dv;
            }
            ti.type = read_u32();
            ti.offset = read_u64();
            tensors.emplace(ti.name, ti);
        }
        long long cur_pos = _ftelli64(fp);
        if (cur_pos < 0) { fclose(fp); err = "Failed to query GGUF header position"; return false; }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > (1u << 24)) {
            fclose(fp); err = "Invalid GGUF alignment (must be positive power of two)"; return false;
        }
        if ((uint64_t)cur_pos > file_size || (uint64_t)(alignment - 1) > UINT64_MAX - (uint64_t)cur_pos) {
            fclose(fp); err = "GGUF header exceeds file size"; return false;
        }
        data_offset = (uint64_t)pad_up((size_t)cur_pos, (size_t)alignment);
        if (data_offset > file_size) {
            fclose(fp); err = "GGUF data_offset exceeds file size"; return false;
        }
        for (const auto & kv : tensors) {
            const TensorInfo & ti = kv.second;
            bool known_type = (ti.type == RDNA_TYPE_F32 || ti.type == RDNA_TYPE_F16 ||
                               ti.type == RDNA_TYPE_Q4_0 || ti.type == RDNA_TYPE_Q4_K ||
                               ti.type == RDNA_TYPE_Q6_K || ti.type == RDNA_TYPE_PTQ1_0 ||
                               rdna_words_per_256(ti.type) > 0);
            size_t nb = 0;
            if (known_type) {
                if (!ti.n_bytes_checked(nb)) {
                    fclose(fp); err = "Invalid/overflowing tensor byte size: " + ti.name; return false;
                }
                if (ti.offset > file_size - data_offset || (uint64_t)nb > (file_size - data_offset) - ti.offset) {
                    fclose(fp); err = "Tensor byte range exceeds file size: " + ti.name; return false;
                }
            } else {
                if (ti.offset > file_size - data_offset) {
                    fclose(fp); err = "Tensor offset exceeds file size: " + ti.name; return false;
                }
            }
        }
        fclose(fp);
        return true;
    }

    const TensorInfo & get(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
    float get_tscale(const std::string & name) const {
        auto it = tscales.find(name);
        return (it != tscales.end()) ? it->second : 1.0f;
    }
};

inline int resolve_moe_cpu_expert_count(
        const std::string & spec, int n_expert,
        size_t non_routed_vram_bytes, size_t all_routed_vram_bytes) {
    if (n_expert <= 0 || spec.empty() || spec == "0") return 0;
    if (spec == "auto" || spec == "AUTO") {
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || all_routed_vram_bytes == 0) return 0;
        // Reserve 2.0 GiB headroom for KV cache, prefill/decode workspace, and OS/WDDM margin
        constexpr size_t RESERVE_BYTES = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        size_t avail = (free_b > non_routed_vram_bytes + RESERVE_BYTES)
            ? (free_b - non_routed_vram_bytes - RESERVE_BYTES)
            : 0ULL;
        if (avail >= all_routed_vram_bytes) return 0;
        double frac_gpu = (double)avail / (double)all_routed_vram_bytes;
        int n_gpu = std::max(0, std::min(n_expert, (int)std::floor(frac_gpu * (double)n_expert)));
        return n_expert - n_gpu;
    }
    if (spec.back() == '%') {
        char * ep = nullptr;
        double pct = std::strtod(spec.c_str(), &ep);
        if (!ep || ep != spec.c_str() + spec.size() - 1 || !std::isfinite(pct) || pct < 0.0 || pct > 100.0) {
            fprintf(stderr, "ERROR: Invalid --moe-cpu-experts percentage '%s' (expected 0%%..100%%)\n", spec.c_str());
            return -1;
        }
        int n_cpu = (int)std::llround((pct / 100.0) * (double)n_expert);
        return std::max(0, std::min(n_expert, n_cpu));
    }
    char * ep = nullptr;
    long val = std::strtol(spec.c_str(), &ep, 10);
    if (!ep || *ep != '\0' || val < 0) {
        fprintf(stderr, "ERROR: Invalid --moe-cpu-experts '%s' (expected 0..%d, 0%%..100%%, or auto)\n",
                spec.c_str(), n_expert);
        return -1;
    }
    return std::max(0, std::min(n_expert, (int)val));
}

inline bool load_rdna_model(const char * gguf_path, RDNAModel & m, bool quiet = false, bool cpu_embd = false,
                            const std::string & moe_cpu_spec = "0") {
    RDNAGGUFFile gg;
    std::string err;
    if (!gg.open_and_parse(gguf_path, err)) {
        fprintf(stderr, "GGUF parse failed: %s\n", err.c_str());
        return false;
    }
    m.n_layer = gg.n_layer; m.n_embd = gg.n_embd; m.n_ff = gg.n_ff;
    m.n_head = gg.n_head; m.n_head_kv = gg.n_head_kv; m.head_dim = gg.head_dim;
    m.rope_dim = gg.rope_dim; m.rope_freq_base = gg.rope_freq_base; m.rms_eps = gg.rms_eps;
    m.is_minicpm5_moe = gg.is_minicpm5_moe;
    m.bos_token_id = gg.bos_token_id;
    m.eos_token_id = gg.eos_token_id;
    m.eot_token_id = (gg.eot_token_id >= 0) ? gg.eot_token_id : (gg.is_minicpm5_moe ? gg.im_end_token_id : -1);
    m.has_tokenizer_vocab = gg.has_tokenizer_vocab;
    m.tied_output = gg.has_tied_output_kv ? gg.tied_output : (gg.tensors.count("output.weight") == 0);

    if (m.is_minicpm5_moe) {
        m.full_attn_interval = 1;
        m.gdn_d_inner = 0; m.gdn_head_dim = 0;
        m.gdn_num_k_heads = 0; m.gdn_num_v_heads = 0;
        m.gdn_conv_kernel = 0; m.gdn_conv_channels = 0;
        m.gdn_grouped_heads = false; m.gdn_out_head_perm = false;
        m.hadamard_block = 0;
        m.n_expert = gg.n_expert;
        m.n_expert_used = gg.n_expert_used;
        m.n_expert_shared = gg.n_expert_shared;
        m.n_ff_exp = gg.n_ff_exp;
        m.n_layer_dense_lead = gg.n_layer_dense_lead;
        m.expert_gating_func = gg.expert_gating_func;
        m.expert_weights_norm = gg.expert_weights_norm;
        m.expert_weights_scale = gg.expert_weights_scale;

        if (m.n_layer <= 0 || m.n_embd <= 0 || (m.n_embd % 256) != 0 ||
            m.n_ff <= 0 || (m.n_ff % 256) != 0 ||
            m.n_head <= 0 || m.n_head_kv <= 0 || (m.n_head % m.n_head_kv) != 0 ||
            m.head_dim != 128 || m.rope_dim != 128 ||
            m.n_expert <= 0 || m.n_expert_used <= 0 || m.n_expert_used > 32 ||
            m.n_expert_used > m.n_expert || m.n_expert_shared != 1 ||
            m.n_ff_exp <= 0 || (m.n_ff_exp % 256) != 0 ||
            m.n_layer_dense_lead < 0 || m.n_layer_dense_lead > m.n_layer) {
            fprintf(stderr, "ERROR: Invalid MiniCPM5 MoE geometry (layers=%d d=%d ff=%d ff_exp=%d heads=%d/%d hd=%d rope=%d exp=%d/%d sh=%d lead=%d)\n",
                    m.n_layer, m.n_embd, m.n_ff, m.n_ff_exp, m.n_head, m.n_head_kv, m.head_dim, m.rope_dim,
                    m.n_expert, m.n_expert_used, m.n_expert_shared, m.n_layer_dense_lead);
            return false;
        }
    } else {
        m.full_attn_interval = gg.full_attn_interval;
        m.gdn_d_inner = gg.gdn_d_inner; m.gdn_head_dim = gg.gdn_head_dim;
        m.gdn_num_k_heads = gg.gdn_num_k_heads; m.gdn_num_v_heads = gg.gdn_num_v_heads;
        m.gdn_conv_kernel = gg.gdn_conv_kernel;
        m.gdn_conv_channels = 0;
        m.gdn_grouped_heads = gg.gdn_grouped_heads;
        m.gdn_out_head_perm = gg.gdn_out_head_perm;
        m.hadamard_block = gg.hadamard_block;

        // Detect embedded NextN / MTP layer(s) (e.g. PrismML Bonsai 2.5 27B: block_count=65, nextn_predict_layers=1 -> blk.64)
        if (gg.nextn_predict_layers > 0 && m.n_layer > gg.nextn_predict_layers) {
            int mtp_blk = m.n_layer - gg.nextn_predict_layers;
            std::string eh_key = "blk." + std::to_string(mtp_blk) + ".nextn.eh_proj.weight";
            if (gg.tensors.count(eh_key) > 0) {
                m.n_layer = mtp_blk;
                m.has_embedded_mtp = true;
                m.embedded_mtp_layer = mtp_blk;
            }
        }

        // Fail-loud validation for model geometry, GDN head invariants, Hadamard block size, and embedding shape
        if (m.n_layer <= 0 || m.n_embd <= 0 || m.n_ff <= 0 || m.full_attn_interval <= 0 ||
            m.n_head <= 0 || m.n_head_kv <= 0 || m.head_dim <= 0 || (m.n_head % m.n_head_kv) != 0) {
            fprintf(stderr, "ERROR: Invalid model geometry (layers=%d d=%d ff=%d heads=%d/%d hd=%d fa_int=%d)\n",
                    m.n_layer, m.n_embd, m.n_ff, m.n_head, m.n_head_kv, m.head_dim, m.full_attn_interval);
            return false;
        }
        if (m.gdn_num_k_heads <= 0 || m.gdn_num_v_heads <= 0 ||
            (m.gdn_num_v_heads % m.gdn_num_k_heads) != 0 ||
            m.gdn_head_dim != 128 || m.gdn_conv_kernel != 4 ||
            (int64_t)m.gdn_d_inner != (int64_t)128 * (int64_t)m.gdn_num_v_heads) {
            fprintf(stderr, "ERROR: Invalid GDN geometry (k_heads=%d v_heads=%d gdn_hd=%d d_inner=%d conv_k=%d; expected conv_k=4)\n",
                    m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_head_dim, m.gdn_d_inner, m.gdn_conv_kernel);
            return false;
        }
        int64_t conv_ch64 = (int64_t)2 * (int64_t)m.gdn_num_k_heads * (int64_t)m.gdn_head_dim + (int64_t)m.gdn_d_inner;
        if (conv_ch64 <= 0 || conv_ch64 > (int64_t)INT_MAX) {
            fprintf(stderr, "ERROR: GDN conv_channels overflow (%lld)\n", (long long)conv_ch64);
            return false;
        }
        m.gdn_conv_channels = (int)conv_ch64;
        if (m.hadamard_block != 512 && m.hadamard_block != 1024) {
            fprintf(stderr, "ERROR: Unsupported hadamard_block_size=%d (expected 512 or 1024)\n", m.hadamard_block);
            return false;
        }
        if ((m.n_embd % m.hadamard_block) != 0 || (m.gdn_d_inner % m.hadamard_block) != 0 || (m.n_ff % m.hadamard_block) != 0) {
            fprintf(stderr, "ERROR: Model dims (%d, %d, %d) not divisible by hadamard_block=%d\n",
                    m.n_embd, m.gdn_d_inner, m.n_ff, m.hadamard_block);
            return false;
        }
        if (!gg.signs_by_width.count(m.n_embd) || !gg.signs_by_width.count(m.gdn_d_inner) || !gg.signs_by_width.count(m.n_ff)) {
            fprintf(stderr, "ERROR: Missing Hadamard explicit sign vectors for widths (%d, %d, %d)\n",
                    m.n_embd, m.gdn_d_inner, m.n_ff);
            return false;
        }
    }

    const auto & emb_ti = gg.get("token_embd.weight");
    if (emb_ti.n_dims != 2 || emb_ti.dims[0] != (int64_t)m.n_embd ||
        emb_ti.dims[1] <= 0 || emb_ti.dims[1] > (int64_t)INT_MAX) {
        fprintf(stderr, "ERROR: Invalid token_embd.weight shape (rank=%u dims=[%lld,%lld], expected [%d, n_vocab])\n",
                emb_ti.n_dims, (long long)emb_ti.dims[0], (long long)emb_ti.dims[1], m.n_embd);
        return false;
    }
    size_t emb_nb = 0;
    bool emb_type_ok = (emb_ti.type == RDNA_TYPE_PTQ1_0 || emb_ti.type == RDNA_TYPE_Q4_K ||
                        emb_ti.type == RDNA_TYPE_Q6_K   || rdna_words_per_256(emb_ti.type) > 0);
    if (!emb_ti.n_bytes_checked(emb_nb) || emb_nb == 0 || (emb_nb & 3ULL) != 0 || !emb_type_ok) {
        fprintf(stderr, "ERROR: Unsupported or invalid token_embd.weight type=%u bytes=%zu\n", emb_ti.type, emb_nb);
        return false;
    }
    size_t emb_row_bytes = (emb_ti.type == RDNA_TYPE_PTQ1_0) ? ((size_t)(m.n_embd / 128) * 28ULL)
                         : (emb_ti.type == RDNA_TYPE_Q4_K)   ? ((size_t)(m.n_embd / 256) * 144ULL)
                         : (emb_ti.type == RDNA_TYPE_Q6_K)   ? ((size_t)(m.n_embd / 256) * 210ULL)
                         : ((size_t)(m.n_embd / 256) * (size_t)rdna_words_per_256(emb_ti.type) * 4ULL);
    if (emb_row_bytes == 0 || (size_t)emb_ti.dims[1] > SIZE_MAX / emb_row_bytes ||
        emb_nb != (size_t)emb_ti.dims[1] * emb_row_bytes) {
        fprintf(stderr, "ERROR: token_embd.weight byte size mismatch (%zu vs expected %zu)\n",
                emb_nb, (size_t)emb_ti.dims[1] * emb_row_bytes);
        return false;
    }
    m.n_vocab = (int)emb_ti.dims[1];

    FILE * fp = fopen(gguf_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot reopen GGUF\n"); return false; }

    // Resolve MoE GPU/CPU expert split BEFORE slab planning so offloaded experts consume 0 VRAM!
    int moe_n_cpu = 0;
    int moe_n_gpu = m.n_expert;
    if (m.is_minicpm5_moe) {
        size_t non_routed_vram = (cpu_embd ? 0ULL : emb_ti.n_bytes())
                               + (size_t)m.n_embd * sizeof(float)
                               + gg.get(m.tied_output ? "token_embd.weight" : "output.weight").soa_bytes();
        size_t all_routed_vram = 0;
        for (int il = 0; il < m.n_layer; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            non_routed_vram += 2ULL * (size_t)m.n_embd * sizeof(float)
                             + gg.get(p + "attn_q.weight").soa_bytes()
                             + gg.get(p + "attn_gate.weight").soa_bytes()
                             + gg.get(p + "attn_k.weight").soa_bytes()
                             + gg.get(p + "attn_v.weight").soa_bytes()
                             + gg.get(p + "attn_output.weight").soa_bytes();
            if (il < m.n_layer_dense_lead) {
                non_routed_vram += gg.get(p + "ffn_gate.weight").soa_bytes()
                                 + gg.get(p + "ffn_up.weight").soa_bytes()
                                 + gg.get(p + "ffn_down.weight").soa_bytes();
            } else {
                non_routed_vram += (size_t)m.n_expert * (size_t)(m.n_embd + 1) * sizeof(float)
                                 + gg.get(p + "ffn_gate_shexp.weight").soa_bytes()
                                 + gg.get(p + "ffn_up_shexp.weight").soa_bytes()
                                 + gg.get(p + "ffn_down_shexp.weight").soa_bytes();
                all_routed_vram += gg.get(p + "ffn_gate_exps.weight").soa_bytes()
                                 + gg.get(p + "ffn_up_exps.weight").soa_bytes()
                                 + gg.get(p + "ffn_down_exps.weight").soa_bytes();
            }
        }
        moe_n_cpu = resolve_moe_cpu_expert_count(moe_cpu_spec, m.n_expert, non_routed_vram, all_routed_vram);
        if (moe_n_cpu < 0) { fclose(fp); return false; }
        moe_n_gpu = m.n_expert - moe_n_cpu;
        m.moe_gpu_experts = moe_n_gpu;
        m.moe_cpu_experts = moe_n_cpu;
    }

    // Pre-plan exact zero-slack <=64 MiB slabs in the exact allocation order (0 bytes wasted tail!)
    {
        auto plan_mat = [&](const std::string & name) { m.plan_alloc(gg.get(name).soa_bytes()); };
        auto plan_mat_exps = [&](const std::string & name, int n_gpu) {
            if (n_gpu <= 0) return;
            const auto & ti = gg.get(name);
            int n_exps = (ti.n_dims == 3) ? (int)ti.dims[2] : 1;
            size_t full_b = ti.soa_bytes();
            size_t per_e  = (n_exps > 0) ? (full_b / (size_t)n_exps) : 0;
            m.plan_alloc(per_e * (size_t)n_gpu);
        };
        if (!m.is_minicpm5_moe) {
            m.plan_alloc(32 * sizeof(uint32_t));
            m.plan_alloc(16 * sizeof(uint32_t));
            m.plan_alloc(32 * sizeof(uint32_t));
            m.plan_alloc(16 * sizeof(uint32_t));
            m.plan_alloc(32 * sizeof(uint32_t));
            m.plan_alloc(16 * sizeof(uint32_t));
            m.plan_alloc((size_t)m.n_embd * sizeof(float));
            if (m.gdn_d_inner != m.n_embd) m.plan_alloc((size_t)m.gdn_d_inner * sizeof(float));
            m.plan_alloc((size_t)m.n_ff * sizeof(float));
        }
        if (!cpu_embd) m.plan_alloc(emb_ti.n_bytes());
        m.plan_alloc((size_t)m.n_embd * sizeof(float));
        plan_mat(m.tied_output ? "token_embd.weight" : "output.weight");
        for (int il = 0; il < m.n_layer; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            m.plan_alloc((size_t)m.n_embd * sizeof(float));
            m.plan_alloc((size_t)m.n_embd * sizeof(float));
            if (m.is_minicpm5_moe) {
                plan_mat(p + "attn_q.weight");
                plan_mat(p + "attn_gate.weight");
                plan_mat(p + "attn_k.weight");
                plan_mat(p + "attn_v.weight");
                plan_mat(p + "attn_output.weight");
                if (il < m.n_layer_dense_lead) {
                    plan_mat(p + "ffn_gate.weight");
                    plan_mat(p + "ffn_up.weight");
                    plan_mat(p + "ffn_down.weight");
                } else {
                    m.plan_alloc((size_t)m.n_expert * m.n_embd * sizeof(float));
                    m.plan_alloc((size_t)m.n_expert * sizeof(float));
                    plan_mat(p + "ffn_gate_shexp.weight");
                    plan_mat(p + "ffn_up_shexp.weight");
                    plan_mat(p + "ffn_down_shexp.weight");
                    plan_mat_exps(p + "ffn_gate_exps.weight", moe_n_gpu);
                    plan_mat_exps(p + "ffn_up_exps.weight",   moe_n_gpu);
                    plan_mat_exps(p + "ffn_down_exps.weight", moe_n_gpu);
                    if (moe_n_gpu > 0 && moe_n_cpu > 0) {
                        m.plan_alloc((size_t)m.n_expert * sizeof(int16_t));
                    }
                }
            } else {
                bool is_fa = (((il + 1) % m.full_attn_interval) == 0);
                if (!is_fa) {
                    plan_mat(p + "attn_qkv.weight");
                    plan_mat(p + "attn_gate.weight");
                    plan_mat(p + "ssm_out.weight");
                    m.plan_alloc((size_t)m.gdn_num_v_heads * m.n_embd * sizeof(__half));
                    m.plan_alloc((size_t)m.gdn_num_v_heads * m.n_embd * sizeof(__half));
                    m.plan_alloc((size_t)m.gdn_num_v_heads * sizeof(float));
                    m.plan_alloc((size_t)m.gdn_num_v_heads * sizeof(float));
                    m.plan_alloc((size_t)m.gdn_conv_kernel * m.gdn_conv_channels * sizeof(float));
                    m.plan_alloc((size_t)m.gdn_head_dim * sizeof(float));
                } else {
                    plan_mat(p + "attn_q.weight");
                    plan_mat(p + "attn_k.weight");
                    plan_mat(p + "attn_v.weight");
                    plan_mat(p + "attn_output.weight");
                    m.plan_alloc((size_t)m.head_dim * sizeof(float));
                    m.plan_alloc((size_t)m.head_dim * sizeof(float));
                }
                plan_mat(p + "ffn_gate.weight");
                plan_mat(p + "ffn_up.weight");
                plan_mat(p + "ffn_down.weight");
            }
        }
        m.finish_slab_plan();
    }

    const size_t CHUNK_BYTES = 32ULL * 1024 * 1024;
    const size_t STAGE_GPU_BYTES = 64ULL * 1024 * 1024; // 64 MiB streamed staging (saves ~600 MiB peak load VRAM!)
    void * h_stage = nullptr;
    HIP_CHECK(hipHostMalloc(&h_stage, CHUNK_BYTES));

    void * d_raw_tmp = nullptr;
    HIP_CHECK(hipMalloc(&d_raw_tmp, STAGE_GPU_BYTES));

    auto read_slice_to_gpu = [&](const std::string & name, size_t byte_off, size_t slice_bytes, void * d_dst) {
        const auto & ti = gg.get(name);
        _fseeki64(fp, (long long)(gg.data_offset + ti.offset + byte_off), SEEK_SET);
        size_t rem = slice_bytes; char * out = (char *)d_dst;
        while (rem > 0) {
            size_t take = std::min(rem, CHUNK_BYTES);
            if (fread(h_stage, 1, take, fp) != take) { fprintf(stderr, "Short read on %s\n", name.c_str()); exit(1); }
            HIP_CHECK(hipMemcpy(out, h_stage, take, hipMemcpyHostToDevice));
            out += take; rem -= take;
        }
    };

    auto read_to_gpu = [&](const std::string & name, void * d_dst, size_t expected_bytes) {
        const auto & ti = gg.get(name);
        size_t nb = ti.n_bytes();
        if (nb != expected_bytes) {
            fprintf(stderr, "Size mismatch on %s: got %zu expected %zu\n", name.c_str(), nb, expected_bytes);
            exit(1);
        }
        read_slice_to_gpu(name, 0, nb, d_dst);
    };

    auto load_f32 = [&](const std::string & name, size_t count) -> const float * {
        float * d = m.alloc_gpu<float>(count);
        read_to_gpu(name, d, count * 4);
        return d;
    };

    auto load_f16_from_f32 = [&](const std::string & name, size_t count) -> const __half * {
        __half * d = m.alloc_gpu<__half>(count);
        size_t max_elems = STAGE_GPU_BYTES / 4;
        size_t done = 0;
        while (done < count) {
            size_t take = std::min(count - done, max_elems);
            read_slice_to_gpu(name, done * 4, take * 4, d_raw_tmp);
            f32_to_f16_kernel<<<(int)((take + 255) / 256), 256>>>((const float *)d_raw_tmp, d + done, take);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
            done += take;
        }
        return d;
    };

    auto load_rdna_mat = [&](const std::string & name, bool allow_3d = false) -> RDNAMatrix {
        const auto & ti = gg.get(name);
        if ((ti.n_dims != 2 && !(allow_3d && ti.n_dims == 3)) ||
            ti.dims[0] <= 0 || ti.dims[1] <= 0 ||
            ti.dims[0] > (int64_t)INT_MAX || ti.dims[1] > (int64_t)INT_MAX ||
            (ti.n_dims == 3 && (ti.dims[2] <= 0 || ti.dims[2] > (int64_t)INT_MAX))) {
            fprintf(stderr, "Invalid matrix shape on %s (rank=%u)\n", name.c_str(), ti.n_dims); exit(1);
        }
        int K = (int)ti.dims[0];
        int M_single = (int)ti.dims[1];
        int n_exps = (ti.n_dims == 3) ? (int)ti.dims[2] : 1;
        if ((M_single % 32) != 0) { fprintf(stderr, "Matrix %s M=%d not divisible by 32\n", name.c_str(), M_single); exit(1); }
        int64_t M_tot64 = (int64_t)M_single * (int64_t)n_exps;
        if (M_tot64 <= 0 || M_tot64 > (int64_t)INT_MAX) { fprintf(stderr, "Matrix %s M_total overflow\n", name.c_str()); exit(1); }
        int M = (int)M_tot64;

        if (ti.type == RDNA_TYPE_Q4_K) {
            if ((K % 256) != 0) { fprintf(stderr, "Q4_K matrix %s K=%d not divisible by 256\n", name.c_str(), K); exit(1); }
            int n256 = K / 256;
            size_t row_bytes = (size_t)n256 * 144ULL;
            if (row_bytes == 0 || row_bytes > STAGE_GPU_BYTES / 32) {
                fprintf(stderr, "Q4_K matrix %s row_bytes=%zu exceeds staging tile limit\n", name.c_str(), row_bytes); exit(1);
            }
            size_t nb = (size_t)M * row_bytes;
            if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on Q4_K %s\n", name.c_str()); exit(1); }
            uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * RDNA_Q4K_SOA_NW * 32);
            int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
            for (int r0 = 0; r0 < M; r0 += chunk_rows) {
                int take_rows = std::min(chunk_rows, M - r0);
                read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
                uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n256) * (RDNA_Q4K_SOA_NW * 32);
                dim3 block(32, 4), grid((take_rows + 31) / 32, (n256 + 3) / 4);
                repack_q4_k_to_soa_kernel<<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
                HIP_CHECK(hipGetLastError());
                if (r0 + take_rows < M) HIP_CHECK(hipDeviceSynchronize());
            }
            size_t exp_stride = (size_t)(M_single / 32) * n256 * RDNA_Q4K_SOA_NW * 32;
            return {d_soa, ti.type, M_single, K, 1.0f, n_exps, exp_stride};
        }
        if (ti.type == RDNA_TYPE_Q6_K) {
            if ((K % 256) != 0) { fprintf(stderr, "Q6_K matrix %s K=%d not divisible by 256\n", name.c_str(), K); exit(1); }
            int n256 = K / 256;
            size_t row_bytes = (size_t)n256 * 210ULL;
            if (row_bytes == 0 || row_bytes > STAGE_GPU_BYTES / 32) {
                fprintf(stderr, "Q6_K matrix %s row_bytes=%zu exceeds staging tile limit\n", name.c_str(), row_bytes); exit(1);
            }
            size_t nb = (size_t)M * row_bytes;
            if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on Q6_K %s\n", name.c_str()); exit(1); }
            uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * RDNA_Q6K_SOA_NW * 32);
            int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
            for (int r0 = 0; r0 < M; r0 += chunk_rows) {
                int take_rows = std::min(chunk_rows, M - r0);
                read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
                uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n256) * (RDNA_Q6K_SOA_NW * 32);
                dim3 block(32, 4), grid((take_rows + 31) / 32, (n256 + 3) / 4);
                repack_q6_k_to_soa_kernel<<<grid, block>>>((const uint8_t *)d_raw_tmp, dst_chunk, take_rows, n256);
                HIP_CHECK(hipGetLastError());
                if (r0 + take_rows < M) HIP_CHECK(hipDeviceSynchronize());
            }
            size_t exp_stride = (size_t)(M_single / 32) * n256 * RDNA_Q6K_SOA_NW * 32;
            return {d_soa, ti.type, M_single, K, 1.0f, n_exps, exp_stride};
        }
        if (ti.type == RDNA_TYPE_PTQ1_0) {
            if ((K % 128) != 0) { fprintf(stderr, "PTQ1_0 matrix %s K=%d not divisible by 128\n", name.c_str(), K); exit(1); }
            int n128 = K / 128;
            size_t row_bytes = (size_t)n128 * 28;
            if (row_bytes == 0 || row_bytes > STAGE_GPU_BYTES / 32) {
                fprintf(stderr, "PTQ1_0 matrix %s row_bytes=%zu exceeds staging tile limit\n", name.c_str(), row_bytes); exit(1);
            }
            size_t nb = (size_t)M * row_bytes;
            if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on PTQ1_0 %s\n", name.c_str()); exit(1); }
            uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n128 * 7 * 32);
            int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
            for (int r0 = 0; r0 < M; r0 += chunk_rows) {
                int take_rows = std::min(chunk_rows, M - r0);
                read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
                uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n128) * (7 * 32);
                dim3 block(32, 4), grid((take_rows + 31) / 32, (n128 + 3) / 4);
                repack_ptq1_0_to_soa_kernel<<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n128);
                HIP_CHECK(hipGetLastError());
                if (r0 + take_rows < M) HIP_CHECK(hipDeviceSynchronize());
            }
            return {d_soa, ti.type, M_single, K, 1.0f};
        }
        if (ti.type == RDNA_TYPE_Q4_0) {
            if ((K % 256) != 0) { fprintf(stderr, "Q4_0 matrix %s K=%d not divisible by 256\n", name.c_str(), K); exit(1); }
            int n256 = K / 256;
            size_t row_bytes = (size_t)(K / 32) * 18;
            if (row_bytes == 0 || row_bytes > STAGE_GPU_BYTES / 32) {
                fprintf(stderr, "Q4_0 matrix %s row_bytes=%zu exceeds staging tile limit\n", name.c_str(), row_bytes); exit(1);
            }
            size_t nb = (size_t)M * row_bytes;
            if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on Q4_0 %s\n", name.c_str()); exit(1); }
            uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * 36 * 32);
            int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
            for (int r0 = 0; r0 < M; r0 += chunk_rows) {
                int take_rows = std::min(chunk_rows, M - r0);
                read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
                uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n256) * (36 * 32);
                dim3 block(32, 4), grid((take_rows + 31) / 32, (n256 + 3) / 4);
                repack_q4_0_to_soa_kernel<<<grid, block>>>((const uint16_t *)d_raw_tmp, dst_chunk, take_rows, n256);
                HIP_CHECK(hipGetLastError());
                if (r0 + take_rows < M) HIP_CHECK(hipDeviceSynchronize());
            }
            return {d_soa, ti.type, M_single, K, 1.0f};
        }
        int nw = rdna_words_per_256(ti.type);
        if (nw <= 0) { fprintf(stderr, "Unsupported RDNA type %u on %s\n", ti.type, name.c_str()); exit(1); }
        if ((K % 256) != 0) { fprintf(stderr, "Matrix %s K=%d not divisible by 256\n", name.c_str(), K); exit(1); }
        int n256 = K / 256;
        size_t row_bytes = (size_t)n256 * nw * 4;
        if (row_bytes == 0 || row_bytes > STAGE_GPU_BYTES / 32) {
            fprintf(stderr, "Matrix %s row_bytes=%zu exceeds staging tile limit\n", name.c_str(), row_bytes); exit(1);
        }
        size_t nb = (size_t)M * row_bytes;
        if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on %s\n", name.c_str()); exit(1); }
        uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * nw * 32);

        // Stream row-tiles (multiple of 32 rows) through fixed 64 MiB d_raw_tmp -> zero 660 MiB load spike!
        int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
        for (int r0 = 0; r0 < M; r0 += chunk_rows) {
            int take_rows = std::min(chunk_rows, M - r0);
            read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
            uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n256) * (nw * 32);
            dim3 block(32, 4), grid((take_rows + 31) / 32, (n256 + 3) / 4);
            if      (nw == 13) repack_words_to_soa_kernel<13><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 17) repack_words_to_soa_kernel<17><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 25) repack_words_to_soa_kernel<25><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 28) repack_words_to_soa_kernel<28><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 33) repack_words_to_soa_kernel<33><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 36) repack_words_to_soa_kernel<36><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 44) repack_words_to_soa_kernel<44><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 50) repack_words_to_soa_kernel<50><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            else if (nw == 65) repack_words_to_soa_kernel<65><<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
            HIP_CHECK(hipGetLastError());
            if (r0 + take_rows < M) HIP_CHECK(hipDeviceSynchronize());
        }
        return {d_soa, ti.type, M_single, K, gg.get_tscale(name)};
    };

    // Upload codebooks & explicit signs (Qwen3.5/Bonsai only; MiniCPM5 uses unrotated GGML Q4_K/Q6_K!)
    if (!m.is_minicpm5_moe) {
        auto host_f32_to_fp8 = [](float x) -> uint8_t {
            uint32_t sign = (x < 0.0f) ? 0x80u : 0u;
            float ax = fabsf(x);
            if (ax == 0.0f) return (uint8_t)sign;
            if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
            uint8_t best = 0; float best_err = 1e30f;
            for (int code = 0; code <= 0x7E; ++code) {
                int e = (code >> 3) & 0xF, mv = code & 0x7;
                float val = (e == 0) ? ldexpf((float)mv, -9) : ldexpf(1.0f + (float)mv / 8.0f, e - 7);
                float err = fabsf(val - ax);
                if (err < best_err) { best_err = err; best = (uint8_t)code; }
            }
            return (uint8_t)(sign | best);
        };
        auto enc_odd4_fp8 = [&](uint32_t raw4, bool is_unsigned_shape) -> uint32_t {
            uint32_t out = 0u;
            for (int j = 0; j < 4; ++j) {
                uint8_t b = (uint8_t)((raw4 >> (8 * j)) & 0xFFu);
                float fv = is_unsigned_shape ? (2.0f * (float)b + 1.0f) : (2.0f * (float)(int8_t)b + 1.0f);
                out |= ((uint32_t)host_f32_to_fp8(fv)) << (8 * j);
            }
            return out;
        };

        std::vector<uint32_t> l32_raw(32, 0u), s16_raw(16, 0u);
        for (size_t i = 0; i < std::min<size_t>(32, gg.v4_64_lut32.size()); ++i) l32_raw[i] = gg.v4_64_lut32[i];
        for (size_t i = 0; i < std::min<size_t>(16, gg.s4_8b_shape16.size()); ++i) s16_raw[i] = gg.s4_8b_shape16[i];

        uint32_t * dl32 = m.alloc_gpu<uint32_t>(32);
        HIP_CHECK(hipMemcpy(dl32, l32_raw.data(), 32 * 4, hipMemcpyHostToDevice));
        m.d_v4_64_lut32 = dl32;

        uint32_t * ds16 = m.alloc_gpu<uint32_t>(16);
        HIP_CHECK(hipMemcpy(ds16, s16_raw.data(), 16 * 4, hipMemcpyHostToDevice));
        m.d_s4_8b_shape16 = ds16;

        auto enc_odd4_i8 = [&](uint32_t raw4, bool is_unsigned_shape) -> uint32_t {
            uint32_t out = 0u;
            for (int j = 0; j < 4; ++j) {
                uint8_t b = (uint8_t)((raw4 >> (8 * j)) & 0xFFu);
                int iv = is_unsigned_shape ? (2 * (int)b + 1) : (2 * (int)(int8_t)b + 1);
                out |= ((uint32_t)(uint8_t)(int8_t)iv) << (8 * j);
            }
            return out;
        };

        std::vector<uint32_t> l32_fp8(32, 0u), s16_fp8(16, 0u), l32_i8(32, 0u), s16_i8(16, 0u);
        for (size_t i = 0; i < std::min<size_t>(32, gg.v4_64_lut32.size()); ++i) {
            l32_fp8[i] = enc_odd4_fp8(gg.v4_64_lut32[i], false);
            l32_i8[i]  = enc_odd4_i8(gg.v4_64_lut32[i], false);
        }
        for (size_t i = 0; i < std::min<size_t>(16, gg.s4_8b_shape16.size()); ++i) {
            s16_fp8[i] = enc_odd4_fp8(gg.s4_8b_shape16[i], true);
            s16_i8[i]  = enc_odd4_i8(gg.s4_8b_shape16[i], true);
        }

        uint32_t * dl32_f = m.alloc_gpu<uint32_t>(32);
        HIP_CHECK(hipMemcpy(dl32_f, l32_fp8.data(), 32 * 4, hipMemcpyHostToDevice));
        m.d_v4_64_lut32_fp8 = dl32_f;

        uint32_t * ds16_f = m.alloc_gpu<uint32_t>(16);
        HIP_CHECK(hipMemcpy(ds16_f, s16_fp8.data(), 16 * 4, hipMemcpyHostToDevice));
        m.d_s4_8b_shape16_fp8 = ds16_f;

        uint32_t * dl32_i = m.alloc_gpu<uint32_t>(32);
        HIP_CHECK(hipMemcpy(dl32_i, l32_i8.data(), 32 * 4, hipMemcpyHostToDevice));
        m.d_v4_64_lut32_i8 = dl32_i;

        uint32_t * ds16_i = m.alloc_gpu<uint32_t>(16);
        HIP_CHECK(hipMemcpy(ds16_i, s16_i8.data(), 16 * 4, hipMemcpyHostToDevice));
        m.d_s4_8b_shape16_i8 = ds16_i;

        auto up_sign = [&](int w) -> const float * {
            const auto & sv = gg.signs_by_width.at(w);
            float * d = m.alloc_gpu<float>(w);
            HIP_CHECK(hipMemcpy(d, sv.data(), w * 4, hipMemcpyHostToDevice));
            return d;
        };
        m.signs_embd = up_sign(m.n_embd);
        m.signs_gdn  = (m.gdn_d_inner == m.n_embd) ? m.signs_embd : up_sign(m.gdn_d_inner);
        m.signs_ff   = up_sign(m.n_ff);
    }

    // Load token_embd raw (for fast O(1) row lookup; GPU VRAM or zero-copy mapped Host RAM via --cpu-embd)
    // + output head (SoA in GPU VRAM for fast LM head GEMV!)
    {
        size_t nb = emb_ti.n_bytes();
        if (cpu_embd) {
            void * h_emb = nullptr;
            HIP_CHECK(hipHostMalloc(&h_emb, nb, hipHostMallocMapped));
            _fseeki64(fp, (long long)(gg.data_offset + emb_ti.offset), SEEK_SET);
            size_t rem = nb;
            char * out = (char *)h_emb;
            while (rem > 0) {
                size_t take = std::min(rem, CHUNK_BYTES);
                if (fread(out, 1, take, fp) != take) {
                    fprintf(stderr, "Short read on token_embd.weight (cpu-embd)\n");
                    exit(1);
                }
                out += take;
                rem -= take;
            }
            void * d_mapped = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&d_mapped, h_emb, 0));
            m.host_embd_alloc = h_emb;
            m.token_embd_on_host = true;
            m.total_host_weights = nb;
            m.token_embd_raw = (const uint32_t *)d_mapped;
        } else {
            uint32_t * d_emb = m.alloc_gpu<uint32_t>(nb / 4);
            read_to_gpu("token_embd.weight", d_emb, nb);
            m.token_embd_raw = d_emb;
        }
        m.token_embd_type = emb_ti.type;
        m.token_embd_tscale = gg.get_tscale("token_embd.weight");
    }
    m.output_norm = load_f32("output_norm.weight", m.n_embd);
    m.output_head = load_rdna_mat(m.tied_output ? "token_embd.weight" : "output.weight");

    // Open read-only GGUF mmap once when any MoE experts live on CPU:
    //   - Zero heap duplication & zero commit charge on 32GB hosts (scales to 35B-80B+ MoE!)
    //   - ALL [0..n_expert-1] experts remain directly addressable by global e_id for dynamic eviction/promotion!
    if (m.is_minicpm5_moe && moe_n_cpu > 0) {
        if (!m.open_gguf_mmap(gguf_path, gg.file_size)) {
            fprintf(stderr, "ERROR: Failed to mmap GGUF for Hybrid CPU+GPU MoE (%s)\n", gguf_path);
            HIP_CHECK(hipFree(d_raw_tmp));
            HIP_CHECK(hipHostFree(h_stage));
            fclose(fp);
            return false;
        }
    }

    // Optional best-effort Windows Virtual Memory prefetch ranges for initial CPU experts [n_gpu..n_expert-1]
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    struct PrefetchRange { const uint8_t * ptr; size_t len; };
    std::vector<PrefetchRange> cpu_prefetch_ranges;
#endif

    // Hybrid MoE split loader:
    //   - Initial GPU slots [0..n_gpu-1] -> GPU SoA VRAM
    //   - ALL [0..n_exps-1] -> read-only GGUF mmap (base points to expert 0; indexed directly by global e_id!)
    auto load_rdna_moe_split = [&](const std::string & name, int n_gpu,
                                   const uint8_t * & cpu_out, uint32_t & cpu_type,
                                   size_t & cpu_row_b, size_t & cpu_exp_b) -> RDNAMatrix {
        const auto & ti = gg.get(name);
        if (ti.n_dims != 3 || ti.dims[0] <= 0 || ti.dims[1] <= 0 || ti.dims[2] <= 0) {
            fprintf(stderr, "Invalid 3D MoE tensor %s (rank=%u)\n", name.c_str(), ti.n_dims); exit(1);
        }
        int K        = (int)ti.dims[0];
        int M_single = (int)ti.dims[1];
        int n_exps   = (int)ti.dims[2];
        if ((M_single % 32) != 0 || (K % 256) != 0 || (ti.type != RDNA_TYPE_Q4_K && ti.type != RDNA_TYPE_Q6_K)) {
            fprintf(stderr, "Unsupported MoE tensor %s (type=%u M=%d K=%d)\n", name.c_str(), ti.type, M_single, K); exit(1);
        }
        int n256 = K / 256;
        size_t blk_bytes = (ti.type == RDNA_TYPE_Q4_K) ? 144ULL : 210ULL;
        int    soa_nw    = (ti.type == RDNA_TYPE_Q4_K) ? RDNA_Q4K_SOA_NW : RDNA_Q6K_SOA_NW;
        size_t row_bytes = (size_t)n256 * blk_bytes;
        size_t exp_bytes = (size_t)M_single * row_bytes;
        if (ti.n_bytes() != (size_t)n_exps * exp_bytes) {
            fprintf(stderr, "Size mismatch on MoE %s\n", name.c_str()); exit(1);
        }
        n_gpu = std::max(0, std::min(n_exps, n_gpu));
        int n_cpu = n_exps - n_gpu;

        RDNAMatrix gpu_mat = {nullptr, ti.type, M_single, K, 1.0f, n_gpu, 0};
        if (n_gpu > 0) {
            int M_gpu = M_single * n_gpu;
            uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M_gpu / 32) * n256 * soa_nw * 32);
            int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
            for (int r0 = 0; r0 < M_gpu; r0 += chunk_rows) {
                int take_rows = std::min(chunk_rows, M_gpu - r0);
                read_slice_to_gpu(name, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
                uint32_t * dst_chunk = d_soa + ((size_t)(r0 >> 5) * n256) * ((size_t)soa_nw * 32);
                dim3 block(32, 4), grid((take_rows + 31) / 32, (n256 + 3) / 4);
                if (ti.type == RDNA_TYPE_Q4_K) {
                    repack_q4_k_to_soa_kernel<<<grid, block>>>((const uint32_t *)d_raw_tmp, dst_chunk, take_rows, n256);
                } else {
                    repack_q6_k_to_soa_kernel<<<grid, block>>>((const uint8_t *)d_raw_tmp, dst_chunk, take_rows, n256);
                }
                HIP_CHECK(hipGetLastError());
                if (r0 + take_rows < M_gpu) HIP_CHECK(hipDeviceSynchronize());
            }
            gpu_mat.soa = d_soa;
            gpu_mat.exp_stride_u32 = (size_t)(M_single / 32) * n256 * soa_nw * 32;
        }

        cpu_out = nullptr; cpu_type = ti.type; cpu_row_b = row_bytes; cpu_exp_b = exp_bytes;
        if (n_cpu > 0) {
            uint64_t tensor_off = gg.data_offset + ti.offset;
            size_t total_exp_bytes = (size_t)n_exps * exp_bytes;
            if (!m.gguf_mmap_base || tensor_off + total_exp_bytes > m.gguf_mmap_size) {
                fprintf(stderr, "ERROR: mmap bounds exceeded for MoE tensor %s\n", name.c_str());
                exit(1);
            }
            cpu_out = m.gguf_mmap_base + tensor_off;
            size_t init_cpu_bytes = (size_t)n_cpu * exp_bytes;
            m.total_host_moe_weights += init_cpu_bytes;
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
            cpu_prefetch_ranges.push_back({cpu_out + (size_t)n_gpu * exp_bytes, init_cpu_bytes});
#endif
        }
        return gpu_mat;
    };

    m.layers.resize(m.n_layer);
    for (int il = 0; il < m.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        RDNALayerWeights & lw = m.layers[il];
        if (m.is_minicpm5_moe) {
            lw.is_fa  = true;
            lw.is_moe = (il >= m.n_layer_dense_lead);
            lw.attn_norm      = load_f32(p + "attn_norm.weight", m.n_embd);
            lw.post_attn_norm = load_f32(p + "ffn_norm.weight",  m.n_embd);
            lw.attn_q      = load_rdna_mat(p + "attn_q.weight");
            lw.attn_gate   = load_rdna_mat(p + "attn_gate.weight");
            lw.attn_k      = load_rdna_mat(p + "attn_k.weight");
            lw.attn_v      = load_rdna_mat(p + "attn_v.weight");
            lw.attn_output = load_rdna_mat(p + "attn_output.weight");
            if (!lw.is_moe) {
                lw.ffn_gate = load_rdna_mat(p + "ffn_gate.weight");
                lw.ffn_up   = load_rdna_mat(p + "ffn_up.weight");
                lw.ffn_down = load_rdna_mat(p + "ffn_down.weight");
            } else {
                lw.n_gpu_experts  = moe_n_gpu;
                lw.n_cpu_experts  = moe_n_cpu;
                lw.ffn_gate_inp   = load_f32(p + "ffn_gate_inp.weight", (size_t)m.n_expert * m.n_embd);
                lw.exp_probs_b    = load_f32(p + "exp_probs_b.bias",    (size_t)m.n_expert);
                lw.ffn_gate_shexp = load_rdna_mat(p + "ffn_gate_shexp.weight");
                lw.ffn_up_shexp   = load_rdna_mat(p + "ffn_up_shexp.weight");
                lw.ffn_down_shexp = load_rdna_mat(p + "ffn_down_shexp.weight");
                if (moe_n_cpu > 0) {
                    lw.ffn_gate_exps = load_rdna_moe_split(p + "ffn_gate_exps.weight", moe_n_gpu,
                        lw.cpu_gate_exps, lw.cpu_gate_type, lw.cpu_gate_row_bytes, lw.cpu_gate_exp_bytes);
                    lw.ffn_up_exps   = load_rdna_moe_split(p + "ffn_up_exps.weight",   moe_n_gpu,
                        lw.cpu_up_exps,   lw.cpu_up_type,   lw.cpu_up_row_bytes,   lw.cpu_up_exp_bytes);
                    lw.ffn_down_exps = load_rdna_moe_split(p + "ffn_down_exps.weight", moe_n_gpu,
                        lw.cpu_down_exps, lw.cpu_down_type, lw.cpu_down_row_bytes, lw.cpu_down_exp_bytes);
                    if (moe_n_gpu > 0) {
                        int16_t * d_slot = m.alloc_gpu<int16_t>(m.n_expert);
                        std::vector<int16_t> h_slot(m.n_expert, (int16_t)-1);
                        for (int e = 0; e < moe_n_gpu; ++e) h_slot[e] = (int16_t)e;
                        HIP_CHECK(hipMemcpy(d_slot, h_slot.data(), (size_t)m.n_expert * sizeof(int16_t), hipMemcpyHostToDevice));
                        lw.d_exp_slot = d_slot;
                    }
                } else {
                    lw.ffn_gate_exps  = load_rdna_mat(p + "ffn_gate_exps.weight", true);
                    lw.ffn_up_exps    = load_rdna_mat(p + "ffn_up_exps.weight",   true);
                    lw.ffn_down_exps  = load_rdna_mat(p + "ffn_down_exps.weight", true);
                }
            }
        } else {
            lw.is_fa = (((il + 1) % m.full_attn_interval) == 0);
            lw.attn_norm      = load_f32(p + "attn_norm.weight", m.n_embd);
            lw.post_attn_norm = load_f32(p + "post_attention_norm.weight", m.n_embd);
            if (!lw.is_fa) {
                lw.attn_qkv      = load_rdna_mat(p + "attn_qkv.weight");
                lw.attn_gate     = load_rdna_mat(p + "attn_gate.weight");
                lw.ssm_out       = load_rdna_mat(p + "ssm_out.weight");
                lw.ssm_alpha_f16 = load_f16_from_f32(p + "ssm_alpha.weight", (size_t)m.gdn_num_v_heads * m.n_embd);
                lw.ssm_beta_f16  = load_f16_from_f32(p + "ssm_beta.weight",  (size_t)m.gdn_num_v_heads * m.n_embd);
                lw.ssm_dt_bias   = load_f32(p + "ssm_dt.bias", m.gdn_num_v_heads);
                lw.ssm_a         = load_f32(p + "ssm_a", m.gdn_num_v_heads);
                lw.ssm_conv1d    = load_f32(p + "ssm_conv1d.weight", (size_t)m.gdn_conv_kernel * m.gdn_conv_channels);
                lw.ssm_norm      = load_f32(p + "ssm_norm.weight", m.gdn_head_dim);
            } else {
                lw.attn_q      = load_rdna_mat(p + "attn_q.weight");
                lw.attn_k      = load_rdna_mat(p + "attn_k.weight");
                lw.attn_v      = load_rdna_mat(p + "attn_v.weight");
                lw.attn_output = load_rdna_mat(p + "attn_output.weight");
                lw.attn_q_norm = load_f32(p + "attn_q_norm.weight", m.head_dim);
                lw.attn_k_norm = load_f32(p + "attn_k_norm.weight", m.head_dim);
            }
            lw.ffn_gate = load_rdna_mat(p + "ffn_gate.weight");
            lw.ffn_up   = load_rdna_mat(p + "ffn_up.weight");
            lw.ffn_down = load_rdna_mat(p + "ffn_down.weight");
        }
    }

    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw_tmp));
    HIP_CHECK(hipHostFree(h_stage));
    fclose(fp);

    // Best-effort OS page-cache warmup of initial CPU-resident experts (only when it comfortably fits in free RAM!)
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    if (!cpu_prefetch_ranges.empty()) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && m.total_host_moe_weights < (size_t)((double)ms.ullAvailPhys * 0.70)) {
            struct WinMemRangeEntry { PVOID VirtualAddress; SIZE_T NumberOfBytes; };
            using FnPrefetchVM = BOOL(WINAPI *)(HANDLE, ULONG_PTR, WinMemRangeEntry *, ULONG);
            HMODULE hk32 = GetModuleHandleW(L"kernel32.dll");
            auto fn_pf = hk32 ? (FnPrefetchVM)GetProcAddress(hk32, "PrefetchVirtualMemory") : nullptr;
            if (fn_pf) {
                std::vector<WinMemRangeEntry> ents;
                ents.reserve(cpu_prefetch_ranges.size());
                for (const auto & r : cpu_prefetch_ranges) {
                    ents.push_back({(PVOID)r.ptr, (SIZE_T)r.len});
                }
                (void)fn_pf(GetCurrentProcess(), (ULONG_PTR)ents.size(), ents.data(), 0);
            }
        }
    }
#endif

    if (!quiet) {
        if (m.is_minicpm5_moe) {
            printf("Loaded MiniCPM5-MoE GGUF (%d layers [%d dense + %d MoE %dx%d+1, gpu_exp=%d cpu_exp=%d], d=%d, ff=%d/%d, heads=%d/%d hd=%d, bos=%d eos=%d eot=%d, slabs=%zu): %.2f MiB GPU weights",
                   m.n_layer, m.n_layer_dense_lead, m.n_layer - m.n_layer_dense_lead, m.n_expert, m.n_expert_used,
                   m.moe_gpu_experts, m.moe_cpu_experts,
                   m.n_embd, m.n_ff, m.n_ff_exp, m.n_head, m.n_head_kv, m.head_dim,
                   m.bos_token_id, m.eos_token_id, m.eot_token_id,
                   m.device_allocations.size(), m.total_vram_weights / (1024.0 * 1024.0));
            if (m.total_host_moe_weights > 0) {
                printf(" + %.2f MiB Host-MoE(mmap, %d slots)",
                       m.total_host_moe_weights / (1024.0 * 1024.0), m.moe_gpu_experts);
            }
            if (m.token_embd_on_host) {
                printf(" + %.2f MiB Host-RAM embd", m.total_host_weights / (1024.0 * 1024.0));
            }
            printf("\n");
        } else if (m.token_embd_on_host) {
            printf("Loaded RDNA-GGUF (%d layers, d=%d, ff=%d, tied=%d, eos=%d, vocab_meta=%d, slabs=%zu): %.2f MiB GPU weights + %.2f MiB Host-RAM embd\n",
                   m.n_layer, m.n_embd, m.n_ff, (int)m.tied_output, m.eos_token_id, (int)m.has_tokenizer_vocab,
                   m.device_allocations.size(), m.total_vram_weights / (1024.0 * 1024.0),
                   m.total_host_weights / (1024.0 * 1024.0));
        } else {
            printf("Loaded RDNA-GGUF (%d layers, d=%d, ff=%d, tied=%d, eos=%d, vocab_meta=%d, slabs=%zu): %.2f MiB GPU weights\n",
                   m.n_layer, m.n_embd, m.n_ff, (int)m.tied_output, m.eos_token_id, (int)m.has_tokenizer_vocab,
                   m.device_allocations.size(), m.total_vram_weights / (1024.0 * 1024.0));
        }
    }
    return true;
}
