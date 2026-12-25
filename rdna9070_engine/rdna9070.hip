#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_prefill.cuh"
#include "rdna_mtp_k2.cuh"
#include "rdna_mtp_k3.cuh"
#include "rdna_sampler.cuh"

// ============================================================================
// Unified CU-Aware GEMV Dispatcher for ALL 5 RDNA Formats (150..154)
// Scales cleanly across RDNA 1/2/3/3.5/4 (12-CU iGPU -> 56-CU RX 9070 -> 96-CU RX 7900 XTX!)
// ============================================================================
template <uint32_t FMT, int OUT_MODE>
static inline void launch_rdna_gemv_fmt(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8, const uint32_t * d_lut,
        float * d_dst, float * d_splitk_part, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_splitk_part && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        // Small-M, medium-K (e.g., 0.8B ffn_down on 40-96 CU GPUs): deterministic split-K=2!
        rdna_gemv_kw_kernel<FMT, 4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(
            mat.soa, d_q8, d_lut, d_splitk_part, n256, mat.t_scale);
        splitk_reduce_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else if (d_splitk_part && n_tiles <= cu_count * 4 && n256 >= 40) {
        // Medium-M, large-K (e.g., 27B ffn_down [5120, 17408] on 40-96 CU GPUs): deterministic K_WARPS=8, SPLIT_K=4!
        rdna_gemv_kw_kernel<FMT, 8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(
            mat.soa, d_q8, d_lut, d_splitk_part, n256, mat.t_scale);
        splitk_reduce_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else {
        rdna_gemv_kw_kernel<FMT, 4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(
            mat.soa, d_q8, d_lut, d_dst, n256, mat.t_scale);
    }
}

static constexpr int PTQ1_MULTI_KWARPS = 4;

template <int OUT_MODE>
static inline void launch_ptq1_gemv(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8,
        float * d_dst, float * d_splitk_part, int cu_count, hipStream_t s) {
    int n128 = mat.K / 128;
    int n_tiles = mat.M / 32;
    if (n_tiles >= cu_count * 6) {
        // Large-M (LM head 7760, ffn_gu 544, etc.): K_WARPS=1, 0 LDS, 0 barriers, ~596 GB/s!
        ptq1_0_gemv_kw_kernel<1, OUT_MODE, 1><<<n_tiles, dim3(32, 1), 0, s>>>(mat.soa, d_q8, d_dst, n128);
    } else if (d_splitk_part && n_tiles <= cu_count * 4 && n128 >= 32 && n128 < 80) {
        // Medium-M, medium-K (27B out_proj 5120x6144 = 160 tiles, n128=48): 320 CTAs, K_WARPS=4, SPLIT_K=2!
        ptq1_0_gemv_kw_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_splitk_part, n128);
        splitk_reduce_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else {
        // Medium-M, large-K (27B ffn_down 5120x17408 = 160 tiles, n128=136 = 17/warp exact!): K_WARPS=8, SPLIT_K=1, 0 splitk_reduce!
        ptq1_0_gemv_kw_kernel<8, OUT_MODE, 1><<<n_tiles, dim3(32, 8), 0, s>>>(mat.soa, d_q8, d_dst, n128);
    }
}

template <int OUT_MODE>
static inline void launch_q4_0_gemv(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8,
        float * d_dst, float * d_splitk_part, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_splitk_part && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        q4_0_gemv_kw_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_splitk_part, n256);
        splitk_reduce_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else if (d_splitk_part && n_tiles <= cu_count * 4 && n256 >= 40) {
        q4_0_gemv_kw_kernel<8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(mat.soa, d_q8, d_splitk_part, n256);
        splitk_reduce_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else {
        q4_0_gemv_kw_kernel<4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_dst, n256);
    }
}

template <uint32_t FMT, int OUT_MODE>
static inline void launch_kquant_gemv(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8,
        float * d_dst, float * d_splitk_part, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (n_tiles >= cu_count * 6) {
        kquant_gemv_kw_kernel<FMT, 1, OUT_MODE, 1><<<n_tiles, dim3(32, 1), 0, s>>>(mat.soa, d_q8, d_dst, n256);
    } else if (d_splitk_part && n_tiles < cu_count * 2 && n256 >= 24) {
        kquant_gemv_kw_kernel<FMT, 4, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_splitk_part, n256);
        splitk_reduce_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else if (n_tiles >= cu_count && n256 >= 16) {
        kquant_gemv_kw_kernel<FMT, 8, OUT_MODE, 1><<<n_tiles, dim3(32, 8), 0, s>>>(mat.soa, d_q8, d_dst, n256);
    } else if (d_splitk_part && n_tiles < cu_count && n256 >= 8) {
        kquant_gemv_kw_kernel<FMT, 4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_splitk_part, n256);
        splitk_reduce_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_splitk_part, d_dst, mat.M);
    } else {
        kquant_gemv_kw_kernel<FMT, 4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, d_dst, n256);
    }
}

template <int OUT_MODE>
static inline void dispatch_rdna_gemv(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8, const RDNAModel & m,
        float * d_dst, float * d_splitk_part, int cu_count, hipStream_t s) {
    switch (mat.type) {
        case RDNA_TYPE_PTQ1_0:   launch_ptq1_gemv<OUT_MODE>(mat, d_q8, d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q4_0:     launch_q4_0_gemv<OUT_MODE>(mat, d_q8, d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q4_K:     launch_kquant_gemv<RDNA_TYPE_Q4_K, OUT_MODE>(mat, d_q8, d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q6_K:     launch_kquant_gemv<RDNA_TYPE_Q6_K, OUT_MODE>(mat, d_q8, d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_V4_64:    launch_rdna_gemv_fmt<RDNA_TYPE_V4_64,    OUT_MODE>(mat, d_q8, m.d_v4_64_lut32,   d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q2U:      launch_rdna_gemv_fmt<RDNA_TYPE_Q2U,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_S4_8B:    launch_rdna_gemv_fmt<RDNA_TYPE_S4_8B,    OUT_MODE>(mat, d_q8, m.d_s4_8b_shape16, d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q4I:      launch_rdna_gemv_fmt<RDNA_TYPE_Q4I,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q3G_PERM: launch_rdna_gemv_fmt<RDNA_TYPE_Q3G_PERM, OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q8I:      launch_rdna_gemv_fmt<RDNA_TYPE_Q8I,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q4A:      launch_rdna_gemv_fmt<RDNA_TYPE_Q4A,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q6I:      launch_rdna_gemv_fmt<RDNA_TYPE_Q6I,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q5A:      launch_rdna_gemv_fmt<RDNA_TYPE_Q5A,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        case RDNA_TYPE_Q3A:      launch_rdna_gemv_fmt<RDNA_TYPE_Q3A,      OUT_MODE>(mat, d_q8, nullptr,           d_dst, d_splitk_part, cu_count, s); break;
        default: fprintf(stderr, "Unsupported matrix type %u\n", mat.type); exit(1);
    }
}

static inline void dispatch_rdna_gemv_subset(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8, const int32_t * d_tile_ids, int n_sub_tiles,
        const RDNAModel & m, float * d_dst_compact, hipStream_t s) {
    if (mat.type == RDNA_TYPE_PTQ1_0) {
        ptq1_0_gemv_subset_tiles_kernel<1><<<n_sub_tiles, dim3(32, 1), 0, s>>>(mat.soa, d_q8, d_tile_ids, d_dst_compact, mat.K / 128);
        return;
    }
    int n256 = mat.K / 256;
    switch (mat.type) {
        case RDNA_TYPE_V4_64:    rdna_gemv_subset_tiles_kernel<RDNA_TYPE_V4_64,    4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, m.d_v4_64_lut32,   d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q2U:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q2U,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_S4_8B:    rdna_gemv_subset_tiles_kernel<RDNA_TYPE_S4_8B,    4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, m.d_s4_8b_shape16, d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q4I:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q4I,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q3G_PERM: rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q3G_PERM, 4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q8I:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q8I,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q4A:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q4A,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q6I:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q6I,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q5A:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q5A,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        case RDNA_TYPE_Q3A:      rdna_gemv_subset_tiles_kernel<RDNA_TYPE_Q3A,      4><<<n_sub_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8, nullptr,           d_tile_ids, d_dst_compact, n256, mat.t_scale); break;
        default: fprintf(stderr, "Unsupported matrix type %u\n", mat.type); exit(1);
    }
}

template <int OUT_MODE>
static inline void launch_ptq1_gemv_k2(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1,
        float * d_dst0, float * d_dst1, float * d_sk0, float * d_sk1, int cu_count, hipStream_t s) {
    int n128 = mat.K / 128;
    int n_tiles = mat.M / 32;
    if (n_tiles >= cu_count * 6) {
        ptq1_0_gemv_k2_kernel<1, OUT_MODE, 1><<<n_tiles, dim3(32, 1), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_dst0, d_dst1, n128);
    } else if (d_sk0 && d_sk1 && n_tiles <= cu_count * 4 && n128 >= 32 && n128 < 80) {
        ptq1_0_gemv_k2_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_sk0, d_sk1, n128);
        splitk_reduce_k2_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_dst0, d_dst1, mat.M);
    } else {
        ptq1_0_gemv_k2_kernel<8, OUT_MODE, 1><<<n_tiles, dim3(32, 8), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_dst0, d_dst1, n128);
    }
}

template <int OUT_MODE>
static inline void launch_q4_0_gemv_k2(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1,
        float * d_dst0, float * d_dst1, float * d_sk0, float * d_sk1, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_sk0 && d_sk1 && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        q4_0_gemv_k2_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_sk0, d_sk1, n256);
        splitk_reduce_k2_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_dst0, d_dst1, mat.M);
    } else if (d_sk0 && d_sk1 && n_tiles <= cu_count * 4 && n256 >= 40) {
        q4_0_gemv_k2_kernel<8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_sk0, d_sk1, n256);
        splitk_reduce_k2_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_dst0, d_dst1, mat.M);
    } else {
        q4_0_gemv_k2_kernel<4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_dst0, d_dst1, n256);
    }
}

template <uint32_t FMT, int OUT_MODE>
static inline void launch_rdna_gemv_k2_fmt(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const uint32_t * d_lut,
        float * d_dst0, float * d_dst1, float * d_sk0, float * d_sk1, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_sk0 && d_sk1 && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        rdna_gemv_k2_kernel<FMT, 4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_lut, d_sk0, d_sk1, n256, mat.t_scale);
        splitk_reduce_k2_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_dst0, d_dst1, mat.M);
    } else if (d_sk0 && d_sk1 && n_tiles <= cu_count * 4 && n256 >= 40) {
        rdna_gemv_k2_kernel<FMT, 8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_lut, d_sk0, d_sk1, n256, mat.t_scale);
        splitk_reduce_k2_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_dst0, d_dst1, mat.M);
    } else {
        rdna_gemv_k2_kernel<FMT, 4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_lut, d_dst0, d_dst1, n256, mat.t_scale);
    }
}

template <int OUT_MODE>
static inline void dispatch_rdna_gemv_k2(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const RDNAModel & m,
        float * d_dst0, float * d_dst1, float * d_sk0, float * d_sk1, int cu_count, hipStream_t s) {
    switch (mat.type) {
        case RDNA_TYPE_PTQ1_0:   launch_ptq1_gemv_k2<OUT_MODE>(mat, d_q8_0, d_q8_1, d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q4_0:     launch_q4_0_gemv_k2<OUT_MODE>(mat, d_q8_0, d_q8_1, d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_V4_64:    launch_rdna_gemv_k2_fmt<RDNA_TYPE_V4_64,    OUT_MODE>(mat, d_q8_0, d_q8_1, m.d_v4_64_lut32,   d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q2U:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q2U,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_S4_8B:    launch_rdna_gemv_k2_fmt<RDNA_TYPE_S4_8B,    OUT_MODE>(mat, d_q8_0, d_q8_1, m.d_s4_8b_shape16, d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q4I:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q4I,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q3G_PERM: launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q3G_PERM, OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q8I:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q8I,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q4A:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q4A,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q6I:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q6I,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q5A:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q5A,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        case RDNA_TYPE_Q3A:      launch_rdna_gemv_k2_fmt<RDNA_TYPE_Q3A,      OUT_MODE>(mat, d_q8_0, d_q8_1, nullptr,           d_dst0, d_dst1, d_sk0, d_sk1, cu_count, s); break;
        default: fprintf(stderr, "Unsupported matrix type %u in K=2 GEMV\n", mat.type); exit(1);
    }
}

template <int OUT_MODE>
static inline void launch_ptq1_gemv_k3(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2,
        float * d_dst0, float * d_dst1, float * d_dst2, float * d_sk0, float * d_sk1, float * d_sk2, int cu_count, hipStream_t s) {
    int n128 = mat.K / 128;
    int n_tiles = mat.M / 32;
    if (n_tiles >= cu_count * 6) {
        ptq1_0_gemv_k3_kernel<1, OUT_MODE, 1><<<n_tiles, dim3(32, 1), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n128);
    } else if (d_sk0 && d_sk1 && d_sk2 && n_tiles <= cu_count * 4 && n128 >= 32 && n128 < 80) {
        ptq1_0_gemv_k3_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_sk0, d_sk1, d_sk2, n128);
        splitk_reduce_k3_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else {
        ptq1_0_gemv_k3_kernel<8, OUT_MODE, 1><<<n_tiles, dim3(32, 8), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n128);
    }
}

template <int OUT_MODE>
static inline void launch_q4_0_gemv_k3(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2,
        float * d_dst0, float * d_dst1, float * d_dst2, float * d_sk0, float * d_sk1, float * d_sk2, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_sk0 && d_sk1 && d_sk2 && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        q4_0_gemv_k3_kernel<4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_sk0, d_sk1, d_sk2, n256);
        splitk_reduce_k3_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else if (d_sk0 && d_sk1 && d_sk2 && n_tiles <= cu_count * 4 && n256 >= 40) {
        q4_0_gemv_k3_kernel<8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_sk0, d_sk1, d_sk2, n256);
        splitk_reduce_k3_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else {
        q4_0_gemv_k3_kernel<4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n256);
    }
}

template <uint32_t FMT, int OUT_MODE>
static inline void launch_rdna_gemv_k3_fmt(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2, const uint32_t * d_lut,
        float * d_dst0, float * d_dst1, float * d_dst2, float * d_sk0, float * d_sk1, float * d_sk2, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (d_sk0 && d_sk1 && d_sk2 && n_tiles < cu_count * 2 && n256 >= 14 && n256 < 40) {
        rdna_gemv_k3_kernel<FMT, 4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_lut, d_sk0, d_sk1, d_sk2, n256, mat.t_scale);
        splitk_reduce_k3_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else if (d_sk0 && d_sk1 && d_sk2 && n_tiles <= cu_count * 4 && n256 >= 40) {
        rdna_gemv_k3_kernel<FMT, 8, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 8), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_lut, d_sk0, d_sk1, d_sk2, n256, mat.t_scale);
        splitk_reduce_k3_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else {
        rdna_gemv_k3_kernel<FMT, 4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_lut, d_dst0, d_dst1, d_dst2, n256, mat.t_scale);
    }
}

template <uint32_t FMT, int OUT_MODE>
static inline void launch_kquant_gemv_k3(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2,
        float * d_dst0, float * d_dst1, float * d_dst2, float * d_sk0, float * d_sk1, float * d_sk2, int cu_count, hipStream_t s) {
    int n256 = mat.K / 256;
    int n_tiles = mat.M / 32;
    if (n_tiles >= cu_count * 6) {
        kquant_gemv_k3_kernel<FMT, 1, OUT_MODE, 1><<<n_tiles, dim3(32, 1), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n256);
    } else if (d_sk0 && d_sk1 && d_sk2 && n_tiles < cu_count * 2 && n256 >= 24) {
        kquant_gemv_k3_kernel<FMT, 4, OUT_MODE, 4><<<dim3(n_tiles, 4), dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_sk0, d_sk1, d_sk2, n256);
        splitk_reduce_k3_kernel<4, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else if (n_tiles >= cu_count && n256 >= 16) {
        kquant_gemv_k3_kernel<FMT, 8, OUT_MODE, 1><<<n_tiles, dim3(32, 8), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n256);
    } else if (d_sk0 && d_sk1 && d_sk2 && n_tiles < cu_count && n256 >= 8) {
        kquant_gemv_k3_kernel<FMT, 4, OUT_MODE, 2><<<dim3(n_tiles, 2), dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_sk0, d_sk1, d_sk2, n256);
        splitk_reduce_k3_kernel<2, OUT_MODE><<<(mat.M + 255) / 256, 256, 0, s>>>(d_sk0, d_sk1, d_sk2, d_dst0, d_dst1, d_dst2, mat.M);
    } else {
        kquant_gemv_k3_kernel<FMT, 4, OUT_MODE, 1><<<n_tiles, dim3(32, 4), 0, s>>>(
            mat.soa, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, n256);
    }
}

template <int OUT_MODE>
static inline void dispatch_rdna_gemv_k3(
        const RDNAMatrix & mat, const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2, const RDNAModel & m,
        float * d_dst0, float * d_dst1, float * d_dst2, float * d_sk0, float * d_sk1, float * d_sk2, int cu_count, hipStream_t s) {
    switch (mat.type) {
        case RDNA_TYPE_PTQ1_0:   launch_ptq1_gemv_k3<OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q4_0:     launch_q4_0_gemv_k3<OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q4_K:     launch_kquant_gemv_k3<RDNA_TYPE_Q4_K, OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q6_K:     launch_kquant_gemv_k3<RDNA_TYPE_Q6_K, OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_V4_64:    launch_rdna_gemv_k3_fmt<RDNA_TYPE_V4_64,    OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, m.d_v4_64_lut32,   d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q2U:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q2U,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_S4_8B:    launch_rdna_gemv_k3_fmt<RDNA_TYPE_S4_8B,    OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, m.d_s4_8b_shape16, d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q4I:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q4I,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q3G_PERM: launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q3G_PERM, OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q8I:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q8I,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q4A:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q4A,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q6I:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q6I,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q5A:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q5A,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        case RDNA_TYPE_Q3A:      launch_rdna_gemv_k3_fmt<RDNA_TYPE_Q3A,      OUT_MODE>(mat, d_q8_0, d_q8_1, d_q8_2, nullptr,           d_dst0, d_dst1, d_dst2, d_sk0, d_sk1, d_sk2, cu_count, s); break;
        default: fprintf(stderr, "Unsupported matrix type %u in K=3 GEMV\n", mat.type); exit(1);
    }
}

// ============================================================================
// Opt #4: Fused Multi-Matrix (QKV / QKV+Gate) & Fused (Gate, Up)+SwiGLU Dispatch
//         for ALL RDNA-v3 Formats (150..159), K=1/2/3, 0-ULP K1==K2==K3!
// ============================================================================
static inline bool is_rdna_v3_fmt(uint32_t t) {
    return (t >= RDNA_TYPE_V4_64 && t <= RDNA_TYPE_Q3A);
}

static inline const uint32_t * rdna_fmt_lut_ptr(uint32_t t, const RDNAModel & m) {
    if (t == RDNA_TYPE_V4_64) return m.d_v4_64_lut32;
    if (t == RDNA_TYPE_S4_8B) return m.d_s4_8b_shape16;
    return nullptr;
}

static inline void dispatch_rdna_gemv_multi_k1(
        const RDNAMatrix & m0, float * d0,
        const RDNAMatrix & m1, float * d1,
        const RDNAMatrix * m2, float * d2,
        const Q8Blk128 * d_q8, const RDNAModel & m, hipStream_t s) {
    int t0 = m0.M / 32, t1 = m1.M / 32, t2 = m2 ? (m2->M / 32) : 0;
    int n256 = m0.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(m0.type, m);
    const uint32_t * w2 = m2 ? m2->soa : nullptr;
    float ts2 = m2 ? m2->t_scale : 1.0f;
    auto go = [&]<uint32_t FMT>() {
        rdna_gemv_multi_kw_kernel<FMT, 4><<<t0 + t1 + t2, dim3(32, 4), 0, s>>>(
            m0.soa, m1.soa, w2, d0, d1, d2, m0.t_scale, m1.t_scale, ts2, t0, t1, d_q8, lut, n256);
    };
    switch (m0.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in multi K=1 GEMV\n", m0.type); exit(1);
    }
}

static inline void dispatch_rdna_ffn_swiglu_k1(
        const RDNAMatrix & mg, const RDNAMatrix & mu,
        const Q8Blk128 * d_q8, const RDNAModel & m, float * d_mid, hipStream_t s) {
    int n_tiles = mg.M / 32;
    int n256 = mg.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(mg.type, m);
    auto go = [&]<uint32_t FMT>() {
        rdna_ffn_swiglu_kw_kernel<FMT, 4><<<n_tiles, dim3(32, 4), 0, s>>>(
            mg.soa, mu.soa, d_q8, lut, d_mid, n256, mg.t_scale, mu.t_scale);
    };
    switch (mg.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in SwiGLU K=1\n", mg.type); exit(1);
    }
}

static inline void dispatch_rdna_gemv_multi_k2(
        const RDNAMatrix & m0, float * d0a, float * d0b,
        const RDNAMatrix & m1, float * d1a, float * d1b,
        const RDNAMatrix * m2, float * d2a, float * d2b,
        const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const RDNAModel & m, hipStream_t s) {
    int t0 = m0.M / 32, t1 = m1.M / 32, t2 = m2 ? (m2->M / 32) : 0;
    int n256 = m0.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(m0.type, m);
    const uint32_t * w2 = m2 ? m2->soa : nullptr;
    float ts2 = m2 ? m2->t_scale : 1.0f;
    auto go = [&]<uint32_t FMT>() {
        rdna_gemv_multi_k2_kernel<FMT, 4><<<t0 + t1 + t2, dim3(32, 4), 0, s>>>(
            m0.soa, m1.soa, w2, d0a, d0b, d1a, d1b, d2a, d2b,
            m0.t_scale, m1.t_scale, ts2, t0, t1, d_q8_0, d_q8_1, lut, n256);
    };
    switch (m0.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in multi K=2 GEMV\n", m0.type); exit(1);
    }
}

static inline void dispatch_rdna_ffn_swiglu_k2(
        const RDNAMatrix & mg, const RDNAMatrix & mu,
        const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1,
        const RDNAModel & m, float * out0, float * out1, hipStream_t s) {
    int n_tiles = mg.M / 32;
    int n256 = mg.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(mg.type, m);
    auto go = [&]<uint32_t FMT>() {
        rdna_ffn_swiglu_k2_kernel<FMT, 4><<<n_tiles, dim3(32, 4), 0, s>>>(
            mg.soa, mu.soa, d_q8_0, d_q8_1, lut, out0, out1, n256, mg.t_scale, mu.t_scale);
    };
    switch (mg.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in SwiGLU K=2\n", mg.type); exit(1);
    }
}

static inline void dispatch_rdna_gemv_multi_k3(
        const RDNAMatrix & m0, float * d0a, float * d0b, float * d0c,
        const RDNAMatrix & m1, float * d1a, float * d1b, float * d1c,
        const RDNAMatrix * m2, float * d2a, float * d2b, float * d2c,
        const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2,
        const RDNAModel & m, hipStream_t s) {
    int t0 = m0.M / 32, t1 = m1.M / 32, t2 = m2 ? (m2->M / 32) : 0;
    int n256 = m0.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(m0.type, m);
    const uint32_t * w2 = m2 ? m2->soa : nullptr;
    float ts2 = m2 ? m2->t_scale : 1.0f;
    auto go = [&]<uint32_t FMT>() {
        rdna_gemv_multi_k3_kernel<FMT, 4><<<t0 + t1 + t2, dim3(32, 4), 0, s>>>(
            m0.soa, m1.soa, w2, d0a, d0b, d0c, d1a, d1b, d1c, d2a, d2b, d2c,
            m0.t_scale, m1.t_scale, ts2, t0, t1, d_q8_0, d_q8_1, d_q8_2, lut, n256);
    };
    switch (m0.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in multi K=3 GEMV\n", m0.type); exit(1);
    }
}

static inline void dispatch_rdna_ffn_swiglu_k3(
        const RDNAMatrix & mg, const RDNAMatrix & mu,
        const Q8Blk128 * d_q8_0, const Q8Blk128 * d_q8_1, const Q8Blk128 * d_q8_2,
        const RDNAModel & m, float * out0, float * out1, float * out2, hipStream_t s) {
    int n_tiles = mg.M / 32;
    int n256 = mg.K / 256;
    const uint32_t * lut = rdna_fmt_lut_ptr(mg.type, m);
    auto go = [&]<uint32_t FMT>() {
        rdna_ffn_swiglu_k3_kernel<FMT, 4><<<n_tiles, dim3(32, 4), 0, s>>>(
            mg.soa, mu.soa, d_q8_0, d_q8_1, d_q8_2, lut, out0, out1, out2, n256, mg.t_scale, mu.t_scale);
    };
    switch (mg.type) {
        case RDNA_TYPE_V4_64:    go.template operator()<RDNA_TYPE_V4_64>();    break;
        case RDNA_TYPE_Q2U:      go.template operator()<RDNA_TYPE_Q2U>();      break;
        case RDNA_TYPE_S4_8B:    go.template operator()<RDNA_TYPE_S4_8B>();    break;
        case RDNA_TYPE_Q4I:      go.template operator()<RDNA_TYPE_Q4I>();      break;
        case RDNA_TYPE_Q3G_PERM: go.template operator()<RDNA_TYPE_Q3G_PERM>(); break;
        case RDNA_TYPE_Q8I:      go.template operator()<RDNA_TYPE_Q8I>();      break;
        case RDNA_TYPE_Q4A:      go.template operator()<RDNA_TYPE_Q4A>();      break;
        case RDNA_TYPE_Q6I:      go.template operator()<RDNA_TYPE_Q6I>();      break;
        case RDNA_TYPE_Q5A:      go.template operator()<RDNA_TYPE_Q5A>();      break;
        case RDNA_TYPE_Q3A:      go.template operator()<RDNA_TYPE_Q3A>();      break;
        default: fprintf(stderr, "Unsupported matrix type %u in SwiGLU K=3\n", mg.type); exit(1);
    }
}

// MiniCPM5 Embedding & MoE Q8 Dispatch Helpers
static inline void dispatch_mcpm_embed(
        const RDNAModel & m, const int32_t * d_toks, int batch, float * d_out, hipStream_t s) {
    if (m.token_embd_type == RDNA_TYPE_Q4_K) {
        embed_q4k_kernel<<<dim3(m.n_embd / 256, batch), 32, 0, s>>>(
            (const uint32_t *)m.token_embd_raw, m.n_embd, d_toks, d_out);
    } else if (m.token_embd_type == RDNA_TYPE_Q6_K) {
        embed_q6k_kernel<<<dim3(m.n_embd / 256, batch), 32, 0, s>>>(
            (const uint8_t *)m.token_embd_raw, m.n_embd, d_toks, d_out);
    } else {
        fprintf(stderr, "Unsupported MiniCPM5 token_embd type %u\n", m.token_embd_type);
        exit(1);
    }
}

static inline void dispatch_mcpm_moe_gu_q8(
        const RDNALayerWeights & lw, const RDNAModel & m,
        const int32_t * d_moe_idx, const Q8Blk128 * d_q8_embd, Q8Blk128 * d_q8_moe,
        int batch, hipStream_t s) {
    dim3 gr(m.n_ff_exp / 32, (m.n_expert_used + 1) * batch);
    dim3 bl(32, 4);
    int n256 = m.n_embd / 256;
    int n_gpu = lw.n_gpu_experts;
    uint32_t fe = lw.ffn_gate_exps.type, fs = lw.ffn_gate_shexp.type;
    if (fe == RDNA_TYPE_Q4_K && fs == RDNA_TYPE_Q4_K) {
        mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q4_K, 4><<<gr, bl, 0, s>>>(
            lw.ffn_gate_exps.soa, lw.ffn_up_exps.soa, lw.ffn_gate_exps.exp_stride_u32,
            lw.ffn_gate_shexp.soa, lw.ffn_up_shexp.soa, d_moe_idx, d_q8_embd, d_q8_moe,
            m.n_expert_used, m.n_ff_exp, n256, n_gpu, lw.d_exp_slot);
    } else if (fe == RDNA_TYPE_Q4_K && fs == RDNA_TYPE_Q6_K) {
        mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q6_K, 4><<<gr, bl, 0, s>>>(
            lw.ffn_gate_exps.soa, lw.ffn_up_exps.soa, lw.ffn_gate_exps.exp_stride_u32,
            lw.ffn_gate_shexp.soa, lw.ffn_up_shexp.soa, d_moe_idx, d_q8_embd, d_q8_moe,
            m.n_expert_used, m.n_ff_exp, n256, n_gpu, lw.d_exp_slot);
    } else if (fe == RDNA_TYPE_Q6_K && fs == RDNA_TYPE_Q4_K) {
        mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q4_K, 4><<<gr, bl, 0, s>>>(
            lw.ffn_gate_exps.soa, lw.ffn_up_exps.soa, lw.ffn_gate_exps.exp_stride_u32,
            lw.ffn_gate_shexp.soa, lw.ffn_up_shexp.soa, d_moe_idx, d_q8_embd, d_q8_moe,
            m.n_expert_used, m.n_ff_exp, n256, n_gpu, lw.d_exp_slot);
    } else {
        mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q6_K, 4><<<gr, bl, 0, s>>>(
            lw.ffn_gate_exps.soa, lw.ffn_up_exps.soa, lw.ffn_gate_exps.exp_stride_u32,
            lw.ffn_gate_shexp.soa, lw.ffn_up_shexp.soa, d_moe_idx, d_q8_embd, d_q8_moe,
            m.n_expert_used, m.n_ff_exp, n256, n_gpu, lw.d_exp_slot);
    }
}

static inline void dispatch_mcpm_moe_down_q8(
        const RDNALayerWeights & lw, const RDNAModel & m,
        const int32_t * d_moe_idx, const float * d_moe_w, const Q8Blk128 * d_q8_moe,
        float * d_split_part, float * d_x_dst, int batch, hipStream_t s,
        const float * d_next_norm_w = nullptr, Q8Blk128 * d_next_q8_out = nullptr,
        MoECpuMailbox * d_mb = nullptr) {
    int n256  = m.n_ff_exp / 256;
    int n_gpu = lw.n_gpu_experts;
    uint32_t fe = lw.ffn_down_exps.type, fs = lw.ffn_down_shexp.type;
    dim3 bl(32, 2);

    auto launch_split = [&]<int SPLIT_E>() {
        dim3 gr(m.n_embd / 32, SPLIT_E, batch);
        if (fe == RDNA_TYPE_Q4_K && fs == RDNA_TYPE_Q4_K) {
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q4_K, SPLIT_E><<<gr, bl, 0, s>>>(
                lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32, lw.ffn_down_shexp.soa,
                d_moe_idx, d_moe_w, d_q8_moe, d_split_part, m.n_embd, m.n_expert_used, n256, n_gpu, lw.d_exp_slot);
        } else if (fe == RDNA_TYPE_Q4_K && fs == RDNA_TYPE_Q6_K) {
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q6_K, SPLIT_E><<<gr, bl, 0, s>>>(
                lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32, lw.ffn_down_shexp.soa,
                d_moe_idx, d_moe_w, d_q8_moe, d_split_part, m.n_embd, m.n_expert_used, n256, n_gpu, lw.d_exp_slot);
        } else if (fe == RDNA_TYPE_Q6_K && fs == RDNA_TYPE_Q4_K) {
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q4_K, SPLIT_E><<<gr, bl, 0, s>>>(
                lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32, lw.ffn_down_shexp.soa,
                d_moe_idx, d_moe_w, d_q8_moe, d_split_part, m.n_embd, m.n_expert_used, n256, n_gpu, lw.d_exp_slot);
        } else {
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q6_K, SPLIT_E><<<gr, bl, 0, s>>>(
                lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32, lw.ffn_down_shexp.soa,
                d_moe_idx, d_moe_w, d_q8_moe, d_split_part, m.n_embd, m.n_expert_used, n256, n_gpu, lw.d_exp_slot);
        }
        if (d_next_norm_w && d_next_q8_out) {
            int norm_blk = (m.n_embd >= 2048) ? 512 : 256;
            if (d_mb != nullptr) {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<SPLIT_E, false, true><<<dim3(1, batch), norm_blk, 0, s>>>(
                    d_split_part, (size_t)SPLIT_E * (size_t)m.n_embd, d_x_dst,
                    d_next_norm_w, nullptr, d_next_q8_out, m.n_embd, m.rms_eps, d_mb);
            } else {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<SPLIT_E, false, false><<<dim3(1, batch), norm_blk, 0, s>>>(
                    d_split_part, (size_t)SPLIT_E * (size_t)m.n_embd, d_x_dst,
                    d_next_norm_w, nullptr, d_next_q8_out, m.n_embd, m.rms_eps, nullptr);
            }
        } else {
            mcpm_split_reduce_batched_add_kernel<SPLIT_E><<<dim3((m.n_embd + 255) / 256, batch), 256, 0, s>>>(
                d_split_part, d_x_dst, m.n_embd);
        }
    };

    if (n_gpu == 0) {
        launch_split.template operator()<1>();
    } else {
        launch_split.template operator()<9>();
    }
}

// Unified Embedding + FWHT-512 / FWHT-1024 Dispatch Helpers
static inline void dispatch_embed_inv_fwht(
        const RDNAModel & m, const int32_t * d_toks, int batch, float * d_out, hipStream_t s, bool is_prefill = false) {
    if (m.token_embd_type == RDNA_TYPE_PTQ1_0) {
        embed_ptq1_0_inv_fwht1024_kernel<<<dim3(m.n_embd / 1024, batch), 128, 0, s>>>(
            m.token_embd_raw, m.n_embd, d_toks, m.signs_embd, d_out);
    } else if (is_prefill) {
        batched_embed_rdna_inv_fwht512_kernel<<<dim3(m.n_embd / 512, batch), 128, 0, s>>>(
            m.token_embd_raw, m.token_embd_type, m.token_embd_tscale, m.n_embd,
            d_toks, m.signs_embd, m.d_v4_64_lut32, m.d_s4_8b_shape16, d_out);
    } else if (batch == 1) {
        embed_rdna_inv_fwht512_kernel<<<m.n_embd / 512, 128, 0, s>>>(
            m.token_embd_raw, m.token_embd_type, m.token_embd_tscale, m.n_embd,
            d_toks, m.signs_embd, m.d_v4_64_lut32, m.d_s4_8b_shape16, d_out);
    } else {
        embed_rdna_inv_fwht512_k2_kernel<<<dim3(m.n_embd / 512, batch), 128, 0, s>>>(
            m.token_embd_raw, m.token_embd_type, m.token_embd_tscale, m.n_embd,
            d_toks, m.signs_embd, m.d_v4_64_lut32, m.d_s4_8b_shape16, d_out);
    }
}

template <bool FROM_X_NORM>
static inline void dispatch_fwht_q8(
        const RDNAModel & m, const float * src_x, const float * norm_w, const float * signs,
        const float * d_rms, Q8Blk128 * q8_out, int width, int batch, hipStream_t s) {
    if (m.hadamard_block == 1024) {
        rmsnorm_fwht1024_q8_batched_kernel<FROM_X_NORM><<<dim3(width / 1024, batch), 128, 0, s>>>(
            src_x, norm_w, signs, d_rms, q8_out, width);
    } else if (batch == 1) {
        rmsnorm_fwht512_q8_kernel<FROM_X_NORM><<<width / 512, 128, 0, s>>>(src_x, norm_w, signs, d_rms, q8_out);
    } else {
        rmsnorm_fwht512_q8_batched_kernel<FROM_X_NORM><<<dim3(width / 512, batch), 128, 0, s>>>(src_x, norm_w, signs, d_rms, q8_out, width);
    }
}

template <bool SAVE_NORM>
static inline void dispatch_rmsnorm_fwht_q8(
        const RDNAModel & m, const float * d_x, const float * norm_w, const float * signs,
        float * d_x_norm, float * d_rms, Q8Blk128 * q8_out, int batch, hipStream_t s) {
    if (m.hadamard_block == 1024 && m.n_embd <= 8192 && (m.n_embd % 1024) == 0) {
        rmsnorm_fwht1024_q8_fused_kernel<SAVE_NORM><<<dim3(1, batch), (m.n_embd / 1024) * 128, (size_t)m.n_embd * sizeof(float), s>>>(
            d_x, norm_w, signs, d_x_norm, q8_out, m.n_embd, m.rms_eps);
        return;
    }
    if (batch == 1) {
        rmsnorm_scale_generic_kernel<SAVE_NORM><<<1, 256, 0, s>>>(d_x, norm_w, d_x_norm, d_rms, m.n_embd, m.rms_eps);
    } else {
        rmsnorm_scale_batched_f32_kernel<SAVE_NORM><<<batch, 256, 0, s>>>(d_x, norm_w, d_x_norm, d_rms, m.n_embd, m.rms_eps);
    }
    if constexpr (SAVE_NORM) {
        dispatch_fwht_q8<true>(m, d_x_norm, nullptr, signs, d_rms, q8_out, m.n_embd, batch, s);
    } else {
        dispatch_fwht_q8<false>(m, d_x, norm_w, signs, d_rms, q8_out, m.n_embd, batch, s);
    }
}

static inline void dispatch_gdn_norm_fwht_q8(
        const RDNAModel & m, const float * d_s_out, const float * d_gate, const float * ssm_norm,
        float * d_norm_out_tmp, Q8Blk128 * d_q8_gdn, int batch, hipStream_t s) {
    if (m.hadamard_block == 1024) {
        if (m.gdn_out_head_perm) {
            gdn_norm_gate_fwht1024_q8_kernel<true><<<dim3(m.gdn_d_inner / 1024, batch), 128, 0, s>>>(
                d_s_out, d_gate, ssm_norm, m.signs_gdn, d_q8_gdn, m.gdn_num_k_heads, m.gdn_num_v_heads, m.rms_eps);
        } else {
            gdn_norm_gate_fwht1024_q8_kernel<false><<<dim3(m.gdn_d_inner / 1024, batch), 128, 0, s>>>(
                d_s_out, d_gate, ssm_norm, m.signs_gdn, d_q8_gdn, m.gdn_num_k_heads, m.gdn_num_v_heads, m.rms_eps);
        }
    } else {
        if (batch == 1) {
            gdn_norm_gate_generic_kernel<<<m.gdn_num_v_heads, 128, 0, s>>>(d_s_out, d_gate, ssm_norm, d_norm_out_tmp, m.rms_eps);
            rmsnorm_fwht512_q8_kernel<true><<<m.gdn_d_inner / 512, 128, 0, s>>>(d_norm_out_tmp, nullptr, m.signs_gdn, nullptr, d_q8_gdn);
        } else {
            gdn_norm_gate_batched_kernel<<<dim3(m.gdn_num_v_heads, batch), 128, 0, s>>>(d_s_out, d_gate, ssm_norm, d_norm_out_tmp, m.gdn_d_inner, m.rms_eps);
            rmsnorm_fwht512_q8_batched_kernel<true><<<dim3(m.gdn_d_inner / 512, batch), 128, 0, s>>>(d_norm_out_tmp, nullptr, m.signs_gdn, nullptr, d_q8_gdn, m.gdn_d_inner);
        }
    }
}

static inline int choose_gqa_tile(int gqa, int max_tile) {
    if (max_tile >= 6 && (gqa % 6) == 0) return 6;
    if (max_tile >= 4 && (gqa % 4) == 0) return 4;
    if (max_tile >= 3 && (gqa % 3) == 0) return 3;
    if (max_tile >= 2 && (gqa % 2) == 0) return 2;
    return 1;
}

// ============================================================================
// Runtime Inference State (Generic across 0.8B / 9B / 27B!)
// ============================================================================
struct InferenceState {
    hipStream_t stream = nullptr;
    hipStream_t dma_stream = nullptr;        // Opt #5: Secondary non-blocking async DMA stream for D_CMD_CKPT_SAVE
    hipEvent_t  ev_compute_ready = nullptr;  // Signaled on compute stream before async checkpoint D2H
    hipEvent_t  ev_ckpt_save_done = nullptr; // Signaled on dma_stream after async checkpoint D2H finishes
    bool        ckpt_save_inflight = false;
    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    hipGraph_t graph_nologit = nullptr;      // Opt #2: Logit-free K=1 trunk graph for short delta prefills
    hipGraphExec_t graph_nologit_exec = nullptr;
    bool graph_record_tok = false;
    bool graph_do_argmax = true;

    int n_gdn_layers = 0, n_fa_layers = 0;
    int max_pages = 0, allocated_pages = 0;
    int n_head_kv = 0, head_dim = 256;

    // Contiguous decode scratch + WDDM-safe <=32 MiB GDN state slabs (avoids >100 MiB WDDM shared-RAM eviction!)
    uint8_t * d_decode_scratch_slab = nullptr;
    std::vector<uint8_t *> gdn_state_slabs;
    std::vector<size_t> gdn_state_slab_sizes;
    size_t gdn_state_slab_bytes = 0;
    size_t gdn_conv_bytes = 0;
    size_t gdn_layer_stride = 0;
    float ** d_conv_state_ptrs = nullptr; // [n_gdn_layers] device pointer table
    float ** d_ssm_state_ptrs  = nullptr; // [n_gdn_layers] device pointer table

    // Scratch activation buffers (pointers into d_decode_scratch_slab)
    float * d_x = nullptr;
    float * d_x_norm = nullptr;
    float * d_rms_scale = nullptr;
    Q8Blk128 * d_q8_embd = nullptr;
    Q8Blk128 * d_q8_gdn  = nullptr;
    Q8Blk128 * d_q8_ff   = nullptr;

    // GDN scratch & persistent states
    float * d_gdn_qkv = nullptr;
    float * d_gdn_gate = nullptr;
    float * d_gdn_qkv_conv = nullptr;
    float * d_gdn_beta = nullptr;
    float * d_gdn_g = nullptr;
    float * d_gdn_s_out = nullptr;
    float * d_gdn_norm_out = nullptr;
    std::vector<float *> d_conv_states; // [n_gdn_layers][conv_channels * 3]
    std::vector<float *> d_ssm_states;  // [n_gdn_layers][n_v_heads * 128 * 128]

    // FA scratch & paged KV cache (supports q8_0, rdna2, rdna2_k4 + Split-KV FlashDecoding!)
    KVMode kv_mode = KV_Q8_0;
    float * d_fa_q = nullptr;
    float * d_fa_gate = nullptr;
    float * d_fa_k = nullptr;
    float * d_fa_v = nullptr;
    float * d_fa_q_rot = nullptr;
    float * d_fa_out = nullptr;
    float * d_fa_part_m = nullptr;
    float * d_fa_part_l = nullptr;
    float * d_fa_part_o = nullptr;
    std::vector<std::vector<uint8_t *>> h_pages; // [n_fa][page_idx]
    std::vector<uint8_t *> kv_slabs;             // Contiguous slab allocations (eliminates per-page TLB thrashing!)
    std::vector<uint8_t **> d_page_tables;       // [n_fa][max_pages]

    // FFN / MoE & LM head
    float * d_ffn_gate = nullptr;
    float * d_ffn_up = nullptr;
    float * d_ffn_mid = nullptr;
    float * d_router_logits = nullptr;
    int32_t * d_moe_idx = nullptr;
    float * d_moe_w = nullptr;
    Q8Blk128 * d_q8_moe = nullptr;
    float * d_splitk_part = nullptr; // Deterministic SPLIT_K partial sums [4 * max_M] (0 atomicAdd!)
    float * d_logits = nullptr;
    float * d_part_val = nullptr;
    int32_t * d_part_idx = nullptr;

    int32_t * d_tok = nullptr;
    int32_t * d_pos = nullptr;
    int32_t * d_step = nullptr;
    int32_t * d_out_toks = nullptr;
    AttnFocusTable * d_attn_focus = nullptr; // Fixed 288B device table in scratch slab -> 100% HIP-Graph safe!
    AttnFocusTable   h_attn_focus{};         // Persistent host mirror for async DMA safety
    int max_out_toks = 2048;

    // Optional Hybrid Concurrent CPU+GPU MoE Execution Engine + Dynamic Hot-Expert Promotion Ring
    std::unique_ptr<MoECpuEngine> cpu_moe;
    static constexpr int MOE_PROMO_RING_MAX = 4;
    int        moe_promo_ring_n = 0;
    size_t     moe_promo_slot_bytes = 0;
    uint8_t *  h_moe_promo_stage = nullptr;
    uint8_t *  d_moe_promo_raw   = nullptr;
    int16_t *  h_moe_slot_stage  = nullptr;
    hipEvent_t ev_moe_promo_ring[MOE_PROMO_RING_MAX] = {nullptr, nullptr, nullptr, nullptr};

    inline void wake_cpu_moe() { if (cpu_moe) cpu_moe->wake(); }
    inline bool has_dynamic_moe_cache() const { return cpu_moe && cpu_moe->dynamic_cache_active(); }
    inline bool check_and_reset_cpu_moe_error() { return cpu_moe ? cpu_moe->check_and_reset_error() : false; }

    // Opt #5: Zero-race barrier helpers between async DMA checkpoint save and compute/restore/drop
    inline void wait_ckpt_save_on_compute() {
        if (ckpt_save_inflight && ev_ckpt_save_done && stream) {
            HIP_CHECK(hipStreamWaitEvent(stream, ev_ckpt_save_done, 0));
        }
    }
    inline void sync_ckpt_save() {
        if (ckpt_save_inflight && ev_ckpt_save_done) {
            HIP_CHECK(hipEventSynchronize(ev_ckpt_save_done));
            ckpt_save_inflight = false;
        }
    }

    void apply_moe_promotions(const RDNAModel & m, const std::vector<MoECpuEngine::PromoTask> & tasks, bool is_prefill) {
        if (tasks.empty() || !cpu_moe || !h_moe_promo_stage || !d_moe_promo_raw || !h_moe_slot_stage || moe_promo_ring_n <= 0) {
            return;
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<uint8_t> dirty_layers((size_t)m.n_layer, 0);

        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const auto & tk = tasks[ti];
            if (tk.il < 0 || tk.il >= m.n_layer) continue;
            const RDNALayerWeights & lw = m.layers[tk.il];
            if (!lw.is_moe || !lw.d_exp_slot || tk.slot < 0 || tk.slot >= lw.n_gpu_experts || tk.e_hot < 0 || tk.e_hot >= m.n_expert) {
                continue;
            }
            int ri = (int)(ti % (size_t)moe_promo_ring_n);
            if (ti >= (size_t)moe_promo_ring_n) {
                HIP_CHECK(hipEventSynchronize(ev_moe_promo_ring[ri]));
            }
            size_t gb = lw.cpu_gate_exp_bytes, ub = lw.cpu_up_exp_bytes, db = lw.cpu_down_exp_bytes;
            size_t off_g = 0;
            size_t off_u = (gb + 255ULL) & ~255ULL;
            size_t off_d = off_u + ((ub + 255ULL) & ~255ULL);
            size_t tot_b = off_d + db;
            if (tot_b > moe_promo_slot_bytes) continue;

            uint8_t * h_buf = h_moe_promo_stage + (size_t)ri * moe_promo_slot_bytes;
            uint8_t * d_buf = d_moe_promo_raw   + (size_t)ri * moe_promo_slot_bytes;
            std::memcpy(h_buf + off_g, lw.cpu_gate_exps + (size_t)tk.e_hot * gb, gb);
            std::memcpy(h_buf + off_u, lw.cpu_up_exps   + (size_t)tk.e_hot * ub, ub);
            std::memcpy(h_buf + off_d, lw.cpu_down_exps + (size_t)tk.e_hot * db, db);

            // Single coalesced PCIe DMA burst for gate + up + down!
            HIP_CHECK(hipMemcpyAsync(d_buf, h_buf, tot_b, hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipEventRecord(ev_moe_promo_ring[ri], stream));

            auto launch_repack = [&](const RDNAMatrix & mat, const uint8_t * d_src) {
                int M_s = mat.M;
                int n256 = mat.K / 256;
                uint32_t * dst_slot = const_cast<uint32_t *>(mat.soa) + (size_t)tk.slot * mat.exp_stride_u32;
                dim3 block(32, 4), grid((M_s + 31) / 32, (n256 + 3) / 4);
                if (mat.type == RDNA_TYPE_Q4_K) {
                    repack_q4_k_to_soa_kernel<<<grid, block, 0, stream>>>((const uint32_t *)d_src, dst_slot, M_s, n256);
                } else {
                    repack_q6_k_to_soa_kernel<<<grid, block, 0, stream>>>(d_src, dst_slot, M_s, n256);
                }
            };
            launch_repack(lw.ffn_gate_exps, d_buf + off_g);
            launch_repack(lw.ffn_up_exps,   d_buf + off_u);
            launch_repack(lw.ffn_down_exps, d_buf + off_d);
            dirty_layers[tk.il] = 1;
        }

        // Upload updated 320-byte d_exp_slot tables for modified layers (100% static HIP Graph safe!)
        for (int il = 0; il < m.n_layer; ++il) {
            if (!dirty_layers[il]) continue;
            const int16_t * src_tab = cpu_moe->layer_slot_table(il);
            if (!src_tab || !m.layers[il].d_exp_slot) continue;
            int16_t * h_dst = h_moe_slot_stage + (size_t)il * (size_t)m.n_expert;
            std::memcpy(h_dst, src_tab, (size_t)m.n_expert * sizeof(int16_t));
            HIP_CHECK(hipMemcpyAsync(m.layers[il].d_exp_slot, h_dst, (size_t)m.n_expert * sizeof(int16_t),
                                     hipMemcpyHostToDevice, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        double ms = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() * 1000.0;
        cpu_moe->stat_promo_ms += ms;
        if (is_prefill) cpu_moe->stat_promos_pp  += (uint64_t)tasks.size();
        else            cpu_moe->stat_promos_dec += (uint64_t)tasks.size();
    }

    inline void flush_prefill_moe_promotions(const RDNAModel & m) {
        if (!cpu_moe || !cpu_moe->dynamic_cache_active() || !cpu_moe->has_pending_prefill_promos()) return;
        auto tasks = cpu_moe->plan_prefill_promotions();
        if (!tasks.empty()) apply_moe_promotions(m, tasks, true);
    }

    inline void flush_decode_moe_promotions(const RDNAModel & m, int max_promos = 4) {
        if (!cpu_moe || !cpu_moe->dynamic_cache_active() || !cpu_moe->has_pending_decode_promos()) return;
        auto tasks = cpu_moe->plan_decode_promotions(max_promos);
        if (!tasks.empty()) apply_moe_promotions(m, tasks, false);
    }

    void print_moe_cache_stats(const char * tag = "MOE_CACHE_STATS") const {
        if (!cpu_moe) return;
        uint64_t dh = cpu_moe->stat_dec_gpu_hits.load(std::memory_order_relaxed);
        uint64_t dm = cpu_moe->stat_dec_cpu_misses.load(std::memory_order_relaxed);
        uint64_t ph = cpu_moe->stat_pp_gpu_hits.load(std::memory_order_relaxed);
        uint64_t pm = cpu_moe->stat_pp_cpu_misses.load(std::memory_order_relaxed);
        double d_rate = (dh + dm > 0) ? (100.0 * (double)dh / (double)(dh + dm)) : 0.0;
        double p_rate = (ph + pm > 0) ? (100.0 * (double)ph / (double)(ph + pm)) : 0.0;
        printf("%s(mode=%s, dec_gpu_hits=%llu, dec_cpu_misses=%llu, dec_hit_rate=%.1f%%, "
               "pp_gpu_hits=%llu, pp_cpu_misses=%llu, pp_hit_rate=%.1f%%, promos_pp=%llu, promos_dec=%llu, promo_ms=%.2f)\n",
               tag, cpu_moe->dynamic_cache_active() ? "dynamic-2hit" : "static",
               (unsigned long long)dh, (unsigned long long)dm, d_rate,
               (unsigned long long)ph, (unsigned long long)pm, p_rate,
               (unsigned long long)cpu_moe->stat_promos_pp,
               (unsigned long long)cpu_moe->stat_promos_dec,
               cpu_moe->stat_promo_ms);
    }

    size_t kv_page_bytes() const {
        if (head_dim == 128)        return (size_t)n_head_kv * KV_PAGE_SIZE * (2 * sizeof(KVQ8HeadTok128));
        if (kv_mode == KV_Q8_0)     return (size_t)n_head_kv * KV_PAGE_SIZE * (2 * sizeof(KVQ8HeadTok));
        if (kv_mode == KV_RDNA2_K4) return (size_t)n_head_kv * KV_PAGE_SIZE * (sizeof(KVRDNA4HeadTok) + sizeof(KVRDNA2HeadTok));
        return (size_t)n_head_kv * KV_PAGE_SIZE * (2 * sizeof(KVRDNA2HeadTok));
    }

    void init(const RDNAModel & m, int init_pages, int max_p, KVMode kvm = KV_Q8_0,
              int moe_cpu_threads = 0, bool moe_dynamic_cache = true, int req_out_toks = 2048) {
        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&ev_compute_ready, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_ckpt_save_done, hipEventDisableTiming));
        ckpt_save_inflight = false;
        kv_mode = kvm;
        n_head_kv = m.n_head_kv;
        head_dim  = m.head_dim;
        max_pages = max_p;
        max_out_toks = std::max(2048, req_out_toks);
        for (int il = 0; il < m.n_layer; ++il) {
            if (m.layers[il].is_fa) n_fa_layers++; else n_gdn_layers++;
        }

        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        size_t sc_off = 0;
        auto sc_resv = [&](size_t bytes) -> size_t { size_t o = sc_off; sc_off += a256(bytes); return o; };
        size_t o_x          = sc_resv((size_t)m.n_embd * 4);
        size_t o_x_norm     = sc_resv((size_t)m.n_embd * 4);
        size_t o_rms        = sc_resv(4);
        size_t o_q8_e       = sc_resv((m.n_embd / 128) * sizeof(Q8Blk128));
        size_t o_q8_g       = sc_resv((std::max(m.gdn_d_inner, m.n_head * m.head_dim) / 128) * sizeof(Q8Blk128));
        size_t o_q8_f       = sc_resv((m.n_ff / 128) * sizeof(Q8Blk128));
        size_t o_gqkv       = sc_resv((size_t)m.gdn_conv_channels * 4);
        size_t o_ggate      = sc_resv((size_t)m.gdn_d_inner * 4);
        size_t o_gconv      = sc_resv((size_t)m.gdn_conv_channels * 4);
        size_t o_gbeta      = sc_resv((size_t)m.gdn_num_v_heads * 4);
        size_t o_gg         = sc_resv((size_t)m.gdn_num_v_heads * 4);
        size_t o_gsout      = sc_resv((size_t)m.gdn_d_inner * 4);
        size_t o_gnout      = sc_resv((size_t)m.gdn_d_inner * 4);
        size_t o_fq         = sc_resv((size_t)m.n_head * (m.is_minicpm5_moe ? m.head_dim : (2 * m.head_dim)) * 4);
        size_t o_fgate      = m.is_minicpm5_moe ? sc_resv((size_t)m.n_head * m.head_dim * 4) : 0;
        size_t o_fk         = sc_resv((size_t)m.n_head_kv * m.head_dim * 4);
        size_t o_fv         = sc_resv((size_t)m.n_head_kv * m.head_dim * 4);
        size_t o_fqrot      = sc_resv((size_t)m.n_head * m.head_dim * 4);
        size_t o_fout       = sc_resv((size_t)m.n_head * m.head_dim * 4);
        size_t o_fpm        = sc_resv((size_t)m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpl        = sc_resv((size_t)m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpo        = sc_resv((size_t)m.n_head * FA_SPLIT_KV * m.head_dim * 4);
        size_t o_ffg        = sc_resv((size_t)m.n_ff * 4);
        size_t o_ffu        = sc_resv((size_t)m.n_ff * 4);
        size_t o_ffm        = sc_resv((size_t)m.n_ff * 4);
        size_t o_rlog       = m.is_minicpm5_moe ? sc_resv((size_t)m.n_expert * 4) : 0;
        size_t o_midx       = m.is_minicpm5_moe ? sc_resv((size_t)m.n_expert_used * 4) : 0;
        size_t o_mw         = m.is_minicpm5_moe ? sc_resv((size_t)m.n_expert_used * 4) : 0;
        size_t o_q8m        = m.is_minicpm5_moe ? sc_resv((size_t)(m.n_expert_used + 1) * (m.n_ff_exp / 128) * sizeof(Q8Blk128)) : 0;
        int max_sk_m        = std::max({m.n_embd, m.n_ff, m.gdn_conv_channels, m.n_head * 2 * m.head_dim});
        size_t o_skpart     = sc_resv(std::max(4ULL * max_sk_m, 9ULL * m.n_embd) * 4);
        size_t o_logits     = sc_resv((size_t)m.n_vocab * 4);
        size_t o_pval       = sc_resv(256 * 4);
        size_t o_pidx       = sc_resv(256 * 4);
        size_t o_tok        = sc_resv(4);
        size_t o_pos        = sc_resv(4);
        size_t o_step       = sc_resv(4);
        size_t o_otoks      = sc_resv((size_t)max_out_toks * 4);
        size_t o_afocus     = sc_resv(sizeof(AttnFocusTable));
        std::vector<size_t> o_pt(n_fa_layers);
        for (int i = 0; i < n_fa_layers; ++i) o_pt[i] = sc_resv((size_t)max_pages * sizeof(uint8_t *));
        size_t o_cptr       = sc_resv((size_t)std::max(1, n_gdn_layers) * sizeof(float *));
        size_t o_sptr       = sc_resv((size_t)std::max(1, n_gdn_layers) * sizeof(float *));

        HIP_CHECK(hipMalloc(&d_decode_scratch_slab, sc_off));
        HIP_CHECK(hipMemset(d_decode_scratch_slab, 0, sc_off));
        auto sp = [&](size_t o) -> uint8_t * { return d_decode_scratch_slab + o; };
        d_x            = (float *)sp(o_x);
        d_x_norm       = (float *)sp(o_x_norm);
        d_rms_scale    = (float *)sp(o_rms);
        d_q8_embd      = (Q8Blk128 *)sp(o_q8_e);
        d_q8_gdn       = (Q8Blk128 *)sp(o_q8_g);
        d_q8_ff        = (Q8Blk128 *)sp(o_q8_f);
        d_gdn_qkv      = (float *)sp(o_gqkv);
        d_gdn_gate     = (float *)sp(o_ggate);
        d_gdn_qkv_conv = (float *)sp(o_gconv);
        d_gdn_beta     = (float *)sp(o_gbeta);
        d_gdn_g        = (float *)sp(o_gg);
        d_gdn_s_out    = (float *)sp(o_gsout);
        d_gdn_norm_out = (float *)sp(o_gnout);
        d_fa_q         = (float *)sp(o_fq);
        d_fa_gate      = m.is_minicpm5_moe ? (float *)sp(o_fgate) : nullptr;
        d_fa_k         = (float *)sp(o_fk);
        d_fa_v         = (float *)sp(o_fv);
        d_fa_q_rot     = (float *)sp(o_fqrot);
        d_fa_out       = (float *)sp(o_fout);
        d_fa_part_m    = (float *)sp(o_fpm);
        d_fa_part_l    = (float *)sp(o_fpl);
        d_fa_part_o    = (float *)sp(o_fpo);
        d_ffn_gate     = (float *)sp(o_ffg);
        d_ffn_up       = (float *)sp(o_ffu);
        d_ffn_mid      = (float *)sp(o_ffm);
        if (m.is_minicpm5_moe) {
            d_router_logits = (float    *)sp(o_rlog);
            d_moe_idx       = (int32_t  *)sp(o_midx);
            d_moe_w         = (float    *)sp(o_mw);
            d_q8_moe        = (Q8Blk128 *)sp(o_q8m);
        }
        d_splitk_part  = (float *)sp(o_skpart);
        d_logits       = (float *)sp(o_logits);
        d_part_val     = (float *)sp(o_pval);
        d_part_idx     = (int32_t *)sp(o_pidx);
        d_tok          = (int32_t *)sp(o_tok);
        d_pos          = (int32_t *)sp(o_pos);
        d_step         = (int32_t *)sp(o_step);
        d_out_toks     = (int32_t *)sp(o_otoks);
        d_attn_focus   = (AttnFocusTable *)sp(o_afocus);

        // WDDM-safe <=32 MiB GDN state slabs (e.g., 6 x 24.94 MiB on 27B instead of 1 x 149.6 MiB -> 0 shared spill!)
        size_t conv_b = a256((size_t)m.gdn_conv_channels * 3 * 4);
        size_t ssm_b  = a256((size_t)m.gdn_num_v_heads * 128 * 128 * 4);
        gdn_conv_bytes = conv_b;
        gdn_layer_stride = conv_b + ssm_b;
        gdn_state_slab_bytes = (size_t)n_gdn_layers * gdn_layer_stride;
        d_conv_states.resize(n_gdn_layers);
        d_ssm_states.resize(n_gdn_layers);
        d_conv_state_ptrs = (float **)sp(o_cptr);
        d_ssm_state_ptrs  = (float **)sp(o_sptr);
        if (n_gdn_layers > 0) {
            int layers_per_slab = std::max(1, (int)((32ULL * 1024 * 1024) / gdn_layer_stride));
            for (int i0 = 0; i0 < n_gdn_layers; i0 += layers_per_slab) {
                int take = std::min(layers_per_slab, n_gdn_layers - i0);
                size_t sb = (size_t)take * gdn_layer_stride;
                uint8_t * slab = nullptr;
                HIP_CHECK(hipMalloc(&slab, sb));
                gdn_state_slabs.push_back(slab);
                gdn_state_slab_sizes.push_back(sb);
                for (int k = 0; k < take; ++k) {
                    size_t off_k = (size_t)k * gdn_layer_stride;
                    d_conv_states[i0 + k] = (float *)(slab + off_k);
                    d_ssm_states[i0 + k]  = (float *)(slab + off_k + conv_b);
                }
            }
            HIP_CHECK(hipMemcpy(d_conv_state_ptrs, d_conv_states.data(), (size_t)n_gdn_layers * sizeof(float *), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ssm_state_ptrs,  d_ssm_states.data(),  (size_t)n_gdn_layers * sizeof(float *), hipMemcpyHostToDevice));
        }

        h_pages.resize(n_fa_layers);
        d_page_tables.resize(n_fa_layers);
        for (int i = 0; i < n_fa_layers; ++i) {
            d_page_tables[i] = (uint8_t **)sp(o_pt[i]);
        }
        ensure_pages(init_pages);
        reset(m);

        if (m.has_cpu_moe_experts()) {
            std::vector<MoECpuLayerRef> refs(m.n_layer);
            for (int il = 0; il < m.n_layer; ++il) {
                const auto & lw = m.layers[il];
                if (lw.is_moe && lw.n_cpu_experts > 0) {
                    refs[il].n_gpu_experts  = lw.n_gpu_experts;
                    refs[il].n_cpu_experts  = lw.n_cpu_experts;
                    refs[il].gate_type      = lw.cpu_gate_type;
                    refs[il].up_type        = lw.cpu_up_type;
                    refs[il].down_type      = lw.cpu_down_type;
                    refs[il].gate_row_bytes = lw.cpu_gate_row_bytes;
                    refs[il].up_row_bytes   = lw.cpu_up_row_bytes;
                    refs[il].down_row_bytes = lw.cpu_down_row_bytes;
                    refs[il].gate_exp_bytes = lw.cpu_gate_exp_bytes;
                    refs[il].up_exp_bytes   = lw.cpu_up_exp_bytes;
                    refs[il].down_exp_bytes = lw.cpu_down_exp_bytes;
                    refs[il].gate_base      = lw.cpu_gate_exps;
                    refs[il].up_base        = lw.cpu_up_exps;
                    refs[il].down_base      = lw.cpu_down_exps;
                }
            }
            cpu_moe = std::make_unique<MoECpuEngine>();
            if (!cpu_moe->init(refs, m.n_layer, m.n_embd, m.n_ff_exp, m.n_expert, m.n_expert_used,
                               moe_cpu_threads, moe_dynamic_cache)) {
                fprintf(stderr, "ERROR: Failed to initialize MoECpuEngine\n");
                exit(1);
            }
            if (cpu_moe->dynamic_cache_active()) {
                size_t max_slot_b = 0;
                for (int il = 0; il < m.n_layer; ++il) {
                    const auto & lw = m.layers[il];
                    if (lw.is_moe && lw.n_cpu_experts > 0 && lw.n_gpu_experts > 0) {
                        size_t sb = ((lw.cpu_gate_exp_bytes + 255ULL) & ~255ULL)
                                  + ((lw.cpu_up_exp_bytes   + 255ULL) & ~255ULL)
                                  + ((lw.cpu_down_exp_bytes + 255ULL) & ~255ULL);
                        max_slot_b = std::max(max_slot_b, sb);
                    }
                }
                if (max_slot_b > 0) {
                    moe_promo_slot_bytes = max_slot_b;
                    // Cap ring staging at <= 32 MiB so huge 80B MoE models stay lean while MiniCPM5 gets full 4-slot overlap!
                    int n_ring = (int)((32ULL * 1024 * 1024) / max_slot_b);
                    moe_promo_ring_n = std::max(1, std::min(MOE_PROMO_RING_MAX, n_ring));
                    size_t ring_bytes = (size_t)moe_promo_ring_n * moe_promo_slot_bytes;
                    HIP_CHECK(hipHostMalloc(&h_moe_promo_stage, ring_bytes, hipHostMallocDefault));
                    HIP_CHECK(hipMalloc(&d_moe_promo_raw, ring_bytes));
                    HIP_CHECK(hipHostMalloc(&h_moe_slot_stage, (size_t)m.n_layer * (size_t)m.n_expert * sizeof(int16_t),
                                            hipHostMallocDefault));
                    for (int r = 0; r < moe_promo_ring_n; ++r) {
                        HIP_CHECK(hipEventCreateWithFlags(&ev_moe_promo_ring[r], hipEventDisableTiming));
                    }
                }
            }
            printf("[RDNA-MOE-CPU] Hybrid Concurrent MoE ready: gpu_exp=%d cpu_exp=%d | cache=%s | isa=%s | threads=%d | host_moe=%.2f MiB (HIP Graph=ON)\n",
                   m.moe_gpu_experts, m.moe_cpu_experts,
                   cpu_moe->dynamic_cache_active() ? "dynamic-2hit" : "static",
                   cpu_isa_name(cpu_moe->isa), cpu_moe->n_threads,
                   m.total_host_moe_weights / (1024.0 * 1024.0));
        }
    }

    void ensure_pages(int needed) {
        if (needed < 0 || needed > max_pages) {
            fprintf(stderr, "ERROR [RDNA-KV]: ensure_pages(%d) out of bounds (max_pages=%d, max_toks=%d)\n",
                    needed, max_pages, max_pages * KV_PAGE_SIZE);
            exit(1);
        }
        if (needed <= allocated_pages) return;
        size_t pg_bytes = kv_page_bytes();
        int add_p = needed - allocated_pages;
        // Allocate ONE contiguous GPU slab PER FA layer -> zero TLB fragmentation AND never hits WDDM >2GiB single-alloc spill!
        for (int i = 0; i < n_fa_layers; ++i) {
            uint8_t * slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, (size_t)add_p * pg_bytes));
            kv_slabs.push_back(slab);
            for (int p = 0; p < add_p; ++p) {
                h_pages[i].push_back(slab + (size_t)p * pg_bytes);
            }
            HIP_CHECK(hipMemcpy(d_page_tables[i], h_pages[i].data(), needed * sizeof(uint8_t *), hipMemcpyHostToDevice));
        }
        allocated_pages = needed;
    }

    void reset(const RDNAModel & m) {
        (void)m;
        for (size_t i = 0; i < gdn_state_slabs.size(); ++i)
            HIP_CHECK(hipMemsetAsync(gdn_state_slabs[i], 0, gdn_state_slab_sizes[i], stream));
        HIP_CHECK(hipMemsetAsync(d_pos, 0, 4, stream));
        HIP_CHECK(hipMemsetAsync(d_step, 0, 4, stream));
        if (d_attn_focus) {
            h_attn_focus = AttnFocusTable{};
            HIP_CHECK(hipMemsetAsync(d_attn_focus, 0, sizeof(AttnFocusTable), stream));
        }
    }

    void set_attn_focus(const AttnFocusTable & tbl) {
        h_attn_focus = tbl;
        if (!d_attn_focus) return;
        HIP_CHECK(hipMemcpyAsync(d_attn_focus, &h_attn_focus, sizeof(AttnFocusTable), hipMemcpyHostToDevice, stream));
    }

    // Reusable Pinned Staging Buffer for Coalesced CoW KV & GDN Checkpoint DMA (+0.00 MiB GPU VRAM!)
    mutable uint8_t * h_cow_pin = nullptr;
    mutable size_t    h_cow_pin_cap = 0;

    uint8_t * ensure_cow_pin(size_t need_bytes) const {
        size_t want = std::max<size_t>(4ULL * 1024 * 1024, need_bytes);
        if (want > h_cow_pin_cap) {
            if (h_cow_pin) { (void)hipHostFree(h_cow_pin); h_cow_pin = nullptr; h_cow_pin_cap = 0; }
            size_t alloc_sz = (want + (1024ULL * 1024 - 1)) & ~(1024ULL * 1024 - 1);
            HIP_CHECK(hipHostMalloc(&h_cow_pin, alloc_sz, hipHostMallocDefault));
            h_cow_pin_cap = alloc_sz;
        }
        return h_cow_pin;
    }

    void snapshot_gdn_to_host(std::vector<uint8_t> & h_buf) const {
        h_buf.resize(gdn_state_slab_bytes);
        if (gdn_state_slab_bytes == 0) return;
        constexpr size_t PIN_CAP = 16ULL * 1024 * 1024;
        uint8_t * pin = ensure_cow_pin(std::min(gdn_state_slab_bytes, PIN_CAP));
        size_t off = 0;
        for (size_t i = 0; i < gdn_state_slabs.size(); ++i) {
            size_t rem = gdn_state_slab_sizes[i];
            const uint8_t * src = gdn_state_slabs[i];
            while (rem > 0) {
                size_t take = std::min(rem, h_cow_pin_cap);
                HIP_CHECK(hipMemcpyAsync(pin, src, take, hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                std::memcpy(h_buf.data() + off, pin, take);
                src += take; off += take; rem -= take;
            }
        }
    }

    void restore_gdn_from_host(const std::vector<uint8_t> & h_buf) {
        if (gdn_state_slab_bytes == 0 || h_buf.size() < gdn_state_slab_bytes) return;
        constexpr size_t PIN_CAP = 16ULL * 1024 * 1024;
        uint8_t * pin = ensure_cow_pin(std::min(gdn_state_slab_bytes, PIN_CAP));
        size_t off = 0;
        for (size_t i = 0; i < gdn_state_slabs.size(); ++i) {
            size_t rem = gdn_state_slab_sizes[i];
            uint8_t * dst = gdn_state_slabs[i];
            while (rem > 0) {
                size_t take = std::min(rem, h_cow_pin_cap);
                std::memcpy(pin, h_buf.data() + off, take);
                HIP_CHECK(hipMemcpyAsync(dst, pin, take, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                dst += take; off += take; rem -= take;
            }
        }
    }

    void snapshot_fa_kv_to_host(int n_pages, std::vector<uint8_t> & h_buf) const {
        int np = std::max(0, std::min(n_pages, allocated_pages));
        size_t pg_b = kv_page_bytes();
        h_buf.resize((size_t)n_fa_layers * np * pg_b);
        if (np == 0) return;
        size_t off = 0;
        for (int i = 0; i < n_fa_layers; ++i) {
            int p = 0;
            while (p < np) {
                uint8_t * base = h_pages[i][p];
                int run = 1;
                while (p + run < np && h_pages[i][p + run] == base + (size_t)run * pg_b) run++;
                size_t nb = (size_t)run * pg_b;
                HIP_CHECK(hipMemcpy(h_buf.data() + off, base, nb, hipMemcpyDeviceToHost));
                off += nb;
                p += run;
            }
        }
    }

    void restore_fa_kv_from_host(int n_pages, const std::vector<uint8_t> & h_buf) {
        int np = std::max(0, n_pages);
        if (np == 0) return;
        ensure_pages(np);
        size_t pg_b = kv_page_bytes();
        size_t need = (size_t)n_fa_layers * np * pg_b;
        if (h_buf.size() < need) return;
        size_t off = 0;
        for (int i = 0; i < n_fa_layers; ++i) {
            int p = 0;
            while (p < np) {
                uint8_t * base = h_pages[i][p];
                int run = 1;
                while (p + run < np && h_pages[i][p + run] == base + (size_t)run * pg_b) run++;
                size_t nb = (size_t)run * pg_b;
                HIP_CHECK(hipMemcpyAsync(base, h_buf.data() + off, nb, hipMemcpyHostToDevice, stream));
                off += nb;
                p += run;
            }
        }
    }

    // B12: Single-page async snapshot/restore for per-page CoW checkpoints (caller syncs stream once)
    void snapshot_fa_kv_page_to_host(int page_idx, std::vector<uint8_t> & h_buf) const {
        if (page_idx < 0 || page_idx >= allocated_pages) { h_buf.clear(); return; }
        size_t pg_b = kv_page_bytes();
        h_buf.resize((size_t)n_fa_layers * pg_b);
        for (int i = 0; i < n_fa_layers; ++i) {
            HIP_CHECK(hipMemcpyAsync(h_buf.data() + (size_t)i * pg_b, h_pages[i][page_idx], pg_b, hipMemcpyDeviceToHost, stream));
        }
    }

    void restore_fa_kv_page_from_host(int page_idx, const std::vector<uint8_t> & h_buf) {
        if (page_idx < 0) return;
        ensure_pages(page_idx + 1);
        size_t pg_b = kv_page_bytes();
        if (h_buf.size() < (size_t)n_fa_layers * pg_b) return;
        for (int i = 0; i < n_fa_layers; ++i) {
            HIP_CHECK(hipMemcpyAsync(h_pages[i][page_idx], h_buf.data() + (size_t)i * pg_b, pg_b, hipMemcpyHostToDevice, stream));
        }
    }

    // Coalesced Pinned-Staging Batch CoW FA KV Save/Restore:
    // Replaces N_pages * N_layers tiny unpinned hipMemcpyAsync calls (~5,000 WDDM stalls = 480ms)
    // with 1 pinned slab-coalesced DMA per FA layer (~28 DMA bursts = ~4ms, >100x faster, +0 MiB VRAM!).
    void snapshot_fa_kv_runs_to_host(int p0, int run, const std::vector<std::vector<uint8_t> *> & dsts) const {
        if (n_fa_layers <= 0 || run <= 0 || p0 < 0 || p0 + run > allocated_pages || (int)dsts.size() < run) {
            for (auto * v : dsts) if (v) v->clear();
            return;
        }
        size_t pg_b = kv_page_bytes();
        size_t page_all_b = (size_t)n_fa_layers * pg_b;
        size_t max_stage = std::max<size_t>(16ULL * 1024 * 1024, page_all_b);
        int chunk_p = std::max(1, std::min(run, (int)(max_stage / page_all_b)));
        uint8_t * pin = ensure_cow_pin((size_t)chunk_p * page_all_b);

        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            for (int i = 0; i < n_fa_layers; ++i) {
                uint8_t * pin_layer = pin + (size_t)i * (size_t)take * pg_b;
                int k = 0;
                while (k < take) {
                    uint8_t * gpu_base = h_pages[i][p0 + off_p + k];
                    int sub = 1;
                    while (k + sub < take && h_pages[i][p0 + off_p + k + sub] == gpu_base + (size_t)sub * pg_b) sub++;
                    HIP_CHECK(hipMemcpyAsync(pin_layer + (size_t)k * pg_b, gpu_base, (size_t)sub * pg_b,
                                             hipMemcpyDeviceToHost, stream));
                    k += sub;
                }
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int k = 0; k < take; ++k) {
                auto & v = *dsts[(size_t)(off_p + k)];
                v.resize(page_all_b);
                uint8_t * dst_p = v.data();
                for (int i = 0; i < n_fa_layers; ++i) {
                    std::memcpy(dst_p + (size_t)i * pg_b,
                                pin + ((size_t)i * (size_t)take + (size_t)k) * pg_b, pg_b);
                }
            }
        }
    }

    void restore_fa_kv_runs_from_host(int p0, int run, const std::vector<const std::vector<uint8_t> *> & srcs) {
        if (n_fa_layers <= 0 || run <= 0 || p0 < 0 || (int)srcs.size() < run) return;
        ensure_pages(p0 + run);
        if (p0 + run > allocated_pages) return;
        size_t pg_b = kv_page_bytes();
        size_t page_all_b = (size_t)n_fa_layers * pg_b;
        size_t max_stage = std::max<size_t>(16ULL * 1024 * 1024, page_all_b);
        int chunk_p = std::max(1, std::min(run, (int)(max_stage / page_all_b)));
        uint8_t * pin = ensure_cow_pin((size_t)chunk_p * page_all_b);

        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            for (int k = 0; k < take; ++k) {
                const auto * vp = srcs[(size_t)(off_p + k)];
                if (!vp || vp->size() < page_all_b) return;
                const uint8_t * src_p = vp->data();
                for (int i = 0; i < n_fa_layers; ++i) {
                    std::memcpy(pin + ((size_t)i * (size_t)take + (size_t)k) * pg_b,
                                src_p + (size_t)i * pg_b, pg_b);
                }
            }
            for (int i = 0; i < n_fa_layers; ++i) {
                const uint8_t * pin_layer = pin + (size_t)i * (size_t)take * pg_b;
                int k = 0;
                while (k < take) {
                    uint8_t * gpu_base = h_pages[i][p0 + off_p + k];
                    int sub = 1;
                    while (k + sub < take && h_pages[i][p0 + off_p + k + sub] == gpu_base + (size_t)sub * pg_b) sub++;
                    HIP_CHECK(hipMemcpyAsync(gpu_base, pin_layer + (size_t)k * pg_b, (size_t)sub * pg_b,
                                             hipMemcpyHostToDevice, stream));
                    k += sub;
                }
            }
            HIP_CHECK(hipStreamSynchronize(stream));
        }
    }

    // Opt #5: Zero-memcpy direct DMA for GDN & FA KV using CowHostPagePool pinned host blocks on dma_stream!
    size_t fa_kv_page_all_bytes() const {
        return (size_t)n_fa_layers * kv_page_bytes();
    }

    void snapshot_gdn_to_host_async(uint8_t * dst_host, hipStream_t dma_s) const {
        if (gdn_state_slab_bytes == 0 || !dst_host) return;
        size_t off = 0;
        for (size_t i = 0; i < gdn_state_slabs.size(); ++i) {
            size_t nb = gdn_state_slab_sizes[i];
            HIP_CHECK(hipMemcpyAsync(dst_host + off, gdn_state_slabs[i], nb, hipMemcpyDeviceToHost, dma_s));
            off += nb;
        }
    }

    void restore_gdn_from_host_async(const uint8_t * src_host, hipStream_t s) {
        if (gdn_state_slab_bytes == 0 || !src_host) return;
        size_t off = 0;
        for (size_t i = 0; i < gdn_state_slabs.size(); ++i) {
            size_t nb = gdn_state_slab_sizes[i];
            HIP_CHECK(hipMemcpyAsync(gdn_state_slabs[i], src_host + off, nb, hipMemcpyHostToDevice, s));
            off += nb;
        }
    }

    void snapshot_fa_kv_pooled_async(int p0, int run, uint8_t * const * dst_ptrs, hipStream_t dma_s) const {
        if (n_fa_layers <= 0 || run <= 0 || p0 < 0 || p0 + run > allocated_pages || !dst_ptrs) return;
        size_t pg_b = kv_page_bytes();
        for (int k = 0; k < run; ++k) {
            uint8_t * dst_p = dst_ptrs[k];
            if (!dst_p) continue;
            for (int i = 0; i < n_fa_layers; ++i) {
                HIP_CHECK(hipMemcpyAsync(dst_p + (size_t)i * pg_b, h_pages[i][p0 + k], pg_b,
                                         hipMemcpyDeviceToHost, dma_s));
            }
        }
    }

    void restore_fa_kv_pooled_async(int p0, int run, const uint8_t * const * src_ptrs, hipStream_t s) {
        if (n_fa_layers <= 0 || run <= 0 || p0 < 0 || !src_ptrs) return;
        ensure_pages(p0 + run);
        if (p0 + run > allocated_pages) return;
        size_t pg_b = kv_page_bytes();
        for (int k = 0; k < run; ++k) {
            const uint8_t * src_p = src_ptrs[k];
            if (!src_p) continue;
            for (int i = 0; i < n_fa_layers; ++i) {
                HIP_CHECK(hipMemcpyAsync(h_pages[i][p0 + k], src_p + (size_t)i * pg_b, pg_b,
                                         hipMemcpyHostToDevice, s));
            }
        }
    }

    ~InferenceState() {
        sync_ckpt_save();
        if (cpu_moe) { cpu_moe->shutdown(); cpu_moe.reset(); }
        if (h_cow_pin) { (void)hipHostFree(h_cow_pin); h_cow_pin = nullptr; h_cow_pin_cap = 0; }
        for (int r = 0; r < MOE_PROMO_RING_MAX; ++r) {
            if (ev_moe_promo_ring[r]) { (void)hipEventDestroy(ev_moe_promo_ring[r]); ev_moe_promo_ring[r] = nullptr; }
        }
        if (h_moe_promo_stage) { (void)hipHostFree(h_moe_promo_stage); h_moe_promo_stage = nullptr; }
        if (d_moe_promo_raw)   { (void)hipFree(d_moe_promo_raw);       d_moe_promo_raw   = nullptr; }
        if (h_moe_slot_stage)  { (void)hipHostFree(h_moe_slot_stage);  h_moe_slot_stage  = nullptr; }
        if (graph_nologit_exec) (void)hipGraphExecDestroy(graph_nologit_exec);
        if (graph_nologit)      (void)hipGraphDestroy(graph_nologit);
        if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
        if (graph) (void)hipGraphDestroy(graph);
        if (ev_ckpt_save_done) (void)hipEventDestroy(ev_ckpt_save_done);
        if (ev_compute_ready)  (void)hipEventDestroy(ev_compute_ready);
        if (dma_stream) (void)hipStreamDestroy(dma_stream);
        if (stream) (void)hipStreamDestroy(stream);
        for (auto p : kv_slabs) if (p) (void)hipFree(p);
        for (auto p : gdn_state_slabs) if (p) (void)hipFree(p);
        if (d_decode_scratch_slab) (void)hipFree(d_decode_scratch_slab);
    }
};

#include "rdna_dflash.cuh"

struct StageProfile {
    float embed_us = 0, norm_fwht_us = 0, qkv_us = 0, gdn_us = 0, fa_us = 0;
    float out_proj_us = 0, ffn_gu_us = 0, ffn_down_us = 0, lm_head_us = 0, argmax_us = 0;
};

static void dispatch_minicpm5_forward_pass(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch,
        bool record_tok, bool do_argmax, StageProfile * prof, bool compute_logits = true) {
    st.wake_cpu_moe();
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    struct Ev { hipEvent_t e0, e1; float * acc; };
    std::vector<Ev> evs;
    auto tic = [&]() { if (!prof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.push_back({e, nullptr, nullptr}); };
    auto toc = [&](float * a) { if (!prof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.back().e1 = e; evs.back().acc = a; };

    tic();
    dispatch_mcpm_embed(m, st.d_tok, 1, st.d_x, s);
    toc(prof ? &prof->embed_us : nullptr);

    int n256_embd = m.n_embd / 256;
    int gqa = m.n_head / m.n_head_kv;
    int gt128 = (gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
    int norm_blk = (m.n_embd >= 2048) ? 512 : 256;
    bool q8_embd_ready = false;

    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];

        // 1. Pre-Attn RMSNorm -> Q8Blk128 (skipped when fused into previous MoE Down!)
        if (!q8_embd_ready) {
            tic();
            mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 1), norm_blk, 0, s>>>(
                st.d_x, lw.attn_norm, nullptr, st.d_q8_embd, m.n_embd, m.rms_eps);
            toc(prof ? &prof->norm_fwht_us : nullptr);
        }
        q8_embd_ready = false;

        // 2. Q, Gate, K, V projections (fused 4-in-1 for BOTH Q4_K and Q6_K attn_v!)
        tic();
        if (lw.attn_q.type == RDNA_TYPE_Q4_K && lw.attn_gate.type == RDNA_TYPE_Q4_K &&
            lw.attn_k.type == RDNA_TYPE_Q4_K && (lw.attn_v.type == RDNA_TYPE_Q4_K || lw.attn_v.type == RDNA_TYPE_Q6_K)) {
            int t0 = lw.attn_q.M / 32, t1 = lw.attn_gate.M / 32, t2 = lw.attn_k.M / 32, t3 = lw.attn_v.M / 32;
            if (lw.attn_v.type == RDNA_TYPE_Q4_K) {
                mcpm_qkv_gate_q4k_kernel<2, RDNA_TYPE_Q4_K><<<t0 + t1 + t2 + t3, dim3(32, 2), 0, s>>>(
                    lw.attn_q.soa, lw.attn_gate.soa, lw.attn_k.soa, lw.attn_v.soa,
                    st.d_fa_q, st.d_fa_gate, st.d_fa_k, st.d_fa_v, t0, t1, t2, st.d_q8_embd, n256_embd);
            } else {
                mcpm_qkv_gate_q4k_kernel<2, RDNA_TYPE_Q6_K><<<t0 + t1 + t2 + t3, dim3(32, 2), 0, s>>>(
                    lw.attn_q.soa, lw.attn_gate.soa, lw.attn_k.soa, lw.attn_v.soa,
                    st.d_fa_q, st.d_fa_gate, st.d_fa_k, st.d_fa_v, t0, t1, t2, st.d_q8_embd, n256_embd);
            }
        } else {
            dispatch_rdna_gemv<GEMV_STORE>(lw.attn_q,    st.d_q8_embd, m, st.d_fa_q,    st.d_splitk_part, cu, s);
            dispatch_rdna_gemv<GEMV_STORE>(lw.attn_gate, st.d_q8_embd, m, st.d_fa_gate, st.d_splitk_part, cu, s);
            dispatch_rdna_gemv<GEMV_STORE>(lw.attn_k,    st.d_q8_embd, m, st.d_fa_k,    st.d_splitk_part, cu, s);
            dispatch_rdna_gemv<GEMV_STORE>(lw.attn_v,    st.d_q8_embd, m, st.d_fa_v,    st.d_splitk_part, cu, s);
        }
        toc(prof ? &prof->qkv_us : nullptr);

        // 3. Full 128-dim NEOX RoPE + KVQ8HeadTok128 Store + Multi-Warp Split-KV FlashDecoding -> Direct Q8Blk128
        tic();
        fa_rope128_kvstore_q8_kernel<true><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
            st.d_fa_q, st.d_fa_k, st.d_fa_v, st.d_pos, 0, st.d_fa_q_rot,
            (KVQ8HeadTok128 * const *)st.d_page_tables[il], m.n_head, m.n_head_kv, m.rope_freq_base);
        auto launch_fa128 = [&]<int G>() {
            fa_decode_splitkv_q8_128_multi_kernel<1, G, 2><<<dim3(m.n_head / G, FA_SPLIT_KV), dim3(32, 2), 0, s>>>(
                st.d_fa_q_rot, (KVQ8HeadTok128 * const *)st.d_page_tables[il], st.d_pos,
                st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv,
                st.d_attn_focus, il);
        };
        if      (gt128 == 4) launch_fa128.template operator()<4>();
        else if (gt128 == 2) launch_fa128.template operator()<2>();
        else                 launch_fa128.template operator()<1>();
        fa_splitkv_reduce_128_gate_q8_multi_kernel<1><<<dim3(m.n_head, 1), dim3(32, 4), 0, s>>>(
            st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, st.d_fa_gate, st.d_pos, st.d_q8_gdn, m.n_head);
        toc(prof ? &prof->fa_us : nullptr);

        // 4. Attention Output Projection (SPLIT_K=4 eliminates 64-CTA tail wave) + Fused Residual Add + Post-Attn RMSNorm!
        bool post_norm_done = false;
        tic();
        if ((lw.attn_output.type == RDNA_TYPE_Q4_K || lw.attn_output.type == RDNA_TYPE_Q6_K) &&
            (lw.attn_output.K / 256) >= 8) {
            int n_tiles_o = lw.attn_output.M / 32;
            int n256_o    = lw.attn_output.K / 256;
            if (lw.attn_output.type == RDNA_TYPE_Q4_K) {
                kquant_gemv_kw_kernel<RDNA_TYPE_Q4_K, 2, GEMV_ADD_RESIDUAL, 4><<<dim3(n_tiles_o, 4), dim3(32, 2), 0, s>>>(
                    lw.attn_output.soa, st.d_q8_gdn, st.d_splitk_part, n256_o);
            } else {
                kquant_gemv_kw_kernel<RDNA_TYPE_Q6_K, 2, GEMV_ADD_RESIDUAL, 4><<<dim3(n_tiles_o, 4), dim3(32, 2), 0, s>>>(
                    lw.attn_output.soa, st.d_q8_gdn, st.d_splitk_part, n256_o);
            }
            if (lw.is_moe) {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<4, true><<<dim3(1, 1), norm_blk, 0, s>>>(
                    st.d_splitk_part, 4ULL * (size_t)m.n_embd, st.d_x,
                    lw.post_attn_norm, st.d_x_norm, st.d_q8_embd, m.n_embd, m.rms_eps);
            } else {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<4, false><<<dim3(1, 1), norm_blk, 0, s>>>(
                    st.d_splitk_part, 4ULL * (size_t)m.n_embd, st.d_x,
                    lw.post_attn_norm, nullptr, st.d_q8_embd, m.n_embd, m.rms_eps);
            }
            post_norm_done = true;
        } else {
            dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(lw.attn_output, st.d_q8_gdn, m, st.d_x, st.d_splitk_part, cu, s);
        }
        toc(prof ? &prof->out_proj_us : nullptr);

        // 5. Dense SwiGLU (Layer 0) or Sparse MoE (Layers 1..27)
        if (!lw.is_moe) {
            if (!post_norm_done) {
                tic();
                mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 1), norm_blk, 0, s>>>(
                    st.d_x, lw.post_attn_norm, nullptr, st.d_q8_embd, m.n_embd, m.rms_eps);
                toc(prof ? &prof->norm_fwht_us : nullptr);
            }

            tic();
            if (lw.ffn_gate.type == RDNA_TYPE_Q4_K && lw.ffn_up.type == RDNA_TYPE_Q4_K) {
                mcpm_dense_swiglu_q8_kernel<RDNA_TYPE_Q4_K, 4><<<dim3(m.n_ff / 32, 1), dim3(32, 4), 0, s>>>(
                    lw.ffn_gate.soa, lw.ffn_up.soa, st.d_q8_embd, st.d_q8_ff, m.n_ff, n256_embd);
            } else if (lw.ffn_gate.type == RDNA_TYPE_Q6_K && lw.ffn_up.type == RDNA_TYPE_Q6_K) {
                mcpm_dense_swiglu_q8_kernel<RDNA_TYPE_Q6_K, 4><<<dim3(m.n_ff / 32, 1), dim3(32, 4), 0, s>>>(
                    lw.ffn_gate.soa, lw.ffn_up.soa, st.d_q8_embd, st.d_q8_ff, m.n_ff, n256_embd);
            } else {
                dispatch_rdna_gemv<GEMV_STORE>(lw.ffn_gate, st.d_q8_embd, m, st.d_ffn_gate, st.d_splitk_part, cu, s);
                dispatch_rdna_gemv<GEMV_STORE>(lw.ffn_up,   st.d_q8_embd, m, st.d_ffn_up,   st.d_splitk_part, cu, s);
                swiglu_mul_kernel<<<(m.n_ff + 255) / 256, 256, 0, s>>>(st.d_ffn_gate, st.d_ffn_up, st.d_ffn_mid, m.n_ff);
                unrotated_to_q8_kernel<false><<<dim3(m.n_ff / 128, 1), 128, 0, s>>>(st.d_ffn_mid, nullptr, nullptr, st.d_q8_ff, m.n_ff);
            }
            toc(prof ? &prof->ffn_gu_us : nullptr);

            tic();
            dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(lw.ffn_down, st.d_q8_ff, m, st.d_x, st.d_splitk_part, cu, s);
            toc(prof ? &prof->ffn_down_us : nullptr);
        } else {
            if (!post_norm_done) {
                tic();
                mcpm_rmsnorm_q8_fused_kernel<true><<<dim3(1, 1), norm_blk, 0, s>>>(
                    st.d_x, lw.post_attn_norm, st.d_x_norm, st.d_q8_embd, m.n_embd, m.rms_eps);
                toc(prof ? &prof->norm_fwht_us : nullptr);
            }

            tic();
            mcpm_moe_router_gemv_kernel<<<dim3(m.n_expert, 1), dim3(32, 4), 0, s>>>(
                st.d_x_norm, lw.ffn_gate_inp, st.d_router_logits, m.n_embd, m.n_expert);
            mcpm_moe_topk_select_kernel<<<1, 32, 0, s>>>(
                st.d_router_logits, lw.exp_probs_b, st.d_moe_idx, st.d_moe_w,
                m.n_expert, m.n_expert_used, m.expert_weights_norm, m.expert_weights_scale);
            MoECpuMailbox * d_mb = (lw.n_cpu_experts > 0 && st.cpu_moe) ? st.cpu_moe->d_mb : nullptr;
            if (d_mb != nullptr) {
                mcpm_moe_signal_cpu_kernel<<<1, 256, 0, s>>>(
                    d_mb, st.d_moe_idx, st.d_moe_w, st.d_q8_embd, il, 1, m.n_expert_used, m.n_embd);
            }
            toc(prof ? &prof->gdn_us : nullptr);

            tic();
            dispatch_mcpm_moe_gu_q8(lw, m, st.d_moe_idx, st.d_q8_embd, st.d_q8_moe, 1, s);
            toc(prof ? &prof->ffn_gu_us : nullptr);

            tic();
            const float * next_nw = (il + 1 < m.n_layer) ? m.layers[il + 1].attn_norm : m.output_norm;
            dispatch_mcpm_moe_down_q8(lw, m, st.d_moe_idx, st.d_moe_w, st.d_q8_moe, st.d_splitk_part, st.d_x, 1, s,
                                      next_nw, st.d_q8_embd, d_mb);
            q8_embd_ready = true;
            toc(prof ? &prof->ffn_down_us : nullptr);
        }
    }

    // Output norm (already fused into Layer 27 MoE Down!) + LM head
    if (compute_logits) {
        if (!q8_embd_ready) {
            tic();
            mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 1), norm_blk, 0, s>>>(
                st.d_x, m.output_norm, nullptr, st.d_q8_embd, m.n_embd, m.rms_eps);
            toc(prof ? &prof->norm_fwht_us : nullptr);
        }

        tic();
        dispatch_rdna_gemv<GEMV_STORE>(m.output_head, st.d_q8_embd, m, st.d_logits, nullptr, cu, s);
        toc(prof ? &prof->lm_head_us : nullptr);

        if (do_argmax) {
            tic();
            argmax_stage1_kernel<<<256, 256, 0, s>>>(st.d_logits, m.n_vocab, st.d_part_val, st.d_part_idx);
            argmax_stage2_kernel<<<1, 256, 0, s>>>(st.d_part_val, st.d_part_idx, 256, st.d_tok, st.d_pos,
                                                   record_tok ? st.d_out_toks : nullptr, record_tok ? st.d_step : nullptr,
                                                   record_tok ? st.max_out_toks : 0);
            toc(prof ? &prof->argmax_us : nullptr);
        }
    }

    if (prof) {
        HIP_CHECK(hipStreamSynchronize(s));
        for (const auto & r : evs) {
            float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, r.e0, r.e1));
            if (r.acc) *(r.acc) += ms * 1000.0f;
            (void)hipEventDestroy(r.e0); (void)hipEventDestroy(r.e1);
        }
    }
}

// Opt #1: Unified Stage-1 Split-KV FlashDecoding Dispatcher (K=1/2/3):
//   - On RDNA 4 (arch.has_hw_fp8) with even GQA (2/4/6 -> 0.8B/4B/9B/27B): dispatches
//     fa_decode_splitkv_wmma_rdna4_multi_kernel (INT8 QK + FP16 PV WMMA, 0-ULP K1==K2==K3!).
//   - On RDNA 1/2/3/3.5 or GQA==1: dispatches portable dp4a fa_decode_splitkv_{q8,rdna}_multi_kernel.
template <int K_TOK, int KV_KIND>
static inline void dispatch_fa_splitkv_stage1(
        const float * d_q_rot, uint8_t ** d_page_table, const int32_t * d_pos0,
        float * d_part_m, float * d_part_l, float * d_part_o,
        int n_head, int n_kv, const AttnFocusTable * d_focus, int fa_idx,
        const RDNAArchInfo & arch, hipStream_t s) {
    int gqa = n_head / n_kv;
    if (arch.has_hw_fp8 && ((gqa % 2) == 0)) {
        if ((gqa % 6) == 0) {
            if constexpr (K_TOK <= 2) {
                fa_decode_splitkv_wmma_rdna4_multi_kernel<KV_KIND, K_TOK, 6, 1><<<dim3(n_head / 6, FA_SPLIT_KV), 32, 0, s>>>(
                    d_q_rot, d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
            } else {
                fa_decode_splitkv_wmma_rdna4_multi_kernel<KV_KIND, K_TOK, 3, 2><<<dim3(n_head / 6, FA_SPLIT_KV), 64, 0, s>>>(
                    d_q_rot, d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
            }
        } else if ((gqa % 4) == 0) {
            fa_decode_splitkv_wmma_rdna4_multi_kernel<KV_KIND, K_TOK, 4, 1><<<dim3(n_head / 4, FA_SPLIT_KV), 32, 0, s>>>(
                d_q_rot, d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
        } else {
            fa_decode_splitkv_wmma_rdna4_multi_kernel<KV_KIND, K_TOK, 2, 1><<<dim3(n_head / 2, FA_SPLIT_KV), 32, 0, s>>>(
                d_q_rot, d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
        }
        return;
    }
    int gt = choose_gqa_tile(gqa, arch.max_kv_gqa_tile);
    auto launch_dp4a = [&]<int G>() {
        if constexpr (KV_KIND == 0) {
            fa_decode_splitkv_q8_multi_kernel<K_TOK, G><<<dim3(n_head / G, FA_SPLIT_KV), dim3(32, K_TOK), 0, s>>>(
                d_q_rot, (KVQ8HeadTok * const *)d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
        } else {
            fa_decode_splitkv_rdna_multi_kernel<(KV_KIND == 2), K_TOK, G><<<dim3(n_head / G, FA_SPLIT_KV), dim3(32, K_TOK), 0, s>>>(
                d_q_rot, d_page_table, d_pos0, d_part_m, d_part_l, d_part_o, n_head, n_kv, d_focus, fa_idx);
        }
    };
    if      (gt == 6) launch_dp4a.template operator()<6>();
    else if (gt == 4) launch_dp4a.template operator()<4>();
    else if (gt == 3) launch_dp4a.template operator()<3>();
    else if (gt == 2) launch_dp4a.template operator()<2>();
    else              launch_dp4a.template operator()<1>();
}

static void dispatch_forward_pass(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch,
        bool record_tok, bool do_argmax, StageProfile * prof,
        const DFlashK1Capture * k1_cap = nullptr, bool compute_logits = true) {
    if (m.is_minicpm5_moe) {
        dispatch_minicpm5_forward_pass(m, st, arch, record_tok, do_argmax, prof, compute_logits);
        return;
    }
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    struct Ev { hipEvent_t e0, e1; float * acc; };
    std::vector<Ev> evs;
    auto tic = [&]() { if (!prof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.push_back({e, nullptr, nullptr}); };
    auto toc = [&](float * a) { if (!prof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.back().e1 = e; evs.back().acc = a; };

    // 1. Token Embedding Lookup (RDNA format -> Inv FWHT-512/1024 * signs)
    tic();
    dispatch_embed_inv_fwht(m, st.d_tok, 1, st.d_x, s, false);
    toc(prof ? &prof->embed_us : nullptr);

    int gdn_idx = 0, fa_idx = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];
        if (!lw.is_fa) {
            tic();
            dispatch_rmsnorm_fwht_q8<true>(m, st.d_x, lw.attn_norm, m.signs_embd, st.d_x_norm, st.d_rms_scale, st.d_q8_embd, 1, s);
            toc(prof ? &prof->norm_fwht_us : nullptr);

            tic();
            if (lw.attn_qkv.type == RDNA_TYPE_PTQ1_0 && lw.attn_gate.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_qkv.M / 32, t1 = lw.attn_gate.M / 32;
                ptq1_0_gemv_multi_kw_kernel<PTQ1_MULTI_KWARPS, 2><<<t0 + t1, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_qkv.soa, lw.attn_gate.soa, nullptr, st.d_gdn_qkv, st.d_gdn_gate, nullptr, t0, t1, st.d_q8_embd, m.n_embd / 128);
            } else if (lw.attn_qkv.type == lw.attn_gate.type && is_rdna_v3_fmt(lw.attn_qkv.type) && lw.attn_qkv.K == lw.attn_gate.K) {
                dispatch_rdna_gemv_multi_k1(lw.attn_qkv, st.d_gdn_qkv, lw.attn_gate, st.d_gdn_gate, nullptr, nullptr, st.d_q8_embd, m, s);
            } else {
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_qkv,  st.d_q8_embd, m, st.d_gdn_qkv,  st.d_splitk_part, cu, s);
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_gate, st.d_q8_embd, m, st.d_gdn_gate, st.d_splitk_part, cu, s);
            }
            toc(prof ? &prof->qkv_us : nullptr);

            tic();
            gdn_alpha_beta_generic_kernel<<<dim3(m.gdn_num_v_heads, 2), 256, 0, s>>>(
                st.d_x_norm, lw.ssm_beta_f16, lw.ssm_alpha_f16, lw.ssm_dt_bias, lw.ssm_a, st.d_gdn_beta, st.d_gdn_g, m.n_embd);
            gdn_conv1d_silu_qk_l2_generic_kernel<<<m.gdn_conv_channels / 128, 128, 0, s>>>(
                st.d_gdn_qkv, lw.ssm_conv1d, st.d_conv_states[gdn_idx], st.d_gdn_qkv_conv, 2 * m.gdn_num_k_heads, m.rms_eps);
            gdn_recurrence_generic_kernel<<<dim3(m.gdn_num_v_heads, 8), dim3(32, 4), 0, s>>>(
                st.d_gdn_qkv_conv, st.d_gdn_g, st.d_gdn_beta, st.d_ssm_states[gdn_idx], st.d_gdn_s_out,
                m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
            if (m.hadamard_block != 1024) {
                gdn_norm_gate_generic_kernel<<<m.gdn_num_v_heads, 128, 0, s>>>(
                    st.d_gdn_s_out, st.d_gdn_gate, lw.ssm_norm, st.d_gdn_norm_out, m.rms_eps);
            }
            toc(prof ? &prof->gdn_us : nullptr);
            gdn_idx++;

            tic();
            if (m.hadamard_block == 1024) {
                dispatch_gdn_norm_fwht_q8(m, st.d_gdn_s_out, st.d_gdn_gate, lw.ssm_norm, st.d_gdn_norm_out, st.d_q8_gdn, 1, s);
            } else {
                rmsnorm_fwht512_q8_kernel<true><<<m.gdn_d_inner / 512, 128, 0, s>>>(st.d_gdn_norm_out, nullptr, m.signs_gdn, nullptr, st.d_q8_gdn);
            }
            toc(prof ? &prof->norm_fwht_us : nullptr);

            tic();
            dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(lw.ssm_out, st.d_q8_gdn, m, st.d_x, st.d_splitk_part, cu, s);
            toc(prof ? &prof->out_proj_us : nullptr);
        } else {
            tic();
            dispatch_rmsnorm_fwht_q8<false>(m, st.d_x, lw.attn_norm, m.signs_embd, nullptr, st.d_rms_scale, st.d_q8_embd, 1, s);
            toc(prof ? &prof->norm_fwht_us : nullptr);

            tic();
            if (lw.attn_q.type == RDNA_TYPE_PTQ1_0 && lw.attn_k.type == RDNA_TYPE_PTQ1_0 && lw.attn_v.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_q.M / 32, t1 = lw.attn_k.M / 32, t2 = lw.attn_v.M / 32;
                ptq1_0_gemv_multi_kw_kernel<PTQ1_MULTI_KWARPS, 3><<<t0 + t1 + t2, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_q.soa, lw.attn_k.soa, lw.attn_v.soa, st.d_fa_q, st.d_fa_k, st.d_fa_v, t0, t1, st.d_q8_embd, m.n_embd / 128);
            } else if (lw.attn_q.type == lw.attn_k.type && lw.attn_q.type == lw.attn_v.type &&
                       is_rdna_v3_fmt(lw.attn_q.type) && lw.attn_q.K == lw.attn_k.K && lw.attn_q.K == lw.attn_v.K) {
                dispatch_rdna_gemv_multi_k1(lw.attn_q, st.d_fa_q, lw.attn_k, st.d_fa_k, &lw.attn_v, st.d_fa_v, st.d_q8_embd, m, s);
            } else if (lw.attn_k.type == lw.attn_v.type && is_rdna_v3_fmt(lw.attn_k.type) && lw.attn_k.K == lw.attn_v.K) {
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_q, st.d_q8_embd, m, st.d_fa_q, st.d_splitk_part, cu, s);
                dispatch_rdna_gemv_multi_k1(lw.attn_k, st.d_fa_k, lw.attn_v, st.d_fa_v, nullptr, nullptr, st.d_q8_embd, m, s);
            } else {
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_q, st.d_q8_embd, m, st.d_fa_q, st.d_splitk_part, cu, s);
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_k, st.d_q8_embd, m, st.d_fa_k, st.d_splitk_part, cu, s);
                dispatch_rdna_gemv<GEMV_STORE>(lw.attn_v, st.d_q8_embd, m, st.d_fa_v, st.d_splitk_part, cu, s);
            }
            toc(prof ? &prof->qkv_us : nullptr);

            tic();
            bool fused_fwht512  = (m.hadamard_block == 512  && (m.n_head % 2) == 0);
            bool fused_fwht1024 = (m.hadamard_block == 1024 && (m.n_head % 4) == 0);
            auto launch_reduce = [&]<bool ROT_V>() {
                if (fused_fwht512) {
                    fa_splitkv_reduce_fwht512_q8_multi_kernel<ROT_V, 1><<<dim3(m.n_head / 2, 1), dim3(32, 4), 0, s>>>(
                        st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, st.d_fa_q, m.signs_gdn,
                        st.d_pos, st.d_q8_gdn, m.n_head);
                } else if (fused_fwht1024) {
                    fa_splitkv_reduce_fwht1024_q8_multi_kernel<ROT_V, 1><<<dim3(m.n_head / 4, 1), dim3(32, 4), 0, s>>>(
                        st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, st.d_fa_q, m.signs_gdn,
                        st.d_pos, st.d_q8_gdn, m.n_head);
                } else {
                    fa_splitkv_reduce_multi_kernel<ROT_V, 1><<<dim3(m.n_head, 1), 32, 0, s>>>(
                        st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, st.d_fa_q, st.d_pos, st.d_fa_out, m.n_head);
                }
            };
            if (st.kv_mode == KV_Q8_0) {
                fa_qknorm_rope_kvstore_batch_kernel<0><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
                    st.d_fa_q, st.d_fa_k, st.d_fa_v, lw.attn_q_norm, lw.attn_k_norm, st.d_pos, st.d_fa_q_rot,
                    st.d_page_tables[fa_idx], m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
                dispatch_fa_splitkv_stage1<1, 0>(
                    st.d_fa_q_rot, st.d_page_tables[fa_idx], st.d_pos,
                    st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv,
                    st.d_attn_focus, fa_idx, arch, s);
                launch_reduce.template operator()<false>();
            } else if (st.kv_mode == KV_RDNA2_K4) {
                fa_qknorm_rope_kvstore_batch_kernel<2><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
                    st.d_fa_q, st.d_fa_k, st.d_fa_v, lw.attn_q_norm, lw.attn_k_norm, st.d_pos, st.d_fa_q_rot,
                    st.d_page_tables[fa_idx], m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
                dispatch_fa_splitkv_stage1<1, 2>(
                    st.d_fa_q_rot, st.d_page_tables[fa_idx], st.d_pos,
                    st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv,
                    st.d_attn_focus, fa_idx, arch, s);
                launch_reduce.template operator()<true>();
            } else {
                fa_qknorm_rope_kvstore_batch_kernel<1><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
                    st.d_fa_q, st.d_fa_k, st.d_fa_v, lw.attn_q_norm, lw.attn_k_norm, st.d_pos, st.d_fa_q_rot,
                    st.d_page_tables[fa_idx], m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
                dispatch_fa_splitkv_stage1<1, 1>(
                    st.d_fa_q_rot, st.d_page_tables[fa_idx], st.d_pos,
                    st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv,
                    st.d_attn_focus, fa_idx, arch, s);
                launch_reduce.template operator()<true>();
            }
            toc(prof ? &prof->fa_us : nullptr);
            fa_idx++;

            if (!fused_fwht512 && !fused_fwht1024) {
                int fa_out_dim = m.n_head * m.head_dim;
                tic();
                dispatch_fwht_q8<true>(m, st.d_fa_out, nullptr, m.signs_gdn, nullptr, st.d_q8_gdn, fa_out_dim, 1, s);
                toc(prof ? &prof->norm_fwht_us : nullptr);
            }

            tic();
            dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(lw.attn_output, st.d_q8_gdn, m, st.d_x, st.d_splitk_part, cu, s);
            toc(prof ? &prof->out_proj_us : nullptr);
        }

        // Dense SwiGLU FFN
        tic();
        dispatch_rmsnorm_fwht_q8<false>(m, st.d_x, lw.post_attn_norm, m.signs_embd, nullptr, st.d_rms_scale, st.d_q8_embd, 1, s);
        toc(prof ? &prof->norm_fwht_us : nullptr);

        tic();
        if (lw.ffn_gate.type == RDNA_TYPE_PTQ1_0 && lw.ffn_up.type == RDNA_TYPE_PTQ1_0) {
            ptq1_0_ffn_swiglu_kw_kernel<PTQ1_MULTI_KWARPS><<<m.n_ff / 32, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                lw.ffn_gate.soa, lw.ffn_up.soa, st.d_q8_embd, st.d_ffn_mid, m.n_embd / 128);
        } else if (lw.ffn_gate.type == lw.ffn_up.type && is_rdna_v3_fmt(lw.ffn_gate.type) &&
                   lw.ffn_gate.M == lw.ffn_up.M && lw.ffn_gate.K == lw.ffn_up.K) {
            dispatch_rdna_ffn_swiglu_k1(lw.ffn_gate, lw.ffn_up, st.d_q8_embd, m, st.d_ffn_mid, s);
        } else {
            dispatch_rdna_gemv<GEMV_STORE>(lw.ffn_gate, st.d_q8_embd, m, st.d_ffn_gate, st.d_splitk_part, cu, s);
            dispatch_rdna_gemv<GEMV_STORE>(lw.ffn_up,   st.d_q8_embd, m, st.d_ffn_up,   st.d_splitk_part, cu, s);
            swiglu_mul_kernel<<<(m.n_ff + 255) / 256, 256, 0, s>>>(st.d_ffn_gate, st.d_ffn_up, st.d_ffn_mid, m.n_ff);
        }
        toc(prof ? &prof->ffn_gu_us : nullptr);

        tic();
        dispatch_fwht_q8<true>(m, st.d_ffn_mid, nullptr, m.signs_ff, nullptr, st.d_q8_ff, m.n_ff, 1, s);
        toc(prof ? &prof->norm_fwht_us : nullptr);

        tic();
        dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(lw.ffn_down, st.d_q8_ff, m, st.d_x, st.d_splitk_part, cu, s);
        toc(prof ? &prof->ffn_down_us : nullptr);

        if (k1_cap && k1_cap->layer_to_slot && k1_cap->layer_to_slot[il] >= 0) {
            int d4 = m.n_embd >> 2;
            dflash_k1_capture_hidden_kernel<<<(d4 + 255) / 256, 256, 0, s>>>(
                st.d_x, k1_cap->d_ctx_hidden, st.d_step, k1_cap->max_slots,
                m.n_embd, k1_cap->n_capture_layers, k1_cap->layer_to_slot[il]);
        }
    }

    // Output norm + LM head (skipped in logit-free short-delta prefill graph!)
    if (compute_logits) {
        tic();
        dispatch_rmsnorm_fwht_q8<false>(m, st.d_x, m.output_norm, m.signs_embd, nullptr, st.d_rms_scale, st.d_q8_embd, 1, s);
        toc(prof ? &prof->norm_fwht_us : nullptr);

        tic();
        dispatch_rdna_gemv<GEMV_STORE>(m.output_head, st.d_q8_embd, m, st.d_logits, nullptr, cu, s);
        toc(prof ? &prof->lm_head_us : nullptr);

        if (do_argmax) {
            tic();
            argmax_stage1_kernel<<<256, 256, 0, s>>>(st.d_logits, m.n_vocab, st.d_part_val, st.d_part_idx);
            argmax_stage2_kernel<<<1, 256, 0, s>>>(st.d_part_val, st.d_part_idx, 256, st.d_tok, st.d_pos,
                                                   record_tok ? st.d_out_toks : nullptr, record_tok ? st.d_step : nullptr,
                                                   record_tok ? st.max_out_toks : 0);
            toc(prof ? &prof->argmax_us : nullptr);
        }
    }

    if (prof) {
        HIP_CHECK(hipStreamSynchronize(s));
        for (const auto & r : evs) {
            float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, r.e0, r.e1));
            if (r.acc) *(r.acc) += ms * 1000.0f;
            (void)hipEventDestroy(r.e0); (void)hipEventDestroy(r.e1);
        }
    }
}

struct PrefillProfile {
    float embed_ms = 0, norm_fwht_ms = 0, qkv_gemm_ms = 0, gdn_ab_ms = 0, gdn_rec_ms = 0;
    float fa_attn_ms = 0, out_gemm_ms = 0, ffn_gu_ms = 0, ffn_down_ms = 0, lm_head_ms = 0;
};

template <bool APPLY_NORM>
static inline void prepare_mcpm_x_prefill(
        const float * d_src, const float * d_norm, const float * d_rms_scales,
        PrefillWorkspace & pw, int N, int width, hipStream_t s) {
    if (pw.use_i8) {
        batched_unrotated_to_i8_g32_kernel<APPLY_NORM><<<dim3(width / 128, N), 128, 0, s>>>(
            d_src, d_norm, d_rms_scales, pw.d_x_rot_i8, pw.d_x_rot_i8_sc, pw.d_x_rot_i8_sum, width, N);
    } else {
        batched_unrotated_to_f16_kernel<APPLY_NORM><<<dim3(width / 256, N), 256, 0, s>>>(
            d_src, d_norm, d_rms_scales, pw.d_x_rot_f16, width);
    }
}

static void dispatch_minicpm5_prefill_chunk(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, PrefillWorkspace & pw,
        const int32_t * d_toks, int N, int pos0, bool compute_last_logits, PrefillProfile * pprof = nullptr) {
    hipStream_t s = st.stream;
    struct Ev { hipEvent_t e0, e1; float * acc; };
    std::vector<Ev> evs;
    auto tic = [&]() { if (!pprof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.push_back({e, nullptr, nullptr}); };
    auto toc = [&](float * a) { if (!pprof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.back().e1 = e; evs.back().acc = a; };

    tic();
    dispatch_mcpm_embed(m, d_toks, N, pw.d_x, s);
    toc(pprof ? &pprof->embed_ms : nullptr);

    int gqa = m.n_head / m.n_head_kv;
    int gt128 = (gqa % 8 == 0 && arch.max_kv_gqa_tile >= 4) ? 8 : ((gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1));
    int fa_out_dim = m.n_head * m.head_dim;

    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];

        // 1. Pre-Attn RMSNorm + Quantize X
        tic();
        batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, lw.attn_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
        prepare_mcpm_x_prefill<true>(pw.d_x, lw.attn_norm, pw.d_rms_scales, pw, N, m.n_embd, s);
        toc(pprof ? &pprof->norm_fwht_ms : nullptr);

        // 2. Q, Gate, K, V Projections
        tic();
        dispatch_rdna_gemm(lw.attn_q,    m, pw, pw.d_fa_q,    N, false, s);
        dispatch_rdna_gemm(lw.attn_gate, m, pw, pw.d_fa_gate, N, false, s);
        dispatch_rdna_gemm(lw.attn_k,    m, pw, pw.d_fa_k,    N, false, s);
        dispatch_rdna_gemm(lw.attn_v,    m, pw, pw.d_fa_v,    N, false, s);
        toc(pprof ? &pprof->qkv_gemm_ms : nullptr);

        // 3. Full 128-dim NEOX RoPE + KV Store + Causal Attention * sigmoid(gate)
        tic();
        fa_rope128_kvstore_q8_kernel<false><<<dim3(m.n_head + m.n_head_kv, N), 32, 0, s>>>(
            pw.d_fa_q, pw.d_fa_k, pw.d_fa_v, nullptr, pos0, pw.d_fa_q_rot,
            (KVQ8HeadTok128 * const *)st.d_page_tables[il], m.n_head, m.n_head_kv, m.rope_freq_base);
        if (arch.has_hw_fp8 && N >= 16) {
            if ((gqa % 4) == 0) {
                batched_fa_causal_prefill_128_wmma_rdna4_kernel<4, 2><<<dim3(m.n_head / 4, (N + 31) / 32), 256, 0, s>>>(
                    pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                    st.d_attn_focus, il);
            } else {
                batched_fa_causal_prefill_128_wmma_rdna4_kernel<1, 4><<<dim3(m.n_head, (N + 63) / 64), 128, 0, s>>>(
                    pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                    st.d_attn_focus, il);
            }
        } else {
            if      (gt128 == 8) batched_fa_causal_prefill_128_gqa_kernel<8><<<dim3(m.n_head / 8, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, il);
            else if (gt128 == 4) batched_fa_causal_prefill_128_gqa_kernel<4><<<dim3(m.n_head / 4, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, il);
            else if (gt128 == 2) batched_fa_causal_prefill_128_gqa_kernel<2><<<dim3(m.n_head / 2, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, il);
            else                 batched_fa_causal_prefill_128_gqa_kernel<1><<<dim3(m.n_head,     N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_gate, (KVQ8HeadTok128 * const *)st.d_page_tables[il], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, il);
        }
        toc(pprof ? &pprof->fa_attn_ms : nullptr);

        // 4. Attention Output Projection + Residual Add
        tic();
        prepare_mcpm_x_prefill<false>(pw.d_fa_out, nullptr, nullptr, pw, N, fa_out_dim, s);
        toc(pprof ? &pprof->norm_fwht_ms : nullptr);

        tic();
        dispatch_rdna_gemm(lw.attn_output, m, pw, pw.d_x, N, true, s);
        toc(pprof ? &pprof->out_gemm_ms : nullptr);

        // 5. Layer-0 Dense SwiGLU OR Layers 1..27 MoE
        if (!lw.is_moe) {
            tic();
            batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, lw.post_attn_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
            prepare_mcpm_x_prefill<true>(pw.d_x, lw.post_attn_norm, pw.d_rms_scales, pw, N, m.n_embd, s);
            toc(pprof ? &pprof->norm_fwht_ms : nullptr);

            tic();
            bool fused_gu = dispatch_rdna_ffn_swiglu_fused(lw.ffn_gate, lw.ffn_up, m, pw, pw.d_ffn_mid, N, s);
            if (!fused_gu) {
                dispatch_rdna_gemm(lw.ffn_gate, m, pw, pw.d_ffn_gate, N, false, s);
                dispatch_rdna_gemm(lw.ffn_up,   m, pw, pw.d_ffn_up,   N, false, s);
            }
            toc(pprof ? &pprof->ffn_gu_ms : nullptr);

            tic();
            if (fused_gu) {
                prepare_mcpm_x_prefill<false>(pw.d_ffn_mid, nullptr, nullptr, pw, N, m.n_ff, s);
            } else {
                batched_swiglu_unrotated_to_f16_kernel<<<dim3(m.n_ff / 256, N), 256, 0, s>>>(
                    pw.d_ffn_gate, pw.d_ffn_up, pw.d_x_rot_f16, m.n_ff);
            }
            toc(pprof ? &pprof->norm_fwht_ms : nullptr);

            tic();
            dispatch_rdna_gemm(lw.ffn_down, m, pw, pw.d_x, N, true, s);
            toc(pprof ? &pprof->ffn_down_ms : nullptr);
        } else {
            // FP32 Router GEMM + Sigmoid + exp_probs_b Top-K Selection
            tic();
            batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, lw.post_attn_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
            mcpm_pp_router_gemm_kernel<<<dim3((m.n_expert + 31) / 32, (N + 31) / 32), dim3(16, 16), 0, s>>>(
                pw.d_x, lw.post_attn_norm, pw.d_rms_scales, lw.ffn_gate_inp, pw.d_pp_router_logits, m.n_expert, N, m.n_embd);
            mcpm_moe_topk_select_kernel<<<N, 32, 0, s>>>(
                pw.d_pp_router_logits, lw.exp_probs_b, pw.d_pp_moe_idx, pw.d_pp_moe_w,
                m.n_expert, m.n_expert_used, m.expert_weights_norm, m.expert_weights_scale);
            toc(pprof ? &pprof->gdn_ab_ms : nullptr);

            bool has_cpu_moe = (lw.n_cpu_experts > 0 && st.cpu_moe != nullptr);
            int pp_slot = il & 1;
            if (has_cpu_moe) {
                st.cpu_moe->ensure_prefill_buffers(pw.max_chunk);
                st.cpu_moe->wait_prefill_slot_free(pp_slot);
                int norm_blk_pp = (m.n_embd >= 2048) ? 512 : 256;
                mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, N), norm_blk_pp, 0, s>>>(
                    pw.d_x, lw.post_attn_norm, nullptr, st.cpu_moe->d_pp_q8[pp_slot], m.n_embd, m.rms_eps);
                HIP_CHECK(hipMemcpyAsync(st.cpu_moe->h_pp_idx[pp_slot], pw.d_pp_moe_idx, (size_t)N * m.n_expert_used * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipMemcpyAsync(st.cpu_moe->h_pp_w[pp_slot],   pw.d_pp_moe_w,   (size_t)N * m.n_expert_used * sizeof(float),   hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipEventRecord(st.cpu_moe->ev_pp_ready[pp_slot], s));
                // Opt #3: Launch async CPU MoE immediately BEFORE GPU Shared+Routed WMMA kernels -> full ping-pong overlap!
                st.cpu_moe->start_prefill_layer_async(il, N, pp_slot);
            }

            if (pw.backend == PP_BACKEND_I8_FUSED && N >= 16 &&
                lw.ffn_gate_exps.type == RDNA_TYPE_Q4_K && lw.ffn_up_exps.type == RDNA_TYPE_Q4_K) {
                int tot_a = N * m.n_expert_used;
                int n_tiles_cap = pw.pp_max_tiles;
                bool has_gpu_routed = (lw.n_gpu_experts > 0);

                tic();
                prepare_mcpm_x_prefill<true>(pw.d_x, lw.post_attn_norm, pw.d_rms_scales, pw, N, m.n_embd, s);
                if (has_gpu_routed) {
                    HIP_CHECK(hipMemsetAsync(pw.d_pp_exp_counts, 0, (size_t)m.n_expert * sizeof(int32_t), s));
                    mcpm_moe_count_experts_kernel<<<(tot_a + 255) / 256, 256, 0, s>>>(
                        pw.d_pp_moe_idx, pw.d_pp_exp_counts, tot_a, lw.n_gpu_experts, lw.d_exp_slot);
                    mcpm_moe_prefix_and_tiles_kernel<32><<<1, 256, 0, s>>>(
                        pw.d_pp_exp_counts, pw.d_pp_exp_offsets, pw.d_pp_exp_cursors,
                        pw.d_pp_tile_exp, pw.d_pp_tile_soff, pw.d_pp_tile_ncnt, pw.d_pp_total_tiles, m.n_expert, n_tiles_cap);
                    mcpm_moe_scatter_tokens_kernel<<<(tot_a + 255) / 256, 256, 0, s>>>(
                        pw.d_pp_moe_idx, pw.d_pp_moe_w, pw.d_pp_exp_cursors,
                        pw.d_pp_sorted_tok, pw.d_pp_sorted_w, pw.d_pp_tok_to_sorted, N, m.n_expert_used, lw.n_gpu_experts, lw.d_exp_slot);
                }
                toc(pprof ? &pprof->norm_fwht_ms : nullptr);

                tic();
                // Shared expert Gate+Up+SwiGLU + Grouped GPU-resident Gate+Up+SwiGLU WMMA
                if (!dispatch_rdna_ffn_swiglu_fused(lw.ffn_gate_shexp, lw.ffn_up_shexp, m, pw, pw.d_pp_shexp_mid, N, s)) {
                    fprintf(stderr, "Unsupported MiniCPM5 shared expert gate/up type (%u/%u) in i8-fused prefill\n",
                            lw.ffn_gate_shexp.type, lw.ffn_up_shexp.type);
                    exit(1);
                }
                if (has_gpu_routed) {
                    fused_moe_q4k_wmma_i8_swiglu_kernel<<<dim3(m.n_ff_exp / 64, n_tiles_cap), 128, 0, s>>>(
                        lw.ffn_gate_exps.soa, lw.ffn_up_exps.soa, lw.ffn_gate_exps.exp_stride_u32,
                        pw.d_pp_tile_exp, pw.d_pp_tile_soff, pw.d_pp_tile_ncnt, pw.d_pp_total_tiles, pw.d_pp_sorted_tok,
                        pw.d_x_rot_i8, pw.d_x_rot_i8_sc, pw.d_x_rot_i8_sum, pw.d_pp_moe_mid, m.n_ff_exp, N, m.n_embd);
                }
                toc(pprof ? &pprof->ffn_gu_ms : nullptr);

                tic();
                prepare_mcpm_x_prefill<false>(pw.d_pp_shexp_mid, nullptr, nullptr, pw, N, m.n_ff_exp, s);
                if (has_gpu_routed) {
                    batched_unrotated_to_i8_g32_kernel<false><<<dim3(m.n_ff_exp / 128, tot_a), 128, 0, s>>>(
                        pw.d_pp_moe_mid, nullptr, nullptr, pw.d_pp_moe_mid_i8, pw.d_pp_moe_mid_sc, pw.d_pp_moe_mid_sum, m.n_ff_exp, tot_a);
                }
                toc(pprof ? &pprof->norm_fwht_ms : nullptr);

                tic();
                dispatch_rdna_gemm(lw.ffn_down_shexp, m, pw, pw.d_x, N, true, s);
                if (has_gpu_routed) {
                    if (lw.ffn_down_exps.type == RDNA_TYPE_Q4_K) {
                        fused_moe_down_wmma_i8_kernel<RDNA_TYPE_Q4_K><<<dim3(m.n_embd / 128, n_tiles_cap), 128, 0, s>>>(
                            lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32,
                            pw.d_pp_tile_exp, pw.d_pp_tile_soff, pw.d_pp_tile_ncnt, pw.d_pp_total_tiles,
                            pw.d_pp_sorted_w,
                            pw.d_pp_moe_mid_i8, pw.d_pp_moe_mid_sc, pw.d_pp_moe_mid_sum, pw.d_pp_moe_down_out, m.n_embd, tot_a, m.n_ff_exp);
                    } else {
                        fused_moe_down_wmma_i8_kernel<RDNA_TYPE_Q6_K><<<dim3(m.n_embd / 128, n_tiles_cap), 128, 0, s>>>(
                            lw.ffn_down_exps.soa, lw.ffn_down_exps.exp_stride_u32,
                            pw.d_pp_tile_exp, pw.d_pp_tile_soff, pw.d_pp_tile_ncnt, pw.d_pp_total_tiles,
                            pw.d_pp_sorted_w,
                            pw.d_pp_moe_mid_i8, pw.d_pp_moe_mid_sc, pw.d_pp_moe_mid_sum, pw.d_pp_moe_down_out, m.n_embd, tot_a, m.n_ff_exp);
                    }
                    mcpm_moe_gather_add_kernel<<<dim3(((m.n_embd >> 2) + 255) / 256, N), 256, 0, s>>>(
                        pw.d_pp_moe_down_out, pw.d_pp_tok_to_sorted, pw.d_x, m.n_embd, m.n_expert_used);
                }
                if (has_cpu_moe) {
                    // Wait for async CPU AVX-512/AVX2 result (overlapped with GPU Shared + GPU Routed WMMA!)
                    if (!st.cpu_moe->wait_prefill_layer_async()) {
                        st.cpu_moe->mark_prefill_error();
                        return;
                    }
                    mcpm_add_f32_mapped_kernel<<<dim3(((m.n_embd >> 2) + 255) / 256, N), 256, 0, s>>>(
                        st.cpu_moe->d_pp_out[pp_slot], pw.d_x, m.n_embd);
                    st.cpu_moe->mark_prefill_slot_consumed(pp_slot, s);
                }
                toc(pprof ? &pprof->ffn_down_ms : nullptr);
            } else {
                // Portable / Small-N / Native / FP16 Exact Q8 MoE Path (works on ALL 7 RDNA gens, 0 atomicAdd!)
                tic();
                mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, N), (m.n_embd >= 2048) ? 512 : 256, 0, s>>>(
                    pw.d_x, lw.post_attn_norm, nullptr, pw.d_pp_q8_embd, m.n_embd, m.rms_eps);
                toc(pprof ? &pprof->norm_fwht_ms : nullptr);

                tic();
                dispatch_mcpm_moe_gu_q8(lw, m, pw.d_pp_moe_idx, pw.d_pp_q8_embd, pw.d_pp_q8_moe, N, s);
                toc(pprof ? &pprof->ffn_gu_ms : nullptr);

                tic();
                dispatch_mcpm_moe_down_q8(lw, m, pw.d_pp_moe_idx, pw.d_pp_moe_w, pw.d_pp_q8_moe, pw.d_pp_splitk_tmp, pw.d_x, N, s);
                if (has_cpu_moe) {
                    if (!st.cpu_moe->wait_prefill_layer_async()) {
                        st.cpu_moe->mark_prefill_error();
                        return;
                    }
                    mcpm_add_f32_mapped_kernel<<<dim3(((m.n_embd >> 2) + 255) / 256, N), 256, 0, s>>>(
                        st.cpu_moe->d_pp_out[pp_slot], pw.d_x, m.n_embd);
                    st.cpu_moe->mark_prefill_slot_consumed(pp_slot, s);
                }
                toc(pprof ? &pprof->ffn_down_ms : nullptr);
            }
        }
    }

    if (compute_last_logits) {
        tic();
        const float * x_last = pw.d_x + (size_t)(N - 1) * m.n_embd;
        mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 1), (m.n_embd >= 2048) ? 512 : 256, 0, s>>>(
            x_last, m.output_norm, nullptr, st.d_q8_embd, m.n_embd, m.rms_eps);
        dispatch_rdna_gemv<GEMV_STORE>(m.output_head, st.d_q8_embd, m, st.d_logits, nullptr, arch.cu_count, s);
        toc(pprof ? &pprof->lm_head_ms : nullptr);
    }

    if (pprof) {
        HIP_CHECK(hipStreamSynchronize(s));
        for (const auto & r : evs) {
            float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, r.e0, r.e1));
            if (r.acc) *(r.acc) += ms;
            (void)hipEventDestroy(r.e0); (void)hipEventDestroy(r.e1);
        }
    }
}

static void dispatch_prefill_chunk(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, PrefillWorkspace & pw,
        const int32_t * d_toks, int N, int pos0, bool compute_last_logits, PrefillProfile * pprof = nullptr,
        const DFlashVerifyHook * df_hook = nullptr) {
    if (m.is_minicpm5_moe) {
        (void)df_hook;
        dispatch_minicpm5_prefill_chunk(m, st, arch, pw, d_toks, N, pos0, compute_last_logits, pprof);
        return;
    }
    hipStream_t s = st.stream;
    struct Ev { hipEvent_t e0, e1; float * acc; };
    std::vector<Ev> evs;
    auto tic = [&]() { if (!pprof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.push_back({e, nullptr, nullptr}); };
    auto toc = [&](float * a) { if (!pprof) return; hipEvent_t e; HIP_CHECK(hipEventCreate(&e)); HIP_CHECK(hipEventRecord(e, s)); evs.back().e1 = e; evs.back().acc = a; };

    tic();
    dispatch_embed_inv_fwht(m, d_toks, N, pw.d_x, s, true);
    toc(pprof ? &pprof->embed_ms : nullptr);

    int gdn_idx = 0, fa_idx = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];
        if (!lw.is_fa) {
            tic();
            batched_rmsnorm_scale_kernel<true><<<N, 256, 0, s>>>(pw.d_x, lw.attn_norm, pw.d_x_norm_f16, pw.d_rms_scales, m.n_embd, m.rms_eps);
            prepare_rotated_x_prefill<true>(pw.d_x, lw.attn_norm, m.signs_embd, pw.d_rms_scales, pw, N, m.n_embd, s, m.hadamard_block);
            toc(pprof ? &pprof->norm_fwht_ms : nullptr);

            tic();
            dispatch_rdna_gemm_2(lw.attn_qkv, pw.d_gdn_qkv, lw.attn_gate, pw.d_gdn_gate, m, pw, N, s);
            toc(pprof ? &pprof->qkv_gemm_ms : nullptr);

            // Batched GDN alpha/beta: Single-X-Read RDNA 4 WMMA (6x less X traffic!) or portable LDS fallback
            tic();
            if (pw.backend == PP_BACKEND_I8_FUSED || pw.backend == PP_BACKEND_FP8_FUSED || pw.backend == PP_BACKEND_NATIVE || !pw.rb) {
                if (arch.has_hw_fp8 && (m.n_embd % 64) == 0) {
                    dim3 gr((N + 15) / 16, (m.gdn_num_v_heads + 47) / 48);
                    batched_gdn_ab_f16_rdna4_kernel<<<gr, 192, 0, s>>>(
                        lw.ssm_beta_f16, lw.ssm_alpha_f16, pw.d_x_norm_f16, lw.ssm_dt_bias, lw.ssm_a,
                        pw.d_gdn_beta, pw.d_gdn_g, m.gdn_num_v_heads, N, m.n_embd);
                } else {
                    dim3 gr((m.gdn_num_v_heads + 15) / 16, (N + 63) / 64, 2);
                    batched_gdn_ab_f16_fused_kernel<<<gr, 128, 0, s>>>(
                        lw.ssm_beta_f16, lw.ssm_alpha_f16, pw.d_x_norm_f16, lw.ssm_dt_bias, lw.ssm_a,
                        pw.d_gdn_beta, pw.d_gdn_g, m.gdn_num_v_heads, N, m.n_embd);
                }
            } else {
                pw.gemm_f16_tn(lw.ssm_beta_f16,  pw.d_x_norm_f16, pw.d_gdn_beta, m.gdn_num_v_heads, N, m.n_embd, false, s);
                pw.gemm_f16_tn(lw.ssm_alpha_f16, pw.d_x_norm_f16, pw.d_gdn_g,    m.gdn_num_v_heads, N, m.n_embd, false, s);
                batched_gdn_beta_g_act_kernel<<<(N * m.gdn_num_v_heads + 255) / 256, 256, 0, s>>>(
                    pw.d_gdn_beta, pw.d_gdn_g, lw.ssm_dt_bias, lw.ssm_a, m.gdn_num_v_heads, N);
            }
            toc(pprof ? &pprof->gdn_ab_ms : nullptr);

            tic();
            if (df_hook && df_hook->record_gdn) {
                HIP_CHECK(hipMemcpyAsync(df_hook->d_rec_qkv[gdn_idx],  pw.d_gdn_qkv,  (size_t)N * m.gdn_conv_channels * 4, hipMemcpyDeviceToDevice, s));
                HIP_CHECK(hipMemcpyAsync(df_hook->d_rec_g[gdn_idx],    pw.d_gdn_g,    (size_t)N * m.gdn_num_v_heads * 4,   hipMemcpyDeviceToDevice, s));
                HIP_CHECK(hipMemcpyAsync(df_hook->d_rec_beta[gdn_idx], pw.d_gdn_beta, (size_t)N * m.gdn_num_v_heads * 4,   hipMemcpyDeviceToDevice, s));
            }
            batched_gdn_conv1d_silu_qk_l2_kernel<<<dim3(m.gdn_conv_channels / 128, N), 128, 0, s>>>(
                pw.d_gdn_qkv, lw.ssm_conv1d, st.d_conv_states[gdn_idx], pw.d_gdn_qkv_conv,
                m.gdn_conv_channels, 2 * m.gdn_num_k_heads, N, m.rms_eps);
            batched_gdn_update_conv_state_kernel<<<(m.gdn_conv_channels + 255) / 256, 256, 0, s>>>(
                pw.d_gdn_qkv, st.d_conv_states[gdn_idx], m.gdn_conv_channels, N);
            if (arch.has_hw_fp8 && N >= 64 && pw.d_gdn_wy_G) {
                int n_ch = (N + 63) / 64;
                gdn_wy_gram_rdna4_kernel<<<dim3(m.gdn_num_k_heads, n_ch), 128, 0, s>>>(
                    pw.d_gdn_qkv_conv, pw.d_gdn_wy_KK, pw.d_gdn_wy_QK,
                    m.gdn_conv_channels, m.gdn_num_k_heads, N);
                gdn_wy_prep_rdna4_kernel<<<dim3(m.gdn_num_v_heads, n_ch), 128, 0, s>>>(
                    pw.d_gdn_qkv_conv, pw.d_gdn_g, pw.d_gdn_beta, pw.d_gdn_wy_KK, pw.d_gdn_wy_QK,
                    pw.d_gdn_wy_G, pw.d_gdn_wy_W, pw.d_gdn_wy_U, pw.d_gdn_wy_T,
                    m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads, N);
                gdn_wy_state_rdna4_kernel<<<m.gdn_num_v_heads, 256, 0, s>>>(
                    pw.d_gdn_qkv_conv, pw.d_gdn_wy_G, pw.d_gdn_wy_W, pw.d_gdn_wy_U, pw.d_gdn_wy_T,
                    st.d_ssm_states[gdn_idx], pw.d_gdn_s_out,
                    m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads, N, n_ch);
            } else {
                batched_gdn_recurrence_kernel<<<dim3(m.gdn_num_v_heads, 8), dim3(32, 4), 0, s>>>(
                    pw.d_gdn_qkv_conv, pw.d_gdn_g, pw.d_gdn_beta, st.d_ssm_states[gdn_idx], pw.d_gdn_s_out,
                    m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads, N);
            }
            if (m.hadamard_block == 1024) {
                toc(pprof ? &pprof->gdn_rec_ms : nullptr);
                gdn_idx++;
                tic();
                if (pw.use_i8) {
                    if (m.gdn_out_head_perm) {
                        batched_gdn_norm_gate_fwht1024_prefill_kernel<true, false><<<dim3(m.gdn_d_inner / 1024, N), 128, 0, s>>>(
                            pw.d_gdn_s_out, pw.d_gdn_gate, lw.ssm_norm, m.signs_gdn,
                            pw.d_x_rot_i8, pw.d_x_rot_i8_sc, nullptr, m.gdn_num_k_heads, m.gdn_num_v_heads, N, m.rms_eps);
                    } else {
                        batched_gdn_norm_gate_fwht1024_prefill_kernel<false, false><<<dim3(m.gdn_d_inner / 1024, N), 128, 0, s>>>(
                            pw.d_gdn_s_out, pw.d_gdn_gate, lw.ssm_norm, m.signs_gdn,
                            pw.d_x_rot_i8, pw.d_x_rot_i8_sc, nullptr, m.gdn_num_k_heads, m.gdn_num_v_heads, N, m.rms_eps);
                    }
                } else {
                    if (m.gdn_out_head_perm) {
                        batched_gdn_norm_gate_fwht1024_prefill_kernel<true, true><<<dim3(m.gdn_d_inner / 1024, N), 128, 0, s>>>(
                            pw.d_gdn_s_out, pw.d_gdn_gate, lw.ssm_norm, m.signs_gdn,
                            nullptr, nullptr, pw.d_x_rot_f16, m.gdn_num_k_heads, m.gdn_num_v_heads, N, m.rms_eps);
                    } else {
                        batched_gdn_norm_gate_fwht1024_prefill_kernel<false, true><<<dim3(m.gdn_d_inner / 1024, N), 128, 0, s>>>(
                            pw.d_gdn_s_out, pw.d_gdn_gate, lw.ssm_norm, m.signs_gdn,
                            nullptr, nullptr, pw.d_x_rot_f16, m.gdn_num_k_heads, m.gdn_num_v_heads, N, m.rms_eps);
                    }
                }
                toc(pprof ? &pprof->norm_fwht_ms : nullptr);
            } else {
                batched_gdn_norm_gate_kernel<<<dim3(m.gdn_num_v_heads, N), 128, 0, s>>>(
                    pw.d_gdn_s_out, pw.d_gdn_gate, lw.ssm_norm, pw.d_gdn_norm_out, m.gdn_d_inner, m.rms_eps);
                toc(pprof ? &pprof->gdn_rec_ms : nullptr);
                gdn_idx++;

                tic();
                prepare_rotated_x_prefill<false>(pw.d_gdn_norm_out, nullptr, m.signs_gdn, nullptr, pw, N, m.gdn_d_inner, s, m.hadamard_block);
                toc(pprof ? &pprof->norm_fwht_ms : nullptr);
            }

            tic();
            dispatch_rdna_gemm(lw.ssm_out, m, pw, pw.d_x, N, true, s);
            toc(pprof ? &pprof->out_gemm_ms : nullptr);
        } else {
            tic();
            batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, lw.attn_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
            prepare_rotated_x_prefill<true>(pw.d_x, lw.attn_norm, m.signs_embd, pw.d_rms_scales, pw, N, m.n_embd, s, m.hadamard_block);
            toc(pprof ? &pprof->norm_fwht_ms : nullptr);

            tic();
            dispatch_rdna_gemm_3(lw.attn_q, pw.d_fa_q, lw.attn_k, pw.d_fa_k, lw.attn_v, pw.d_fa_v, m, pw, N, s);
            toc(pprof ? &pprof->qkv_gemm_ms : nullptr);

            tic();
            int gqa = m.n_head / m.n_head_kv;
            int gt  = choose_gqa_tile(gqa, arch.max_kv_gqa_tile);
            auto launch_fa_pp = [&]<int KVK>() {
                batched_fa_qknorm_rope_kvstore_kernel<KVK><<<dim3(m.n_head + m.n_head_kv, N), 32, 0, s>>>(
                    pw.d_fa_q, pw.d_fa_k, pw.d_fa_v, lw.attn_q_norm, lw.attn_k_norm, pos0, pw.d_fa_q_rot,
                    st.d_page_tables[fa_idx], m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
                if (arch.has_hw_fp8 && N >= 16) {
                    if ((gqa % 6) == 0) {
                        batched_fa_causal_prefill_wmma_rdna4_kernel<KVK, 6, 2><<<dim3(m.n_head / 6, (N + 31) / 32), 384, 0, s>>>(
                            pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                            st.d_attn_focus, fa_idx);
                    } else if ((gqa % 4) == 0) {
                        batched_fa_causal_prefill_wmma_rdna4_kernel<KVK, 4, 2><<<dim3(m.n_head / 4, (N + 31) / 32), 256, 0, s>>>(
                            pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                            st.d_attn_focus, fa_idx);
                    } else if ((gqa % 2) == 0) {
                        batched_fa_causal_prefill_wmma_rdna4_kernel<KVK, 2, 4><<<dim3(m.n_head / 2, (N + 63) / 64), 256, 0, s>>>(
                            pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                            st.d_attn_focus, fa_idx);
                    } else {
                        batched_fa_causal_prefill_wmma_rdna4_kernel<KVK, 1, 4><<<dim3(m.n_head,     (N + 63) / 64), 128, 0, s>>>(
                            pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, N,
                            st.d_attn_focus, fa_idx);
                    }
                } else {
                    if      (gt == 6) batched_fa_causal_prefill_gqa_kernel<KVK, 6><<<dim3(m.n_head / 6, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, fa_idx);
                    else if (gt == 4) batched_fa_causal_prefill_gqa_kernel<KVK, 4><<<dim3(m.n_head / 4, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, fa_idx);
                    else if (gt == 3) batched_fa_causal_prefill_gqa_kernel<KVK, 3><<<dim3(m.n_head / 3, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, fa_idx);
                    else if (gt == 2) batched_fa_causal_prefill_gqa_kernel<KVK, 2><<<dim3(m.n_head / 2, N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, fa_idx);
                    else              batched_fa_causal_prefill_gqa_kernel<KVK, 1><<<dim3(m.n_head,     N), 32, 0, s>>>(pw.d_fa_q_rot, pw.d_fa_q, st.d_page_tables[fa_idx], pos0, pw.d_fa_out, m.n_head, m.n_head_kv, st.d_attn_focus, fa_idx);
                }
            };
            if      (st.kv_mode == KV_Q8_0)     launch_fa_pp.template operator()<0>();
            else if (st.kv_mode == KV_RDNA2_K4) launch_fa_pp.template operator()<2>();
            else                                launch_fa_pp.template operator()<1>();
            toc(pprof ? &pprof->fa_attn_ms : nullptr);
            fa_idx++;

            int fa_out_dim = m.n_head * m.head_dim;
            tic();
            prepare_rotated_x_prefill<false>(pw.d_fa_out, nullptr, m.signs_gdn, nullptr, pw, N, fa_out_dim, s, m.hadamard_block);
            toc(pprof ? &pprof->norm_fwht_ms : nullptr);

            tic();
            dispatch_rdna_gemm(lw.attn_output, m, pw, pw.d_x, N, true, s);
            toc(pprof ? &pprof->out_gemm_ms : nullptr);
        }

        // Batched Dense SwiGLU FFN
        tic();
        batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, lw.post_attn_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
        prepare_rotated_x_prefill<true>(pw.d_x, lw.post_attn_norm, m.signs_embd, pw.d_rms_scales, pw, N, m.n_embd, s, m.hadamard_block);
        toc(pprof ? &pprof->norm_fwht_ms : nullptr);

        tic();
        bool fused_gu = dispatch_rdna_ffn_swiglu_fused(lw.ffn_gate, lw.ffn_up, m, pw, pw.d_ffn_mid, N, s);
        if (!fused_gu) {
            dispatch_rdna_gemm(lw.ffn_gate, m, pw, pw.d_ffn_gate, N, false, s);
            dispatch_rdna_gemm(lw.ffn_up,   m, pw, pw.d_ffn_up,   N, false, s);
        }
        toc(pprof ? &pprof->ffn_gu_ms : nullptr);

        tic();
        if (fused_gu) {
            prepare_rotated_x_prefill<false>(pw.d_ffn_mid, nullptr, m.signs_ff, nullptr, pw, N, m.n_ff, s, m.hadamard_block);
        } else {
            prepare_swiglu_rotated_x_prefill(pw.d_ffn_gate, pw.d_ffn_up, m.signs_ff, pw, N, m.n_ff, s, m.hadamard_block);
        }
        toc(pprof ? &pprof->norm_fwht_ms : nullptr);

        tic();
        dispatch_rdna_gemm(lw.ffn_down, m, pw, pw.d_x, N, true, s);
        toc(pprof ? &pprof->ffn_down_ms : nullptr);

        if (df_hook && df_hook->capture_hidden && df_hook->layer_to_slot && df_hook->layer_to_slot[il] >= 0) {
            int slot = df_hook->layer_to_slot[il];
            int d4 = m.n_embd >> 2;
            dflash_capture_hidden_kernel<<<dim3((d4 + 255) / 256, N), 256, 0, s>>>(
                pw.d_x, df_hook->d_ctx_hidden, N, m.n_embd, df_hook->n_capture_layers, slot);
        }
    }

    if (df_hook && df_hook->all_logits && df_hook->d_verify_logits) {
        tic();
        batched_rmsnorm_scale_kernel<false><<<N, 256, 0, s>>>(pw.d_x, m.output_norm, nullptr, pw.d_rms_scales, m.n_embd, m.rms_eps);
        prepare_rotated_x_prefill<true>(pw.d_x, m.output_norm, m.signs_embd, pw.d_rms_scales, pw, N, m.n_embd, s, m.hadamard_block);
        dispatch_rdna_gemm(m.output_head, m, pw, df_hook->d_verify_logits, N, false, s);
        toc(pprof ? &pprof->lm_head_ms : nullptr);
    } else if (compute_last_logits) {
        tic();
        const float * x_last = pw.d_x + (size_t)(N - 1) * m.n_embd;
        rmsnorm_scale_generic_kernel<false><<<1, 256, 0, s>>>(x_last, m.output_norm, nullptr, st.d_rms_scale, m.n_embd, m.rms_eps);
        dispatch_fwht_q8<false>(m, x_last, m.output_norm, m.signs_embd, st.d_rms_scale, st.d_q8_embd, m.n_embd, 1, s);
        dispatch_rdna_gemv<GEMV_STORE>(m.output_head, st.d_q8_embd, m, st.d_logits, nullptr, arch.cu_count, s);
        toc(pprof ? &pprof->lm_head_ms : nullptr);
    }
    if (pprof) {
        HIP_CHECK(hipStreamSynchronize(s));
        for (const auto & r : evs) {
            float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, r.e0, r.e1));
            if (r.acc) *(r.acc) += ms;
            (void)hipEventDestroy(r.e0); (void)hipEventDestroy(r.e1);
        }
    }
}

static bool run_dflash_generate(
        const RDNAModel & model, const RDNADFlashModel & df, InferenceState & st,
        const RDNAArchInfo & arch, PrefillWorkspace & pw, DFlashWorkspace & dw,
        const std::vector<int32_t> & prompt_tokens, int n_predict,
        const std::vector<int32_t> & stop_ids, const DFlashConfig & cfg,
        std::vector<int32_t> & out_toks, int & stopped_eos_id, DFlashStats & stats,
        int override_max_k = -1) {
    hipStream_t s = st.stream;
    out_toks.clear();
    out_toks.reserve(n_predict);
    stopped_eos_id = -1;
    stats = DFlashStats{};

    int n_prompt = (int)prompt_tokens.size();
    int eff_max_k = (override_max_k > 0) ? override_max_k : std::min(cfg.max_k, df.block_size);
    // [Slice B P0]: Strictly validate prompt & generation bounds against dw.kv_cap before writing Draft KV!
    int max_ctx_limit = std::min(dw.kv_cap, st.max_pages * KV_PAGE_SIZE);
    if (n_prompt <= 0 || n_prompt >= max_ctx_limit) {
        fprintf(stderr,
                "[RDNA-DFLASH] ERROR: Prompt length %d exceeds DFlash KV capacity %d (dw.kv_cap=%d, st.max_pages=%d)\n",
                n_prompt, max_ctx_limit, dw.kv_cap, st.max_pages);
        return false;
    }
    int eff_n_predict = std::min(n_predict, std::max(0, max_ctx_limit - n_prompt));
    int need_pages = (n_prompt + eff_n_predict + df.block_size + KV_PAGE_SIZE + 4) / KV_PAGE_SIZE;
    st.ensure_pages(std::min(st.max_pages, need_pages));
    st.reset(model);
    dw.reset();

    auto is_stop_tok = [&](int32_t t) -> bool {
        return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
    };

    int32_t * d_ptoks = nullptr;
    HIP_CHECK(hipMalloc(&d_ptoks, (size_t)std::max(1, n_prompt) * 4));
    HIP_CHECK(hipMemcpy(d_ptoks, prompt_tokens.data(), (size_t)n_prompt * 4, hipMemcpyHostToDevice));

    // 1. Prompt Prefill + Chunked 8-Layer Target Hidden Ingestion into Draft KV
    auto tp0 = std::chrono::high_resolution_clock::now();
    for (int pos0 = 0; pos0 < n_prompt; pos0 += dw.fc_chunk) {
        int take = std::min(dw.fc_chunk, n_prompt - pos0);
        bool is_last = (pos0 + take >= n_prompt);
        DFlashVerifyHook phook;
        phook.layer_to_slot = dw.h_layer_to_slot.data();
        phook.n_capture_layers = (int)df.target_layer_ids.size();
        phook.d_ctx_hidden = dw.d_ctx_hidden;
        phook.capture_hidden = (eff_max_k > 1);
        dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + pos0, take, pos0, is_last, nullptr, &phook);
        if (eff_max_k > 1) {
            if (!dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, take, pos0, s)) {
                HIP_CHECK(hipStreamSynchronize(s));
                HIP_CHECK(hipFree(d_ptoks));
                return false;
            }
        }
    }
    dflash_logits_argmax_lse_stage1_kernel<<<dim3(256, 1), 256, 0, s>>>(
        st.d_logits, model.n_vocab, dw.d_part_m, dw.d_part_l, dw.d_part_idx);
    dflash_logits_argmax_lse_stage2_kernel<<<1, 256, 0, s>>>(
        dw.d_part_m, dw.d_part_l, dw.d_part_idx, 256, dw.d_out_toks, nullptr);
    HIP_CHECK(hipMemcpyAsync(dw.h_toks_pin, dw.d_out_toks, 4, hipMemcpyDeviceToHost, s));
    HIP_CHECK(hipStreamSynchronize(s));
    HIP_CHECK(hipFree(d_ptoks));
    stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();

    int32_t first_tok = dw.h_toks_pin[0];
    if (!stop_ids.empty() && is_stop_tok(first_tok)) {
        stopped_eos_id = first_tok;
        return true;
    }
    if (eff_n_predict > 0) out_toks.push_back(first_tok);
    if ((int)out_toks.size() >= eff_n_predict) return true;

    // 2. Lossless DFlash Block-Diffusion Speculative Decode Loop (+ Automatic Graphed K=1 Circuit Breaker)
    auto ensure_k1_graph = [&]() {
        if (dw.k1_graph_exec) return;
        DFlashK1Capture k1c;
        k1c.layer_to_slot = dw.h_layer_to_slot.data();
        k1c.n_capture_layers = (int)df.target_layer_ids.size();
        k1c.max_slots = dw.fc_chunk;
        k1c.d_ctx_hidden = dw.d_ctx_hidden;
        HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        dispatch_forward_pass(model, st, arch, true, true, nullptr, &k1c);
        HIP_CHECK(hipStreamEndCapture(s, &dw.k1_graph));
        HIP_CHECK(hipGraphInstantiate(&dw.k1_graph_exec, dw.k1_graph, nullptr, nullptr, 0));
    };
    if (cfg.auto_k1 && eff_max_k > 1) ensure_k1_graph();

    int start = n_prompt;
    int32_t cur_tok = first_tok;
    bool stopped = false;
    float ema_tau = 2.5f;
    int df_streak = 0;
    std::vector<int32_t> draft_toks(df.block_size, 0);
    std::vector<int32_t> block_ids(df.block_size, 0);

    while ((int)out_toks.size() < eff_n_predict && !stopped && start < max_ctx_limit) {
        int need_more = std::min(eff_n_predict - (int)out_toks.size(), max_ctx_limit - start);

        // Automatic Circuit Breaker: when rolling acceptance rate drops below breakeven (e.g. high-entropy
        // casual zh-TW prose), seamlessly burst in Graphed K=1 (~105 tok/s) while capturing 8-layer target
        // hidden states inside the hipGraph for 0-recompute Draft KV sync!
        if (cfg.auto_k1 && eff_max_k > 1 && df_streak >= 6 && ema_tau < cfg.k1_tau_thresh && need_more >= 4) {
            int burst = std::min({cfg.k1_burst, dw.fc_chunk, st.max_out_toks, need_more, dw.kv_cap - start});
            int32_t zero_step = 0;
            auto tk1_0 = std::chrono::high_resolution_clock::now();
            HIP_CHECK(hipMemcpyAsync(st.d_tok,  &cur_tok,   4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(st.d_pos,  &start,     4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(st.d_step, &zero_step, 4, hipMemcpyHostToDevice, s));
            int k1_done = 0;
            while (k1_done < burst && !stopped) {
                int sub = std::min({8, dw.max_block, burst - k1_done});
                for (int j = 0; j < sub; ++j) {
                    HIP_CHECK(hipGraphLaunch(dw.k1_graph_exec, s));
                }
                HIP_CHECK(hipMemcpyAsync(dw.h_toks_pin, st.d_out_toks + k1_done, (size_t)sub * 4, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                for (int j = 0; j < sub; ++j) {
                    int32_t next_t = dw.h_toks_pin[j];
                    k1_done++;
                    if (!stop_ids.empty() && is_stop_tok(next_t)) {
                        stopped_eos_id = next_t;
                        stopped = true;
                        break;
                    }
                    out_toks.push_back(next_t);
                    stats.total_produced++;
                    stats.k1_fallback_toks++;
                    if ((int)out_toks.size() >= eff_n_predict) break;
                }
                if ((int)out_toks.size() >= eff_n_predict) break;
            }
            if (!stopped && (int)out_toks.size() < eff_n_predict && k1_done > 0) {
                if (!dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, k1_done, start, s)) {
                    HIP_CHECK(hipStreamSynchronize(s));
                    return false;
                }
                HIP_CHECK(hipStreamSynchronize(s));
            }
            stats.k1_fallback_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tk1_0).count();
            if (!stopped && (int)out_toks.size() < eff_n_predict) {
                cur_tok = out_toks.back();
                start += k1_done;
                df_streak = 0;
                ema_tau = 1.75f;
            }
            continue;
        }

        int K_draft = std::min({eff_max_k, df.block_size, need_more, dw.kv_cap - start});
        int K_verify = 1;
        block_ids[0] = cur_tok;

        if (K_draft > 1) {
            auto td0 = std::chrono::high_resolution_clock::now();
            K_verify = dispatch_dflash_draft_block(
                model, df, pw, dw, cur_tok, start, K_draft, cfg,
                draft_toks.data(), nullptr, s);
            if (K_verify < 1) return false;
            stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
            for (int i = 1; i < K_verify; ++i) block_ids[i] = draft_toks[i - 1];
        }

        // Snapshot GDN state before verify block (if K_verify > 1)
        auto tv0 = std::chrono::high_resolution_clock::now();
        if (K_verify > 1) dispatch_dflash_snapshot_gdn(st, dw, s);

        HIP_CHECK(hipMemcpyAsync(dw.d_block_toks, block_ids.data(), (size_t)K_verify * 4, hipMemcpyHostToDevice, s));
        DFlashVerifyHook vhook;
        vhook.layer_to_slot = dw.h_layer_to_slot.data();
        vhook.n_capture_layers = (int)df.target_layer_ids.size();
        vhook.d_ctx_hidden = dw.d_ctx_hidden;
        vhook.capture_hidden = (eff_max_k > 1);
        vhook.record_gdn = (K_verify > 1);
        vhook.d_rec_qkv  = dw.d_rec_qkv.data();
        vhook.d_rec_g    = dw.d_rec_g.data();
        vhook.d_rec_beta = dw.d_rec_beta.data();
        vhook.all_logits = true;
        vhook.d_verify_logits = dw.d_verify_logits;

        dispatch_prefill_chunk(model, st, arch, pw, dw.d_block_toks, K_verify, start, false, nullptr, &vhook);
        dflash_logits_argmax_lse_stage1_kernel<<<dim3(256, K_verify), 256, 0, s>>>(
            dw.d_verify_logits, model.n_vocab, dw.d_part_m, dw.d_part_l, dw.d_part_idx);
        dflash_logits_argmax_lse_stage2_kernel<<<K_verify, 256, 0, s>>>(
            dw.d_part_m, dw.d_part_l, dw.d_part_idx, 256, dw.d_out_toks, nullptr);
        HIP_CHECK(hipMemcpyAsync(dw.h_toks_pin, dw.d_out_toks, (size_t)K_verify * 4, hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tv0).count();

        int acc = 0;
        while (acc < K_verify - 1 && block_ids[1 + acc] == dw.h_toks_pin[acc]) acc++;
        int32_t bonus = dw.h_toks_pin[acc];

        int produced = std::min(acc + 1, need_more);
        int emitted_now = 0;
        for (int k = 0; k < produced; ++k) {
            int32_t tok_k = (k < acc) ? block_ids[1 + k] : bonus;
            if (!stop_ids.empty() && is_stop_tok(tok_k)) {
                stopped_eos_id = tok_k;
                stopped = true;
                produced = k + 1;
                break;
            }
            out_toks.push_back(tok_k);
            emitted_now++;
        }

        stats.steps++;
        stats.total_produced += emitted_now;
        stats.total_verify_toks += K_verify;
        int hbin = std::min(32, std::max(1, produced));
        stats.hist[hbin]++;
        ema_tau = 0.75f * ema_tau + 0.25f * (float)produced;
        df_streak++;

        if ((int)out_toks.size() >= eff_n_predict || stopped) break;

        // Bit-exact GDN rollback + replay when produced < K_verify, and ingest accepted hidden states into Draft KV
        auto tr0 = std::chrono::high_resolution_clock::now();
        if (produced < K_verify) {
            dispatch_dflash_rollback_gdn(model, st, pw, dw, produced, K_verify, s);
        }
        if (eff_max_k > 1) {
            if (!dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, produced, start, s)) {
                HIP_CHECK(hipStreamSynchronize(s));
                return false;
            }
        }
        HIP_CHECK(hipStreamSynchronize(s));
        stats.rollback_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();

        cur_tok = out_toks.back();
        start += produced;
    }
    return true;
}

// Fast native 8-layer target hidden dumper for offline ZH-TW DFlash distillation (`train_dflash_zhtw.py`)!
// Reads comma-separated token sequences from `in_seq_path` (one sequence per line), runs RDNA 4 prefill,
// and writes compact binary `.dfbin`:
//   Header: magic="DFBF"(4B), version=1(u32), n_seqs(u32), n_cap(u32), hidden_size(u32), target_layer_ids[n_cap](i32)
//   Per seq: seq_len(u32), token_ids[seq_len](i32), hidden_f16[seq_len * n_cap * hidden_size](u16)
static bool run_dflash_dump_features(
        const RDNAModel & model, const RDNADFlashModel & df, InferenceState & st,
        const RDNAArchInfo & arch, PrefillWorkspace & pw, DFlashWorkspace & dw,
        const std::string & in_seq_path, const std::string & out_bin_path) {
    FILE * fin = fopen(in_seq_path.c_str(), "r");
    if (!fin) { fprintf(stderr, "[DFLASH-DUMP] Cannot open input sequence file: %s\n", in_seq_path.c_str()); return false; }
    std::vector<std::vector<int32_t>> seqs;
    std::string line;
    char buf[4096];
    while (fgets(buf, sizeof(buf), fin)) {
        line += buf;
        if (!line.empty() && line.back() == '\n') {
            std::vector<int32_t> seq;
            std::stringstream ss(line);
            std::string item;
            while (std::getline(ss, item, ',')) {
                size_t p0 = item.find_first_not_of(" \t\r\n");
                if (p0 == std::string::npos) continue;
                seq.push_back(atoi(item.c_str() + p0));
            }
            if (seq.size() >= 8) seqs.push_back(std::move(seq));
            line.clear();
        }
    }
    if (!line.empty()) {
        std::vector<int32_t> seq;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, ',')) {
            size_t p0 = item.find_first_not_of(" \t\r\n");
            if (p0 == std::string::npos) continue;
            seq.push_back(atoi(item.c_str() + p0));
        }
        if (seq.size() >= 8) seqs.push_back(std::move(seq));
    }
    fclose(fin);

    FILE * fout = fopen(out_bin_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "[DFLASH-DUMP] Cannot create output file: %s\n", out_bin_path.c_str()); return false; }

    uint32_t ver = 1, n_seqs = (uint32_t)seqs.size(), n_cap = (uint32_t)df.target_layer_ids.size(), hdim = (uint32_t)df.hidden_size;
    fwrite("DFBF", 1, 4, fout);
    fwrite(&ver, 4, 1, fout);
    fwrite(&n_seqs, 4, 1, fout);
    fwrite(&n_cap, 4, 1, fout);
    fwrite(&hdim, 4, 1, fout);
    std::vector<int32_t> lids(df.target_layer_ids.begin(), df.target_layer_ids.end());
    fwrite(lids.data(), 4, lids.size(), fout);

    size_t chunk_elems = (size_t)dw.fc_chunk * df.fc_in_dim;
    __half * d_ctx_f16 = nullptr;
    HIP_CHECK(hipMalloc(&d_ctx_f16, chunk_elems * sizeof(__half)));
    std::vector<uint16_t> h_ctx_f16(chunk_elems);

    int32_t * d_toks = nullptr;
    int d_toks_cap = 0;
    size_t total_toks = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (size_t si = 0; si < seqs.size(); ++si) {
        const auto & seq = seqs[si];
        int L = (int)seq.size();
        int need_p = (L + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE + 1;
        if (L <= 0 || need_p > st.max_pages) {
            fprintf(stderr, "[DFLASH-DUMP] ERROR: sequence #%zu length %d requires %d KV pages > max_pages=%d (use larger --max-ctx)\n",
                    si, L, need_p, st.max_pages);
            if (d_toks) HIP_CHECK(hipFree(d_toks));
            HIP_CHECK(hipFree(d_ctx_f16));
            fclose(fout);
            return false;
        }
        st.ensure_pages(need_p);
        st.reset(model);
        if (L > d_toks_cap) {
            if (d_toks) HIP_CHECK(hipFree(d_toks));
            d_toks_cap = std::max(L, 1024);
            HIP_CHECK(hipMalloc(&d_toks, (size_t)d_toks_cap * 4));
        }
        HIP_CHECK(hipMemcpy(d_toks, seq.data(), (size_t)L * 4, hipMemcpyHostToDevice));

        uint32_t uL = (uint32_t)L;
        fwrite(&uL, 4, 1, fout);
        fwrite(seq.data(), 4, L, fout);

        for (int pos0 = 0; pos0 < L; pos0 += dw.fc_chunk) {
            int take = std::min(dw.fc_chunk, L - pos0);
            DFlashVerifyHook phook;
            phook.layer_to_slot = dw.h_layer_to_slot.data();
            phook.n_capture_layers = (int)df.target_layer_ids.size();
            phook.d_ctx_hidden = dw.d_ctx_hidden;
            phook.capture_hidden = true;
            dispatch_prefill_chunk(model, st, arch, pw, d_toks + pos0, take, pos0, false, nullptr, &phook);
            size_t elems = (size_t)take * df.fc_in_dim;
            f32_to_f16_kernel<<<(int)((elems + 255) / 256), 256, 0, st.stream>>>(dw.d_ctx_hidden, d_ctx_f16, elems);
            HIP_CHECK(hipMemcpyAsync(h_ctx_f16.data(), d_ctx_f16, elems * 2, hipMemcpyDeviceToHost, st.stream));
            HIP_CHECK(hipStreamSynchronize(st.stream));
            fwrite(h_ctx_f16.data(), 2, elems, fout);
        }
        total_toks += (size_t)L;
    }

    double sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("DFLASH_DUMP_OK: seqs=%u total_toks=%zu time=%.2fs (%.1f tok/s) -> %s\n",
           n_seqs, total_toks, sec, sec > 0 ? total_toks / sec : 0.0, out_bin_path.c_str());

    if (d_toks) HIP_CHECK(hipFree(d_toks));
    HIP_CHECK(hipFree(d_ctx_f16));
    fclose(fout);
    return true;
}

static void capture_decode_graph(const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, bool record_tok, bool do_argmax = true) {
    if (st.graph_exec && st.graph_record_tok == record_tok && st.graph_do_argmax == do_argmax) return;
    if (st.graph_exec) { HIP_CHECK(hipGraphExecDestroy(st.graph_exec)); st.graph_exec = nullptr; }
    if (st.graph)      { HIP_CHECK(hipGraphDestroy(st.graph)); st.graph = nullptr; }
    HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
    dispatch_forward_pass(m, st, arch, record_tok, do_argmax, nullptr);
    HIP_CHECK(hipStreamEndCapture(st.stream, &st.graph));
    HIP_CHECK(hipGraphInstantiate(&st.graph_exec, st.graph, nullptr, nullptr, 0));
    st.graph_record_tok = record_tok;
    st.graph_do_argmax  = do_argmax;
}

static void capture_decode_nologit_graph(const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch) {
    if (st.graph_nologit_exec) return;
    HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
    dispatch_forward_pass(m, st, arch, false, false, nullptr, nullptr, false);
    HIP_CHECK(hipStreamEndCapture(st.stream, &st.graph_nologit));
    HIP_CHECK(hipGraphInstantiate(&st.graph_nologit_exec, st.graph_nologit, nullptr, nullptr, 0));
}

// ============================================================================
// Lossless MTP2 Speculative Decoding: Fused K=2 Trunk Verify + MTP Draft Step
// ============================================================================
// Exclusively used by the MTP speculative draft head (whose proposed tokens are
// losslessly verified by the full trunk with st.d_attn_focus), so omitting
// AttnFocusTable here is intentional and cannot alter sampled output distribution.
static inline void dispatch_fa_single_tok(
        const float * d_q, const float * d_k, const float * d_v,
        const float * q_norm_w, const float * k_norm_w,
        const int32_t * d_pos_ptr, float * d_q_rot, float * d_out,
        uint8_t ** d_page_table, InferenceState & st,
        const RDNAModel & m, const RDNAArchInfo & arch, hipStream_t s) {
    int gqa = m.n_head / m.n_head_kv;
    int gt  = choose_gqa_tile(gqa, arch.max_kv_gqa_tile);
    if (st.kv_mode == KV_Q8_0) {
        fa_qknorm_rope_kvstore_batch_kernel<0><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos_ptr, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        auto launch_q8 = [&]<int G>() {
            fa_decode_splitkv_q8_multi_kernel<1, G><<<dim3(m.n_head / G, FA_SPLIT_KV), dim3(32, 1), 0, s>>>(
                d_q_rot, (KVQ8HeadTok * const *)d_page_table, d_pos_ptr,
                st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv);
        };
        if      (gt == 6) launch_q8.template operator()<6>();
        else if (gt == 4) launch_q8.template operator()<4>();
        else if (gt == 3) launch_q8.template operator()<3>();
        else if (gt == 2) launch_q8.template operator()<2>();
        else              launch_q8.template operator()<1>();
        fa_splitkv_reduce_multi_kernel<false, 1><<<dim3(m.n_head, 1), 32, 0, s>>>(
            st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, d_q, d_pos_ptr, d_out, m.n_head);
    } else if (st.kv_mode == KV_RDNA2_K4) {
        fa_qknorm_rope_kvstore_batch_kernel<2><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos_ptr, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        auto launch_k4 = [&]<int G>() {
            fa_decode_splitkv_rdna_multi_kernel<true, 1, G><<<dim3(m.n_head / G, FA_SPLIT_KV), dim3(32, 1), 0, s>>>(
                d_q_rot, d_page_table, d_pos_ptr,
                st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv);
        };
        if      (gt == 6) launch_k4.template operator()<6>();
        else if (gt == 4) launch_k4.template operator()<4>();
        else if (gt == 3) launch_k4.template operator()<3>();
        else if (gt == 2) launch_k4.template operator()<2>();
        else              launch_k4.template operator()<1>();
        fa_splitkv_reduce_multi_kernel<true, 1><<<dim3(m.n_head, 1), 32, 0, s>>>(
            st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, d_q, d_pos_ptr, d_out, m.n_head);
    } else {
        fa_qknorm_rope_kvstore_batch_kernel<1><<<dim3(m.n_head + m.n_head_kv, 1), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos_ptr, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        auto launch_k2 = [&]<int G>() {
            fa_decode_splitkv_rdna_multi_kernel<false, 1, G><<<dim3(m.n_head / G, FA_SPLIT_KV), dim3(32, 1), 0, s>>>(
                d_q_rot, d_page_table, d_pos_ptr,
                st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, m.n_head, m.n_head_kv);
        };
        if      (gt == 6) launch_k2.template operator()<6>();
        else if (gt == 4) launch_k2.template operator()<4>();
        else if (gt == 3) launch_k2.template operator()<3>();
        else if (gt == 2) launch_k2.template operator()<2>();
        else              launch_k2.template operator()<1>();
        fa_splitkv_reduce_multi_kernel<true, 1><<<dim3(m.n_head, 1), 32, 0, s>>>(
            st.d_fa_part_m, st.d_fa_part_l, st.d_fa_part_o, d_q, d_pos_ptr, d_out, m.n_head);
    }
}

template <int K_TOK>
static inline bool dispatch_fa_multi_tok(
        const float * d_q, const float * d_k, const float * d_v,
        const float * q_norm_w, const float * k_norm_w,
        const int32_t * d_pos0, float * d_q_rot, float * d_out,
        Q8Blk128 * d_q8_out, int fa_idx,
        uint8_t ** d_page_table, InferenceState & st, MTPWorkspace & mw,
        const RDNAModel & m, const RDNAArchInfo & arch, hipStream_t s) {
    int gqa = m.n_head / m.n_head_kv;
    int gt  = choose_gqa_tile(gqa, arch.max_kv_gqa_tile);
    bool fused_fwht512  = (d_q8_out != nullptr && m.hadamard_block == 512  && (m.n_head % 2) == 0);
    bool fused_fwht1024 = (d_q8_out != nullptr && m.hadamard_block == 1024 && (m.n_head % 4) == 0);
    auto launch_reduce = [&]<bool ROT_V>() {
        if (fused_fwht512) {
            fa_splitkv_reduce_fwht512_q8_multi_kernel<ROT_V, K_TOK><<<dim3(m.n_head / 2, K_TOK), dim3(32, 4), 0, s>>>(
                mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, d_q, m.signs_gdn,
                d_pos0, d_q8_out, m.n_head);
        } else if (fused_fwht1024) {
            fa_splitkv_reduce_fwht1024_q8_multi_kernel<ROT_V, K_TOK><<<dim3(m.n_head / 4, K_TOK), dim3(32, 4), 0, s>>>(
                mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, d_q, m.signs_gdn,
                d_pos0, d_q8_out, m.n_head);
        } else {
            fa_splitkv_reduce_multi_kernel<ROT_V, K_TOK><<<dim3(m.n_head, K_TOK), 32, 0, s>>>(
                mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, d_q, d_pos0, d_out, m.n_head);
        }
    };
    if (st.kv_mode == KV_Q8_0) {
        fa_qknorm_rope_kvstore_batch_kernel<0><<<dim3(m.n_head + m.n_head_kv, K_TOK), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos0, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        dispatch_fa_splitkv_stage1<K_TOK, 0>(
            d_q_rot, d_page_table, d_pos0,
            mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, m.n_head, m.n_head_kv,
            st.d_attn_focus, fa_idx, arch, s);
        launch_reduce.template operator()<false>();
    } else if (st.kv_mode == KV_RDNA2_K4) {
        fa_qknorm_rope_kvstore_batch_kernel<2><<<dim3(m.n_head + m.n_head_kv, K_TOK), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos0, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        dispatch_fa_splitkv_stage1<K_TOK, 2>(
            d_q_rot, d_page_table, d_pos0,
            mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, m.n_head, m.n_head_kv,
            st.d_attn_focus, fa_idx, arch, s);
        launch_reduce.template operator()<true>();
    } else {
        fa_qknorm_rope_kvstore_batch_kernel<1><<<dim3(m.n_head + m.n_head_kv, K_TOK), 32, 0, s>>>(
            d_q, d_k, d_v, q_norm_w, k_norm_w, d_pos0, d_q_rot,
            d_page_table, m.n_head, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        dispatch_fa_splitkv_stage1<K_TOK, 1>(
            d_q_rot, d_page_table, d_pos0,
            mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, m.n_head, m.n_head_kv,
            st.d_attn_focus, fa_idx, arch, s);
        launch_reduce.template operator()<true>();
    }
    return fused_fwht512 || fused_fwht1024;
}

static void dispatch_trunk_k2_verify(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw) {
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    int q8e_stride = m.n_embd / 128;
    int q8g_stride = m.gdn_d_inner / 128;
    int q8f_stride = m.n_ff / 128;
    int key_dim    = m.gdn_num_k_heads * 128;

    dispatch_embed_inv_fwht(m, mw.d_toks2, 2, mw.d_x2, s, false);

    int gdn_idx = 0, fa_idx = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];
        if (!lw.is_fa) {
            dispatch_rmsnorm_fwht_q8<true>(m, mw.d_x2, lw.attn_norm, m.signs_embd, mw.d_x_norm2, mw.d_rms2, mw.d_q8_embd2, 2, s);

            if (lw.attn_qkv.type == RDNA_TYPE_PTQ1_0 && lw.attn_gate.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_qkv.M / 32, t1 = lw.attn_gate.M / 32;
                ptq1_0_gemv_multi_k2_kernel<PTQ1_MULTI_KWARPS, 2><<<t0 + t1, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_qkv.soa, lw.attn_gate.soa, nullptr,
                    mw.d_gdn_qkv2,  mw.d_gdn_qkv2  + m.gdn_conv_channels,
                    mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner,
                    nullptr, nullptr, t0, t1, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m.n_embd / 128);
            } else if (lw.attn_qkv.type == lw.attn_gate.type && is_rdna_v3_fmt(lw.attn_qkv.type) && lw.attn_qkv.K == lw.attn_gate.K) {
                dispatch_rdna_gemv_multi_k2(
                    lw.attn_qkv,  mw.d_gdn_qkv2,  mw.d_gdn_qkv2  + m.gdn_conv_channels,
                    lw.attn_gate, mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner,
                    nullptr, nullptr, nullptr, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m, s);
            } else {
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_qkv,  mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_gdn_qkv2,  mw.d_gdn_qkv2  + m.gdn_conv_channels, mw.d_splitk0, mw.d_splitk1, cu, s);
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner,       mw.d_splitk0, mw.d_splitk1, cu, s);
            }

            gdn_alpha_beta_k2_kernel<<<dim3(m.gdn_num_v_heads, 2), 256, 0, s>>>(
                mw.d_x_norm2, lw.ssm_beta_f16, lw.ssm_alpha_f16, lw.ssm_dt_bias, lw.ssm_a,
                mw.d_gdn_beta2, mw.d_gdn_g2, m.n_embd, m.gdn_num_v_heads);
            gdn_conv1d_silu_qk_l2_k2_kernel<<<m.gdn_conv_channels / 128, 128, 0, s>>>(
                mw.d_gdn_qkv2, lw.ssm_conv1d, st.d_conv_states[gdn_idx],
                mw.d_gdn_x1_all + (size_t)gdn_idx * m.gdn_conv_channels,
                mw.d_gdn_qkv_conv2, m.gdn_conv_channels, 2 * m.gdn_num_k_heads, m.rms_eps);
            gdn_recurrence_k2_kernel<<<dim3(m.gdn_num_v_heads, 8), dim3(32, 4), 0, s>>>(
                mw.d_gdn_qkv_conv2, mw.d_gdn_g2, mw.d_gdn_beta2,
                st.d_ssm_states[gdn_idx], mw.d_gdn_s_out2,
                mw.d_gdn_k1_all    + (size_t)gdn_idx * key_dim,
                mw.d_gdn_v1_all    + (size_t)gdn_idx * m.gdn_d_inner,
                mw.d_gdn_ge1_all   + (size_t)gdn_idx * m.gdn_num_v_heads,
                mw.d_gdn_beta1_all + (size_t)gdn_idx * m.gdn_num_v_heads,
                m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
            gdn_idx++;

            dispatch_gdn_norm_fwht_q8(m, mw.d_gdn_s_out2, mw.d_gdn_gate2, lw.ssm_norm, mw.d_gdn_norm_out2, mw.d_q8_gdn2, 2, s);
            dispatch_rdna_gemv_k2<GEMV_ADD_RESIDUAL>(lw.ssm_out, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, m,
                                                     mw.d_x2, mw.d_x2 + m.n_embd, mw.d_splitk0, mw.d_splitk1, cu, s);
        } else {
            dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, lw.attn_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 2, s);

            int q_dim = m.n_head * 512, kv_dim = m.n_head_kv * 256, fa_out_dim = m.n_head * 256;
            if (lw.attn_q.type == RDNA_TYPE_PTQ1_0 && lw.attn_k.type == RDNA_TYPE_PTQ1_0 && lw.attn_v.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_q.M / 32, t1 = lw.attn_k.M / 32, t2 = lw.attn_v.M / 32;
                ptq1_0_gemv_multi_k2_kernel<PTQ1_MULTI_KWARPS, 3><<<t0 + t1 + t2, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_q.soa, lw.attn_k.soa, lw.attn_v.soa,
                    mw.d_fa_q2, mw.d_fa_q2 + q_dim,
                    mw.d_fa_k2, mw.d_fa_k2 + kv_dim,
                    mw.d_fa_v2, mw.d_fa_v2 + kv_dim,
                    t0, t1, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m.n_embd / 128);
            } else if (lw.attn_q.type == lw.attn_k.type && lw.attn_q.type == lw.attn_v.type &&
                       is_rdna_v3_fmt(lw.attn_q.type) && lw.attn_q.K == lw.attn_k.K && lw.attn_q.K == lw.attn_v.K) {
                dispatch_rdna_gemv_multi_k2(
                    lw.attn_q,  mw.d_fa_q2, mw.d_fa_q2 + q_dim,
                    lw.attn_k,  mw.d_fa_k2, mw.d_fa_k2 + kv_dim,
                    &lw.attn_v, mw.d_fa_v2, mw.d_fa_v2 + kv_dim,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m, s);
            } else if (lw.attn_k.type == lw.attn_v.type && is_rdna_v3_fmt(lw.attn_k.type) && lw.attn_k.K == lw.attn_v.K) {
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_q, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_fa_q2, mw.d_fa_q2 + q_dim,  mw.d_splitk0, mw.d_splitk1, cu, s);
                dispatch_rdna_gemv_multi_k2(
                    lw.attn_k, mw.d_fa_k2, mw.d_fa_k2 + kv_dim,
                    lw.attn_v, mw.d_fa_v2, mw.d_fa_v2 + kv_dim,
                    nullptr, nullptr, nullptr, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m, s);
            } else {
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_q, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_fa_q2, mw.d_fa_q2 + q_dim,  mw.d_splitk0, mw.d_splitk1, cu, s);
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_k, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_fa_k2, mw.d_fa_k2 + kv_dim, mw.d_splitk0, mw.d_splitk1, cu, s);
                dispatch_rdna_gemv_k2<GEMV_STORE>(lw.attn_v, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                                  mw.d_fa_v2, mw.d_fa_v2 + kv_dim, mw.d_splitk0, mw.d_splitk1, cu, s);
            }

            bool fa_fused = dispatch_fa_multi_tok<2>(mw.d_fa_q2, mw.d_fa_k2, mw.d_fa_v2, lw.attn_q_norm, lw.attn_k_norm,
                                                     mw.d_pos2, mw.d_fa_q_rot2, mw.d_fa_out2,
                                                     mw.d_q8_gdn2, fa_idx,
                                                     st.d_page_tables[fa_idx], st, mw, m, arch, s);
            fa_idx++;

            if (!fa_fused) {
                dispatch_fwht_q8<true>(m, mw.d_fa_out2, nullptr, m.signs_gdn, nullptr, mw.d_q8_gdn2, fa_out_dim, 2, s);
            }
            dispatch_rdna_gemv_k2<GEMV_ADD_RESIDUAL>(lw.attn_output, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, m,
                                                     mw.d_x2, mw.d_x2 + m.n_embd, mw.d_splitk0, mw.d_splitk1, cu, s);
        }

        // Dense SwiGLU FFN (K=2 single weight read!)
        dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, lw.post_attn_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 2, s);

        if (lw.ffn_gate.type == RDNA_TYPE_PTQ1_0 && lw.ffn_up.type == RDNA_TYPE_PTQ1_0) {
            ptq1_0_ffn_swiglu_k2_kernel<PTQ1_MULTI_KWARPS><<<m.n_ff / 32, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                lw.ffn_gate.soa, lw.ffn_up.soa, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride,
                mw.d_ffn_mid2, mw.d_ffn_mid2 + m.n_ff, m.n_embd / 128);
        } else if (lw.ffn_gate.type == lw.ffn_up.type && is_rdna_v3_fmt(lw.ffn_gate.type) &&
                   lw.ffn_gate.M == lw.ffn_up.M && lw.ffn_gate.K == lw.ffn_up.K) {
            dispatch_rdna_ffn_swiglu_k2(lw.ffn_gate, lw.ffn_up, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride,
                                        m, mw.d_ffn_mid2, mw.d_ffn_mid2 + m.n_ff, s);
        } else {
            dispatch_rdna_gemv_k2<GEMV_STORE>(lw.ffn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                              mw.d_ffn_gate2, mw.d_ffn_gate2 + m.n_ff, mw.d_splitk0, mw.d_splitk1, cu, s);
            dispatch_rdna_gemv_k2<GEMV_STORE>(lw.ffn_up,   mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                              mw.d_ffn_up2,   mw.d_ffn_up2   + m.n_ff, mw.d_splitk0, mw.d_splitk1, cu, s);
            swiglu_mul_kernel<<<(2 * m.n_ff + 255) / 256, 256, 0, s>>>(mw.d_ffn_gate2, mw.d_ffn_up2, mw.d_ffn_mid2, 2 * m.n_ff);
        }

        dispatch_fwht_q8<true>(m, mw.d_ffn_mid2, nullptr, m.signs_ff, nullptr, mw.d_q8_ff2, m.n_ff, 2, s);
        dispatch_rdna_gemv_k2<GEMV_ADD_RESIDUAL>(lw.ffn_down, mw.d_q8_ff2, mw.d_q8_ff2 + q8f_stride, m,
                                                 mw.d_x2, mw.d_x2 + m.n_embd, mw.d_splitk0, mw.d_splitk1, cu, s);
    }

    // Output norm + Single-Pass K=2 LM Head + K=2 Argmax (mw.d_x2 retains exact pre-norm h_0, h_1!)
    dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, m.output_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 2, s);

    dispatch_rdna_gemv_k2<GEMV_STORE>(m.output_head, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, m,
                                      mw.d_logits2, mw.d_logits2 + m.n_vocab, nullptr, nullptr, cu, s);
    argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2,             m.n_vocab, mw.d_pv0, mw.d_pi0);
    argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2 + m.n_vocab, m.n_vocab, mw.d_pv1, mw.d_pi1);
    argmax_pair_stage2_kernel<<<2, 256, 0, s>>>(mw.d_pv0, mw.d_pi0, mw.d_pv1, mw.d_pi1, 256, mw.d_verify_out);
}

static void capture_trunk_k2_graph(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw) {
    if (mw.graph_k2_exec) return;
    HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
    dispatch_trunk_k2_verify(m, st, arch, mw);
    HIP_CHECK(hipStreamEndCapture(st.stream, &mw.graph_k2));
    HIP_CHECK(hipGraphInstantiate(&mw.graph_k2_exec, mw.graph_k2, nullptr, nullptr, 0));
}

// Run MTP layer for batch_k in {1, 2, 3}:
//   - Inputs: mw.d_mtp_toks2[0..batch_k-1], d_hidden_in[0..batch_k-1, n_embd], mw.d_mtp_pos2[0..batch_k-1]
//   - Populates MTP's 1-layer KV cache at mw.d_mtp_pos2[0..batch_k-1]
//   - If do_draft_head: runs mtp.norm -> FWHT-512 -> shared output_head -> argmax -> d_draft_out (default mw.d_mtp_draft[0])!
static void dispatch_mtp_step(
        const RDNAModel & m, const RDNAMTPModel & mtp, InferenceState & st,
        const RDNAArchInfo & arch, MTPWorkspace & mw,
        const float * d_hidden_in, int batch_k, bool do_draft_head,
        int32_t * d_draft_out_opt = nullptr, bool do_lm_head = true) {
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    int q8e_stride  = m.n_embd / 128;
    int q82d_stride = (2 * m.n_embd) / 128;
    int fa_out_dim  = m.n_head * 256;
    int q8o_stride  = fa_out_dim / 128;
    int q8f_stride  = m.n_ff / 128;
    int q_dim = m.n_head * 512, kv_dim = m.n_head_kv * 256;

    // 1. Embed token(s) via trunk's token_embd + Inv-FWHT-512/1024 -> mw.d_mtp_embd2
    dispatch_embed_inv_fwht(m, mw.d_mtp_toks2, batch_k, mw.d_mtp_embd2, s, false);

    // 2. RMSNorm(embd, pre_fc_norm_embd) || RMSNorm(hidden, pre_fc_norm_hidden) -> unrotated Q8 [2*n_embd]
    rmsnorm_scale_batched_f32_kernel<false><<<batch_k, 256, 0, s>>>(
        mw.d_mtp_embd2, mtp.pre_fc_norm_embd,   nullptr, mw.d_mtp_rms_e2, m.n_embd, m.rms_eps);
    rmsnorm_scale_batched_f32_kernel<false><<<batch_k, 256, 0, s>>>(
        d_hidden_in,    mtp.pre_fc_norm_hidden, nullptr, mw.d_mtp_rms_h2, m.n_embd, m.rms_eps);
    mtp_concat_norm_to_q8_kernel<<<dim3(q82d_stride, batch_k), 128, 0, s>>>(
        mw.d_mtp_embd2, d_hidden_in, mtp.pre_fc_norm_embd, mtp.pre_fc_norm_hidden,
        mw.d_mtp_rms_e2, mw.d_mtp_rms_h2, mw.d_mtp_q8_2d2, m.n_embd);

    auto run_mtp_gemv = [&]<int OUT_MODE>(const RDNAMatrix & mat, const Q8Blk128 * q8, int q8_s, float * dst, int d_s) {
        if      (batch_k == 3) dispatch_rdna_gemv_k3<OUT_MODE>(mat, q8, q8 + q8_s, q8 + 2 * q8_s, m, dst, dst + d_s, dst + 2 * d_s, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        else if (batch_k == 2) dispatch_rdna_gemv_k2<OUT_MODE>(mat, q8, q8 + q8_s, m, dst, dst + d_s, mw.d_splitk0, mw.d_splitk1, cu, s);
        else                   dispatch_rdna_gemv<OUT_MODE>(mat, q8, m, dst, mw.d_splitk0, cu, s);
    };

    // 3. mtp.fc: [5120, 10240] -> mw.d_mtp_x2
    run_mtp_gemv.template operator()<GEMV_STORE>(mtp.fc, mw.d_mtp_q8_2d2, q82d_stride, mw.d_mtp_x2, m.n_embd);

    // 4. MTP Full-Attention layer (mtp.layers.0) using MTP's own 1-layer paged KV cache!
    rmsnorm_scale_batched_f32_kernel<false><<<batch_k, 256, 0, s>>>(
        mw.d_mtp_x2, mtp.attn_norm, nullptr, mw.d_rms2, m.n_embd, m.rms_eps);
    unrotated_to_q8_kernel<true><<<dim3(q8e_stride, batch_k), 128, 0, s>>>(
        mw.d_mtp_x2, mtp.attn_norm, mw.d_rms2, mw.d_q8_embd2, m.n_embd);

    run_mtp_gemv.template operator()<GEMV_STORE>(mtp.attn_k, mw.d_q8_embd2, q8e_stride, mw.d_fa_k2, kv_dim);
    run_mtp_gemv.template operator()<GEMV_STORE>(mtp.attn_v, mw.d_q8_embd2, q8e_stride, mw.d_fa_v2, kv_dim);

    auto launch_kv_only = [&](int b) {
        const float * kb = mw.d_fa_k2 + (size_t)b * kv_dim;
        const float * vb = mw.d_fa_v2 + (size_t)b * kv_dim;
        if      (st.kv_mode == KV_Q8_0)     fa_kv_only_store_single_kernel<0><<<m.n_head_kv, 32, 0, s>>>(kb, vb, mtp.attn_k_norm, mw.d_mtp_pos2 + b, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        else if (st.kv_mode == KV_RDNA2_K4) fa_kv_only_store_single_kernel<2><<<m.n_head_kv, 32, 0, s>>>(kb, vb, mtp.attn_k_norm, mw.d_mtp_pos2 + b, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        else                                fa_kv_only_store_single_kernel<1><<<m.n_head_kv, 32, 0, s>>>(kb, vb, mtp.attn_k_norm, mw.d_mtp_pos2 + b, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
    };

    if (!do_draft_head) {
        // Warmup-only: only K/V cache is persistent across tokens -> skip Q, FA, attn_output & FFN (~6x faster!)
        for (int b = 0; b < batch_k; ++b) launch_kv_only(b);
        return;
    }

    // Store earlier slot(s) KV-only (0 Q, 0 FA!), and run Q/FA/O/FFN/LMHead strictly for last slot!
    for (int b = 0; b < batch_k - 1; ++b) launch_kv_only(b);

    int last_b = batch_k - 1;
    const Q8Blk128 * q8_last = mw.d_q8_embd2 + (size_t)last_b * q8e_stride;
    float * last_x = mw.d_mtp_x2 + (size_t)last_b * m.n_embd;

    dispatch_rdna_gemv<GEMV_STORE>(mtp.attn_q, q8_last, m, mw.d_fa_q2, mw.d_splitk0, cu, s);
    dispatch_fa_single_tok(mw.d_fa_q2, mw.d_fa_k2 + (size_t)last_b * kv_dim, mw.d_fa_v2 + (size_t)last_b * kv_dim,
                           mtp.attn_q_norm, mtp.attn_k_norm, mw.d_mtp_pos2 + last_b,
                           mw.d_fa_q_rot2, mw.d_fa_out2,
                           mw.d_page_table, st, m, arch, s);
    unrotated_to_q8_kernel<false><<<dim3(q8o_stride, 1), 128, 0, s>>>(
        mw.d_fa_out2, nullptr, nullptr, mw.d_q8_gdn2, fa_out_dim);
    dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(mtp.attn_output, mw.d_q8_gdn2, m, last_x, mw.d_splitk0, cu, s);

    // 5. MTP SwiGLU FFN (unrotated Q4I, last slot only!)
    rmsnorm_scale_batched_f32_kernel<false><<<1, 256, 0, s>>>(
        last_x, mtp.post_attn_norm, nullptr, mw.d_rms2, m.n_embd, m.rms_eps);
    unrotated_to_q8_kernel<true><<<dim3(q8e_stride, 1), 128, 0, s>>>(
        last_x, mtp.post_attn_norm, mw.d_rms2, mw.d_q8_embd2, m.n_embd);

    dispatch_rdna_gemv<GEMV_STORE>(mtp.ffn_gate, mw.d_q8_embd2, m, mw.d_ffn_gate2, mw.d_splitk0, cu, s);
    dispatch_rdna_gemv<GEMV_STORE>(mtp.ffn_up,   mw.d_q8_embd2, m, mw.d_ffn_up2,   mw.d_splitk0, cu, s);
    swiglu_mul_kernel<<<(m.n_ff + 255) / 256, 256, 0, s>>>(mw.d_ffn_gate2, mw.d_ffn_up2, mw.d_ffn_mid2, m.n_ff);
    unrotated_to_q8_kernel<false><<<dim3(q8f_stride, 1), 128, 0, s>>>(
        mw.d_ffn_mid2, nullptr, nullptr, mw.d_q8_ff2, m.n_ff);
    dispatch_rdna_gemv<GEMV_ADD_RESIDUAL>(mtp.ffn_down, mw.d_q8_ff2, m, last_x, mw.d_splitk0, cu, s);
    if (!do_lm_head) return;

    // 6. Final MTP Norm + FWHT-512/1024 + Shared Trunk LM Head (FR-Spec 65K Subset or Full 248K) -> mw.d_mtp_draft[0/1]
    rmsnorm_scale_generic_kernel<false><<<1, 256, 0, s>>>(last_x, mtp.norm, nullptr, st.d_rms_scale, m.n_embd, m.rms_eps);
    dispatch_fwht_q8<false>(m, last_x, mtp.norm, m.signs_embd, st.d_rms_scale, st.d_q8_embd, m.n_embd, 1, s);
    if (mw.use_fr_spec) {
        dispatch_rdna_gemv_subset(m.output_head, st.d_q8_embd, mw.d_draft_tiles, MTPWorkspace::DRAFT_SUB_TILES, m, mw.d_draft_logits, s);
        argmax_subset_stage1_kernel<<<256, 256, 0, s>>>(mw.d_draft_logits, mw.d_draft_tiles, MTPWorkspace::DRAFT_SUB_VOCAB, st.d_part_val, st.d_part_idx);
        argmax_pair_stage2_kernel<<<1, 256, 0, s>>>(st.d_part_val, st.d_part_idx, nullptr, nullptr, 256, d_draft_out_opt ? d_draft_out_opt : mw.d_mtp_draft);
    } else {
        dispatch_rdna_gemv<GEMV_STORE>(m.output_head, st.d_q8_embd, m, st.d_logits, nullptr, cu, s);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(st.d_logits, m.n_vocab, st.d_part_val, st.d_part_idx);
        argmax_pair_stage2_kernel<<<1, 256, 0, s>>>(st.d_part_val, st.d_part_idx, nullptr, nullptr, 256, d_draft_out_opt ? d_draft_out_opt : mw.d_mtp_draft);
    }
}

static void dispatch_minicpm5_trunk_k3_verify(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw,
        bool compute_logits = true) {
    st.wake_cpu_moe();
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    int n256_embd  = m.n_embd / 256;
    int q8e_stride = m.n_embd / 128;
    int q_dim      = m.n_head * m.head_dim;
    int kv_dim     = m.n_head_kv * m.head_dim;
    int q8g_stride = q_dim / 128;
    int q8f_stride = m.n_ff / 128;
    int gqa        = m.n_head / m.n_head_kv;
    int gt128      = (gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
    int norm_blk   = (m.n_embd >= 2048) ? 512 : 256;
    size_t sk_stride_f = (size_t)(mw.d_splitk1 - mw.d_splitk0);
    bool sk_uniform = (mw.d_splitk2 - mw.d_splitk1 == mw.d_splitk1 - mw.d_splitk0);
    bool q8_embd_ready = false;

    dispatch_mcpm_embed(m, mw.d_toks2, 3, mw.d_x2, s);

    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];

        if (!q8_embd_ready) {
            mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 3), norm_blk, 0, s>>>(
                mw.d_x2, lw.attn_norm, nullptr, mw.d_q8_embd2, m.n_embd, m.rms_eps);
        }
        q8_embd_ready = false;

        if (lw.attn_q.type == RDNA_TYPE_Q4_K && lw.attn_gate.type == RDNA_TYPE_Q4_K &&
            lw.attn_k.type == RDNA_TYPE_Q4_K && (lw.attn_v.type == RDNA_TYPE_Q4_K || lw.attn_v.type == RDNA_TYPE_Q6_K)) {
            int t0 = lw.attn_q.M / 32, t1 = lw.attn_gate.M / 32, t2 = lw.attn_k.M / 32, t3 = lw.attn_v.M / 32;
            if (lw.attn_v.type == RDNA_TYPE_Q4_K) {
                mcpm_qkv_gate_q4k_k3_kernel<2, RDNA_TYPE_Q4_K><<<t0 + t1 + t2 + t3, dim3(32, 2), 0, s>>>(
                    lw.attn_q.soa, lw.attn_gate.soa, lw.attn_k.soa, lw.attn_v.soa,
                    mw.d_fa_q2, mw.d_fa_gate2, mw.d_fa_k2, mw.d_fa_v2,
                    t0, t1, t2, q_dim, q_dim, kv_dim, kv_dim,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, n256_embd);
            } else {
                mcpm_qkv_gate_q4k_k3_kernel<2, RDNA_TYPE_Q6_K><<<t0 + t1 + t2 + t3, dim3(32, 2), 0, s>>>(
                    lw.attn_q.soa, lw.attn_gate.soa, lw.attn_k.soa, lw.attn_v.soa,
                    mw.d_fa_q2, mw.d_fa_gate2, mw.d_fa_k2, mw.d_fa_v2,
                    t0, t1, t2, q_dim, q_dim, kv_dim, kv_dim,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, n256_embd);
            }
        } else {
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_q,    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_fa_q2,    mw.d_fa_q2    + q_dim,  mw.d_fa_q2    + 2 * q_dim,  mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_fa_gate2, mw.d_fa_gate2 + q_dim,  mw.d_fa_gate2 + 2 * q_dim,  mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_k,    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_fa_k2,    mw.d_fa_k2    + kv_dim, mw.d_fa_k2    + 2 * kv_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_v,    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_fa_v2,    mw.d_fa_v2    + kv_dim, mw.d_fa_v2    + 2 * kv_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        }

        fa_rope128_kvstore_q8_kernel<true><<<dim3(m.n_head + m.n_head_kv, 3), 32, 0, s>>>(
            mw.d_fa_q2, mw.d_fa_k2, mw.d_fa_v2, mw.d_pos2, 0, mw.d_fa_q_rot2,
            (KVQ8HeadTok128 * const *)st.d_page_tables[il], m.n_head, m.n_head_kv, m.rope_freq_base);
        auto launch_fa128_k3 = [&]<int G>() {
            fa_decode_splitkv_q8_128_multi_kernel<3, G, 2><<<dim3(m.n_head / G, FA_SPLIT_KV), dim3(32, 6), 0, s>>>(
                mw.d_fa_q_rot2, (KVQ8HeadTok128 * const *)st.d_page_tables[il], mw.d_pos2,
                mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, m.n_head, m.n_head_kv,
                st.d_attn_focus, il);
        };
        if      (gt128 == 4) launch_fa128_k3.template operator()<4>();
        else if (gt128 == 2) launch_fa128_k3.template operator()<2>();
        else                 launch_fa128_k3.template operator()<1>();
        fa_splitkv_reduce_128_gate_q8_multi_kernel<3><<<dim3(m.n_head, 3), dim3(32, 4), 0, s>>>(
            mw.d_fa_part_m3, mw.d_fa_part_l3, mw.d_fa_part_o3, mw.d_fa_gate2, mw.d_pos2, mw.d_q8_gdn2, m.n_head);

        bool post_norm_done = false;
        if (sk_uniform && (lw.attn_output.type == RDNA_TYPE_Q4_K || lw.attn_output.type == RDNA_TYPE_Q6_K) &&
            (lw.attn_output.K / 256) >= 8) {
            int n_tiles_o = lw.attn_output.M / 32;
            int n256_o    = lw.attn_output.K / 256;
            if (lw.attn_output.type == RDNA_TYPE_Q4_K) {
                kquant_gemv_k3_kernel<RDNA_TYPE_Q4_K, 2, GEMV_ADD_RESIDUAL, 4><<<dim3(n_tiles_o, 4), dim3(32, 2), 0, s>>>(
                    lw.attn_output.soa, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, mw.d_q8_gdn2 + 2 * q8g_stride,
                    mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, n256_o);
            } else {
                kquant_gemv_k3_kernel<RDNA_TYPE_Q6_K, 2, GEMV_ADD_RESIDUAL, 4><<<dim3(n_tiles_o, 4), dim3(32, 2), 0, s>>>(
                    lw.attn_output.soa, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, mw.d_q8_gdn2 + 2 * q8g_stride,
                    mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, n256_o);
            }
            if (lw.is_moe) {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<4, true><<<dim3(1, 3), norm_blk, 0, s>>>(
                    mw.d_splitk0, sk_stride_f, mw.d_x2,
                    lw.post_attn_norm, mw.d_x_norm2, mw.d_q8_embd2, m.n_embd, m.rms_eps);
            } else {
                mcpm_split_reduce_add_rmsnorm_q8_kernel<4, false><<<dim3(1, 3), norm_blk, 0, s>>>(
                    mw.d_splitk0, sk_stride_f, mw.d_x2,
                    lw.post_attn_norm, nullptr, mw.d_q8_embd2, m.n_embd, m.rms_eps);
            }
            post_norm_done = true;
        } else {
            dispatch_rdna_gemv_k3<GEMV_ADD_RESIDUAL>(lw.attn_output, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, mw.d_q8_gdn2 + 2 * q8g_stride, m,
                mw.d_x2, mw.d_x2 + m.n_embd, mw.d_x2 + 2 * m.n_embd, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        }

        if (!lw.is_moe) {
            if (!post_norm_done) {
                mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 3), norm_blk, 0, s>>>(
                    mw.d_x2, lw.post_attn_norm, nullptr, mw.d_q8_embd2, m.n_embd, m.rms_eps);
            }
            if (lw.ffn_gate.type == RDNA_TYPE_Q4_K && lw.ffn_up.type == RDNA_TYPE_Q4_K) {
                mcpm_dense_swiglu_q8_k3_kernel<RDNA_TYPE_Q4_K, 4><<<m.n_ff / 32, dim3(32, 4), 0, s>>>(
                    lw.ffn_gate.soa, lw.ffn_up.soa,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride,
                    mw.d_q8_ff2, m.n_ff, n256_embd);
            } else if (lw.ffn_gate.type == RDNA_TYPE_Q6_K && lw.ffn_up.type == RDNA_TYPE_Q6_K) {
                mcpm_dense_swiglu_q8_k3_kernel<RDNA_TYPE_Q6_K, 4><<<m.n_ff / 32, dim3(32, 4), 0, s>>>(
                    lw.ffn_gate.soa, lw.ffn_up.soa,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride,
                    mw.d_q8_ff2, m.n_ff, n256_embd);
            } else {
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.ffn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_ffn_gate2, mw.d_ffn_gate2 + m.n_ff, mw.d_ffn_gate2 + 2 * m.n_ff, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.ffn_up, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_ffn_up2, mw.d_ffn_up2 + m.n_ff, mw.d_ffn_up2 + 2 * m.n_ff, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                swiglu_mul_kernel<<<(3 * m.n_ff + 255) / 256, 256, 0, s>>>(mw.d_ffn_gate2, mw.d_ffn_up2, mw.d_ffn_mid2, 3 * m.n_ff);
                unrotated_to_q8_kernel<false><<<dim3(q8f_stride, 3), 128, 0, s>>>(mw.d_ffn_mid2, nullptr, nullptr, mw.d_q8_ff2, m.n_ff);
            }
            dispatch_rdna_gemv_k3<GEMV_ADD_RESIDUAL>(lw.ffn_down, mw.d_q8_ff2, mw.d_q8_ff2 + q8f_stride, mw.d_q8_ff2 + 2 * q8f_stride, m,
                mw.d_x2, mw.d_x2 + m.n_embd, mw.d_x2 + 2 * m.n_embd, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        } else {
            if (!post_norm_done) {
                mcpm_rmsnorm_q8_fused_kernel<true><<<dim3(1, 3), norm_blk, 0, s>>>(
                    mw.d_x2, lw.post_attn_norm, mw.d_x_norm2, mw.d_q8_embd2, m.n_embd, m.rms_eps);
            }
            mcpm_moe_router_gemv_kernel<<<dim3(m.n_expert, 3), dim3(32, 4), 0, s>>>(
                mw.d_x_norm2, lw.ffn_gate_inp, mw.d_router_logits3, m.n_embd, m.n_expert);
            mcpm_moe_topk_select_kernel<<<3, 32, 0, s>>>(
                mw.d_router_logits3, lw.exp_probs_b, mw.d_moe_idx3, mw.d_moe_w3,
                m.n_expert, m.n_expert_used, m.expert_weights_norm, m.expert_weights_scale);
            MoECpuMailbox * d_mb = (lw.n_cpu_experts > 0 && st.cpu_moe) ? st.cpu_moe->d_mb : nullptr;
            if (d_mb != nullptr) {
                mcpm_moe_signal_cpu_kernel<<<1, 256, 0, s>>>(
                    d_mb, mw.d_moe_idx3, mw.d_moe_w3, mw.d_q8_embd2, il, 3, m.n_expert_used, m.n_embd);
            }
            dispatch_mcpm_moe_gu_q8(lw, m, mw.d_moe_idx3, mw.d_q8_embd2, mw.d_q8_moe3, 3, s);
            const float * next_nw = (il + 1 < m.n_layer) ? m.layers[il + 1].attn_norm : m.output_norm;
            dispatch_mcpm_moe_down_q8(lw, m, mw.d_moe_idx3, mw.d_moe_w3, mw.d_q8_moe3, mw.d_splitk0, mw.d_x2, 3, s,
                                      next_nw, mw.d_q8_embd2, d_mb);
            q8_embd_ready = true;
        }
    }

    if (compute_logits) {
        if (!q8_embd_ready) {
            mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 3), norm_blk, 0, s>>>(
                mw.d_x2, m.output_norm, nullptr, mw.d_q8_embd2, m.n_embd, m.rms_eps);
        }
        dispatch_rdna_gemv_k3<GEMV_STORE>(m.output_head, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
            mw.d_logits2, mw.d_logits2 + m.n_vocab, mw.d_logits2 + 2 * m.n_vocab, nullptr, nullptr, nullptr, cu, s);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2,                 m.n_vocab, mw.d_pv0, mw.d_pi0);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2 + m.n_vocab,     m.n_vocab, mw.d_pv1, mw.d_pi1);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2 + 2 * m.n_vocab, m.n_vocab, mw.d_pv2, mw.d_pi2);
        argmax_triple_stage2_kernel<<<3, 256, 0, s>>>(mw.d_pv0, mw.d_pi0, mw.d_pv1, mw.d_pi1, mw.d_pv2, mw.d_pi2, 256, mw.d_verify_out);
    }
}

// ============================================================================
// Lossless MTP3 (K=3) Trunk Verify + Chained 2-Step Greedy Draft Graphs!
// ============================================================================
static void dispatch_trunk_k3_verify(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw,
        bool compute_logits = true) {
    if (m.is_minicpm5_moe) {
        dispatch_minicpm5_trunk_k3_verify(m, st, arch, mw, compute_logits);
        return;
    }
    hipStream_t s = st.stream;
    int cu = arch.cu_count;
    int q8e_stride = m.n_embd / 128;
    int q8g_stride = m.gdn_d_inner / 128;
    int q8f_stride = m.n_ff / 128;
    int key_dim    = m.gdn_num_k_heads * 128;

    dispatch_embed_inv_fwht(m, mw.d_toks2, 3, mw.d_x2, s, false);

    int gdn_idx = 0, fa_idx = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];
        if (!lw.is_fa) {
            dispatch_rmsnorm_fwht_q8<true>(m, mw.d_x2, lw.attn_norm, m.signs_embd, mw.d_x_norm2, mw.d_rms2, mw.d_q8_embd2, 3, s);

            if (lw.attn_qkv.type == RDNA_TYPE_PTQ1_0 && lw.attn_gate.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_qkv.M / 32, t1 = lw.attn_gate.M / 32;
                ptq1_0_gemv_multi_k3_kernel<PTQ1_MULTI_KWARPS, 2><<<t0 + t1, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_qkv.soa, lw.attn_gate.soa, nullptr,
                    mw.d_gdn_qkv2,  mw.d_gdn_qkv2  + m.gdn_conv_channels, mw.d_gdn_qkv2  + 2 * m.gdn_conv_channels,
                    mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner,       mw.d_gdn_gate2 + 2 * m.gdn_d_inner,
                    nullptr, nullptr, nullptr, t0, t1,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m.n_embd / 128);
            } else if (lw.attn_qkv.type == lw.attn_gate.type && is_rdna_v3_fmt(lw.attn_qkv.type) && lw.attn_qkv.K == lw.attn_gate.K) {
                dispatch_rdna_gemv_multi_k3(
                    lw.attn_qkv,  mw.d_gdn_qkv2,  mw.d_gdn_qkv2  + m.gdn_conv_channels, mw.d_gdn_qkv2  + 2 * m.gdn_conv_channels,
                    lw.attn_gate, mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner,       mw.d_gdn_gate2 + 2 * m.gdn_d_inner,
                    nullptr, nullptr, nullptr, nullptr,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m, s);
            } else {
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_qkv, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_gdn_qkv2, mw.d_gdn_qkv2 + m.gdn_conv_channels, mw.d_gdn_qkv2 + 2 * m.gdn_conv_channels,
                    mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_gdn_gate2, mw.d_gdn_gate2 + m.gdn_d_inner, mw.d_gdn_gate2 + 2 * m.gdn_d_inner,
                    mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            }

            gdn_alpha_beta_k3_kernel<<<dim3(m.gdn_num_v_heads, 2), 256, 0, s>>>(
                mw.d_x_norm2, lw.ssm_beta_f16, lw.ssm_alpha_f16, lw.ssm_dt_bias, lw.ssm_a,
                mw.d_gdn_beta2, mw.d_gdn_g2, m.n_embd, m.gdn_num_v_heads);
            gdn_conv1d_silu_qk_l2_k3_kernel<<<m.gdn_conv_channels / 128, 128, 0, s>>>(
                mw.d_gdn_qkv2, lw.ssm_conv1d, st.d_conv_states[gdn_idx],
                mw.d_gdn_x1_all + (size_t)gdn_idx * m.gdn_conv_channels,
                mw.d_gdn_x2_all + (size_t)gdn_idx * m.gdn_conv_channels,
                mw.d_gdn_qkv_conv2, m.gdn_conv_channels, 2 * m.gdn_num_k_heads, m.rms_eps);
            gdn_recurrence_k3_kernel<<<dim3(m.gdn_num_v_heads, 8), dim3(32, 4), 0, s>>>(
                mw.d_gdn_qkv_conv2, mw.d_gdn_g2, mw.d_gdn_beta2,
                st.d_ssm_states[gdn_idx], mw.d_gdn_s_out2,
                mw.d_gdn_k1_all + (size_t)gdn_idx * key_dim,       mw.d_gdn_v1_all + (size_t)gdn_idx * m.gdn_d_inner,
                mw.d_gdn_ge1_all + (size_t)gdn_idx * m.gdn_num_v_heads, mw.d_gdn_beta1_all + (size_t)gdn_idx * m.gdn_num_v_heads,
                mw.d_gdn_k2_all + (size_t)gdn_idx * key_dim,       mw.d_gdn_v2_all + (size_t)gdn_idx * m.gdn_d_inner,
                mw.d_gdn_ge2_all + (size_t)gdn_idx * m.gdn_num_v_heads, mw.d_gdn_beta2_all + (size_t)gdn_idx * m.gdn_num_v_heads,
                m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
            gdn_idx++;

            dispatch_gdn_norm_fwht_q8(m, mw.d_gdn_s_out2, mw.d_gdn_gate2, lw.ssm_norm, mw.d_gdn_norm_out2, mw.d_q8_gdn2, 3, s);
            dispatch_rdna_gemv_k3<GEMV_ADD_RESIDUAL>(lw.ssm_out, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, mw.d_q8_gdn2 + 2 * q8g_stride, m,
                mw.d_x2, mw.d_x2 + m.n_embd, mw.d_x2 + 2 * m.n_embd, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        } else {
            dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, lw.attn_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 3, s);

            int q_dim = m.n_head * 512, kv_dim = m.n_head_kv * 256, fa_out_dim = m.n_head * 256;
            if (lw.attn_q.type == RDNA_TYPE_PTQ1_0 && lw.attn_k.type == RDNA_TYPE_PTQ1_0 && lw.attn_v.type == RDNA_TYPE_PTQ1_0) {
                int t0 = lw.attn_q.M / 32, t1 = lw.attn_k.M / 32, t2 = lw.attn_v.M / 32;
                ptq1_0_gemv_multi_k3_kernel<PTQ1_MULTI_KWARPS, 3><<<t0 + t1 + t2, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                    lw.attn_q.soa, lw.attn_k.soa, lw.attn_v.soa,
                    mw.d_fa_q2, mw.d_fa_q2 + q_dim,  mw.d_fa_q2 + 2 * q_dim,
                    mw.d_fa_k2, mw.d_fa_k2 + kv_dim, mw.d_fa_k2 + 2 * kv_dim,
                    mw.d_fa_v2, mw.d_fa_v2 + kv_dim, mw.d_fa_v2 + 2 * kv_dim,
                    t0, t1, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m.n_embd / 128);
            } else if (lw.attn_q.type == lw.attn_k.type && lw.attn_q.type == lw.attn_v.type &&
                       is_rdna_v3_fmt(lw.attn_q.type) && lw.attn_q.K == lw.attn_k.K && lw.attn_q.K == lw.attn_v.K) {
                dispatch_rdna_gemv_multi_k3(
                    lw.attn_q,  mw.d_fa_q2, mw.d_fa_q2 + q_dim,  mw.d_fa_q2 + 2 * q_dim,
                    lw.attn_k,  mw.d_fa_k2, mw.d_fa_k2 + kv_dim, mw.d_fa_k2 + 2 * kv_dim,
                    &lw.attn_v, mw.d_fa_v2, mw.d_fa_v2 + kv_dim, mw.d_fa_v2 + 2 * kv_dim,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m, s);
            } else if (lw.attn_k.type == lw.attn_v.type && is_rdna_v3_fmt(lw.attn_k.type) && lw.attn_k.K == lw.attn_v.K) {
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_q, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_fa_q2, mw.d_fa_q2 + q_dim, mw.d_fa_q2 + 2 * q_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                dispatch_rdna_gemv_multi_k3(
                    lw.attn_k, mw.d_fa_k2, mw.d_fa_k2 + kv_dim, mw.d_fa_k2 + 2 * kv_dim,
                    lw.attn_v, mw.d_fa_v2, mw.d_fa_v2 + kv_dim, mw.d_fa_v2 + 2 * kv_dim,
                    nullptr, nullptr, nullptr, nullptr,
                    mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m, s);
            } else {
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_q, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_fa_q2, mw.d_fa_q2 + q_dim, mw.d_fa_q2 + 2 * q_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_k, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_fa_k2, mw.d_fa_k2 + kv_dim, mw.d_fa_k2 + 2 * kv_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
                dispatch_rdna_gemv_k3<GEMV_STORE>(lw.attn_v, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                    mw.d_fa_v2, mw.d_fa_v2 + kv_dim, mw.d_fa_v2 + 2 * kv_dim, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            }

            bool fa_fused = dispatch_fa_multi_tok<3>(mw.d_fa_q2, mw.d_fa_k2, mw.d_fa_v2, lw.attn_q_norm, lw.attn_k_norm,
                                                     mw.d_pos2, mw.d_fa_q_rot2, mw.d_fa_out2,
                                                     mw.d_q8_gdn2, fa_idx,
                                                     st.d_page_tables[fa_idx], st, mw, m, arch, s);
            fa_idx++;

            if (!fa_fused) {
                dispatch_fwht_q8<true>(m, mw.d_fa_out2, nullptr, m.signs_gdn, nullptr, mw.d_q8_gdn2, fa_out_dim, 3, s);
            }
            dispatch_rdna_gemv_k3<GEMV_ADD_RESIDUAL>(lw.attn_output, mw.d_q8_gdn2, mw.d_q8_gdn2 + q8g_stride, mw.d_q8_gdn2 + 2 * q8g_stride, m,
                mw.d_x2, mw.d_x2 + m.n_embd, mw.d_x2 + 2 * m.n_embd, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
        }

        dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, lw.post_attn_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 3, s);

        if (lw.ffn_gate.type == RDNA_TYPE_PTQ1_0 && lw.ffn_up.type == RDNA_TYPE_PTQ1_0) {
            ptq1_0_ffn_swiglu_k3_kernel<PTQ1_MULTI_KWARPS><<<m.n_ff / 32, dim3(32, PTQ1_MULTI_KWARPS), 0, s>>>(
                lw.ffn_gate.soa, lw.ffn_up.soa,
                mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride,
                mw.d_ffn_mid2, mw.d_ffn_mid2 + m.n_ff, mw.d_ffn_mid2 + 2 * m.n_ff, m.n_embd / 128);
        } else if (lw.ffn_gate.type == lw.ffn_up.type && is_rdna_v3_fmt(lw.ffn_gate.type) &&
                   lw.ffn_gate.M == lw.ffn_up.M && lw.ffn_gate.K == lw.ffn_up.K) {
            dispatch_rdna_ffn_swiglu_k3(
                lw.ffn_gate, lw.ffn_up,
                mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride,
                m, mw.d_ffn_mid2, mw.d_ffn_mid2 + m.n_ff, mw.d_ffn_mid2 + 2 * m.n_ff, s);
        } else {
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.ffn_gate, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_ffn_gate2, mw.d_ffn_gate2 + m.n_ff, mw.d_ffn_gate2 + 2 * m.n_ff, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            dispatch_rdna_gemv_k3<GEMV_STORE>(lw.ffn_up, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
                mw.d_ffn_up2, mw.d_ffn_up2 + m.n_ff, mw.d_ffn_up2 + 2 * m.n_ff, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
            swiglu_mul_kernel<<<(3 * m.n_ff + 255) / 256, 256, 0, s>>>(mw.d_ffn_gate2, mw.d_ffn_up2, mw.d_ffn_mid2, 3 * m.n_ff);
        }

        dispatch_fwht_q8<true>(m, mw.d_ffn_mid2, nullptr, m.signs_ff, nullptr, mw.d_q8_ff2, m.n_ff, 3, s);
        dispatch_rdna_gemv_k3<GEMV_ADD_RESIDUAL>(lw.ffn_down, mw.d_q8_ff2, mw.d_q8_ff2 + q8f_stride, mw.d_q8_ff2 + 2 * q8f_stride, m,
            mw.d_x2, mw.d_x2 + m.n_embd, mw.d_x2 + 2 * m.n_embd, mw.d_splitk0, mw.d_splitk1, mw.d_splitk2, cu, s);
    }

    if (compute_logits) {
        dispatch_rmsnorm_fwht_q8<false>(m, mw.d_x2, m.output_norm, m.signs_embd, nullptr, mw.d_rms2, mw.d_q8_embd2, 3, s);

        dispatch_rdna_gemv_k3<GEMV_STORE>(m.output_head, mw.d_q8_embd2, mw.d_q8_embd2 + q8e_stride, mw.d_q8_embd2 + 2 * q8e_stride, m,
            mw.d_logits2, mw.d_logits2 + m.n_vocab, mw.d_logits2 + 2 * m.n_vocab, nullptr, nullptr, nullptr, cu, s);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2,                 m.n_vocab, mw.d_pv0, mw.d_pi0);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2 + m.n_vocab,     m.n_vocab, mw.d_pv1, mw.d_pi1);
        argmax_stage1_kernel<<<256, 256, 0, s>>>(mw.d_logits2 + 2 * m.n_vocab, m.n_vocab, mw.d_pv2, mw.d_pi2);
        argmax_triple_stage2_kernel<<<3, 256, 0, s>>>(mw.d_pv0, mw.d_pi0, mw.d_pv1, mw.d_pi1, mw.d_pv2, mw.d_pi2, 256, mw.d_verify_out);
    }
}

static void capture_trunk_k3_graph(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw) {
    if (mw.graph_k3_exec) return;
    HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
    dispatch_trunk_k3_verify(m, st, arch, mw, true);
    HIP_CHECK(hipStreamEndCapture(st.stream, &mw.graph_k3));
    HIP_CHECK(hipGraphInstantiate(&mw.graph_k3_exec, mw.graph_k3, nullptr, nullptr, 0));
}

static void capture_trunk_k3_nologit_graph(
        const RDNAModel & m, InferenceState & st, const RDNAArchInfo & arch, MTPWorkspace & mw) {
    if (mw.graph_k3_nologit_exec) return;
    HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
    dispatch_trunk_k3_verify(m, st, arch, mw, false);
    HIP_CHECK(hipStreamEndCapture(st.stream, &mw.graph_k3_nologit));
    HIP_CHECK(hipGraphInstantiate(&mw.graph_k3_nologit_exec, mw.graph_k3_nologit, nullptr, nullptr, 0));
}

static inline void dispatch_gdn_commit_steps(
        const RDNAModel & m, InferenceState & st, MTPWorkspace & mw, int n_acc, hipStream_t s) {
    if (st.n_gdn_layers == 0) return;
    if (n_acc == 1) {
        gdn_commit_step1_conv_all_kernel<<<dim3((m.gdn_conv_channels + 255) / 256, st.n_gdn_layers), 256, 0, s>>>(
            st.d_conv_state_ptrs, mw.d_gdn_x1_all, m.gdn_conv_channels);
        gdn_commit_step1_ssm_all_kernel<<<dim3(m.gdn_num_v_heads, 8, st.n_gdn_layers), dim3(32, 4), 0, s>>>(
            st.d_ssm_state_ptrs, mw.d_gdn_k1_all, mw.d_gdn_v1_all, mw.d_gdn_ge1_all, mw.d_gdn_beta1_all,
            m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
    } else if (n_acc == 2) {
        gdn_commit_step12_conv_all_kernel<<<dim3((m.gdn_conv_channels + 255) / 256, st.n_gdn_layers), 256, 0, s>>>(
            st.d_conv_state_ptrs, mw.d_gdn_x1_all, mw.d_gdn_x2_all, m.gdn_conv_channels);
        gdn_commit_step12_ssm_all_kernel<<<dim3(m.gdn_num_v_heads, 8, st.n_gdn_layers), dim3(32, 4), 0, s>>>(
            st.d_ssm_state_ptrs,
            mw.d_gdn_k1_all, mw.d_gdn_v1_all, mw.d_gdn_ge1_all, mw.d_gdn_beta1_all,
            mw.d_gdn_k2_all, mw.d_gdn_v2_all, mw.d_gdn_ge2_all, mw.d_gdn_beta2_all,
            m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
    }
}

static void dispatch_mtp3_commit_and_draft_greedy(
        const RDNAModel & m, const RDNAMTPModel & mtp, InferenceState & st,
        const RDNAArchInfo & arch, MTPWorkspace & mw, int n_acc) {
    hipStream_t s = st.stream;
    dispatch_gdn_commit_steps(m, st, mw, n_acc, s);
    int bk = n_acc + 1;
    // Step 1: commit earlier KV-only slot(s) + draft d1 into mw.d_mtp_draft[0]
    dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_x2, bk, true, mw.d_mtp_draft + 0, true);
    // Step 2: chain (h_mtp1, d1, pos_last+1) ON GPU -> draft d2 into mw.d_mtp_draft[1] (0 CPU sync!)
    mtp_chain_draft2_setup_kernel<<<1, 1, 0, s>>>(mw.d_mtp_draft + 0, mw.d_mtp_pos2 + n_acc, mw.d_mtp_toks2, mw.d_mtp_pos2);
    dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * m.n_embd, 1, true, mw.d_mtp_draft + 1, true);
}

static void capture_mtp3_graphs(
        const RDNAModel & m, const RDNAMTPModel & mtp, InferenceState & st,
        const RDNAArchInfo & arch, MTPWorkspace & mw) {
    auto cap_one = [&](hipGraph_t & g, hipGraphExec_t & ge, auto && fn) {
        if (ge) return;
        HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
        fn();
        HIP_CHECK(hipStreamEndCapture(st.stream, &g));
        HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    };
    cap_one(mw.graph_mtp3_acc0, mw.graph_mtp3_acc0_exec, [&]() { dispatch_mtp3_commit_and_draft_greedy(m, mtp, st, arch, mw, 0); });
    cap_one(mw.graph_mtp3_acc1, mw.graph_mtp3_acc1_exec, [&]() { dispatch_mtp3_commit_and_draft_greedy(m, mtp, st, arch, mw, 1); });
    cap_one(mw.graph_mtp3_acc2, mw.graph_mtp3_acc2_exec, [&]() { dispatch_mtp3_commit_and_draft_greedy(m, mtp, st, arch, mw, 2); });

    // Split Step-1 & Step-2 MTP3 graphs for Grammar-Constrained & Stochastic (temp > 0) MTP3!
    auto cap_s1 = [&](hipGraph_t & g, hipGraphExec_t & ge, int n_acc) {
        cap_one(g, ge, [&]() {
            dispatch_gdn_commit_steps(m, st, mw, n_acc, st.stream);
            dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_x2, n_acc + 1, true, mw.d_mtp_draft + 0, true);
        });
    };
    auto cap_s2 = [&](hipGraph_t & g, hipGraphExec_t & ge, int n_acc) {
        cap_one(g, ge, [&]() {
            dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * m.n_embd, 1, true, mw.d_mtp_draft + 1, true);
        });
    };
    cap_s1(mw.graph_mtp3_s1_acc0, mw.graph_mtp3_s1_acc0_exec, 0);
    cap_s1(mw.graph_mtp3_s1_acc1, mw.graph_mtp3_s1_acc1_exec, 1);
    cap_s1(mw.graph_mtp3_s1_acc2, mw.graph_mtp3_s1_acc2_exec, 2);
    cap_s2(mw.graph_mtp3_s2_acc0, mw.graph_mtp3_s2_acc0_exec, 0);
    cap_s2(mw.graph_mtp3_s2_acc1, mw.graph_mtp3_s2_acc1_exec, 1);
    cap_s2(mw.graph_mtp3_s2_acc2, mw.graph_mtp3_s2_acc2_exec, 2);
}

// Batched WMMA MTP KV Prefill Warmup (+0.00 MiB VRAM, aliases dead pw.d_stage_slab!)
// Replaces N/2 sequential dispatch_mtp_step calls (~200 ms / 512 toks) with 3 batched WMMA GEMMs (~0.7 ms)!
static void dispatch_mtp_kv_prefill_chunk(
        const RDNAModel & m, const RDNAMTPModel & mtp, InferenceState & st,
        const RDNAArchInfo & arch, PrefillWorkspace & pw, MTPWorkspace & mw,
        const int32_t * d_mtp_toks, const int32_t * h_mtp_toks,
        const float * d_hidden_in, int n_warm, int pos0) {
    if (n_warm <= 0) return;
    hipStream_t s = st.stream;
    if (arch.has_hw_fp8 && n_warm >= 4 && pw.d_stage_slab != nullptr && n_warm <= pw.max_chunk) {
        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        int kv_dim = m.n_head_kv * 256;
        int w2 = 2 * m.n_embd;
        size_t off = 0;
        auto resv = [&](size_t nb) -> uint8_t * { uint8_t * p = pw.d_stage_slab + off; off += a256(nb); return p; };
        float  * d_embd = (float  *)resv((size_t)n_warm * m.n_embd * 4);
        float  * d_mx   = (float  *)resv((size_t)n_warm * m.n_embd * 4);
        float  * d_mk   = (float  *)resv((size_t)n_warm * kv_dim * 4);
        float  * d_mv   = (float  *)resv((size_t)n_warm * kv_dim * 4);
        float  * d_rmse = (float  *)resv((size_t)n_warm * 4);
        float  * d_rmsh = (float  *)resv((size_t)n_warm * 4);
        int8_t * d_xi8  = (int8_t *)resv((size_t)n_warm * w2);
        float  * d_xsc  = (float  *)resv((size_t)(w2 / 64) * n_warm * 4);

        dispatch_embed_inv_fwht(m, d_mtp_toks, n_warm, d_embd, s, true);
        batched_rmsnorm_scale_kernel<false><<<n_warm, 256, 0, s>>>(d_embd,      mtp.pre_fc_norm_embd,   nullptr, d_rmse, m.n_embd, m.rms_eps);
        batched_rmsnorm_scale_kernel<false><<<n_warm, 256, 0, s>>>(d_hidden_in, mtp.pre_fc_norm_hidden, nullptr, d_rmsh, m.n_embd, m.rms_eps);
        batched_mtp_concat_norm_to_i8_g64_kernel<<<dim3(w2 / 256, n_warm), 128, 0, s>>>(
            d_embd, d_hidden_in, mtp.pre_fc_norm_embd, mtp.pre_fc_norm_hidden, d_rmse, d_rmsh, d_xi8, d_xsc, m.n_embd, n_warm);
        auto launch_mtp_wmma = [&](const RDNAMatrix & mat, float * dst) {
            dim3 gr((mat.M + 127) / 128, (n_warm + 63) / 64);
            if (mat.type == RDNA_TYPE_Q4_0) {
                fused_q4_0_wmma_i8_gemm_kernel<<<gr, 128, 0, s>>>(mat.soa, d_xi8, d_xsc, dst, mat.M, n_warm, mat.K, false);
            } else {
                fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4I, true><<<gr, 128, 0, s>>>(mat.soa, nullptr, d_xi8, d_xsc, dst, mat.M, n_warm, mat.K, mat.t_scale, false);
            }
        };
        launch_mtp_wmma(mtp.fc, d_mx);

        batched_rmsnorm_scale_kernel<false><<<n_warm, 256, 0, s>>>(d_mx, mtp.attn_norm, nullptr, d_rmse, m.n_embd, m.rms_eps);
        batched_unrotated_to_i8_g64_kernel<true><<<dim3(m.n_embd / 256, n_warm), 128, 0, s>>>(
            d_mx, mtp.attn_norm, d_rmse, d_xi8, d_xsc, m.n_embd, n_warm);
        launch_mtp_wmma(mtp.attn_k, d_mk);
        launch_mtp_wmma(mtp.attn_v, d_mv);

        if      (st.kv_mode == KV_Q8_0)     batched_fa_kv_only_store_kernel<0><<<dim3(m.n_head_kv, n_warm), 32, 0, s>>>(d_mk, d_mv, mtp.attn_k_norm, pos0, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        else if (st.kv_mode == KV_RDNA2_K4) batched_fa_kv_only_store_kernel<2><<<dim3(m.n_head_kv, n_warm), 32, 0, s>>>(d_mk, d_mv, mtp.attn_k_norm, pos0, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        else                                batched_fa_kv_only_store_kernel<1><<<dim3(m.n_head_kv, n_warm), 32, 0, s>>>(d_mk, d_mv, mtp.attn_k_norm, pos0, mw.d_page_table, m.n_head_kv, m.rope_freq_base, m.rms_eps);
        return;
    }
    // Portable fallback for RDNA 2/3/3.5 or n_warm < 4 (already 6x faster via KV-only dispatch_mtp_step!)
    for (int t = 0; t < n_warm; ) {
        int bk = (t + 1 < n_warm) ? 2 : 1;
        int32_t m_toks[2] = { h_mtp_toks[t], (bk == 2) ? h_mtp_toks[t + 1] : 0 };
        int32_t m_pos[2]  = { pos0 + t, pos0 + t + 1 };
        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, m_toks, bk * 4, hipMemcpyHostToDevice, s));
        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  m_pos,  bk * 4, hipMemcpyHostToDevice, s));
        dispatch_mtp_step(m, mtp, st, arch, mw, d_hidden_in + (size_t)t * m.n_embd, bk, false);
        t += bk;
    }
}

static void capture_mtp_graphs(
        const RDNAModel & m, const RDNAMTPModel & mtp, InferenceState & st,
        const RDNAArchInfo & arch, MTPWorkspace & mw) {
    if (!mw.graph_mtp_acc_exec) {
        HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
        gdn_commit_step1_conv_all_kernel<<<dim3((m.gdn_conv_channels + 255) / 256, st.n_gdn_layers), 256, 0, st.stream>>>(
            st.d_conv_state_ptrs, mw.d_gdn_x1_all, m.gdn_conv_channels);
        gdn_commit_step1_ssm_all_kernel<<<dim3(m.gdn_num_v_heads, 8, st.n_gdn_layers), dim3(32, 4), 0, st.stream>>>(
            st.d_ssm_state_ptrs,
            mw.d_gdn_k1_all, mw.d_gdn_v1_all, mw.d_gdn_ge1_all, mw.d_gdn_beta1_all,
            m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads);
        dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_x2, 2, true);
        HIP_CHECK(hipStreamEndCapture(st.stream, &mw.graph_mtp_acc));
        HIP_CHECK(hipGraphInstantiate(&mw.graph_mtp_acc_exec, mw.graph_mtp_acc, nullptr, nullptr, 0));
    }
    if (!mw.graph_mtp_rej_exec) {
        HIP_CHECK(hipStreamBeginCapture(st.stream, hipStreamCaptureModeGlobal));
        dispatch_mtp_step(m, mtp, st, arch, mw, mw.d_x2, 1, true);
        HIP_CHECK(hipStreamEndCapture(st.stream, &mw.graph_mtp_rej));
        HIP_CHECK(hipGraphInstantiate(&mw.graph_mtp_rej_exec, mw.graph_mtp_rej, nullptr, nullptr, 0));
    }
}

#include "rdna_daemon.cuh"

// ============================================================================
// Unit Tests: Verify ALL 4 Formats (150, 151, 152, 153) + Embed Lookup vs CPU!
// ============================================================================
static float host_decode_e4m4_rel(uint8_t sc) {
    if (sc == 0) return 0.0f;
    uint32_t bits = ((uint32_t)sc << 19) + (119u << 23);
    float f; memcpy(&f, &bits, 4); return f;
}

static void cpu_fwht512(float * a) {
    for (int st = 256; st >= 1; st >>= 1)
        for (int b = 0; b < 512; b += st * 2)
            for (int i = 0; i < st; ++i) { float u = a[b+i], v = a[b+i+st]; a[b+i] = u+v; a[b+i+st] = u-v; }
    float inv = 1.0f / sqrtf(512.0f);
    for (int i = 0; i < 512; ++i) a[i] *= inv;
}

static bool run_unit_tests(const RDNAArchInfo & arch) {
    printf("=== rdna9070.exe Unit Tests (ALL 6 Formats + K=2/K=3 + Deterministic SPLIT_K + Inv-FWHT-512 Embed) ===\n");
    srand(2026);
    const int M = 128, K = 512, n256 = K / 256;
    const float t_scale = 0.0125f;

    std::vector<Q8Blk128> h_q8(K / 128);
    std::vector<float> x_deq(K);
    for (int kb = 0; kb < K / 128; ++kb) {
        for (int sk = 0; sk < 4; ++sk) {
            __half dh = __float2half(0.01f + 0.002f * (rand() % 8));
            float d8 = __half2float(dh);
            int isum = 0;
            for (int w = 0; w < 8; ++w) {
                uint32_t word = 0;
                for (int b = 0; b < 4; ++b) {
                    int8_t q = (int8_t)((rand() % 181) - 90);
                    isum += q; word |= ((uint32_t)(uint8_t)q << (8 * b));
                    x_deq[kb * 128 + sk * 32 + w * 4 + b] = d8 * (float)q;
                }
                h_q8[kb].q[sk * 8 + w] = (int32_t)word;
            }
            h_q8[kb].ds[sk] = __halves2half2(dh, __short_as_half((short)isum));
        }
    }

    std::vector<uint32_t> h_lut32(32), h_sh16(16);
    for (int i = 0; i < 32; ++i)
        h_lut32[i] = (uint32_t)(uint8_t)(int8_t)((rand()%32)-16) | ((uint32_t)(uint8_t)(int8_t)((rand()%32)-16)<<8) |
                     ((uint32_t)(uint8_t)(int8_t)((rand()%32)-16)<<16) | ((uint32_t)(uint8_t)(int8_t)((rand()%32)-16)<<24);
    for (int i = 0; i < 16; ++i)
        h_sh16[i] = (uint32_t)(rand()%16) | ((uint32_t)(rand()%16)<<8) | ((uint32_t)(rand()%16)<<16) | ((uint32_t)(rand()%16)<<24);

    Q8Blk128 *d_q8; float *d_y; uint32_t *d_lut32, *d_sh16;
    HIP_CHECK(hipMalloc(&d_q8, h_q8.size() * sizeof(Q8Blk128)));
    HIP_CHECK(hipMalloc(&d_y, M * 4));
    HIP_CHECK(hipMalloc(&d_lut32, 32 * 4)); HIP_CHECK(hipMalloc(&d_sh16, 16 * 4));
    HIP_CHECK(hipMemcpy(d_q8, h_q8.data(), h_q8.size() * sizeof(Q8Blk128), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_lut32, h_lut32.data(), 32 * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sh16, h_sh16.data(), 16 * 4, hipMemcpyHostToDevice));

    // Test RDNA-Q4I (type 153) + Embed lookup for ALL 4 formats!
    std::vector<float> h_signs(K);
    for (int i = 0; i < K; ++i) h_signs[i] = (rand() & 1) ? 1.0f : -1.0f;
    float *d_signs, *d_emb_out; int32_t *d_tok;
    HIP_CHECK(hipMalloc(&d_signs, K * 4)); HIP_CHECK(hipMalloc(&d_emb_out, K * 4)); HIP_CHECK(hipMalloc(&d_tok, 4));
    HIP_CHECK(hipMemcpy(d_signs, h_signs.data(), K * 4, hipMemcpyHostToDevice));
    int32_t tok_id = 7; HIP_CHECK(hipMemcpy(d_tok, &tok_id, 4, hipMemcpyHostToDevice));

    const int8_t q3g_lut[8] = { -127, -79, -45, -15, 15, 45, 79, 127 };
    auto fill_g32_blk = [&](uint32_t fmt, uint32_t * blk, float t_sc, auto && on_val) {
        uint32_t sc0 = 0, sc1 = 0, zp0 = 0, zp1 = 0;
        for (int h8 = 0; h8 < 8; ++h8) {
            uint8_t sc = (uint8_t)(0x58 + (rand() % 0x28));
            if (h8 < 4) sc0 |= ((uint32_t)sc << (8 * h8)); else sc1 |= ((uint32_t)sc << (8 * (h8 - 4)));
            float dw = host_decode_e4m4_rel(sc) * t_sc;
            int g = h8 >> 1, half = h8 & 1;
            if (fmt == RDNA_TYPE_Q4A) {
                uint8_t zu = (uint8_t)(rand() % 121); // [0..120]
                if (h8 < 4) zp0 |= ((uint32_t)zu << (8 * h8)); else zp1 |= ((uint32_t)zu << (8 * (h8 - 4)));
                float zf = (float)zu * 0.125f;
                for (int ww = 0; ww < 4; ++ww) {
                    uint32_t p = 0;
                    for (int qi = 0; qi < 2; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                        uint32_t q = rand() % 16; p |= (q << (l4 * 8 + qi * 4));
                        on_val(h8 * 32 + (ww * 2 + qi) * 4 + l4, ((float)q - zf) * dw);
                    }
                    blk[g * 8 + half * 4 + ww] = p;
                }
            } else if (fmt == RDNA_TYPE_Q6I) {
                uint32_t lo[4] = {0,0,0,0}, hi[2] = {0,0};
                for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                    uint32_t u = rand() % 64;
                    lo[q8 >> 1] |= ((u & 0xFu) << (l4 * 8 + (q8 & 1) * 4));
                    hi[q8 >> 2] |= (((u >> 4) & 0x3u) << (l4 * 8 + (q8 & 3) * 2));
                    on_val(h8 * 32 + q8 * 4 + l4, ((float)u - 32.0f) * dw);
                }
                int base = g * 12 + half * 6;
                for (int k = 0; k < 4; ++k) blk[base + k] = lo[k];
                blk[base + 4] = hi[0]; blk[base + 5] = hi[1];
            } else if (fmt == RDNA_TYPE_Q5A) {
                uint8_t zu = (uint8_t)(rand() % 125); // [0..124]
                if (h8 < 4) zp0 |= ((uint32_t)zu << (8 * h8)); else zp1 |= ((uint32_t)zu << (8 * (h8 - 4)));
                float zf = (float)zu * 0.25f;
                uint32_t lo[4] = {0,0,0,0}, hi = 0;
                for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                    uint32_t u = rand() % 32;
                    lo[q8 >> 1] |= ((u & 0xFu) << (l4 * 8 + (q8 & 1) * 4));
                    hi |= (((u >> 4) & 0x1u) << (l4 * 8 + q8));
                    on_val(h8 * 32 + q8 * 4 + l4, ((float)u - zf) * dw);
                }
                int base = g * 10 + half * 5;
                for (int k = 0; k < 4; ++k) blk[base + k] = lo[k];
                blk[base + 4] = hi;
            } else { // RDNA_TYPE_Q3A
                uint8_t zu = (uint8_t)(rand() % 113); // [0..112]
                if (h8 < 4) zp0 |= ((uint32_t)zu << (8 * h8)); else zp1 |= ((uint32_t)zu << (8 * (h8 - 4)));
                float zf = (float)zu * 0.0625f;
                uint32_t s[8] = {0,0,0,0,0,0,0,0};
                for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                    uint32_t u = rand() % 8; s[q8] |= (u << (8 * l4));
                    on_val(h8 * 32 + q8 * 4 + l4, ((float)u - zf) * dw);
                }
                int base = g * 6 + half * 3;
                blk[base + 0] = s[0] | (s[1] << 3) | ((s[6] & 0x03030303u) << 6);
                blk[base + 1] = s[2] | (s[3] << 3) | (((s[6] >> 2) & 0x01010101u) << 6) | ((s[7] & 0x01010101u) << 7);
                blk[base + 2] = s[4] | (s[5] << 3) | (((s[7] >> 1) & 0x03030303u) << 6);
            }
        }
        int nc = (fmt == RDNA_TYPE_Q4A) ? 32 : (fmt == RDNA_TYPE_Q6I ? 48 : (fmt == RDNA_TYPE_Q5A ? 40 : 24));
        blk[nc + 0] = sc0; blk[nc + 1] = sc1;
        if (fmt != RDNA_TYPE_Q6I) { blk[nc + 2] = zp0; blk[nc + 3] = zp1; }
    };
    auto repack_any = [](int nw, uint32_t * d_src, uint32_t * d_dst, int rows, int nb256) {
        dim3 bl(32, 4), gr(rows / 32, (nb256 + 3) / 4);
        if      (nw == 13) repack_words_to_soa_kernel<13><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 17) repack_words_to_soa_kernel<17><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 25) repack_words_to_soa_kernel<25><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 28) repack_words_to_soa_kernel<28><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 36) repack_words_to_soa_kernel<36><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 44) repack_words_to_soa_kernel<44><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 50) repack_words_to_soa_kernel<50><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else if (nw == 65) repack_words_to_soa_kernel<65><<<gr, bl>>>(d_src, d_dst, rows, nb256);
        else               repack_words_to_soa_kernel<33><<<gr, bl>>>(d_src, d_dst, rows, nb256);
    };
    for (uint32_t fmt : {RDNA_TYPE_V4_64, RDNA_TYPE_Q2U, RDNA_TYPE_S4_8B, RDNA_TYPE_Q4I, RDNA_TYPE_Q3G_PERM, RDNA_TYPE_Q8I, RDNA_TYPE_Q4A, RDNA_TYPE_Q6I, RDNA_TYPE_Q5A, RDNA_TYPE_Q3A}) {
        int nw = rdna_words_per_256(fmt);
        std::vector<uint32_t> h_raw(M * n256 * nw, 0);
        std::vector<float> y_ref(M, 0.0f);
        std::vector<float> row7_rot(K, 0.0f);
        for (int r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int kb = 0; kb < n256; ++kb) {
                uint32_t * blk = &h_raw[(r * n256 + kb) * nw];
                if (fmt >= RDNA_TYPE_Q4A && fmt <= RDNA_TYPE_Q3A) {
                    fill_g32_blk(fmt, blk, t_scale, [&](int local_k, float wv) {
                        int ci = kb * 256 + local_k;
                        acc += (double)wv * (double)x_deq[ci];
                        if (r == tok_id) row7_rot[ci] = wv;
                    });
                    continue;
                }
                uint32_t sc4 = 0;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc = (uint8_t)(0x70 + (rand() % 0x20));
                    sc4 |= ((uint32_t)sc << (8 * g));
                    float dw = host_decode_e4m4_rel(sc) * t_scale;
                    if (fmt == RDNA_TYPE_V4_64) {
                        uint32_t w0=0, w1=0, w2=0;
                        for (int c = 0; c < 16; ++c) {
                            uint32_t idx = rand() % 32, sgn = rand() & 1;
                            if (c < 6) w0 |= (idx << (5*c)); else if (c < 12) w1 |= (idx << (5*(c-6))); else w2 |= (idx << (5*(c-12)));
                            if (c < 12) w2 |= (sgn << (20+c)); else if (c < 14) w0 |= (sgn << (30+c-12)); else w1 |= (sgn << (30+c-14));
                            for (int j = 0; j < 4; ++j) {
                                int8_t bv = (int8_t)((h_lut32[idx] >> (8*j)) & 0xFF);
                                float wv = (sgn ? -1.0f : 1.0f) * (2.0f * bv + 1.0f) * dw;
                                int ci = kb*256 + g*64 + c*4 + j;
                                acc += (double)wv * (double)x_deq[ci];
                                if (r == tok_id) row7_rot[ci] = wv;
                            }
                        }
                        blk[g*3+0]=w0; blk[g*3+1]=w1; blk[g*3+2]=w2;
                    } else if (fmt == RDNA_TYPE_Q2U) {
                        for (int ww = 0; ww < 4; ++ww) {
                            uint32_t p = 0;
                            for (int qi = 0; qi < 4; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                uint32_t q = rand() % 4; p |= (q << (l4*8 + qi*2));
                                float wv = (2.0f * q - 3.0f) * dw;
                                int ci = kb*256 + g*64 + (ww*4+qi)*4 + l4;
                                acc += (double)wv * (double)x_deq[ci];
                                if (r == tok_id) row7_rot[ci] = wv;
                            }
                            blk[g*4+ww] = p;
                        }
                    } else if (fmt == RDNA_TYPE_S4_8B) {
                        for (int ww = 0; ww < 4; ++ww) {
                            uint32_t p = 0;
                            for (int b = 0; b < 4; ++b) {
                                uint8_t sh = rand()%16, s4 = rand()%16; p |= ((uint32_t)(sh | (s4<<4)) << (8*b));
                                for (int j = 0; j < 4; ++j) {
                                    uint8_t bv = (uint8_t)((h_sh16[sh] >> (8*j)) & 0xFF);
                                    float wv = (((s4>>j)&1) ? -1.0f : 1.0f) * (2.0f * bv + 1.0f) * dw;
                                    int ci = kb*256 + g*64 + (ww*4+b)*4 + j;
                                    acc += (double)wv * (double)x_deq[ci];
                                    if (r == tok_id) row7_rot[ci] = wv;
                                }
                            }
                            blk[g*4+ww] = p;
                        }
                    } else if (fmt == RDNA_TYPE_Q3G_PERM) {
                        for (int h = 0; h < 2; ++h) {
                            uint32_t s[8] = {0,0,0,0,0,0,0,0};
                            for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                                uint32_t idx = rand() % 8;
                                s[q8] |= (idx << (8 * l4));
                                float wv = (float)q3g_lut[idx] * dw;
                                int ci = kb*256 + g*64 + (h*8 + q8)*4 + l4;
                                acc += (double)wv * (double)x_deq[ci];
                                if (r == tok_id) row7_rot[ci] = wv;
                            }
                            uint32_t A = s[0] | (s[1] << 3) | ((s[6] & 0x03030303u) << 6);
                            uint32_t B = s[2] | (s[3] << 3) | (((s[6] >> 2) & 0x01010101u) << 6) | ((s[7] & 0x01010101u) << 7);
                            uint32_t C = s[4] | (s[5] << 3) | (((s[7] >> 1) & 0x03030303u) << 6);
                            blk[g*6 + h*3 + 0] = A; blk[g*6 + h*3 + 1] = B; blk[g*6 + h*3 + 2] = C;
                        }
                    } else if (fmt == RDNA_TYPE_Q8I) {
                        for (int ww = 0; ww < 16; ++ww) {
                            uint32_t p = 0;
                            for (int l4 = 0; l4 < 4; ++l4) {
                                int8_t q = (int8_t)((rand() % 255) - 127);
                                p |= ((uint32_t)(uint8_t)q << (l4 * 8));
                                float wv = (float)q * dw;
                                int ci = kb * 256 + g * 64 + ww * 4 + l4;
                                acc += (double)wv * (double)x_deq[ci];
                                if (r == tok_id) row7_rot[ci] = wv;
                            }
                            blk[g * 16 + ww] = p;
                        }
                    } else {
                        for (int ww = 0; ww < 8; ++ww) {
                            uint32_t p = 0;
                            for (int qi = 0; qi < 2; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                uint32_t q = 1 + (rand() % 15); p |= (q << (l4*8 + qi*4));
                                float wv = ((float)q - 8.0f) * dw;
                                int ci = kb*256 + g*64 + (ww*2+qi)*4 + l4;
                                acc += (double)wv * (double)x_deq[ci];
                                if (r == tok_id) row7_rot[ci] = wv;
                            }
                            blk[g*8+ww] = p;
                        }
                    }
                }
                blk[nw - 1] = sc4;
            }
            y_ref[r] = (float)acc;
        }
        uint32_t *d_raw, *d_soa;
        HIP_CHECK(hipMalloc(&d_raw, h_raw.size() * 4)); HIP_CHECK(hipMalloc(&d_soa, h_raw.size() * 4));
        HIP_CHECK(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * 4, hipMemcpyHostToDevice));
        repack_any(nw, d_raw, d_soa, M, n256);

        if      (fmt == RDNA_TYPE_V4_64)    rdna_gemv_kw_kernel<RDNA_TYPE_V4_64,    2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, d_lut32, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q2U)      rdna_gemv_kw_kernel<RDNA_TYPE_Q2U,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_S4_8B)    rdna_gemv_kw_kernel<RDNA_TYPE_S4_8B,    2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, d_sh16,  d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q3G_PERM) rdna_gemv_kw_kernel<RDNA_TYPE_Q3G_PERM, 2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q8I)      rdna_gemv_kw_kernel<RDNA_TYPE_Q8I,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q4A)      rdna_gemv_kw_kernel<RDNA_TYPE_Q4A,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q6I)      rdna_gemv_kw_kernel<RDNA_TYPE_Q6I,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q5A)      rdna_gemv_kw_kernel<RDNA_TYPE_Q5A,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else if (fmt == RDNA_TYPE_Q3A)      rdna_gemv_kw_kernel<RDNA_TYPE_Q3A,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);
        else                                rdna_gemv_kw_kernel<RDNA_TYPE_Q4I,      2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, nullptr, d_y, n256, t_scale);

        // Also test Fused K=2 & K=3 GEMV + Deterministic SPLIT_K=2 (K1==K2==K3 bit-identical!)
        float * d_yk2_0 = nullptr, * d_yk2_1 = nullptr, * d_skp0 = nullptr, * d_skp1 = nullptr, * d_skp2 = nullptr;
        float * d_ysk1 = nullptr, * d_ysk2_0 = nullptr, * d_ysk2_1 = nullptr;
        float * d_yk3_0 = nullptr, * d_yk3_1 = nullptr, * d_yk3_2 = nullptr, * d_ysk3_0 = nullptr, * d_ysk3_1 = nullptr, * d_ysk3_2 = nullptr;
        HIP_CHECK(hipMalloc(&d_yk2_0, M * 4)); HIP_CHECK(hipMalloc(&d_yk2_1, M * 4));
        HIP_CHECK(hipMalloc(&d_yk3_0, M * 4)); HIP_CHECK(hipMalloc(&d_yk3_1, M * 4)); HIP_CHECK(hipMalloc(&d_yk3_2, M * 4));
        HIP_CHECK(hipMalloc(&d_skp0, 2 * M * 4)); HIP_CHECK(hipMalloc(&d_skp1, 2 * M * 4)); HIP_CHECK(hipMalloc(&d_skp2, 2 * M * 4));
        HIP_CHECK(hipMalloc(&d_ysk1, M * 4)); HIP_CHECK(hipMalloc(&d_ysk2_0, M * 4)); HIP_CHECK(hipMalloc(&d_ysk2_1, M * 4));
        HIP_CHECK(hipMalloc(&d_ysk3_0, M * 4)); HIP_CHECK(hipMalloc(&d_ysk3_1, M * 4)); HIP_CHECK(hipMalloc(&d_ysk3_2, M * 4));
        auto run_k2_sk = [&]<uint32_t F>(const uint32_t * lut_p) {
            rdna_gemv_k2_kernel<F, 2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, d_q8, lut_p, d_yk2_0, d_yk2_1, n256, t_scale);
            rdna_gemv_k3_kernel<F, 2, GEMV_STORE, 1><<<M/32, dim3(32,2)>>>(d_soa, d_q8, d_q8, d_q8, lut_p, d_yk3_0, d_yk3_1, d_yk3_2, n256, t_scale);
            rdna_gemv_kw_kernel<F, 2, GEMV_STORE, 2><<<dim3(M/32, 2), dim3(32,2)>>>(d_soa, d_q8, lut_p, d_skp0, n256, t_scale);
            splitk_reduce_kernel<2, GEMV_STORE><<<(M + 255) / 256, 256>>>(d_skp0, d_ysk1, M);
            rdna_gemv_k2_kernel<F, 2, GEMV_STORE, 2><<<dim3(M/32, 2), dim3(32,2)>>>(d_soa, d_q8, d_q8, lut_p, d_skp0, d_skp1, n256, t_scale);
            splitk_reduce_k2_kernel<2, GEMV_STORE><<<(M + 255) / 256, 256>>>(d_skp0, d_skp1, d_ysk2_0, d_ysk2_1, M);
            rdna_gemv_k3_kernel<F, 2, GEMV_STORE, 2><<<dim3(M/32, 2), dim3(32,2)>>>(d_soa, d_q8, d_q8, d_q8, lut_p, d_skp0, d_skp1, d_skp2, n256, t_scale);
            splitk_reduce_k3_kernel<2, GEMV_STORE><<<(M + 255) / 256, 256>>>(d_skp0, d_skp1, d_skp2, d_ysk3_0, d_ysk3_1, d_ysk3_2, M);
        };
        if      (fmt == RDNA_TYPE_V4_64)    run_k2_sk.template operator()<RDNA_TYPE_V4_64>(d_lut32);
        else if (fmt == RDNA_TYPE_Q2U)      run_k2_sk.template operator()<RDNA_TYPE_Q2U>(nullptr);
        else if (fmt == RDNA_TYPE_S4_8B)    run_k2_sk.template operator()<RDNA_TYPE_S4_8B>(d_sh16);
        else if (fmt == RDNA_TYPE_Q3G_PERM) run_k2_sk.template operator()<RDNA_TYPE_Q3G_PERM>(nullptr);
        else if (fmt == RDNA_TYPE_Q8I)      run_k2_sk.template operator()<RDNA_TYPE_Q8I>(nullptr);
        else if (fmt == RDNA_TYPE_Q4A)      run_k2_sk.template operator()<RDNA_TYPE_Q4A>(nullptr);
        else if (fmt == RDNA_TYPE_Q6I)      run_k2_sk.template operator()<RDNA_TYPE_Q6I>(nullptr);
        else if (fmt == RDNA_TYPE_Q5A)      run_k2_sk.template operator()<RDNA_TYPE_Q5A>(nullptr);
        else if (fmt == RDNA_TYPE_Q3A)      run_k2_sk.template operator()<RDNA_TYPE_Q3A>(nullptr);
        else                                run_k2_sk.template operator()<RDNA_TYPE_Q4I>(nullptr);

        embed_rdna_inv_fwht512_kernel<<<1, 128>>>(d_raw, fmt, t_scale, K, d_tok, d_signs, d_lut32, d_sh16, d_emb_out);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> y_gpu(M), yk0(M), yk1(M), yk3_0(M), yk3_1(M), yk3_2(M), ysk1(M), ysk2_0(M), ysk2_1(M), ysk3_0(M), ysk3_1(M), ysk3_2(M), e_gpu(K);
        HIP_CHECK(hipMemcpy(y_gpu.data(), d_y, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(yk0.data(), d_yk2_0, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(yk1.data(), d_yk2_1, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(yk3_0.data(), d_yk3_0, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(yk3_1.data(), d_yk3_1, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(yk3_2.data(), d_yk3_2, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk1.data(), d_ysk1, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk2_0.data(), d_ysk2_0, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk2_1.data(), d_ysk2_1, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk3_0.data(), d_ysk3_0, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk3_1.data(), d_ysk3_1, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ysk3_2.data(), d_ysk3_2, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(e_gpu.data(), d_emb_out, K * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_yk2_0)); HIP_CHECK(hipFree(d_yk2_1));
        HIP_CHECK(hipFree(d_yk3_0)); HIP_CHECK(hipFree(d_yk3_1)); HIP_CHECK(hipFree(d_yk3_2));
        HIP_CHECK(hipFree(d_skp0)); HIP_CHECK(hipFree(d_skp1)); HIP_CHECK(hipFree(d_skp2));
        HIP_CHECK(hipFree(d_ysk1)); HIP_CHECK(hipFree(d_ysk2_0)); HIP_CHECK(hipFree(d_ysk2_1));
        HIP_CHECK(hipFree(d_ysk3_0)); HIP_CHECK(hipFree(d_ysk3_1)); HIP_CHECK(hipFree(d_ysk3_2));
        cpu_fwht512(row7_rot.data());
        for (int i = 0; i < K; ++i) row7_rot[i] *= h_signs[i];

        double ge = 0, ke = 0, ske = 0, ee = 0;
        int sk_bit_diffs = 0;
        for (int r = 0; r < M; ++r) {
            ge = std::max(ge, (double)fabsf(y_gpu[r] - y_ref[r]));
            ke = std::max(ke, (double)std::max({fabsf(yk0[r] - y_ref[r]), fabsf(yk1[r] - y_ref[r]),
                                                fabsf(yk3_0[r] - y_ref[r]), fabsf(yk3_1[r] - y_ref[r]), fabsf(yk3_2[r] - y_ref[r])}));
            ske = std::max(ske, (double)std::max({fabsf(ysk1[r] - y_ref[r]), fabsf(ysk2_0[r] - y_ref[r]), fabsf(ysk2_1[r] - y_ref[r]),
                                                  fabsf(ysk3_0[r] - y_ref[r]), fabsf(ysk3_1[r] - y_ref[r]), fabsf(ysk3_2[r] - y_ref[r])}));
            if (memcmp(&ysk1[r], &ysk2_0[r], 4) != 0 || memcmp(&ysk1[r], &ysk2_1[r], 4) != 0 ||
                memcmp(&ysk1[r], &ysk3_0[r], 4) != 0 || memcmp(&ysk1[r], &ysk3_1[r], 4) != 0 || memcmp(&ysk1[r], &ysk3_2[r], 4) != 0)
                sk_bit_diffs++;
        }
        for (int i = 0; i < K; ++i) ee = std::max(ee, (double)fabsf(e_gpu[i] - row7_rot[i]));
        printf("  [TYPE %u] GEMV=%.2e | K2/K3=%.2e | SPLIT_K=%.2e (K1==K2==K3 bit_diffs=%d) | EMBED=%.2e  %s\n",
               fmt, ge, ke, ske, sk_bit_diffs, ee, (ge < 1e-4 && ke < 1e-4 && ske < 1e-4 && sk_bit_diffs == 0 && ee < 1e-4) ? "PASS" : "FAIL");
        HIP_CHECK(hipFree(d_raw)); HIP_CHECK(hipFree(d_soa));
        if (ge >= 1e-4 || ke >= 1e-4 || ske >= 1e-4 || sk_bit_diffs != 0 || ee >= 1e-4) return false;
    }

    HIP_CHECK(hipFree(d_q8)); HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_lut32));
    HIP_CHECK(hipFree(d_sh16)); HIP_CHECK(hipFree(d_signs)); HIP_CHECK(hipFree(d_emb_out)); HIP_CHECK(hipFree(d_tok));

    // ---- KV Cache Unit Test: Multi-page Split-KV Full-Attention (seq_len=137, 9 pages -> exercises ALL Split-KV warps!) ----
    printf("\n=== KV Cache + Split-KV FlashDecoding Unit Test (seq_len=137, 9 pages: Q8_0 vs RDNA2_K4 vs RDNA2 vs FP32 CPU) ===\n");
    {
        const int nh = 8, nkv = 2, hd = 256, seq_len = 137, n_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        const float freq_base = 10000000.0f, eps = 1e-6f;
        auto rand_n = [&]() -> float {
            // Box-Muller approximate Gaussian with realistic channel outliers on dims 3 & 17!
            float s = 0.0f; for (int k = 0; k < 6; ++k) s += ((float)(rand() % 10001) / 10000.0f - 0.5f);
            return s * 0.7f;
        };
        std::vector<float> qn(hd), kn(hd);
        for (int d = 0; d < hd; ++d) { qn[d] = 0.8f + 0.4f * (d % 5) / 4.0f; kn[d] = 0.7f + 0.5f * (d % 7) / 6.0f; }

        // Generate 37 steps of Q, K, V (with intentional massive channel outliers on K/V dims 3, 17, 130!)
        std::vector<std::vector<float>> all_q(seq_len, std::vector<float>(nh * 512));
        std::vector<std::vector<float>> all_k(seq_len, std::vector<float>(nkv * 256));
        std::vector<std::vector<float>> all_v(seq_len, std::vector<float>(nkv * 256));
        for (int t = 0; t < seq_len; ++t) {
            for (int i = 0; i < nh * 512; ++i) all_q[t][i] = rand_n();
            for (int h = 0; h < nkv; ++h) for (int d = 0; d < 256; ++d) {
                float outlier = (d == 3) ? 8.0f : ((d == 17) ? -6.5f : ((d == 130) ? 5.5f : 1.0f));
                all_k[t][h*256 + d] = rand_n() * outlier;
                all_v[t][h*256 + d] = rand_n() * ((d == 17) ? 7.0f : ((d == 201) ? -5.0f : 1.0f));
            }
        }

        // Exact FP32 CPU reference for final step t = seq_len - 1
        auto cpu_norm_rope = [&](const float * src, const std::vector<float> & nw, int pos, std::vector<float> & out) {
            double ss = 0.0; for (int d = 0; d < 256; ++d) ss += (double)src[d] * src[d];
            float inv = 1.0f / sqrtf((float)(ss / 256.0) + eps);
            std::vector<float> tmp(256);
            for (int d = 0; d < 256; ++d) tmp[d] = src[d] * inv * nw[d];
            out = tmp;
            for (int p = 0; p < 32; ++p) {
                float th = (float)pos * powf(freq_base, -(2.0f * p) / 64.0f);
                float ct = cosf(th), st = sinf(th);
                out[p]      = tmp[p] * ct - tmp[p + 32] * st;
                out[p + 32] = tmp[p] * st + tmp[p + 32] * ct;
            }
        };
        std::vector<std::vector<std::vector<float>>> k_hist(seq_len, std::vector<std::vector<float>>(nkv));
        for (int t = 0; t < seq_len; ++t)
            for (int h = 0; h < nkv; ++h) cpu_norm_rope(&all_k[t][h*256], kn, t, k_hist[t][h]);
        std::vector<float> ref_out(nh * 256, 0.0f);
        for (int qh = 0; qh < nh; ++qh) {
            int kvh = qh / (nh / nkv);
            std::vector<float> qr; cpu_norm_rope(&all_q[seq_len-1][qh*512], qn, seq_len-1, qr);
            std::vector<double> scores(seq_len);
            double mx = -1e30;
            for (int t = 0; t < seq_len; ++t) {
                double s = 0; for (int d = 0; d < 256; ++d) s += (double)qr[d] * k_hist[t][kvh][d];
                scores[t] = s / 16.0; mx = std::max(mx, scores[t]);
            }
            double lsum = 0; for (int t = 0; t < seq_len; ++t) { scores[t] = exp(scores[t] - mx); lsum += scores[t]; }
            for (int d = 0; d < 256; ++d) {
                double acc = 0; for (int t = 0; t < seq_len; ++t) acc += (scores[t] / lsum) * all_v[t][kvh*256 + d];
                float g = all_q[seq_len-1][qh*512 + 256 + d];
                ref_out[qh*256 + d] = (float)(acc / (1.0 + exp(-(double)g)));
            }
        }

        // Run all 3 GPU KV modes through the EXACT Split-KV FlashDecoding path!
        float *dq, *dk, *dv, *dqn, *dkn, *dqr, *dout, *dpm, *dpl, *dpo; int32_t *dpos;
        HIP_CHECK(hipMalloc(&dq, nh*512*4)); HIP_CHECK(hipMalloc(&dk, nkv*256*4)); HIP_CHECK(hipMalloc(&dv, nkv*256*4));
        HIP_CHECK(hipMalloc(&dqn, 256*4)); HIP_CHECK(hipMalloc(&dkn, 256*4));
        HIP_CHECK(hipMalloc(&dqr, nh*256*4)); HIP_CHECK(hipMalloc(&dout, nh*256*4)); HIP_CHECK(hipMalloc(&dpos, 4));
        HIP_CHECK(hipMalloc(&dpm, nh*FA_SPLIT_KV*4)); HIP_CHECK(hipMalloc(&dpl, nh*FA_SPLIT_KV*4)); HIP_CHECK(hipMalloc(&dpo, nh*FA_SPLIT_KV*256*4));
        HIP_CHECK(hipMemcpy(dqn, qn.data(), 256*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dkn, kn.data(), 256*4, hipMemcpyHostToDevice));

        const char * mnames[3] = { "q8_0     (8.50 bpe, 272 B/ht)", "rdna2_k4 (3.25 bpe, 104 B/ht)", "rdna2    (2.25 bpe,  72 B/ht)" };
        KVMode modes[3] = { KV_Q8_0, KV_RDNA2_K4, KV_RDNA2 };
        double min_cos[3] = { 0.999, 0.95, 0.90 };
        for (int mi = 0; mi < 3; ++mi) {
            KVMode km = modes[mi];
            size_t pgb = (km == KV_Q8_0) ? (nkv*KV_PAGE_SIZE*2*sizeof(KVQ8HeadTok))
                       : (km == KV_RDNA2_K4) ? (nkv*KV_PAGE_SIZE*(sizeof(KVRDNA4HeadTok)+sizeof(KVRDNA2HeadTok)))
                       : (nkv*KV_PAGE_SIZE*2*sizeof(KVRDNA2HeadTok));
            std::vector<uint8_t *> hpg(n_pages);
            for (int p = 0; p < n_pages; ++p) HIP_CHECK(hipMalloc(&hpg[p], pgb));
            uint8_t ** dpt; HIP_CHECK(hipMalloc(&dpt, n_pages * sizeof(uint8_t *)));
            HIP_CHECK(hipMemcpy(dpt, hpg.data(), n_pages * sizeof(uint8_t *), hipMemcpyHostToDevice));

            for (int t = 0; t < seq_len; ++t) {
                HIP_CHECK(hipMemcpy(dq, all_q[t].data(), nh*512*4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dk, all_k[t].data(), nkv*256*4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dv, all_v[t].data(), nkv*256*4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dpos, &t, 4, hipMemcpyHostToDevice));
                if (km == KV_Q8_0) {
                    fa_qknorm_rope_kvstore_generic_kernel<<<nh+nkv, 256>>>(dq, dk, dv, dqn, dkn, dpos, dqr, (KVQ8HeadTok * const *)dpt, nh, nkv, freq_base, eps);
                } else if (km == KV_RDNA2_K4) {
                    fa_qknorm_rope_kvstore_rdna_kernel<true><<<nh+nkv, 32>>>(dq, dk, dv, dqn, dkn, dpos, dqr, dpt, nh, nkv, freq_base, eps);
                } else {
                    fa_qknorm_rope_kvstore_rdna_kernel<false><<<nh+nkv, 32>>>(dq, dk, dv, dqn, dkn, dpos, dqr, dpt, nh, nkv, freq_base, eps);
                }
            }
            if (km == KV_Q8_0) {
                fa_decode_splitkv_q8_gqa_kernel<4><<<dim3(nkv, FA_SPLIT_KV), dim3(32, 4)>>>(dqr, (KVQ8HeadTok * const *)dpt, dpos, dpm, dpl, dpo, nh, nkv);
                fa_splitkv_reduce_kernel<false><<<nh, 32>>>(dpm, dpl, dpo, dq, dpos, dout);
            } else if (km == KV_RDNA2_K4) {
                fa_decode_splitkv_rdna_gqa_kernel<true, 4><<<dim3(nkv, FA_SPLIT_KV), dim3(32, 4)>>>(dqr, dpt, dpos, dpm, dpl, dpo, nh, nkv);
                fa_splitkv_reduce_kernel<true><<<nh, 32>>>(dpm, dpl, dpo, dq, dpos, dout);
            } else {
                fa_decode_splitkv_rdna_gqa_kernel<false, 4><<<dim3(nkv, FA_SPLIT_KV), dim3(32, 4)>>>(dqr, dpt, dpos, dpm, dpl, dpo, nh, nkv);
                fa_splitkv_reduce_kernel<true><<<nh, 32>>>(dpm, dpl, dpo, dq, dpos, dout);
            }
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got(nh * 256);
            HIP_CHECK(hipMemcpy(got.data(), dout, nh*256*4, hipMemcpyDeviceToHost));
            double dot = 0, nr = 0, ng = 0, err2 = 0;
            for (int i = 0; i < nh * 256; ++i) {
                dot += (double)ref_out[i] * got[i]; nr += (double)ref_out[i]*ref_out[i]; ng += (double)got[i]*got[i];
                double e = (double)ref_out[i] - got[i]; err2 += e * e;
            }
            double cos_sim = dot / (sqrt(nr * ng) + 1e-18);
            double rel_l2  = sqrt(err2 / (nr + 1e-18));
            bool ok = (cos_sim >= min_cos[mi]);
            printf("  [%s] cos=%.6f | rel_L2=%.4f  %s\n", mnames[mi], cos_sim, rel_l2, ok ? "PASS" : "FAIL");
            if (ok && arch.has_hw_fp8) {
                // Verify RDNA 4 FlashAttention-2 FP16 WMMA Prefill on non-aligned pos0=84, N=53 (84+53=137)
                // against Split-KV FlashDecoding over the exact same quantized KV pages!
                const int pos0_u = 84, N_u = seq_len - pos0_u;
                std::vector<float> h_qb((size_t)N_u * nh * 512), h_kb((size_t)N_u * nkv * 256), h_vb((size_t)N_u * nkv * 256);
                for (int t = 0; t < N_u; ++t) {
                    memcpy(h_qb.data() + (size_t)t * nh  * 512, all_q[pos0_u + t].data(), nh  * 512 * 4);
                    memcpy(h_kb.data() + (size_t)t * nkv * 256, all_k[pos0_u + t].data(), nkv * 256 * 4);
                    memcpy(h_vb.data() + (size_t)t * nkv * 256, all_v[pos0_u + t].data(), nkv * 256 * 4);
                }
                float *dqb, *dkb, *dvb, *dqrb, *dob;
                HIP_CHECK(hipMalloc(&dqb,  h_qb.size() * 4)); HIP_CHECK(hipMalloc(&dkb,  h_kb.size() * 4));
                HIP_CHECK(hipMalloc(&dvb,  h_vb.size() * 4)); HIP_CHECK(hipMalloc(&dqrb, (size_t)N_u * nh * 256 * 4));
                HIP_CHECK(hipMalloc(&dob,  (size_t)N_u * nh * 256 * 4));
                HIP_CHECK(hipMemcpy(dqb, h_qb.data(), h_qb.size() * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dkb, h_kb.data(), h_kb.size() * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dvb, h_vb.data(), h_vb.size() * 4, hipMemcpyHostToDevice));
                auto run_wmma_u = [&]<int KVK>() {
                    batched_fa_qknorm_rope_kvstore_kernel<KVK><<<dim3(nh + nkv, N_u), 32>>>(
                        dqb, dkb, dvb, dqn, dkn, pos0_u, dqrb, dpt, nh, nkv, freq_base, eps);
                    batched_fa_causal_prefill_wmma_rdna4_kernel<KVK, 2, 4><<<dim3(nh / 2, (N_u + 63) / 64), 256>>>(
                        dqrb, dqb, dpt, pos0_u, dob, nh, nkv, N_u);
                };
                if      (km == KV_Q8_0)     run_wmma_u.template operator()<0>();
                else if (km == KV_RDNA2_K4) run_wmma_u.template operator()<2>();
                else                        run_wmma_u.template operator()<1>();
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> got_wmma(nh * 256);
                HIP_CHECK(hipMemcpy(got_wmma.data(), dob + (size_t)(N_u - 1) * nh * 256, nh * 256 * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(dqb)); HIP_CHECK(hipFree(dkb)); HIP_CHECK(hipFree(dvb));
                HIP_CHECK(hipFree(dqrb)); HIP_CHECK(hipFree(dob));
                double wdot = 0, wn1 = 0, wn2 = 0, we2 = 0;
                for (int i = 0; i < nh * 256; ++i) {
                    wdot += (double)got[i] * got_wmma[i]; wn1 += (double)got[i] * got[i]; wn2 += (double)got_wmma[i] * got_wmma[i];
                    double e = (double)got[i] - got_wmma[i]; we2 += e * e;
                }
                double wcos = wdot / (sqrt(wn1 * wn2) + 1e-18);
                double wrel = sqrt(we2 / (wn1 + 1e-18));
                bool wok = (wcos >= 0.9999 && wrel < 0.01);
                printf("    [RDNA4 FA-WMMA Prefill pos0=%d N=%d vs Decode] cos=%.6f | rel_L2=%.5f  %s\n",
                       pos0_u, N_u, wcos, wrel, wok ? "PASS" : "FAIL");
                ok = wok;
            }
            for (auto p : hpg) HIP_CHECK(hipFree(p));
            HIP_CHECK(hipFree(dpt));
            if (!ok) return false;
        }
        HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
        HIP_CHECK(hipFree(dqn)); HIP_CHECK(hipFree(dkn)); HIP_CHECK(hipFree(dqr)); HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(dpos));
        HIP_CHECK(hipFree(dpm)); HIP_CHECK(hipFree(dpl)); HIP_CHECK(hipFree(dpo));
    }

    // ---- RDNA 4 GDN Chunkwise WY FP16 WMMA Unit Test (non-aligned N=137, non-zero S0, extreme decay!) ----
    if (arch.has_hw_fp8) {
        printf("\n=== RDNA 4 GDN Chunkwise WY FP16 WMMA Unit Test (N=137, rep=3, non-zero S0, extreme decay) ===\n");
        const int N_g = 137, n_ch = (N_g + 63) / 64;
        const int nk = 4, nv = 12, conv_ch = (2 * nk + nv) * 128, d_in = nv * 128;
        std::vector<float> h_qkv((size_t)N_g * conv_ch), h_g((size_t)N_g * nv), h_b((size_t)N_g * nv), h_s0((size_t)nv * 128 * 128);
        auto rf = []() { return ((float)(rand() % 20001) / 10000.0f) - 1.0f; };
        for (int t = 0; t < N_g; ++t) {
            float * row = h_qkv.data() + (size_t)t * conv_ch;
            for (int kh = 0; kh < 2 * nk; ++kh) {
                double ss = 0;
                for (int d = 0; d < 128; ++d) { float x = rf(); row[kh * 128 + d] = x; ss += (double)x * x; }
                float inv = 1.0f / sqrtf((float)ss + 1e-6f);
                for (int d = 0; d < 128; ++d) row[kh * 128 + d] *= inv;
            }
            for (int d = 0; d < d_in; ++d) row[2 * nk * 128 + d] = rf() * 3.0f;
            for (int h = 0; h < nv; ++h) {
                h_g[(size_t)t * nv + h] = -0.001f - 3.5f * ((float)(rand() % 10000) / 10000.0f);
                h_b[(size_t)t * nv + h] = 0.02f + 0.97f * ((float)(rand() % 10000) / 10000.0f);
            }
        }
        for (size_t i = 0; i < h_s0.size(); ++i) h_s0[i] = rf() * 0.5f;

        float *dqkv, *dg, *db, *ds_ref, *ds_wy, *do_ref, *do_wy, *dG;
        __half *dKK, *dQK, *dW, *dU, *dT;
        HIP_CHECK(hipMalloc(&dqkv,   h_qkv.size() * 4));
        HIP_CHECK(hipMalloc(&dg,     h_g.size() * 4));
        HIP_CHECK(hipMalloc(&db,     h_b.size() * 4));
        HIP_CHECK(hipMalloc(&ds_ref, h_s0.size() * 4));
        HIP_CHECK(hipMalloc(&ds_wy,  h_s0.size() * 4));
        HIP_CHECK(hipMalloc(&do_ref, (size_t)N_g * d_in * 4));
        HIP_CHECK(hipMalloc(&do_wy,  (size_t)N_g * d_in * 4));
        HIP_CHECK(hipMalloc(&dG,     (size_t)nv * n_ch * 64 * 4));
        HIP_CHECK(hipMalloc(&dKK,    (size_t)nk * n_ch * 64 * 64 * 2));
        HIP_CHECK(hipMalloc(&dQK,    (size_t)nk * n_ch * 64 * 64 * 2));
        HIP_CHECK(hipMalloc(&dW,     (size_t)nv * n_ch * 64 * 128 * 2));
        HIP_CHECK(hipMalloc(&dU,     (size_t)nv * n_ch * 64 * 128 * 2));
        HIP_CHECK(hipMalloc(&dT,     (size_t)nv * n_ch * 64 * 64 * 2));
        HIP_CHECK(hipMemcpy(dqkv,   h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dg,     h_g.data(),   h_g.size() * 4,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db,     h_b.data(),   h_b.size() * 4,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds_ref, h_s0.data(),  h_s0.size() * 4,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds_wy,  h_s0.data(),  h_s0.size() * 4,  hipMemcpyHostToDevice));

        batched_gdn_recurrence_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv, dg, db, ds_ref, do_ref, conv_ch, nk, nv, true, N_g);
        gdn_wy_gram_rdna4_kernel<<<dim3(nk, n_ch), 128>>>(dqkv, dKK, dQK, conv_ch, nk, N_g);
        gdn_wy_prep_rdna4_kernel<<<dim3(nv, n_ch), 128>>>(dqkv, dg, db, dKK, dQK, dG, dW, dU, dT, conv_ch, nk, nv, true, N_g);
        gdn_wy_state_rdna4_kernel<<<nv, 256>>>(dqkv, dG, dW, dU, dT, ds_wy, do_wy, conv_ch, nk, nv, true, N_g, n_ch);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> o_ref((size_t)N_g * d_in), o_wy((size_t)N_g * d_in), s_ref(h_s0.size()), s_wy(h_s0.size());
        HIP_CHECK(hipMemcpy(o_ref.data(), do_ref, o_ref.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o_wy.data(),  do_wy,  o_wy.size() * 4,  hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(s_ref.data(), ds_ref, s_ref.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(s_wy.data(),  ds_wy,  s_wy.size() * 4,  hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(dqkv)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db));
        HIP_CHECK(hipFree(ds_ref)); HIP_CHECK(hipFree(ds_wy)); HIP_CHECK(hipFree(do_ref)); HIP_CHECK(hipFree(do_wy));
        HIP_CHECK(hipFree(dG)); HIP_CHECK(hipFree(dKK)); HIP_CHECK(hipFree(dQK));
        HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dU)); HIP_CHECK(hipFree(dT));

        double oe2 = 0, or2 = 0, se2 = 0, sr2 = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) { double e = (double)o_ref[i] - o_wy[i]; oe2 += e * e; or2 += (double)o_ref[i] * o_ref[i]; }
        for (size_t i = 0; i < s_ref.size(); ++i) { double e = (double)s_ref[i] - s_wy[i]; se2 += e * e; sr2 += (double)s_ref[i] * s_ref[i]; }
        double o_rel = sqrt(oe2 / (or2 + 1e-18)), s_rel = sqrt(se2 / (sr2 + 1e-18));
        bool gok = (o_rel < 2e-3 && s_rel < 2e-3);
        printf("  [GDN WY 3-kernel vs FP32 Serial] out_rel=%.3e | state_rel=%.3e  %s\n", o_rel, s_rel, gok ? "PASS" : "FAIL");
        if (!gok) return false;
    }

    // ---- GPU Sampler + 31KB Grammar Bitmask + Exact Leviathan K=2 Unit Test ----
    {
        printf("\n=== GPU Sampler + 31KB Grammar Bitmask + Leviathan K=2 Unit Test (n_vocab=248320) ===\n");
        const int nv = 248320, mw_n = (nv + 31) / 32;
        SamplerWorkspace sw;
        sw.init(nv);
        std::vector<float> h_log(nv, -5.0f);
        h_log[100] = 10.0f; // disallowed by grammar mask!
        h_log[200] = 9.0f;  // allowed, penalized by repeat_penalty!
        h_log[300] = 8.0f;  // allowed, highest after penalty!
        h_log[400] = 7.5f;  // allowed, 2nd candidate
        std::vector<uint32_t> h_mask(mw_n, 0u);
        auto set_bit = [&](int idx) { h_mask[idx >> 5] |= (1u << (idx & 31)); };
        set_bit(200); set_bit(300); set_bit(400);

        float * d_log = nullptr, * d_pv = nullptr; int32_t * d_pi = nullptr;
        HIP_CHECK(hipMalloc(&d_log, nv * 4));
        HIP_CHECK(hipMalloc(&d_pv, 256 * 4));
        HIP_CHECK(hipMalloc(&d_pi, 256 * 4));
        HIP_CHECK(hipMemcpy(d_log, h_log.data(), nv * 4, hipMemcpyHostToDevice));

        int32_t h_id = 200, h_cnt = 2;
        SamplerConfig cfg;
        cfg.temperature = 0.8f; cfg.top_p = 0.95f; cfg.min_p = 0.05f; cfg.top_k = 10;
        cfg.rep_penalty = 1.5f; cfg.freq_penalty = 0.5f; cfg.pres_penalty = 0.0f;
        // 200: 9.0/1.5 - 2*0.5 = 5.0; 300: 8.0 (top1!); 400: 7.5; 100: masked (-1e30)
        sw.upload_history(&h_id, &h_cnt, 1, nullptr);
        sw.upload_mask(0, h_mask.data(), mw_n, nullptr);
        sw.enqueue_filter_and_compact(0, d_log, d_pv, d_pi, cfg, true, 1, nullptr);
        HIP_CHECK(hipMemcpy(sw.h_arg2, sw.d_arg2, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(sw.h_max2, sw.d_max2, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(sw.h_cnt2, sw.d_cnt2, 4, hipMemcpyDeviceToHost));
        SparseDist dist; int32_t argm = -1;
        sw.finalize_sparse_dist(0, d_log, cfg, dist, argm, nullptr);
        HIP_CHECK(hipFree(d_log)); HIP_CHECK(hipFree(d_pv)); HIP_CHECK(hipFree(d_pi));

        bool mask_ok = (argm == 300 && dist.prob_of(100) == 0.0f && dist.prob_of(300) > dist.prob_of(400) && dist.prob_of(400) > dist.prob_of(200));

        // Verify Leviathan K=2 unbiasedness over 20,000 draws: empirical P(tv) must match exact p0!
        SparseDist qd{{{10, 0.70f}, {20, 0.25f}, {30, 0.05f}}};
        SparseDist p0{{{10, 0.40f}, {20, 0.40f}, {30, 0.20f}}};
        SparseDist p1{{{99, 1.0f}}};
        FastRng64 rng; rng.seed(12345ULL);
        int cnt10 = 0, cnt20 = 0, cnt30 = 0;
        const int TRIALS = 20000;
        for (int i = 0; i < TRIALS; ++i) {
            int32_t d = SamplerWorkspace::draw_from_dist(qd, rng);
            int32_t tv = 0, tb = 0;
            SamplerWorkspace::leviathan_verify_k2(d, qd, p0, p1, rng, tv, tb);
            if (tv == 10) cnt10++; else if (tv == 20) cnt20++; else if (tv == 30) cnt30++;
        }
        double e10 = fabs((double)cnt10 / TRIALS - 0.40);
        double e20 = fabs((double)cnt20 / TRIALS - 0.40);
        double e30 = fabs((double)cnt30 / TRIALS - 0.20);
        bool lev_ok = (e10 < 0.015 && e20 < 0.015 && e30 < 0.015);
        printf("  [GPU Mask+Penalty+SparseCompact] argmax=%d (exp 300) | p(300)=%.3f p(400)=%.3f p(100)=%.3f  %s\n",
               argm, dist.prob_of(300), dist.prob_of(400), dist.prob_of(100), mask_ok ? "PASS" : "FAIL");
        printf("  [Leviathan K=2 Unbiasedness 20K] max_prob_err=%.4f (<0.015)  %s\n",
               std::max({e10, e20, e30}), lev_ok ? "PASS" : "FAIL");
        if (!mask_ok || !lev_ok) return false;

        // Verify Leviathan K=3 joint (t0, t1) unbiasedness over 20,000 draws!
        SparseDist q2d{{{100, 0.65f}, {200, 0.35f}}};
        SparseDist p1t{{{100, 0.35f}, {200, 0.65f}}};
        SparseDist p2t{{{999, 1.0f}}};
        int k3_t0_10 = 0, k3_t0_20 = 0, k3_t0_30 = 0;
        int k3_d1_acc = 0, k3_t1_100 = 0, k3_t1_200 = 0;
        for (int i = 0; i < TRIALS; ++i) {
            int32_t d1 = SamplerWorkspace::draw_from_dist(qd, rng);
            int32_t d2 = SamplerWorkspace::draw_from_dist(q2d, rng);
            int32_t t0 = -1, t1 = -1, t2 = -1;
            int na = SamplerWorkspace::leviathan_verify_k3(d1, d2, qd, q2d, p0, p1t, p2t, rng, t0, t1, t2);
            if (t0 == 10) k3_t0_10++; else if (t0 == 20) k3_t0_20++; else if (t0 == 30) k3_t0_30++;
            if (na >= 1) {
                k3_d1_acc++;
                if (t1 == 100) k3_t1_100++; else if (t1 == 200) k3_t1_200++;
            }
        }
        double k3_e0 = std::max({fabs((double)k3_t0_10 / TRIALS - 0.40), fabs((double)k3_t0_20 / TRIALS - 0.40), fabs((double)k3_t0_30 / TRIALS - 0.20)});
        double k3_e1 = std::max(fabs((double)k3_t1_100 / std::max(1, k3_d1_acc) - 0.35), fabs((double)k3_t1_200 / std::max(1, k3_d1_acc) - 0.65));
        bool lev3_ok = (k3_e0 < 0.015 && k3_e1 < 0.020);
        printf("  [Leviathan K=3 Unbiasedness 20K] t0_err=%.4f (<0.015) | t1_cond_err=%.4f (<0.020)  %s\n",
               k3_e0, k3_e1, lev3_ok ? "PASS" : "FAIL");
        if (!lev3_ok) return false;

        // Adversarial Leviathan Edge Cases: identity (q==p -> 100% accept), disjoint support (0% accept, 0 NaN),
        // and degenerate 1-step-accept / 2nd-step-disjoint K=3 boundary!
        {
            const int N_EDGE = 1000;
            int id_k2_acc = 0, id_k3_acc2 = 0;
            for (int i = 0; i < N_EDGE; ++i) {
                int32_t d1 = SamplerWorkspace::draw_from_dist(p0, rng);
                int32_t d2 = SamplerWorkspace::draw_from_dist(p1t, rng);
                int32_t tv = -1, tb = -1, t0 = -1, t1 = -1, t2 = -1;
                if (SamplerWorkspace::leviathan_verify_k2(d1, p0, p0, p1t, rng, tv, tb) && tv == d1 && tb >= 0) id_k2_acc++;
                int na = SamplerWorkspace::leviathan_verify_k3(d1, d2, p0, p1t, p0, p1t, p2t, rng, t0, t1, t2);
                if (na == 2 && t0 == d1 && t1 == d2 && t2 == 999) id_k3_acc2++;
            }
            SparseDist q_disj{{{10, 0.6f}, {20, 0.4f}}};
            SparseDist p_disj{{{30, 0.7f}, {40, 0.3f}}};
            int disj_k2_ok = 0, disj_k3_ok = 0;
            for (int i = 0; i < N_EDGE; ++i) {
                int32_t d1 = SamplerWorkspace::draw_from_dist(q_disj, rng);
                int32_t d2 = SamplerWorkspace::draw_from_dist(q_disj, rng);
                int32_t tv = -1, tb = -1, t0 = -1, t1 = -1, t2 = -1;
                bool acc2 = SamplerWorkspace::leviathan_verify_k2(d1, q_disj, p_disj, p1t, rng, tv, tb);
                if (!acc2 && (tv == 30 || tv == 40) && tb == -1) disj_k2_ok++;
                int na3 = SamplerWorkspace::leviathan_verify_k3(d1, d2, q_disj, q_disj, p_disj, p1t, p2t, rng, t0, t1, t2);
                if (na3 == 0 && (t0 == 30 || t0 == 40) && t1 == -1 && t2 == -1) disj_k3_ok++;
            }
            SparseDist deg_p0{{{10, 1.0f}}}, deg_q2{{{20, 1.0f}}}, deg_p1{{{30, 1.0f}}};
            int deg_k3_ok = 0;
            for (int i = 0; i < N_EDGE; ++i) {
                int32_t t0 = -1, t1 = -1, t2 = -1;
                int na = SamplerWorkspace::leviathan_verify_k3(10, 20, deg_p0, deg_q2, deg_p0, deg_p1, p2t, rng, t0, t1, t2);
                if (na == 1 && t0 == 10 && t1 == 30 && t2 == -1) deg_k3_ok++;
            }
            bool edge_ok = (id_k2_acc == N_EDGE && id_k3_acc2 == N_EDGE &&
                            disj_k2_ok == N_EDGE && disj_k3_ok == N_EDGE && deg_k3_ok == N_EDGE);
            printf("  [Leviathan K2/K3 Adversarial Edges] id=(%d,%d)/%d | disj=(%d,%d)/%d | deg1=%d/%d  %s\n",
                   id_k2_acc, id_k3_acc2, N_EDGE, disj_k2_ok, disj_k3_ok, N_EDGE, deg_k3_ok, N_EDGE,
                   edge_ok ? "PASS" : "FAIL");
            if (!edge_ok) return false;
        }
    }

    // ---- Fused INT8 WMMA GEMM + 1-Pass FWHT-i8_g64 Unit Test (ALL 5 Formats, non-aligned M=160, N=53, K=512) ----
    if (arch.has_hw_fp8) {
        printf("\n=== Fused INT8 WMMA GEMM Unit Test (ALL 5 Formats, M=160, N=53, K=512) ===\n");
        const int M_i8 = 160, N_i8 = 53, K_i8 = 512, n256_i8 = K_i8 / 256, n_g64_i8 = K_i8 / 64;
        srand(20261129);
        std::vector<float> h_x_raw((size_t)N_i8 * K_i8), h_signs_i8(K_i8), h_x_rot((size_t)N_i8 * K_i8);
        for (int i = 0; i < K_i8; ++i) h_signs_i8[i] = (rand() & 1) ? 1.0f : -1.0f;
        for (int n = 0; n < N_i8; ++n) {
            for (int k = 0; k < K_i8; ++k) h_x_raw[(size_t)n * K_i8 + k] = ((float)(rand() % 2001) / 1000.0f - 1.0f) * (1.0f + 0.05f * (n % 7));
            std::vector<float> tmp(K_i8);
            for (int k = 0; k < K_i8; ++k) tmp[k] = h_x_raw[(size_t)n * K_i8 + k] * h_signs_i8[k];
            cpu_fwht512(tmp.data());
            for (int k = 0; k < K_i8; ++k) h_x_rot[(size_t)n * K_i8 + k] = tmp[k];
        }
        float * d_xr = nullptr, * d_sg = nullptr, * d_xsc = nullptr, * d_yi8 = nullptr;
        int8_t * d_xi8 = nullptr;
        HIP_CHECK(hipMalloc(&d_xr,  h_x_raw.size() * 4));
        HIP_CHECK(hipMalloc(&d_sg,  K_i8 * 4));
        HIP_CHECK(hipMalloc(&d_xi8, (size_t)N_i8 * K_i8));
        HIP_CHECK(hipMalloc(&d_xsc, (size_t)n_g64_i8 * N_i8 * 4));
        HIP_CHECK(hipMalloc(&d_yi8, (size_t)N_i8 * M_i8 * 4));
        HIP_CHECK(hipMemcpy(d_xr, h_x_raw.data(), h_x_raw.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sg, h_signs_i8.data(), K_i8 * 4, hipMemcpyHostToDevice));

        batched_fwht512_to_i8_g64_kernel<false><<<dim3(K_i8 / 512, N_i8), 128>>>(d_xr, nullptr, d_sg, nullptr, d_xi8, d_xsc, K_i8, N_i8);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int8_t> h_xi8((size_t)N_i8 * K_i8);
        std::vector<float>  h_xsc((size_t)n_g64_i8 * N_i8), h_x_deq((size_t)N_i8 * K_i8);
        HIP_CHECK(hipMemcpy(h_xi8.data(), d_xi8, h_xi8.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_xsc.data(), d_xsc, h_xsc.size() * 4, hipMemcpyDeviceToHost));
        double fwht_rel_num = 0, fwht_rel_den = 0;
        for (int n = 0; n < N_i8; ++n) {
            for (int k = 0; k < K_i8; ++k) {
                float v_deq = (float)h_xi8[(size_t)n * K_i8 + k] * h_xsc[(size_t)(k >> 6) * N_i8 + n];
                h_x_deq[(size_t)n * K_i8 + k] = v_deq;
                double e = (double)v_deq - h_x_rot[(size_t)n * K_i8 + k];
                fwht_rel_num += e * e;
                fwht_rel_den += (double)h_x_rot[(size_t)n * K_i8 + k] * h_x_rot[(size_t)n * K_i8 + k];
            }
        }
        double fwht_i8_rel = sqrt(fwht_rel_num / (fwht_rel_den + 1e-18));
        printf("  [FWHT-512 -> i8_g64] quant_rel_err=%.4e (<1e-2)  %s\n", fwht_i8_rel, (fwht_i8_rel < 1e-2) ? "PASS" : "FAIL");
        if (fwht_i8_rel >= 1e-2) return false;

        std::vector<uint32_t> h_l32(32), h_s16(16), h_l32_i8(32), h_s16_i8(16);
        for (int i = 0; i < 32; ++i) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= ((uint32_t)(uint8_t)(int8_t)((rand() % 15) - 7)) << (8 * j);
            h_l32[i] = w;
            h_l32_i8[i] = rdna_host_encode_odd4_to_i8(w, false);
        }
        for (int i = 0; i < 16; ++i) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= ((uint32_t)(uint8_t)(rand() % 8)) << (8 * j);
            h_s16[i] = w;
            h_s16_i8[i] = rdna_host_encode_odd4_to_i8(w, true);
        }
        uint32_t * d_l32_i8 = nullptr, * d_s16_i8 = nullptr;
        HIP_CHECK(hipMalloc(&d_l32_i8, 32 * 4)); HIP_CHECK(hipMalloc(&d_s16_i8, 16 * 4));
        HIP_CHECK(hipMemcpy(d_l32_i8, h_l32_i8.data(), 32 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s16_i8, h_s16_i8.data(), 16 * 4, hipMemcpyHostToDevice));

        const uint32_t fmts_i8[10] = { RDNA_TYPE_V4_64, RDNA_TYPE_Q2U, RDNA_TYPE_S4_8B, RDNA_TYPE_Q4I, RDNA_TYPE_Q3G_PERM, RDNA_TYPE_Q8I, RDNA_TYPE_Q4A, RDNA_TYPE_Q6I, RDNA_TYPE_Q5A, RDNA_TYPE_Q3A };
        const char * fnames_i8[10] = { "V4_64", "Q2U", "S4_8B", "Q4I", "Q3G_PERM", "Q8I", "Q4A", "Q6I", "Q5A", "Q3A" };
        for (int fi = 0; fi < 10; ++fi) {
            uint32_t fmt = fmts_i8[fi];
            int nw = rdna_words_per_256(fmt);
            float t_sc = 0.037f;
            std::vector<uint32_t> h_raw((size_t)M_i8 * n256_i8 * nw, 0u);
            std::vector<float> h_w_ref((size_t)M_i8 * K_i8, 0.0f);
            for (int r = 0; r < M_i8; ++r) {
                for (int kb = 0; kb < n256_i8; ++kb) {
                    uint32_t * blk = &h_raw[((size_t)r * n256_i8 + kb) * nw];
                    if (fmt >= RDNA_TYPE_Q4A && fmt <= RDNA_TYPE_Q3A) {
                        fill_g32_blk(fmt, blk, t_sc, [&](int local_k, float wv) {
                            h_w_ref[(size_t)r * K_i8 + kb * 256 + local_k] = wv;
                        });
                        continue;
                    }
                    uint32_t sc4 = 0u;
                    for (int g = 0; g < 4; ++g) {
                        uint8_t sc = (uint8_t)(0x40 + (rand() % 64));
                        sc4 |= ((uint32_t)sc << (g * 8));
                        float dw = host_decode_e4m4_rel(sc) * t_sc;
                        if (fmt == RDNA_TYPE_V4_64) {
                            uint32_t w0 = 0, w1 = 0, w2 = 0;
                            for (int c = 0; c < 16; ++c) {
                                uint32_t idx = rand() % 32, sgn = rand() & 1;
                                if (c < 6) w0 |= (idx << (5 * c)); else if (c < 12) w1 |= (idx << (5 * (c - 6))); else w2 |= (idx << (5 * (c - 12)));
                                if (c < 12) w2 |= (sgn << (20 + c)); else if (c < 14) w0 |= (sgn << (30 + c - 12)); else w1 |= (sgn << (30 + c - 14));
                                uint32_t b4 = h_l32[idx]; float sf = sgn ? -1.0f : 1.0f;
                                for (int j = 0; j < 4; ++j) h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + c * 4 + j] = sf * (2.0f * (float)(int8_t)((b4 >> (8 * j)) & 0xFF) + 1.0f) * dw;
                            }
                            blk[g * 3 + 0] = w0; blk[g * 3 + 1] = w1; blk[g * 3 + 2] = w2;
                        } else if (fmt == RDNA_TYPE_Q2U) {
                            for (int ww = 0; ww < 4; ++ww) {
                                uint32_t p = 0;
                                for (int qi = 0; qi < 4; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                    uint32_t q = rand() & 3u; p |= (q << (l4 * 8 + qi * 2));
                                    h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 4 + qi) * 4 + l4] = (2.0f * (float)q - 3.0f) * dw;
                                }
                                blk[g * 4 + ww] = p;
                            }
                        } else if (fmt == RDNA_TYPE_S4_8B) {
                            for (int ww = 0; ww < 4; ++ww) {
                                uint32_t p = 0;
                                for (int b = 0; b < 4; ++b) {
                                    uint8_t sh = rand() % 16, s4 = rand() % 16; p |= ((uint32_t)(sh | (s4 << 4)) << (8 * b));
                                    for (int j = 0; j < 4; ++j) {
                                        uint8_t bv = (uint8_t)((h_s16[sh] >> (8 * j)) & 0xFF);
                                        h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 4 + b) * 4 + j] = (((s4 >> j) & 1) ? -1.0f : 1.0f) * (2.0f * bv + 1.0f) * dw;
                                    }
                                }
                                blk[g * 4 + ww] = p;
                            }
                        } else if (fmt == RDNA_TYPE_Q3G_PERM) {
                            for (int h = 0; h < 2; ++h) {
                                uint32_t s[8] = {0,0,0,0,0,0,0,0};
                                for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                                    uint32_t idx = rand() % 8; s[q8] |= (idx << (8 * l4));
                                    h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (h * 8 + q8) * 4 + l4] = (float)q3g_lut[idx] * dw;
                                }
                                blk[g * 6 + h * 3 + 0] = s[0] | (s[1] << 3) | ((s[6] & 0x03030303u) << 6);
                                blk[g * 6 + h * 3 + 1] = s[2] | (s[3] << 3) | (((s[6] >> 2) & 0x01010101u) << 6) | ((s[7] & 0x01010101u) << 7);
                                blk[g * 6 + h * 3 + 2] = s[4] | (s[5] << 3) | (((s[7] >> 1) & 0x03030303u) << 6);
                            }
                        } else if (fmt == RDNA_TYPE_Q8I) {
                            for (int ww = 0; ww < 16; ++ww) {
                                uint32_t p = 0;
                                for (int l4 = 0; l4 < 4; ++l4) {
                                    int8_t q = (int8_t)((rand() % 255) - 127);
                                    p |= ((uint32_t)(uint8_t)q << (l4 * 8));
                                    h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + ww * 4 + l4] = (float)q * dw;
                                }
                                blk[g * 16 + ww] = p;
                            }
                        } else {
                            for (int ww = 0; ww < 8; ++ww) {
                                uint32_t p = 0;
                                for (int qi = 0; qi < 2; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                    uint32_t q = rand() % 16; p |= (q << (l4 * 8 + qi * 4));
                                    h_w_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 2 + qi) * 4 + l4] = ((float)q - 8.0f) * dw;
                                }
                                blk[g * 8 + ww] = p;
                            }
                        }
                    }
                    blk[nw - 1] = sc4;
                }
            }
            uint32_t * d_raw = nullptr, * d_soa = nullptr;
            HIP_CHECK(hipMalloc(&d_raw, h_raw.size() * 4)); HIP_CHECK(hipMalloc(&d_soa, h_raw.size() * 4));
            HIP_CHECK(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * 4, hipMemcpyHostToDevice));
            repack_any(nw, d_raw, d_soa, M_i8, n256_i8);

            dim3 gr_g((M_i8 + 127) / 128, (N_i8 + 63) / 64);
            if      (fmt == RDNA_TYPE_V4_64)    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_V4_64,    true><<<gr_g, 128>>>(d_soa, d_l32_i8, d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q2U)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q2U,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_S4_8B)    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_S4_8B,    true><<<gr_g, 128>>>(d_soa, d_s16_i8, d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q4I)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4I,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q8I)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q8I,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q4A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4A,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q6I)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q6I,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q5A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q5A,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else if (fmt == RDNA_TYPE_Q3A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3A,      true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            else                                fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3G_PERM, true><<<gr_g, 128>>>(d_soa, nullptr,  d_xi8, d_xsc, d_yi8, M_i8, N_i8, K_i8, t_sc, false);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> h_ygpu((size_t)N_i8 * M_i8);
            HIP_CHECK(hipMemcpy(h_ygpu.data(), d_yi8, h_ygpu.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_raw)); HIP_CHECK(hipFree(d_soa));

            double exact_e2 = 0, exact_r2 = 0, max_abs = 0;
            for (int n = 0; n < N_i8; ++n) {
                for (int r = 0; r < M_i8; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K_i8; ++k) acc += (double)h_w_ref[(size_t)r * K_i8 + k] * (double)h_x_deq[(size_t)n * K_i8 + k];
                    double d = fabs((double)h_ygpu[(size_t)n * M_i8 + r] - acc);
                    max_abs = std::max(max_abs, d);
                    exact_e2 += d * d; exact_r2 += acc * acc;
                }
            }
            double rel_e = sqrt(exact_e2 / (exact_r2 + 1e-18));
            bool ok_i8 = (rel_e < 1e-5);
            printf("  [Fused INT8 WMMA %-8s] rel_err=%.3e (max_abs=%.3e)  %s\n", fnames_i8[fi], rel_e, max_abs, ok_i8 ? "PASS" : "FAIL");
            if (!ok_i8) return false;
        }

        // ---- Fused 4-Wave FFN SwiGLU INT8 WMMA Unit Test (ALL 5 Formats, non-aligned M=160, N=53, K=512) ----
        printf("\n=== Fused 4-Wave FFN SwiGLU INT8 WMMA + GDN Alpha/Beta RDNA4 Unit Test ===\n");
        std::vector<float> h_xsc_tok(N_i8, 0.0f);
        std::vector<int8_t> h_xi8_tok((size_t)N_i8 * K_i8);
        for (int n = 0; n < N_i8; ++n) {
            float amax = 0.0f;
            for (int k = 0; k < K_i8; ++k) amax = std::max(amax, fabsf(h_x_rot[(size_t)n * K_i8 + k]));
            float d = amax / 127.0f;
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            h_xsc_tok[n] = d;
            for (int k = 0; k < K_i8; ++k) {
                h_xi8_tok[(size_t)n * K_i8 + k] = (int8_t)std::max(-127, std::min(127, (int)rintf(h_x_rot[(size_t)n * K_i8 + k] * inv)));
            }
        }
        int8_t * d_xi8_t = nullptr; float * d_xsc_t = nullptr;
        HIP_CHECK(hipMalloc(&d_xi8_t, h_xi8_tok.size())); HIP_CHECK(hipMalloc(&d_xsc_t, (size_t)N_i8 * 4));
        HIP_CHECK(hipMemcpy(d_xi8_t, h_xi8_tok.data(), h_xi8_tok.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_xsc_t, h_xsc_tok.data(), (size_t)N_i8 * 4, hipMemcpyHostToDevice));
        for (int fi = 0; fi < 10; ++fi) {
            uint32_t fmt = fmts_i8[fi];
            int nw = rdna_words_per_256(fmt);
            float t_sg = 0.029f, t_su = 0.023f;
            std::vector<uint32_t> h_raw_g((size_t)M_i8 * n256_i8 * nw, 0u), h_raw_u((size_t)M_i8 * n256_i8 * nw, 0u);
            std::vector<float> h_wg((size_t)M_i8 * K_i8, 0.0f), h_wu((size_t)M_i8 * K_i8, 0.0f);
            auto fill_w = [&](std::vector<uint32_t> & h_raw, std::vector<float> & h_ref, float t_sc) {
                for (int r = 0; r < M_i8; ++r) {
                    for (int kb = 0; kb < n256_i8; ++kb) {
                        uint32_t * blk = &h_raw[((size_t)r * n256_i8 + kb) * nw];
                        if (fmt >= RDNA_TYPE_Q4A && fmt <= RDNA_TYPE_Q3A) {
                            fill_g32_blk(fmt, blk, t_sc, [&](int local_k, float wv) {
                                h_ref[(size_t)r * K_i8 + kb * 256 + local_k] = wv;
                            });
                            continue;
                        }
                        uint32_t sc4 = 0u;
                        for (int g = 0; g < 4; ++g) {
                            uint8_t sc = (uint8_t)(0x40 + (rand() % 48));
                            sc4 |= ((uint32_t)sc << (g * 8));
                            float dw = host_decode_e4m4_rel(sc) * t_sc;
                            if (fmt == RDNA_TYPE_V4_64) {
                                uint32_t w0 = 0, w1 = 0, w2 = 0;
                                for (int c = 0; c < 16; ++c) {
                                    uint32_t idx = rand() % 32, sgn = rand() & 1;
                                    if (c < 6) w0 |= (idx << (5 * c)); else if (c < 12) w1 |= (idx << (5 * (c - 6))); else w2 |= (idx << (5 * (c - 12)));
                                    if (c < 12) w2 |= (sgn << (20 + c)); else if (c < 14) w0 |= (sgn << (30 + c - 12)); else w1 |= (sgn << (30 + c - 14));
                                    uint32_t b4 = h_l32[idx]; float sf = sgn ? -1.0f : 1.0f;
                                    for (int j = 0; j < 4; ++j) h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + c * 4 + j] = sf * (2.0f * (float)(int8_t)((b4 >> (8 * j)) & 0xFF) + 1.0f) * dw;
                                }
                                blk[g * 3 + 0] = w0; blk[g * 3 + 1] = w1; blk[g * 3 + 2] = w2;
                            } else if (fmt == RDNA_TYPE_Q2U) {
                                for (int ww = 0; ww < 4; ++ww) {
                                    uint32_t p = 0;
                                    for (int qi = 0; qi < 4; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                        uint32_t q = rand() & 3u; p |= (q << (l4 * 8 + qi * 2));
                                        h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 4 + qi) * 4 + l4] = (2.0f * (float)q - 3.0f) * dw;
                                    }
                                    blk[g * 4 + ww] = p;
                                }
                            } else if (fmt == RDNA_TYPE_S4_8B) {
                                for (int ww = 0; ww < 4; ++ww) {
                                    uint32_t p = 0;
                                    for (int b = 0; b < 4; ++b) {
                                        uint8_t sh = rand() % 16, s4 = rand() % 16; p |= ((uint32_t)(sh | (s4 << 4)) << (8 * b));
                                        for (int j = 0; j < 4; ++j) {
                                            uint8_t bv = (uint8_t)((h_s16[sh] >> (8 * j)) & 0xFF);
                                            h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 4 + b) * 4 + j] = (((s4 >> j) & 1) ? -1.0f : 1.0f) * (2.0f * bv + 1.0f) * dw;
                                        }
                                    }
                                    blk[g * 4 + ww] = p;
                                }
                            } else if (fmt == RDNA_TYPE_Q3G_PERM) {
                                for (int h = 0; h < 2; ++h) {
                                    uint32_t s[8] = {0,0,0,0,0,0,0,0};
                                    for (int q8 = 0; q8 < 8; ++q8) for (int l4 = 0; l4 < 4; ++l4) {
                                        uint32_t idx = rand() % 8; s[q8] |= (idx << (8 * l4));
                                        h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (h * 8 + q8) * 4 + l4] = (float)q3g_lut[idx] * dw;
                                    }
                                    blk[g * 6 + h * 3 + 0] = s[0] | (s[1] << 3) | ((s[6] & 0x03030303u) << 6);
                                    blk[g * 6 + h * 3 + 1] = s[2] | (s[3] << 3) | (((s[6] >> 2) & 0x01010101u) << 6) | ((s[7] & 0x01010101u) << 7);
                                    blk[g * 6 + h * 3 + 2] = s[4] | (s[5] << 3) | (((s[7] >> 1) & 0x03030303u) << 6);
                                }
                            } else if (fmt == RDNA_TYPE_Q8I) {
                                for (int ww = 0; ww < 16; ++ww) {
                                    uint32_t p = 0;
                                    for (int l4 = 0; l4 < 4; ++l4) {
                                        int8_t q = (int8_t)((rand() % 255) - 127);
                                        p |= ((uint32_t)(uint8_t)q << (l4 * 8));
                                        h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + ww * 4 + l4] = (float)q * dw;
                                    }
                                    blk[g * 16 + ww] = p;
                                }
                            } else {
                                for (int ww = 0; ww < 8; ++ww) {
                                    uint32_t p = 0;
                                    for (int qi = 0; qi < 2; ++qi) for (int l4 = 0; l4 < 4; ++l4) {
                                        uint32_t q = rand() % 16; p |= (q << (l4 * 8 + qi * 4));
                                        h_ref[(size_t)r * K_i8 + kb * 256 + g * 64 + (ww * 2 + qi) * 4 + l4] = ((float)q - 8.0f) * dw;
                                    }
                                    blk[g * 8 + ww] = p;
                                }
                            }
                        }
                        blk[nw - 1] = sc4;
                    }
                }
            };
            fill_w(h_raw_g, h_wg, t_sg);
            fill_w(h_raw_u, h_wu, t_su);
            uint32_t * d_rg = nullptr, * d_sg_soa = nullptr, * d_ru = nullptr, * d_su_soa = nullptr;
            HIP_CHECK(hipMalloc(&d_rg, h_raw_g.size() * 4)); HIP_CHECK(hipMalloc(&d_sg_soa, h_raw_g.size() * 4));
            HIP_CHECK(hipMalloc(&d_ru, h_raw_u.size() * 4)); HIP_CHECK(hipMalloc(&d_su_soa, h_raw_u.size() * 4));
            HIP_CHECK(hipMemcpy(d_rg, h_raw_g.data(), h_raw_g.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ru, h_raw_u.data(), h_raw_u.size() * 4, hipMemcpyHostToDevice));
            repack_any(nw, d_rg, d_sg_soa, M_i8, n256_i8); repack_any(nw, d_ru, d_su_soa, M_i8, n256_i8);
            dim3 gr_sw((M_i8 + 63) / 64, (N_i8 + 63) / 64);
            if      (fmt == RDNA_TYPE_V4_64)    fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_V4_64>   <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, d_l32_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q2U)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q2U>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_S4_8B)    fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_S4_8B>   <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, d_s16_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q4I)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q4I>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q8I)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q8I>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q4A)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q4A>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q6I)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q6I>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q5A)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q5A>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q3A)      fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q3A>     <<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            else                                fused_rdna_wmma_i8_swiglu_kernel<RDNA_TYPE_Q3G_PERM><<<gr_sw, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_i8, K_i8, t_sg, t_su);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> h_ysw((size_t)N_i8 * M_i8);
            HIP_CHECK(hipMemcpy(h_ysw.data(), d_yi8, h_ysw.size() * 4, hipMemcpyDeviceToHost));
            double e2 = 0, r2 = 0, mabs = 0;
            for (int n = 0; n < N_i8; ++n) {
                for (int r = 0; r < M_i8; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (int k = 0; k < K_i8; ++k) {
                        double xv = (double)h_xi8_tok[(size_t)n * K_i8 + k] * (double)h_xsc_tok[n];
                        ag += (double)h_wg[(size_t)r * K_i8 + k] * xv;
                        au += (double)h_wu[(size_t)r * K_i8 + k] * xv;
                    }
                    double ref = (ag / (1.0 + exp(-ag))) * au;
                    double d = fabs((double)h_ysw[(size_t)n * M_i8 + r] - ref);
                    mabs = std::max(mabs, d); e2 += d * d; r2 += ref * ref;
                }
            }
            double rel = sqrt(e2 / (r2 + 1e-18));
            bool ok_sw = (rel < 1e-5);
            printf("  [Fused SwiGLU WMMA %-8s] rel_err=%.3e (max_abs=%.3e)  %s\n", fnames_i8[fi], rel, mabs, ok_sw ? "PASS" : "FAIL");
            if (!ok_sw) { HIP_CHECK(hipFree(d_rg)); HIP_CHECK(hipFree(d_sg_soa)); HIP_CHECK(hipFree(d_ru)); HIP_CHECK(hipFree(d_su_soa)); return false; }

            // Also verify Small-Batch N<=16 (N_s=11) 32M x 16N Split-K WMMA GEMM & SwiGLU parity!
            const int N_s = 11;
            dim3 gr_n16(M_i8 / 32, 1);
            if      (fmt == RDNA_TYPE_V4_64)    fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_V4_64>   <<<gr_n16, 128>>>(d_sg_soa, d_l32_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q2U)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q2U>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_S4_8B)    fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_S4_8B>   <<<gr_n16, 128>>>(d_sg_soa, d_s16_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q4I)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q4I>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q8I)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q8I>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q4A)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q4A>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q6I)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q6I>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q5A)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q5A>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else if (fmt == RDNA_TYPE_Q3A)      fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q3A>     <<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            else                                fused_rdna_wmma_i8_gemm_n16_kernel<RDNA_TYPE_Q3G_PERM><<<gr_n16, 128>>>(d_sg_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, false);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> h_yn16((size_t)N_s * M_i8);
            HIP_CHECK(hipMemcpy(h_yn16.data(), d_yi8, h_yn16.size() * 4, hipMemcpyDeviceToHost));
            double ge2 = 0, gr2 = 0;
            for (int n = 0; n < N_s; ++n) for (int r = 0; r < M_i8; ++r) {
                double ag = 0.0;
                for (int k = 0; k < K_i8; ++k) ag += (double)h_wg[(size_t)r * K_i8 + k] * (double)h_xi8_tok[(size_t)n * K_i8 + k] * (double)h_xsc_tok[n];
                double d = (double)h_yn16[(size_t)n * M_i8 + r] - ag;
                ge2 += d * d; gr2 += ag * ag;
            }
            if      (fmt == RDNA_TYPE_V4_64)    fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_V4_64>   <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, d_l32_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q2U)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q2U>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_S4_8B)    fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_S4_8B>   <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, d_s16_i8, d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q4I)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q4I>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q8I)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q8I>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q4A)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q4A>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q6I)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q6I>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q5A)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q5A>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else if (fmt == RDNA_TYPE_Q3A)      fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q3A>     <<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            else                                fused_rdna_wmma_i8_swiglu_n16_kernel<RDNA_TYPE_Q3G_PERM><<<gr_n16, 128>>>(d_sg_soa, d_su_soa, nullptr,  d_xi8_t, d_xsc_t, d_yi8, M_i8, N_s, K_i8, t_sg, t_su);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(h_yn16.data(), d_yi8, h_yn16.size() * 4, hipMemcpyDeviceToHost));
            double se2 = 0, sr2 = 0;
            for (int n = 0; n < N_s; ++n) for (int r = 0; r < M_i8; ++r) {
                double ref = (double)h_ysw[(size_t)n * M_i8 + r];
                double d = (double)h_yn16[(size_t)n * M_i8 + r] - ref;
                se2 += d * d; sr2 += ref * ref;
            }
            double grel_n16 = sqrt(ge2 / (gr2 + 1e-18)), srel_n16 = sqrt(se2 / (sr2 + 1e-18));
            bool ok_n16 = (grel_n16 < 1e-5 && srel_n16 < 1e-5);
            printf("  [Fused N16 WMMA    %-8s] gemm_rel=%.3e swiglu_rel=%.3e  %s\n", fnames_i8[fi], grel_n16, srel_n16, ok_n16 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_rg)); HIP_CHECK(hipFree(d_sg_soa)); HIP_CHECK(hipFree(d_ru)); HIP_CHECK(hipFree(d_su_soa));
            if (!ok_n16) return false;
        }
        HIP_CHECK(hipFree(d_xi8_t)); HIP_CHECK(hipFree(d_xsc_t));

        // ---- Single-X-Read RDNA 4 GDN Alpha+Beta FP16 Kernel Unit Test (M=48, N=53, K=512) ----
        {
            const int M_ab = 48, N_ab = 53, K_ab = 512;
            std::vector<__half> h_wb((size_t)M_ab * K_ab), h_wa((size_t)M_ab * K_ab), h_xab((size_t)N_ab * K_ab);
            std::vector<float> h_dt(M_ab), h_A(M_ab);
            auto rf_ab = []() { return ((float)(rand() % 2001) / 1000.0f - 1.0f) * 0.25f; };
            for (auto & v : h_wb)  v = __float2half(rf_ab());
            for (auto & v : h_wa)  v = __float2half(rf_ab());
            for (auto & v : h_xab) v = __float2half(rf_ab());
            for (int r = 0; r < M_ab; ++r) { h_dt[r] = rf_ab(); h_A[r] = -fabsf(rf_ab()) - 0.1f; }
            __half * d_wb = nullptr, * d_wa = nullptr, * d_xab = nullptr;
            float * d_dt = nullptr, * d_A = nullptr, * d_bo = nullptr, * d_go = nullptr;
            HIP_CHECK(hipMalloc(&d_wb, h_wb.size() * 2)); HIP_CHECK(hipMalloc(&d_wa, h_wa.size() * 2));
            HIP_CHECK(hipMalloc(&d_xab, h_xab.size() * 2));
            HIP_CHECK(hipMalloc(&d_dt, M_ab * 4)); HIP_CHECK(hipMalloc(&d_A, M_ab * 4));
            HIP_CHECK(hipMalloc(&d_bo, (size_t)N_ab * M_ab * 4)); HIP_CHECK(hipMalloc(&d_go, (size_t)N_ab * M_ab * 4));
            HIP_CHECK(hipMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wa, h_wa.data(), h_wa.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_xab, h_xab.data(), h_xab.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_dt, h_dt.data(), M_ab * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_A, h_A.data(), M_ab * 4, hipMemcpyHostToDevice));
            batched_gdn_ab_f16_rdna4_kernel<<<dim3((N_ab + 15) / 16, (M_ab + 47) / 48), 192>>>(d_wb, d_wa, d_xab, d_dt, d_A, d_bo, d_go, M_ab, N_ab, K_ab);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> h_bo((size_t)N_ab * M_ab), h_go((size_t)N_ab * M_ab);
            HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, h_bo.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_go.data(), d_go, h_go.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_wb)); HIP_CHECK(hipFree(d_wa)); HIP_CHECK(hipFree(d_xab));
            HIP_CHECK(hipFree(d_dt)); HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_bo)); HIP_CHECK(hipFree(d_go));
            double be2 = 0, br2 = 0, ge2 = 0, gr2 = 0;
            for (int n = 0; n < N_ab; ++n) {
                for (int r = 0; r < M_ab; ++r) {
                    double sb = 0.0, sa = 0.0;
                    for (int k = 0; k < K_ab; ++k) {
                        double xv = (double)__half2float(h_xab[(size_t)n * K_ab + k]);
                        sb += (double)__half2float(h_wb[(size_t)r * K_ab + k]) * xv;
                        sa += (double)__half2float(h_wa[(size_t)r * K_ab + k]) * xv;
                    }
                    double b_ref = 1.0 / (1.0 + exp(-sb));
                    double av = sa + (double)h_dt[r];
                    double sp = (av > 20.0) ? av : log(1.0 + exp(av));
                    double g_ref = sp * (double)h_A[r];
                    double db = (double)h_bo[(size_t)n * M_ab + r] - b_ref;
                    double dg = (double)h_go[(size_t)n * M_ab + r] - g_ref;
                    be2 += db * db; br2 += b_ref * b_ref;
                    ge2 += dg * dg; gr2 += g_ref * g_ref;
                }
            }
            double brel = sqrt(be2 / (br2 + 1e-18)), grel = sqrt(ge2 / (gr2 + 1e-18));
            bool ok_ab = (brel < 1e-4 && grel < 1e-4);
            printf("  [GDN Alpha/Beta RDNA4    ] beta_rel=%.3e | g_rel=%.3e  %s\n", brel, grel, ok_ab ? "PASS" : "FAIL");
            if (!ok_ab) return false;
        }
        HIP_CHECK(hipFree(d_xr)); HIP_CHECK(hipFree(d_sg)); HIP_CHECK(hipFree(d_xi8));
        HIP_CHECK(hipFree(d_xsc)); HIP_CHECK(hipFree(d_yi8));
        HIP_CHECK(hipFree(d_l32_i8)); HIP_CHECK(hipFree(d_s16_i8));
    }

    // ---- Bug-to-Property Test A: 0-ULP Bit-Exact GDN K=1 / K=2 / K=3 + Deferred Commit Invariance ----
    {
        printf("\n=== GDN 0-ULP Bit-Exact K=1 / K=2 / K=3 + Deferred Commit Invariance Test ===\n");
        const int nk = 4, nv = 12, key_dim = nk * 128, d_in = nv * 128, conv_ch = (2 * nk + nv) * 128;
        const size_t s_elems = (size_t)nv * 128 * 128;
        srand(20261130);
        auto rf = []() { return ((float)(rand() % 20001) / 10000.0f) - 1.0f; };
        std::vector<float> h_s0(s_elems), h_qkv(3 * (size_t)conv_ch), h_g(3 * nv), h_b(3 * nv);
        for (size_t i = 0; i < s_elems; ++i) h_s0[i] = rf() * 0.5f;
        for (int st_i = 0; st_i < 3; ++st_i) {
            float * row = h_qkv.data() + (size_t)st_i * conv_ch;
            for (int kh = 0; kh < 2 * nk; ++kh) {
                double ss = 0.0;
                for (int d = 0; d < 128; ++d) { float x = rf(); row[kh * 128 + d] = x; ss += (double)x * x; }
                float inv = 1.0f / sqrtf((float)ss + 1e-6f);
                for (int d = 0; d < 128; ++d) row[kh * 128 + d] *= inv;
            }
            for (int d = 0; d < d_in; ++d) row[2 * key_dim + d] = rf() * 2.5f;
            for (int h = 0; h < nv; ++h) {
                h_g[st_i * nv + h] = -0.05f - 2.0f * ((float)(rand() % 10000) / 10000.0f);
                h_b[st_i * nv + h] = 0.05f + 0.90f * ((float)(rand() % 10000) / 10000.0f);
            }
        }
        float *dqkv, *dg, *db, *ds_k1, *ds_k2, *ds_k3, *do_k1, *do_k2, *do_k3;
        float *dk1, *dv1, *dge1, *dbeta1, *dk2, *dv2, *dge2, *dbeta2;
        float **d_sptr_k2, **d_sptr_k3;
        HIP_CHECK(hipMalloc(&dqkv,   h_qkv.size() * 4)); HIP_CHECK(hipMalloc(&dg, h_g.size() * 4)); HIP_CHECK(hipMalloc(&db, h_b.size() * 4));
        HIP_CHECK(hipMalloc(&ds_k1,  s_elems * 4));      HIP_CHECK(hipMalloc(&ds_k2, s_elems * 4)); HIP_CHECK(hipMalloc(&ds_k3, s_elems * 4));
        HIP_CHECK(hipMalloc(&do_k1,  3 * (size_t)d_in * 4));
        HIP_CHECK(hipMalloc(&do_k2,  2 * (size_t)d_in * 4));
        HIP_CHECK(hipMalloc(&do_k3,  3 * (size_t)d_in * 4));
        HIP_CHECK(hipMalloc(&dk1, key_dim * 4)); HIP_CHECK(hipMalloc(&dv1, d_in * 4)); HIP_CHECK(hipMalloc(&dge1, nv * 4)); HIP_CHECK(hipMalloc(&dbeta1, nv * 4));
        HIP_CHECK(hipMalloc(&dk2, key_dim * 4)); HIP_CHECK(hipMalloc(&dv2, d_in * 4)); HIP_CHECK(hipMalloc(&dge2, nv * 4)); HIP_CHECK(hipMalloc(&dbeta2, nv * 4));
        HIP_CHECK(hipMalloc(&d_sptr_k2, sizeof(float *))); HIP_CHECK(hipMalloc(&d_sptr_k3, sizeof(float *)));
        HIP_CHECK(hipMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dg,   h_g.data(),   h_g.size() * 4,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db,   h_b.data(),   h_b.size() * 4,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sptr_k2, &ds_k2, sizeof(float *), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sptr_k3, &ds_k3, sizeof(float *), hipMemcpyHostToDevice));

        auto count_bit_diffs = [](const std::vector<float> & a, const std::vector<float> & b, size_t n) -> size_t {
            size_t diffs = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t ua = 0, ub = 0;
                memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
                if (ua != ub) diffs++;
            }
            return diffs;
        };

        std::vector<float> s1_ref(s_elems), s2_ref(s_elems), s3_ref(s_elems), s_got(s_elems);
        std::vector<float> o_k1(3 * (size_t)d_in), o_k2(2 * (size_t)d_in), o_k3(3 * (size_t)d_in);
        for (int gm = 0; gm < 2; ++gm) {
            bool grouped = (gm == 0);
            HIP_CHECK(hipMemcpy(ds_k1, h_s0.data(), s_elems * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(ds_k2, h_s0.data(), s_elems * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(ds_k3, h_s0.data(), s_elems * 4, hipMemcpyHostToDevice));

            // K=1 reference: 3 sequential steps capturing S_1, S_2, S_3
            gdn_recurrence_generic_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv + 0 * conv_ch, dg + 0 * nv, db + 0 * nv, ds_k1, do_k1 + 0 * d_in, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s1_ref.data(), ds_k1, s_elems * 4, hipMemcpyDeviceToHost));
            gdn_recurrence_generic_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv + 1 * conv_ch, dg + 1 * nv, db + 1 * nv, ds_k1, do_k1 + 1 * d_in, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s2_ref.data(), ds_k1, s_elems * 4, hipMemcpyDeviceToHost));
            gdn_recurrence_generic_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv + 2 * conv_ch, dg + 2 * nv, db + 2 * nv, ds_k1, do_k1 + 2 * d_in, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s3_ref.data(), ds_k1, s_elems * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_k1.data(),   do_k1, 3 * (size_t)d_in * 4, hipMemcpyDeviceToHost));

            // K=2 verify -> check S_1 & out[0..1], then commit_step1 -> check S_2!
            gdn_recurrence_k2_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv, dg, db, ds_k2, do_k2, dk1, dv1, dge1, dbeta1, conv_ch, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s_got.data(), ds_k2, s_elems * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_k2.data(),  do_k2, 2 * (size_t)d_in * 4, hipMemcpyDeviceToHost));
            size_t d_k2_s1 = count_bit_diffs(s_got, s1_ref, s_elems);
            size_t d_k2_o  = count_bit_diffs(o_k2, o_k1, 2 * (size_t)d_in);
            gdn_commit_step1_ssm_all_kernel<<<dim3(nv, 8, 1), dim3(32, 4)>>>(d_sptr_k2, dk1, dv1, dge1, dbeta1, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s_got.data(), ds_k2, s_elems * 4, hipMemcpyDeviceToHost));
            size_t d_k2_s2 = count_bit_diffs(s_got, s2_ref, s_elems);

            // K=3 verify -> check S_1 & out[0..2], then commit_step12 -> check S_3!
            gdn_recurrence_k3_kernel<<<dim3(nv, 8), dim3(32, 4)>>>(dqkv, dg, db, ds_k3, do_k3, dk1, dv1, dge1, dbeta1, dk2, dv2, dge2, dbeta2, conv_ch, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s_got.data(), ds_k3, s_elems * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_k3.data(),  do_k3, 3 * (size_t)d_in * 4, hipMemcpyDeviceToHost));
            size_t d_k3_s1 = count_bit_diffs(s_got, s1_ref, s_elems);
            size_t d_k3_o  = count_bit_diffs(o_k3, o_k1, 3 * (size_t)d_in);
            gdn_commit_step12_ssm_all_kernel<<<dim3(nv, 8, 1), dim3(32, 4)>>>(d_sptr_k3, dk1, dv1, dge1, dbeta1, dk2, dv2, dge2, dbeta2, nk, nv, grouped);
            HIP_CHECK(hipMemcpy(s_got.data(), ds_k3, s_elems * 4, hipMemcpyDeviceToHost));
            size_t d_k3_s3 = count_bit_diffs(s_got, s3_ref, s_elems);

            bool gdn_ok = (d_k2_s1 == 0 && d_k2_o == 0 && d_k2_s2 == 0 && d_k3_s1 == 0 && d_k3_o == 0 && d_k3_s3 == 0);
            printf("  [GDN 0-ULP grouped=%d] K2_bit_diffs=(s1:%zu,out:%zu,s2:%zu) | K3_bit_diffs=(s1:%zu,out:%zu,s3:%zu)  %s\n",
                   (int)grouped, d_k2_s1, d_k2_o, d_k2_s2, d_k3_s1, d_k3_o, d_k3_s3, gdn_ok ? "PASS" : "FAIL");
            if (!gdn_ok) return false;
        }
        HIP_CHECK(hipFree(dqkv)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db));
        HIP_CHECK(hipFree(ds_k1)); HIP_CHECK(hipFree(ds_k2)); HIP_CHECK(hipFree(ds_k3));
        HIP_CHECK(hipFree(do_k1)); HIP_CHECK(hipFree(do_k2)); HIP_CHECK(hipFree(do_k3));
        HIP_CHECK(hipFree(dk1)); HIP_CHECK(hipFree(dv1)); HIP_CHECK(hipFree(dge1)); HIP_CHECK(hipFree(dbeta1));
        HIP_CHECK(hipFree(dk2)); HIP_CHECK(hipFree(dv2)); HIP_CHECK(hipFree(dge2)); HIP_CHECK(hipFree(dbeta2));
        HIP_CHECK(hipFree(d_sptr_k2)); HIP_CHECK(hipFree(d_sptr_k3));
    }

    // ---- Bug-to-Property Test B: Zero-Group E4M4 (sc==0) & Zero-Activation Boundary Test (ALL 5 Formats) ----
    {
        printf("\n=== Zero-Group E4M4 (sc==0) & Zero-Activation Adversarial Boundary Test (ALL 5 Formats) ===\n");
        const int M_z = 128, K_z = 512, n256_z = K_z / 256, n_g64_z = K_z / 64, N_z = 3;
        std::vector<float> h_xz((size_t)N_z * K_z, 0.0f), h_sgz(K_z, 1.0f);
        for (int k = 0; k < K_z; ++k) {
            h_sgz[k] = (k & 1) ? -1.0f : 1.0f;
            h_xz[0 * K_z + k] = 0.0f; // x0: exact all-zero vector!
            h_xz[1 * K_z + k] = ((float)((k * 37) % 201) - 100.0f) * 0.015f; // x1: dense non-zero
            h_xz[2 * K_z + k] = ((k / 64) % 2 == 0) ? 0.0f : (((k % 7) - 3) * 2.5f); // x2: mixed zero/large groups
        }
        float * d_xz = nullptr, * d_sgz = nullptr, * d_xscz = nullptr, * d_yz = nullptr;
        Q8Blk128 * d_q8z = nullptr;
        int8_t * d_xi8z = nullptr;
        HIP_CHECK(hipMalloc(&d_xz,   h_xz.size() * 4));
        HIP_CHECK(hipMalloc(&d_sgz,  K_z * 4));
        HIP_CHECK(hipMalloc(&d_q8z,  (size_t)N_z * (K_z / 128) * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_xi8z, (size_t)N_z * K_z));
        HIP_CHECK(hipMalloc(&d_xscz, (size_t)n_g64_z * N_z * 4));
        HIP_CHECK(hipMalloc(&d_yz,   (size_t)9 * M_z * 4)); // [k1_0..2, k2_0..1, k3_0..2, wmma_0..2(reused)]
        HIP_CHECK(hipMemcpy(d_xz,  h_xz.data(),  h_xz.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sgz, h_sgz.data(), K_z * 4,         hipMemcpyHostToDevice));

        rmsnorm_fwht512_q8_batched_kernel<true><<<dim3(K_z / 512, N_z), 128>>>(d_xz, nullptr, d_sgz, nullptr, d_q8z, K_z);
        if (arch.has_hw_fp8) {
            batched_fwht512_to_i8_g64_kernel<false><<<dim3(K_z / 512, N_z), 128>>>(d_xz, nullptr, d_sgz, nullptr, d_xi8z, d_xscz, K_z, N_z);
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint32_t> h_l32z(32, 0x050301FFu), h_s16z(16, 0x07050301u);
        std::vector<uint32_t> h_l32z_i8(32), h_s16z_i8(16);
        for (int i = 0; i < 32; ++i) h_l32z_i8[i] = rdna_host_encode_odd4_to_i8(h_l32z[i], false);
        for (int i = 0; i < 16; ++i) h_s16z_i8[i] = rdna_host_encode_odd4_to_i8(h_s16z[i], true);
        uint32_t *d_l32z, *d_s16z, *d_l32z_i8, *d_s16z_i8;
        HIP_CHECK(hipMalloc(&d_l32z, 32 * 4)); HIP_CHECK(hipMalloc(&d_s16z, 16 * 4));
        HIP_CHECK(hipMalloc(&d_l32z_i8, 32 * 4)); HIP_CHECK(hipMalloc(&d_s16z_i8, 16 * 4));
        HIP_CHECK(hipMemcpy(d_l32z, h_l32z.data(), 32 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s16z, h_s16z.data(), 16 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_l32z_i8, h_l32z_i8.data(), 32 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s16z_i8, h_s16z_i8.data(), 16 * 4, hipMemcpyHostToDevice));

        const uint32_t fmts_z[10] = { RDNA_TYPE_V4_64, RDNA_TYPE_Q2U, RDNA_TYPE_S4_8B, RDNA_TYPE_Q4I, RDNA_TYPE_Q3G_PERM, RDNA_TYPE_Q8I, RDNA_TYPE_Q4A, RDNA_TYPE_Q6I, RDNA_TYPE_Q5A, RDNA_TYPE_Q3A };
        const char * fnames_z[10] = { "V4_64", "Q2U", "S4_8B", "Q4I", "Q3G_PERM", "Q8I", "Q4A", "Q6I", "Q5A", "Q3A" };
        const int q8_stride = K_z / 128;
        for (int fi = 0; fi < 10; ++fi) {
            uint32_t fmt = fmts_z[fi];
            int nw = rdna_words_per_256(fmt);
            bool is_g32 = (fmt >= RDNA_TYPE_Q4A && fmt <= RDNA_TYPE_Q3A);
            int nc = (fmt == RDNA_TYPE_Q4A) ? 32 : (fmt == RDNA_TYPE_Q6I ? 48 : (fmt == RDNA_TYPE_Q5A ? 40 : (fmt == RDNA_TYPE_Q3A ? 24 : nw - 1)));
            std::vector<uint32_t> h_rawz((size_t)M_z * n256_z * nw, 0xFFFFFFFFu); // adversarial all-1 payload!
            for (int r = 0; r < M_z; ++r) {
                for (int kb = 0; kb < n256_z; ++kb) {
                    uint32_t * blk = &h_rawz[((size_t)r * n256_z + kb) * nw];
                    if ((r & 1) == 0) {
                        if (is_g32) {
                            blk[nc + 0] = 0u; blk[nc + 1] = 0u;
                            if (fmt != RDNA_TYPE_Q6I) { blk[nc + 2] = 0x50505050u; blk[nc + 3] = 0x50505050u; }
                        } else {
                            blk[nw - 1] = 0x00000000u; // ALL 4 E4M4 group scales == 0!
                        }
                    } else {
                        for (int w = 0; w < nc; ++w) blk[w] = 0x13579BDFu ^ ((uint32_t)(r * 257 + kb * 31 + w * 17));
                        if (is_g32) {
                            blk[nc + 0] = 0x70686058u; blk[nc + 1] = 0x70686058u;
                            if (fmt != RDNA_TYPE_Q6I) { blk[nc + 2] = 0x38383838u; blk[nc + 3] = 0x38383838u; }
                        } else {
                            blk[nw - 1] = 0x70686058u; // valid non-zero scales
                        }
                    }
                }
            }
            uint32_t * d_rawz = nullptr, * d_soaz = nullptr;
            HIP_CHECK(hipMalloc(&d_rawz, h_rawz.size() * 4)); HIP_CHECK(hipMalloc(&d_soaz, h_rawz.size() * 4));
            HIP_CHECK(hipMemcpy(d_rawz, h_rawz.data(), h_rawz.size() * 4, hipMemcpyHostToDevice));
            repack_any(nw, d_rawz, d_soaz, M_z, n256_z);

            auto run_gemv_only = [&]<uint32_t F>(const uint32_t * lut_p) {
                for (int bi = 0; bi < 3; ++bi) {
                    rdna_gemv_kw_kernel<F, 4, GEMV_STORE, 1><<<M_z / 32, dim3(32, 4)>>>(
                        d_soaz, d_q8z + bi * q8_stride, lut_p, d_yz + bi * M_z, n256_z, 0.05f);
                }
                rdna_gemv_k2_kernel<F, 4, GEMV_STORE, 1><<<M_z / 32, dim3(32, 4)>>>(
                    d_soaz, d_q8z + 0 * q8_stride, d_q8z + 1 * q8_stride, lut_p, d_yz + 3 * M_z, d_yz + 4 * M_z, n256_z, 0.05f);
                rdna_gemv_k3_kernel<F, 4, GEMV_STORE, 1><<<M_z / 32, dim3(32, 4)>>>(
                    d_soaz, d_q8z + 0 * q8_stride, d_q8z + 1 * q8_stride, d_q8z + 2 * q8_stride, lut_p,
                    d_yz + 5 * M_z, d_yz + 6 * M_z, d_yz + 7 * M_z, n256_z, 0.05f);
            };
            if      (fmt == RDNA_TYPE_V4_64)    run_gemv_only.template operator()<RDNA_TYPE_V4_64>(d_l32z);
            else if (fmt == RDNA_TYPE_Q2U)      run_gemv_only.template operator()<RDNA_TYPE_Q2U>(nullptr);
            else if (fmt == RDNA_TYPE_S4_8B)    run_gemv_only.template operator()<RDNA_TYPE_S4_8B>(d_s16z);
            else if (fmt == RDNA_TYPE_Q3G_PERM) run_gemv_only.template operator()<RDNA_TYPE_Q3G_PERM>(nullptr);
            else if (fmt == RDNA_TYPE_Q8I)      run_gemv_only.template operator()<RDNA_TYPE_Q8I>(nullptr);
            else if (fmt == RDNA_TYPE_Q4A)      run_gemv_only.template operator()<RDNA_TYPE_Q4A>(nullptr);
            else if (fmt == RDNA_TYPE_Q6I)      run_gemv_only.template operator()<RDNA_TYPE_Q6I>(nullptr);
            else if (fmt == RDNA_TYPE_Q5A)      run_gemv_only.template operator()<RDNA_TYPE_Q5A>(nullptr);
            else if (fmt == RDNA_TYPE_Q3A)      run_gemv_only.template operator()<RDNA_TYPE_Q3A>(nullptr);
            else                                run_gemv_only.template operator()<RDNA_TYPE_Q4I>(nullptr);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> h_gv(8 * M_z), h_wm(3 * M_z, 0.0f);
            HIP_CHECK(hipMemcpy(h_gv.data(), d_yz, 8 * M_z * 4, hipMemcpyDeviceToHost));
            if (arch.has_hw_fp8) {
                dim3 gr_w((M_z + 127) / 128, (N_z + 63) / 64);
                if      (fmt == RDNA_TYPE_V4_64)    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_V4_64,    true><<<gr_w, 128>>>(d_soaz, d_l32z_i8, d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q2U)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q2U,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_S4_8B)    fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_S4_8B,    true><<<gr_w, 128>>>(d_soaz, d_s16z_i8, d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q3G_PERM) fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3G_PERM, true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q8I)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q8I,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q4A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4A,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q6I)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q6I,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q5A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q5A,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else if (fmt == RDNA_TYPE_Q3A)      fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q3A,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                else                                fused_rdna_wmma_i8_gemm_kernel<RDNA_TYPE_Q4I,      true><<<gr_w, 128>>>(d_soaz, nullptr,   d_xi8z, d_xscz, d_yz, M_z, N_z, K_z, 0.05f, false);
                HIP_CHECK(hipDeviceSynchronize());
                HIP_CHECK(hipMemcpy(h_wm.data(), d_yz, 3 * M_z * 4, hipMemcpyDeviceToHost));
            }
            HIP_CHECK(hipFree(d_rawz)); HIP_CHECK(hipFree(d_soaz));

            int nan_inf = 0, bad_zero = 0, k_mismatch = 0;
            for (float v : h_gv) if (!std::isfinite(v)) nan_inf++;
            for (float v : h_wm) if (!std::isfinite(v)) nan_inf++;
            for (int r = 0; r < M_z; ++r) {
                // x0 (all-zero activation) MUST be exact 0.0f across K1/K2/K3/WMMA
                if (h_gv[0 * M_z + r] != 0.0f || h_gv[3 * M_z + r] != 0.0f || h_gv[5 * M_z + r] != 0.0f || h_wm[0 * M_z + r] != 0.0f) bad_zero++;
                // Even rows (sc==0, all-1 payload) MUST be exact 0.0f on ALL activations x0, x1, x2!
                if ((r & 1) == 0) {
                    for (int s_i = 0; s_i < 8; ++s_i) if (h_gv[s_i * M_z + r] != 0.0f) bad_zero++;
                    for (int b_i = 0; b_i < 3; ++b_i) if (h_wm[b_i * M_z + r] != 0.0f) bad_zero++;
                }
                // Bit-exact K1 == K2 == K3 across all rows (x0, x1, x2)
                uint32_t u1a, u1b, u1c, u2a, u2b, u3a, u3b, u3c;
                memcpy(&u1a, &h_gv[0 * M_z + r], 4); memcpy(&u1b, &h_gv[1 * M_z + r], 4); memcpy(&u1c, &h_gv[2 * M_z + r], 4);
                memcpy(&u2a, &h_gv[3 * M_z + r], 4); memcpy(&u2b, &h_gv[4 * M_z + r], 4);
                memcpy(&u3a, &h_gv[5 * M_z + r], 4); memcpy(&u3b, &h_gv[6 * M_z + r], 4); memcpy(&u3c, &h_gv[7 * M_z + r], 4);
                if (u1a != u2a || u1b != u2b || u1a != u3a || u1b != u3b || u1c != u3c) k_mismatch++;
            }
            bool zok = (nan_inf == 0 && bad_zero == 0 && k_mismatch == 0);
            printf("  [Zero-Scale/Act %-8s] nan_inf=%d | bad_zero=%d | K1/K2/K3_bit_diff=%d  %s\n",
                   fnames_z[fi], nan_inf, bad_zero, k_mismatch, zok ? "PASS" : "FAIL");
            if (!zok) return false;
        }
        HIP_CHECK(hipFree(d_xz)); HIP_CHECK(hipFree(d_sgz)); HIP_CHECK(hipFree(d_q8z));
        HIP_CHECK(hipFree(d_xi8z)); HIP_CHECK(hipFree(d_xscz)); HIP_CHECK(hipFree(d_yz));
        HIP_CHECK(hipFree(d_l32z)); HIP_CHECK(hipFree(d_s16z)); HIP_CHECK(hipFree(d_l32z_i8)); HIP_CHECK(hipFree(d_s16z_i8));
    }

    // ---- Bug-to-Property Test C: Single-KV-Read Multi-Token FA (K=2, K=3) vs K=1 Parity at Page & Split-KV Boundaries ----
    {
        printf("\n=== Single-KV-Read Multi-Token FA (K=2/K=3) vs K=1 Parity (pos0=63 & pos0=255, All 3 KV Modes) ===\n");
        const int nh = 24, nkv = 4, q_dim = nh * 512, kv_dim = nkv * 256, out_dim = nh * 256;
        const int gqa = nh / nkv;
        const int gt  = choose_gqa_tile(gqa, arch.max_kv_gqa_tile);
        const int max_pos_t = 260, n_pages_t = (max_pos_t + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        const float freq_b = 10000000.0f, eps_t = 1e-6f;
        srand(20261201);
        auto rff = []() { return ((float)(rand() % 2001) / 1000.0f - 1.0f) * 0.4f; };

        std::vector<float> h_qn(256), h_kn(256);
        for (int i = 0; i < 256; ++i) { h_qn[i] = 0.8f + 0.4f * fabsf(rff()); h_kn[i] = 0.8f + 0.4f * fabsf(rff()); }
        std::vector<float> h_q_all((size_t)max_pos_t * q_dim), h_k_all((size_t)max_pos_t * kv_dim), h_v_all((size_t)max_pos_t * kv_dim);
        for (auto & x : h_q_all) x = rff();
        for (auto & x : h_k_all) x = rff();
        for (auto & x : h_v_all) x = rff();

        float *d_qn, *d_kn, *d_q3, *d_k3, *d_v3, *d_qrot3, *d_out_ref, *d_out_k2, *d_out_k3;
        float *d_pm1, *d_pl1, *d_po1, *d_pm3, *d_pl3, *d_po3;
        int32_t *d_pos3;
        HIP_CHECK(hipMalloc(&d_qn, 256 * 4)); HIP_CHECK(hipMalloc(&d_kn, 256 * 4));
        HIP_CHECK(hipMalloc(&d_q3, 3 * (size_t)q_dim * 4));
        HIP_CHECK(hipMalloc(&d_k3, 3 * (size_t)kv_dim * 4));
        HIP_CHECK(hipMalloc(&d_v3, 3 * (size_t)kv_dim * 4));
        HIP_CHECK(hipMalloc(&d_qrot3, 3 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_ref, 3 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_k2,  2 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_k3,  3 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_pm1, (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_pl1, (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_po1, (size_t)nh * FA_SPLIT_KV * 256 * 4));
        HIP_CHECK(hipMalloc(&d_pm3, 3 * (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_pl3, 3 * (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_po3, 3 * (size_t)nh * FA_SPLIT_KV * 256 * 4));
        HIP_CHECK(hipMalloc(&d_pos3, 3 * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), 256 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), 256 * 4, hipMemcpyHostToDevice));

        const char * mnames[3] = { "q8_0", "rdna2_k4", "rdna2" };
        const int test_pos0[2] = { 63, 255 };
        for (int mi = 0; mi < 3; ++mi) {
            size_t pg_bytes = (mi == 0) ? ((size_t)2 * nkv * KV_PAGE_SIZE * sizeof(KVQ8HeadTok))
                            : (mi == 1) ? ((size_t)nkv * KV_PAGE_SIZE * (sizeof(KVRDNA4HeadTok) + sizeof(KVRDNA2HeadTok)))
                                        : ((size_t)2 * nkv * KV_PAGE_SIZE * sizeof(KVRDNA2HeadTok));
            std::vector<uint8_t *> h_pt(n_pages_t);
            uint8_t * d_pages_slab = nullptr;
            uint8_t ** d_pt = nullptr;
            HIP_CHECK(hipMalloc(&d_pages_slab, (size_t)n_pages_t * pg_bytes));
            HIP_CHECK(hipMemset(d_pages_slab, 0, (size_t)n_pages_t * pg_bytes));
            for (int p = 0; p < n_pages_t; ++p) h_pt[p] = d_pages_slab + (size_t)p * pg_bytes;
            HIP_CHECK(hipMalloc(&d_pt, (size_t)n_pages_t * sizeof(uint8_t *)));
            HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), (size_t)n_pages_t * sizeof(uint8_t *), hipMemcpyHostToDevice));

            // Pre-populate KV pages for all positions 0 .. max_pos_t - 1
            for (int t = 0; t < max_pos_t; ++t) {
                HIP_CHECK(hipMemcpy(d_q3, h_q_all.data() + (size_t)t * q_dim,  q_dim * 4,  hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_k3, h_k_all.data() + (size_t)t * kv_dim, kv_dim * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_v3, h_v_all.data() + (size_t)t * kv_dim, kv_dim * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_pos3, &t, 4, hipMemcpyHostToDevice));
                if      (mi == 0) fa_qknorm_rope_kvstore_generic_kernel<<<nh + nkv, 256>>>(d_q3, d_k3, d_v3, d_qn, d_kn, d_pos3, d_qrot3, (KVQ8HeadTok * const *)d_pt, nh, nkv, freq_b, eps_t);
                else if (mi == 1) fa_qknorm_rope_kvstore_rdna_kernel<true> <<<nh + nkv, 32>>>(d_q3, d_k3, d_v3, d_qn, d_kn, d_pos3, d_qrot3, d_pt, nh, nkv, freq_b, eps_t);
                else              fa_qknorm_rope_kvstore_rdna_kernel<false><<<nh + nkv, 32>>>(d_q3, d_k3, d_v3, d_qn, d_kn, d_pos3, d_qrot3, d_pt, nh, nkv, freq_b, eps_t);
            }

            for (int pi = 0; pi < 2; ++pi) {
                int p0 = test_pos0[pi];
                int32_t pos_v[3] = { p0, p0 + 1, p0 + 2 };
                HIP_CHECK(hipMemcpy(d_pos3, pos_v, 12, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_q3, h_q_all.data() + (size_t)p0 * q_dim,  3 * (size_t)q_dim * 4,  hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_k3, h_k_all.data() + (size_t)p0 * kv_dim, 3 * (size_t)kv_dim * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_v3, h_v_all.data() + (size_t)p0 * kv_dim, 3 * (size_t)kv_dim * 4, hipMemcpyHostToDevice));

                // Reference: 3 sequential unified K=1 FA runs (MUST be 0-ULP bit-identical to K=2 & K=3!)
                for (int b = 0; b < 3; ++b) {
                    if (mi == 0) {
                        fa_qknorm_rope_kvstore_generic_kernel<<<nh + nkv, 256>>>(d_q3 + (size_t)b * q_dim, d_k3 + (size_t)b * kv_dim, d_v3 + (size_t)b * kv_dim, d_qn, d_kn, d_pos3 + b, d_qrot3 + (size_t)b * out_dim, (KVQ8HeadTok * const *)d_pt, nh, nkv, freq_b, eps_t);
                        auto lq = [&]<int G>() { fa_decode_splitkv_q8_multi_kernel<1, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, 1)>>>(d_qrot3 + (size_t)b * out_dim, (KVQ8HeadTok * const *)d_pt, d_pos3 + b, d_pm1, d_pl1, d_po1, nh, nkv); };
                        if (gt == 6) lq.template operator()<6>(); else if (gt == 3) lq.template operator()<3>(); else if (gt == 2) lq.template operator()<2>(); else lq.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<false, 1><<<dim3(nh, 1), 32>>>(d_pm1, d_pl1, d_po1, d_q3 + (size_t)b * q_dim, d_pos3 + b, d_out_ref + (size_t)b * out_dim, nh);
                    } else if (mi == 1) {
                        fa_qknorm_rope_kvstore_rdna_kernel<true><<<nh + nkv, 32>>>(d_q3 + (size_t)b * q_dim, d_k3 + (size_t)b * kv_dim, d_v3 + (size_t)b * kv_dim, d_qn, d_kn, d_pos3 + b, d_qrot3 + (size_t)b * out_dim, d_pt, nh, nkv, freq_b, eps_t);
                        auto l4 = [&]<int G>() { fa_decode_splitkv_rdna_multi_kernel<true, 1, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, 1)>>>(d_qrot3 + (size_t)b * out_dim, d_pt, d_pos3 + b, d_pm1, d_pl1, d_po1, nh, nkv); };
                        if (gt == 6) l4.template operator()<6>(); else if (gt == 3) l4.template operator()<3>(); else if (gt == 2) l4.template operator()<2>(); else l4.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<true, 1><<<dim3(nh, 1), 32>>>(d_pm1, d_pl1, d_po1, d_q3 + (size_t)b * q_dim, d_pos3 + b, d_out_ref + (size_t)b * out_dim, nh);
                    } else {
                        fa_qknorm_rope_kvstore_rdna_kernel<false><<<nh + nkv, 32>>>(d_q3 + (size_t)b * q_dim, d_k3 + (size_t)b * kv_dim, d_v3 + (size_t)b * kv_dim, d_qn, d_kn, d_pos3 + b, d_qrot3 + (size_t)b * out_dim, d_pt, nh, nkv, freq_b, eps_t);
                        auto l2 = [&]<int G>() { fa_decode_splitkv_rdna_multi_kernel<false, 1, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, 1)>>>(d_qrot3 + (size_t)b * out_dim, d_pt, d_pos3 + b, d_pm1, d_pl1, d_po1, nh, nkv); };
                        if (gt == 6) l2.template operator()<6>(); else if (gt == 3) l2.template operator()<3>(); else if (gt == 2) l2.template operator()<2>(); else l2.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<true, 1><<<dim3(nh, 1), 32>>>(d_pm1, d_pl1, d_po1, d_q3 + (size_t)b * q_dim, d_pos3 + b, d_out_ref + (size_t)b * out_dim, nh);
                    }
                }
                // Multi-Token K=2 & K=3 runs (using already-stored KV + d_qrot3)
                auto run_multi = [&]<int KT>(float * d_dst) {
                    if (mi == 0) {
                        auto lm = [&]<int G>() { fa_decode_splitkv_q8_multi_kernel<KT, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, KT)>>>(d_qrot3, (KVQ8HeadTok * const *)d_pt, d_pos3, d_pm3, d_pl3, d_po3, nh, nkv); };
                        if (gt == 6) lm.template operator()<6>(); else if (gt == 3) lm.template operator()<3>(); else if (gt == 2) lm.template operator()<2>(); else lm.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<false, KT><<<dim3(nh, KT), 32>>>(d_pm3, d_pl3, d_po3, d_q3, d_pos3, d_dst, nh);
                    } else if (mi == 1) {
                        auto lm = [&]<int G>() { fa_decode_splitkv_rdna_multi_kernel<true, KT, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, KT)>>>(d_qrot3, d_pt, d_pos3, d_pm3, d_pl3, d_po3, nh, nkv); };
                        if (gt == 6) lm.template operator()<6>(); else if (gt == 3) lm.template operator()<3>(); else if (gt == 2) lm.template operator()<2>(); else lm.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<true, KT><<<dim3(nh, KT), 32>>>(d_pm3, d_pl3, d_po3, d_q3, d_pos3, d_dst, nh);
                    } else {
                        auto lm = [&]<int G>() { fa_decode_splitkv_rdna_multi_kernel<false, KT, G><<<dim3(nh / G, FA_SPLIT_KV), dim3(32, KT)>>>(d_qrot3, d_pt, d_pos3, d_pm3, d_pl3, d_po3, nh, nkv); };
                        if (gt == 6) lm.template operator()<6>(); else if (gt == 3) lm.template operator()<3>(); else if (gt == 2) lm.template operator()<2>(); else lm.template operator()<1>();
                        fa_splitkv_reduce_multi_kernel<true, KT><<<dim3(nh, KT), 32>>>(d_pm3, d_pl3, d_po3, d_q3, d_pos3, d_dst, nh);
                    }
                };
                run_multi.template operator()<2>(d_out_k2);
                run_multi.template operator()<3>(d_out_k3);
                HIP_CHECK(hipDeviceSynchronize());

                std::vector<float> h_ref(3 * (size_t)out_dim), h_k2(2 * (size_t)out_dim), h_k3(3 * (size_t)out_dim);
                HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_k2.data(),  d_out_k2,  h_k2.size() * 4,  hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_k3.data(),  d_out_k3,  h_k3.size() * 4,  hipMemcpyDeviceToHost));
                auto cnt_bits = [](const std::vector<float> & a, const std::vector<float> & b, size_t n) {
                    size_t d = 0;
                    for (size_t i = 0; i < n; ++i) { uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4); if (ua != ub) d++; }
                    return d;
                };
                size_t bd2 = cnt_bits(h_k2, h_ref, 2 * (size_t)out_dim);
                size_t bd3 = cnt_bits(h_k3, h_ref, 3 * (size_t)out_dim);
                bool ok_fa = (bd2 == 0 && bd3 == 0);
                printf("  [Multi-FA 0-ULP %-8s pos0=%3d] K2_bit_diffs=%zu | K3_bit_diffs=%zu  %s\n", mnames[mi], p0, bd2, bd3, ok_fa ? "PASS" : "FAIL");
                if (!ok_fa) return false;
            }
            HIP_CHECK(hipFree(d_pages_slab)); HIP_CHECK(hipFree(d_pt));
        }
        HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn));
        HIP_CHECK(hipFree(d_q3)); HIP_CHECK(hipFree(d_k3)); HIP_CHECK(hipFree(d_v3));
        HIP_CHECK(hipFree(d_qrot3)); HIP_CHECK(hipFree(d_out_ref)); HIP_CHECK(hipFree(d_out_k2)); HIP_CHECK(hipFree(d_out_k3));
        HIP_CHECK(hipFree(d_pm1)); HIP_CHECK(hipFree(d_pl1)); HIP_CHECK(hipFree(d_po1));
        HIP_CHECK(hipFree(d_pm3)); HIP_CHECK(hipFree(d_pl3)); HIP_CHECK(hipFree(d_po3));
        HIP_CHECK(hipFree(d_pos3));
    }

    // ---- Bug-to-Property Test D: FR-Spec Subset Tile GEMV (0-ULP All 5 Formats) + Global-ID Argmax + Empty-Mask Fallback ----
    {
        printf("\n=== FR-Spec Tile-Subset Draft LM-Head (0-ULP, ALL 5 Formats) + Subset Sampler Unit Test ===\n");
        const int M_f = 512, K_f = 512, n256_f = K_f / 256, n_full_t = M_f / 32, n_sub_t = 6;
        const int32_t h_sub_tiles[n_sub_t] = { 15, 3, 12, 0, 9, 6 }; // non-monotonic shuffled tiles!
        std::vector<int32_t> h_rev_t(n_full_t, -1);
        for (int i = 0; i < n_sub_t; ++i) h_rev_t[h_sub_tiles[i]] = i;

        std::vector<float> h_xf(K_f), h_sgf(K_f, 1.0f);
        srand(20261202);
        for (int k = 0; k < K_f; ++k) h_xf[k] = ((float)(rand() % 2001) / 1000.0f - 1.0f) * 0.5f;
        float * d_xf = nullptr, * d_sgf = nullptr, * d_yf_full = nullptr, * d_yf_sub = nullptr;
        Q8Blk128 * d_q8f = nullptr;
        int32_t * d_sub_t = nullptr, * d_rev_t = nullptr;
        HIP_CHECK(hipMalloc(&d_xf, K_f * 4)); HIP_CHECK(hipMalloc(&d_sgf, K_f * 4));
        HIP_CHECK(hipMalloc(&d_q8f, (K_f / 128) * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_yf_full, M_f * 4)); HIP_CHECK(hipMalloc(&d_yf_sub, n_sub_t * 32 * 4));
        HIP_CHECK(hipMalloc(&d_sub_t, n_sub_t * 4)); HIP_CHECK(hipMalloc(&d_rev_t, n_full_t * 4));
        HIP_CHECK(hipMemcpy(d_xf, h_xf.data(), K_f * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sgf, h_sgf.data(), K_f * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sub_t, h_sub_tiles, n_sub_t * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_rev_t, h_rev_t.data(), n_full_t * 4, hipMemcpyHostToDevice));
        rmsnorm_fwht512_q8_kernel<true><<<K_f / 512, 128>>>(d_xf, nullptr, d_sgf, nullptr, d_q8f);

        std::vector<uint32_t> h_l32f(32, 0x07050301u), h_s16f(16, 0x05030101u);
        uint32_t * d_l32f = nullptr, * d_s16f = nullptr;
        HIP_CHECK(hipMalloc(&d_l32f, 32 * 4)); HIP_CHECK(hipMalloc(&d_s16f, 16 * 4));
        HIP_CHECK(hipMemcpy(d_l32f, h_l32f.data(), 32 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s16f, h_s16f.data(), 16 * 4, hipMemcpyHostToDevice));

        const uint32_t fmts_f[10] = { RDNA_TYPE_V4_64, RDNA_TYPE_Q2U, RDNA_TYPE_S4_8B, RDNA_TYPE_Q4I, RDNA_TYPE_Q3G_PERM, RDNA_TYPE_Q8I, RDNA_TYPE_Q4A, RDNA_TYPE_Q6I, RDNA_TYPE_Q5A, RDNA_TYPE_Q3A };
        const char * fnames_f[10] = { "V4_64", "Q2U", "S4_8B", "Q4I", "Q3G_PERM", "Q8I", "Q4A", "Q6I", "Q5A", "Q3A" };
        for (int fi = 0; fi < 10; ++fi) {
            uint32_t fmt = fmts_f[fi];
            int nw = rdna_words_per_256(fmt);
            bool is_g32 = (fmt >= RDNA_TYPE_Q4A && fmt <= RDNA_TYPE_Q3A);
            int nc = (fmt == RDNA_TYPE_Q4A) ? 32 : (fmt == RDNA_TYPE_Q6I ? 48 : (fmt == RDNA_TYPE_Q5A ? 40 : (fmt == RDNA_TYPE_Q3A ? 24 : nw - 1)));
            std::vector<uint32_t> h_rw((size_t)M_f * n256_f * nw);
            for (size_t i = 0; i < h_rw.size(); ++i) h_rw[i] = ((uint32_t)rand() << 16) ^ (uint32_t)rand();
            for (int r = 0; r < M_f; ++r) for (int kb = 0; kb < n256_f; ++kb) {
                uint32_t * blk = &h_rw[((size_t)r * n256_f + kb) * nw];
                if (is_g32) {
                    blk[nc + 0] = 0x6064686Cu; blk[nc + 1] = 0x6064686Cu;
                    if (fmt != RDNA_TYPE_Q6I) { blk[nc + 2] = 0x38383838u; blk[nc + 3] = 0x38383838u; }
                } else {
                    blk[nw - 1] = 0x6064686Cu;
                }
            }
            uint32_t * d_rw = nullptr, * d_sw = nullptr;
            HIP_CHECK(hipMalloc(&d_rw, h_rw.size() * 4)); HIP_CHECK(hipMalloc(&d_sw, h_rw.size() * 4));
            HIP_CHECK(hipMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, hipMemcpyHostToDevice));
            repack_any(nw, d_rw, d_sw, M_f, n256_f);
            auto run_f = [&]<uint32_t F>(const uint32_t * lp) {
                rdna_gemv_kw_kernel<F, 4, GEMV_STORE, 1><<<n_full_t, dim3(32, 4)>>>(d_sw, d_q8f, lp, d_yf_full, n256_f, 0.03f);
                rdna_gemv_subset_tiles_kernel<F, 4><<<n_sub_t, dim3(32, 4)>>>(d_sw, d_q8f, lp, d_sub_t, d_yf_sub, n256_f, 0.03f);
            };
            if      (fmt == RDNA_TYPE_V4_64)    run_f.template operator()<RDNA_TYPE_V4_64>(d_l32f);
            else if (fmt == RDNA_TYPE_Q2U)      run_f.template operator()<RDNA_TYPE_Q2U>(nullptr);
            else if (fmt == RDNA_TYPE_S4_8B)    run_f.template operator()<RDNA_TYPE_S4_8B>(d_s16f);
            else if (fmt == RDNA_TYPE_Q3G_PERM) run_f.template operator()<RDNA_TYPE_Q3G_PERM>(nullptr);
            else if (fmt == RDNA_TYPE_Q8I)      run_f.template operator()<RDNA_TYPE_Q8I>(nullptr);
            else if (fmt == RDNA_TYPE_Q4A)      run_f.template operator()<RDNA_TYPE_Q4A>(nullptr);
            else if (fmt == RDNA_TYPE_Q6I)      run_f.template operator()<RDNA_TYPE_Q6I>(nullptr);
            else if (fmt == RDNA_TYPE_Q5A)      run_f.template operator()<RDNA_TYPE_Q5A>(nullptr);
            else if (fmt == RDNA_TYPE_Q3A)      run_f.template operator()<RDNA_TYPE_Q3A>(nullptr);
            else                                run_f.template operator()<RDNA_TYPE_Q4I>(nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> h_full(M_f), h_sub(n_sub_t * 32);
            HIP_CHECK(hipMemcpy(h_full.data(), d_yf_full, M_f * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_sub.data(),  d_yf_sub,  n_sub_t * 32 * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_rw)); HIP_CHECK(hipFree(d_sw));
            int bd = 0;
            for (int ti = 0; ti < n_sub_t; ++ti) {
                int gt = h_sub_tiles[ti];
                for (int j = 0; j < 32; ++j) {
                    uint32_t ua, ub; memcpy(&ua, &h_full[gt * 32 + j], 4); memcpy(&ub, &h_sub[ti * 32 + j], 4);
                    if (ua != ub) bd++;
                }
            }
            printf("  [FR-Spec Subset %-8s] 0-ULP bit_diffs=%d  %s\n", fnames_f[fi], bd, bd == 0 ? "PASS" : "FAIL");
            if (bd != 0) return false;
        }
        // Test global-ID argmax + subset bitmask + empty-mask detection
        std::vector<float> h_sub_l(n_sub_t * 32, -2.0f);
        h_sub_l[2 * 32 + 7] = 9.5f;  // tile 12, lane 7 -> global ID = 12*32 + 7 = 391
        h_sub_l[4 * 32 + 3] = 5.0f;  // tile 9,  lane 3 -> global ID = 9*32  + 3 = 291
        HIP_CHECK(hipMemcpy(d_yf_sub, h_sub_l.data(), h_sub_l.size() * 4, hipMemcpyHostToDevice));
        SamplerWorkspace sw_f; sw_f.init(M_f);
        float * d_pvf = nullptr; int32_t * d_pif = nullptr;
        HIP_CHECK(hipMalloc(&d_pvf, 256 * 4)); HIP_CHECK(hipMalloc(&d_pif, 256 * 4));
        SamplerConfig cf; cf.temperature = 0.0f;
        // Mask allows ONLY global ID 291 (in subset) -> must pick 291!
        std::vector<uint32_t> m_ok(sw_f.mask_words, 0u); m_ok[291 >> 5] |= (1u << (291 & 31));
        sw_f.upload_mask(0, m_ok.data(), sw_f.mask_words, nullptr);
        sw_f.enqueue_filter_and_compact_subset(0, d_yf_sub, d_sub_t, d_rev_t, n_sub_t * 32, d_pvf, d_pif, cf, true, 0, nullptr);
        HIP_CHECK(hipMemcpy(sw_f.h_arg2, sw_f.d_arg2, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(sw_f.h_max2, sw_f.d_max2, 4, hipMemcpyDeviceToHost));
        int32_t got_ok = sw_f.h_arg2[0]; float max_ok = sw_f.h_max2[0];
        // Mask allows ONLY global ID 35 (tile 1, NOT in subset!) -> h_max2 MUST be <= -1e29f!
        HIP_CHECK(hipMemcpy(d_yf_sub, h_sub_l.data(), h_sub_l.size() * 4, hipMemcpyHostToDevice));
        std::vector<uint32_t> m_miss(sw_f.mask_words, 0u); m_miss[35 >> 5] |= (1u << (35 & 31));
        sw_f.upload_mask(0, m_miss.data(), sw_f.mask_words, nullptr);
        sw_f.enqueue_filter_and_compact_subset(0, d_yf_sub, d_sub_t, d_rev_t, n_sub_t * 32, d_pvf, d_pif, cf, true, 0, nullptr);
        HIP_CHECK(hipMemcpy(sw_f.h_max2, sw_f.d_max2, 4, hipMemcpyDeviceToHost));
        float max_miss = sw_f.h_max2[0];
        bool ok_sub_samp = (got_ok == 291 && max_ok > 4.9f && max_miss <= -1e29f);
        printf("  [FR-Spec Sampler+Fallback] masked_gid=%d (exp 291, max=%.2f) | empty_mask_max=%.2e  %s\n",
               got_ok, max_ok, max_miss, ok_sub_samp ? "PASS" : "FAIL");
        HIP_CHECK(hipFree(d_pvf)); HIP_CHECK(hipFree(d_pif));
        HIP_CHECK(hipFree(d_xf)); HIP_CHECK(hipFree(d_sgf)); HIP_CHECK(hipFree(d_q8f));
        HIP_CHECK(hipFree(d_yf_full)); HIP_CHECK(hipFree(d_yf_sub));
        HIP_CHECK(hipFree(d_sub_t)); HIP_CHECK(hipFree(d_rev_t));
        HIP_CHECK(hipFree(d_l32f)); HIP_CHECK(hipFree(d_s16f));
        if (!ok_sub_samp) return false;
    }

    // ---- Bug-to-Property Test E: Multi-Slab Host-RAM FA KV Snapshot/Restore Bit-Exact Test ----
    {
        printf("\n=== Multi-Slab Host-RAM FA KV Snapshot/Restore Bit-Exact Test (2 slabs: 5+4=9 pages, 2 FA layers) ===\n");
        RDNAModel dm;
        dm.n_layer = 2; dm.n_embd = 512; dm.n_ff = 512; dm.n_vocab = 256;
        dm.n_head = 4; dm.n_head_kv = 2; dm.head_dim = 256;
        dm.gdn_d_inner = 512; dm.gdn_num_k_heads = 4; dm.gdn_num_v_heads = 4; dm.gdn_conv_channels = 1536;
        dm.layers.resize(2);
        dm.layers[0].is_fa = true; dm.layers[1].is_fa = true;
        InferenceState ds;
        ds.init(dm, 5, 16, KV_Q8_0);
        ds.ensure_pages(9); // forces 2 distinct GPU slabs per FA layer (5 pages + 4 pages)!
        size_t pgb = ds.kv_page_bytes();
        std::vector<uint8_t> h_pattern(2 * 9 * pgb);
        for (size_t i = 0; i < h_pattern.size(); ++i) h_pattern[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        for (int i = 0; i < 2; ++i) {
            for (int p = 0; p < 9; ++p) {
                HIP_CHECK(hipMemcpy(ds.h_pages[i][p], h_pattern.data() + ((size_t)i * 9 + p) * pgb, pgb, hipMemcpyHostToDevice));
            }
        }
        std::vector<uint8_t> snap;
        ds.snapshot_fa_kv_to_host(9, snap);
        // Clobber all GPU KV pages with 0xAA, then restore from Host RAM snapshot!
        for (int i = 0; i < 2; ++i) {
            for (int p = 0; p < 9; ++p) HIP_CHECK(hipMemset(ds.h_pages[i][p], 0xAA, pgb));
        }
        ds.restore_fa_kv_from_host(9, snap);
        HIP_CHECK(hipStreamSynchronize(ds.stream));
        std::vector<uint8_t> check;
        ds.snapshot_fa_kv_to_host(9, check);
        size_t diffs = 0;
        for (size_t i = 0; i < h_pattern.size(); ++i) if (check[i] != h_pattern[i]) diffs++;
        bool ok_kv = (snap.size() == h_pattern.size() && check.size() == h_pattern.size() && diffs == 0);
        printf("  [Multi-Slab FA KV Snapshot/Restore] bytes=%zu | byte_diffs=%zu  %s\n", snap.size(), diffs, ok_kv ? "PASS" : "FAIL");
        if (!ok_kv) return false;

        // Also test Coalesced Pinned-Staging Batch CoW runs across slab boundary (p0=2, run=6 -> pages 2..7 across slab0[0..4] + slab1[5..8]!)
        std::vector<std::vector<uint8_t>> run_bufs(6);
        std::vector<std::vector<uint8_t> *> run_dsts(6);
        for (int k = 0; k < 6; ++k) run_dsts[k] = &run_bufs[k];
        ds.snapshot_fa_kv_runs_to_host(2, 6, run_dsts);
        // Clobber pages 2..7 with 0x55 (leaving untouched pages 0,1,8 intact) and restore via coalesced pinned runs!
        for (int i = 0; i < 2; ++i) {
            for (int p = 2; p < 8; ++p) HIP_CHECK(hipMemset(ds.h_pages[i][p], 0x55, pgb));
        }
        std::vector<const std::vector<uint8_t> *> run_srcs(6);
        for (int k = 0; k < 6; ++k) run_srcs[k] = &run_bufs[k];
        ds.restore_fa_kv_runs_from_host(2, 6, run_srcs);
        std::vector<uint8_t> check_run;
        ds.snapshot_fa_kv_to_host(9, check_run);
        size_t run_diffs = 0;
        for (size_t i = 0; i < h_pattern.size(); ++i) if (check_run[i] != h_pattern[i]) run_diffs++;
        bool ok_run = (check_run.size() == h_pattern.size() && run_diffs == 0);
        printf("  [Multi-Slab Coalesced Pinned CoW Runs p0=2..7] byte_diffs=%zu  %s\n", run_diffs, ok_run ? "PASS" : "FAIL");
        if (!ok_run) return false;
    }

    // ---- Test F: PrismML PTQ1_0 + 1-Barrier FWHT-1024 + Fused GDN Norm+Perm + Q4_0 SoA + D1 INT8 WMMA ----
    {
        printf("\n=== PTQ1_0 + 1-Barrier FWHT-1024 + Fused GDN Norm+Perm + Q4_0 SoA + D1 INT8 WMMA Unit Tests ===\n");
        auto cpu_dequant_ptq1 = [](const BlockPTQ1_0 * src, float * dst, int k) {
            int nb = k / 128;
            const uint8_t pow3[5] = {1, 3, 9, 27, 81};
            const size_t stages[3] = {32, 16, 8};
            for (int i = 0; i < nb; ++i) {
                __half dh; memcpy(&dh, &src[i].d_bits, 2);
                float d = __half2float(dh);
                size_t j = 0;
                for (int s = 0; s < 3; ++s) {
                    size_t c = stages[s];
                    for (; j + c <= 24; j += c) {
                        for (int n = 0; n < 5; ++n)
                            for (size_t m = 0; m < c; ++m) {
                                uint8_t q = (uint8_t)(src[i].qs[j + m] * pow3[n]);
                                int xi = ((uint16_t)q * 3) >> 8;
                                *dst++ = (float)(xi - 1) * d;
                            }
                    }
                }
                for (int n = 0; n < 4; ++n)
                    for (int h = 0; h < 2; ++h) {
                        uint8_t q = (uint8_t)(src[i].qh[h] * pow3[n]);
                        int xi = ((uint16_t)q * 3) >> 8;
                        *dst++ = (float)(xi - 1) * d;
                    }
            }
        };
        auto cpu_fwht1024 = [](float * data) {
            for (int st = 512; st >= 1; st >>= 1)
                for (int b = 0; b < 1024; b += st * 2)
                    for (int i = 0; i < st; ++i) {
                        float u = data[b + i], v = data[b + i + st];
                        data[b + i] = u + v; data[b + i + st] = u - v;
                    }
            for (int i = 0; i < 1024; ++i) data[i] *= (1.0f / 32.0f);
        };

        // F1. Adversarial PTQ1_0 GEMV (row 0 = all -1 [0x00], row 1 = all 0 [0x80], row 2 = all +1 [0xFF], rest random)
        //     + 1-Barrier FWHT-1024 + Inv-FWHT-1024 Embed + 0-ULP K1==K2==K3 + 0-ULP FR-Spec Subset!
        const int M_p = 256, K_p = 2048, n128_p = K_p / 128;
        std::vector<BlockPTQ1_0> h_wp(M_p * n128_p);
        for (int r = 0; r < M_p; ++r) {
            for (int kb = 0; kb < n128_p; ++kb) {
                BlockPTQ1_0 & b = h_wp[r * n128_p + kb];
                uint8_t fill = (r == 0) ? 0x00u : (r == 1) ? 0x80u : (r == 2) ? 0xFFu : 0x55u;
                for (int i = 0; i < 24; ++i) b.qs[i] = (r < 3) ? fill : (uint8_t)(rand() & 255);
                b.qh[0] = (r < 3) ? fill : (uint8_t)(rand() & 255);
                b.qh[1] = (r < 3) ? fill : (uint8_t)(rand() & 255);
                __half dh = __float2half((r == 1) ? 0.125f : (0.03f + 0.01f * (rand() % 15)));
                memcpy(&b.d_bits, &dh, 2);
            }
        }
        std::vector<float> h_xp(3 * K_p), h_sgp(K_p);
        for (int i = 0; i < 3 * K_p; ++i) h_xp[i] = ((rand() % 2001) - 1000) * 0.003f;
        for (int i = 0; i < K_p; ++i) h_sgp[i] = (rand() & 1) ? 1.0f : -1.0f;

        std::vector<float> xp_rot(3 * K_p);
        for (int b = 0; b < 3; ++b) {
            for (int i = 0; i < K_p; ++i) xp_rot[b * K_p + i] = h_xp[b * K_p + i] * h_sgp[i];
            for (int blk = 0; blk < K_p; blk += 1024) cpu_fwht1024(&xp_rot[b * K_p + blk]);
        }
        std::vector<float> wrow(K_p), yp_ref(3 * M_p), emb_ref(K_p);
        for (int r = 0; r < M_p; ++r) {
            cpu_dequant_ptq1(&h_wp[r * n128_p], wrow.data(), K_p);
            if (r == 7) {
                emb_ref = wrow;
                for (int blk = 0; blk < K_p; blk += 1024) cpu_fwht1024(&emb_ref[blk]);
                for (int i = 0; i < K_p; ++i) emb_ref[i] *= h_sgp[i];
            }
            for (int b = 0; b < 3; ++b) {
                double acc = 0.0;
                for (int c = 0; c < K_p; ++c) acc += (double)wrow[c] * (double)xp_rot[b * K_p + c];
                yp_ref[b * M_p + r] = (float)acc;
            }
        }

        uint32_t * d_wp_raw = nullptr, * d_wp_soa = nullptr;
        float * d_xp = nullptr, * d_sgp = nullptr, * d_embp = nullptr;
        float * d_y1 = nullptr, * d_y2 = nullptr, * d_y3 = nullptr, * d_ysub = nullptr;
        float * d_skp0 = nullptr, * d_skp1 = nullptr, * d_skp2 = nullptr;
        Q8Blk128 * d_q8p = nullptr;
        int32_t * d_tokp = nullptr, * d_sub_idx = nullptr;
        HIP_CHECK(hipMalloc(&d_wp_raw, M_p * n128_p * 28));
        HIP_CHECK(hipMalloc(&d_wp_soa, M_p * n128_p * 28));
        HIP_CHECK(hipMalloc(&d_xp, 3 * K_p * 4));
        HIP_CHECK(hipMalloc(&d_sgp, K_p * 4));
        HIP_CHECK(hipMalloc(&d_embp, K_p * 4));
        HIP_CHECK(hipMalloc(&d_q8p, 3 * n128_p * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_y1, 3 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_y2, 2 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_y3, 3 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_ysub, 4 * 32 * 4));
        HIP_CHECK(hipMalloc(&d_skp0, 4 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_skp1, 4 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_skp2, 4 * M_p * 4));
        HIP_CHECK(hipMalloc(&d_tokp, 4));
        HIP_CHECK(hipMalloc(&d_sub_idx, 4 * 4));
        HIP_CHECK(hipMemcpy(d_wp_raw, h_wp.data(), M_p * n128_p * 28, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_xp, h_xp.data(), 3 * K_p * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sgp, h_sgp.data(), K_p * 4, hipMemcpyHostToDevice));
        int32_t tok7 = 7; HIP_CHECK(hipMemcpy(d_tokp, &tok7, 4, hipMemcpyHostToDevice));
        int32_t sub_t[4] = {0, 2, 5, 7}; HIP_CHECK(hipMemcpy(d_sub_idx, sub_t, 16, hipMemcpyHostToDevice));

        repack_ptq1_0_to_soa_kernel<<<dim3(M_p / 32, (n128_p + 3) / 4), dim3(32, 4)>>>(d_wp_raw, d_wp_soa, M_p, n128_p);
        embed_ptq1_0_inv_fwht1024_kernel<<<dim3(K_p / 1024, 1), 128>>>(d_wp_raw, K_p, d_tokp, d_sgp, d_embp);
        rmsnorm_fwht1024_q8_batched_kernel<true><<<dim3(K_p / 1024, 3), 128>>>(d_xp, nullptr, d_sgp, nullptr, d_q8p, K_p);

        for (int b = 0; b < 3; ++b) {
            ptq1_0_gemv_kw_kernel<8, GEMV_STORE, 2><<<dim3(M_p / 32, 2), dim3(32, 8)>>>(d_wp_soa, d_q8p + b * n128_p, d_skp0, n128_p);
            splitk_reduce_kernel<2, GEMV_STORE><<<(M_p + 255) / 256, 256>>>(d_skp0, d_y1 + b * M_p, M_p);
        }
        ptq1_0_gemv_k2_kernel<8, GEMV_STORE, 2><<<dim3(M_p / 32, 2), dim3(32, 8)>>>(d_wp_soa, d_q8p, d_q8p + n128_p, d_skp0, d_skp1, n128_p);
        splitk_reduce_k2_kernel<2, GEMV_STORE><<<(M_p + 255) / 256, 256>>>(d_skp0, d_skp1, d_y2, d_y2 + M_p, M_p);
        ptq1_0_gemv_k3_kernel<8, GEMV_STORE, 2><<<dim3(M_p / 32, 2), dim3(32, 8)>>>(d_wp_soa, d_q8p, d_q8p + n128_p, d_q8p + 2 * n128_p, d_skp0, d_skp1, d_skp2, n128_p);
        splitk_reduce_k3_kernel<2, GEMV_STORE><<<(M_p + 255) / 256, 256>>>(d_skp0, d_skp1, d_skp2, d_y3, d_y3 + M_p, d_y3 + 2 * M_p, M_p);

        // Full vs FR-Spec Subset 0-ULP check (K_WARPS=1)
        float * d_yfull1 = nullptr; HIP_CHECK(hipMalloc(&d_yfull1, M_p * 4));
        ptq1_0_gemv_kw_kernel<1, GEMV_STORE, 1><<<M_p / 32, dim3(32, 1)>>>(d_wp_soa, d_q8p, d_yfull1, n128_p);
        ptq1_0_gemv_subset_tiles_kernel<1><<<4, dim3(32, 1)>>>(d_wp_soa, d_q8p, d_sub_idx, d_ysub, n128_p);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> h_y1(3 * M_p), h_y2(2 * M_p), h_y3(3 * M_p), h_embp(K_p), h_yfull1(M_p), h_ysub(128);
        HIP_CHECK(hipMemcpy(h_y1.data(), d_y1, 3 * M_p * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_y2.data(), d_y2, 2 * M_p * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_y3.data(), d_y3, 3 * M_p * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_embp.data(), d_embp, K_p * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_yfull1.data(), d_yfull1, M_p * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_ysub.data(), d_ysub, 128 * 4, hipMemcpyDeviceToHost));

        double ld = 0.0, lr = 0.0, emb_max = 0.0;
        for (int i = 0; i < 3 * M_p; ++i) { double d = h_y1[i] - yp_ref[i]; ld += d * d; lr += yp_ref[i] * yp_ref[i]; }
        for (int i = 0; i < K_p; ++i) emb_max = std::max(emb_max, fabs((double)h_embp[i] - (double)emb_ref[i]));
        int k12_bits = 0, k13_bits = 0, sub_bits = 0;
        for (int i = 0; i < 2 * M_p; ++i) { uint32_t a, b; memcpy(&a, &h_y1[i], 4); memcpy(&b, &h_y2[i], 4); if (a != b) k12_bits++; }
        for (int i = 0; i < 3 * M_p; ++i) { uint32_t a, b; memcpy(&a, &h_y1[i], 4); memcpy(&b, &h_y3[i], 4); if (a != b) k13_bits++; }
        for (int ti = 0; ti < 4; ++ti) for (int l = 0; l < 32; ++l) {
            uint32_t a, b; memcpy(&a, &h_yfull1[sub_t[ti] * 32 + l], 4); memcpy(&b, &h_ysub[ti * 32 + l], 4); if (a != b) sub_bits++;
        }
        bool row1_zero = (fabsf(h_y1[1]) == 0.0f && fabsf(h_y1[M_p + 1]) == 0.0f);
        double rel_ptq = sqrt(ld / (lr + 1e-12));
        bool ok_f1 = (rel_ptq < 0.015 && emb_max < 1e-4 && k12_bits == 0 && k13_bits == 0 && sub_bits == 0 && row1_zero);
        printf("  [F1 PTQ1_0+1B-FWHT1024] relL2=%.5f | emb_max=%.2e | row0_zero=%d | K1==K2:%d K1==K3:%d Sub:%d  %s\n",
               rel_ptq, emb_max, (int)row1_zero, k12_bits, k13_bits, sub_bits, ok_f1 ? "PASS" : "FAIL");

        // F2. Fused 1-Barrier GDN Norm+Gate+gdn_v_grouped Permute+Signs+FWHT-1024+Q8 (6144 dims = 48 heads!)
        {
            const int D_g = 6144;
            std::vector<float> s_out(D_g), z_g(D_g), sn(128), sg6(D_g), ref_perm(D_g);
            for (int i = 0; i < D_g; ++i) { s_out[i] = ((rand() % 200) - 100) * 0.01f; z_g[i] = ((rand() % 200) - 100) * 0.01f; sg6[i] = (rand() & 1) ? 1.0f : -1.0f; }
            for (int i = 0; i < 128; ++i) sn[i] = 0.8f + 0.01f * (rand() % 40);
            for (int h = 0; h < 48; ++h) {
                double ss = 0.0;
                for (int c = 0; c < 128; ++c) ss += (double)s_out[h * 128 + c] * s_out[h * 128 + c];
                double rsc = 1.0 / sqrt(ss / 128.0 + 1e-6);
                int h_out = (h / 16) + 3 * (h % 16);
                for (int c = 0; c < 128; ++c) {
                    float zv = z_g[h * 128 + c];
                    ref_perm[h_out * 128 + c] = (float)(s_out[h * 128 + c] * rsc * sn[c] * (zv / (1.0f + expf(-zv)))) * sg6[h_out * 128 + c];
                }
            }
            for (int blk = 0; blk < D_g; blk += 1024) cpu_fwht1024(&ref_perm[blk]);
            float * d_so = nullptr, * d_zg = nullptr, * d_sn = nullptr, * d_sg6 = nullptr;
            Q8Blk128 * d_qg6 = nullptr;
            HIP_CHECK(hipMalloc(&d_so, D_g * 4)); HIP_CHECK(hipMalloc(&d_zg, D_g * 4));
            HIP_CHECK(hipMalloc(&d_sn, 128 * 4)); HIP_CHECK(hipMalloc(&d_sg6, D_g * 4));
            HIP_CHECK(hipMalloc(&d_qg6, (D_g / 128) * sizeof(Q8Blk128)));
            HIP_CHECK(hipMemcpy(d_so, s_out.data(), D_g * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_zg, z_g.data(), D_g * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sn, sn.data(), 128 * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sg6, sg6.data(), D_g * 4, hipMemcpyHostToDevice));
            gdn_norm_gate_fwht1024_q8_kernel<true><<<dim3(D_g / 1024, 1), 128>>>(d_so, d_zg, d_sn, d_sg6, d_qg6, 16, 48, 1e-6f);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<Q8Blk128> h_qg6(D_g / 128);
            HIP_CHECK(hipMemcpy(h_qg6.data(), d_qg6, h_qg6.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            double ld_g = 0.0, lr_g = 0.0;
            for (int kb = 0; kb < D_g / 128; ++kb) {
                for (int sk = 0; sk < 4; ++sk) {
                    float d8 = __low2float(h_qg6[kb].ds[sk]);
                    for (int w = 0; w < 8; ++w) {
                        uint32_t ww = (uint32_t)h_qg6[kb].q[sk * 8 + w];
                        for (int j = 0; j < 4; ++j) {
                            float gval = (float)(int8_t)((ww >> (8 * j)) & 0xFFu) * d8;
                            float rval = ref_perm[kb * 128 + sk * 32 + w * 4 + j];
                            double df = gval - rval; ld_g += df * df; lr_g += rval * rval;
                        }
                    }
                }
            }
            double rel_g = sqrt(ld_g / (lr_g + 1e-12));
            bool ok_f2 = (rel_g < 0.015);
            printf("  [F2 Fused GDN-Norm+Perm+FWHT1024] relL2=%.5f  %s\n", rel_g, ok_f2 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_so)); HIP_CHECK(hipFree(d_zg)); HIP_CHECK(hipFree(d_sn));
            HIP_CHECK(hipFree(d_sg6)); HIP_CHECK(hipFree(d_qg6));
            if (!ok_f2) return false;
        }

        // F3. Lossless GGML Q4_0 SoA (36 u32/256w) K1==K2==K3 0-ULP + Fused Q4_0 INT8 WMMA
        {
            const int M_q = 128, K_q = 512, N_q = 24;
            std::vector<uint16_t> h_q4raw(M_q * (K_q / 32) * 9);
            std::vector<float> w_q4_f32(M_q * K_q);
            for (int r = 0; r < M_q; ++r) {
                for (int b32 = 0; b32 < K_q / 32; ++b32) {
                    uint16_t * blk = &h_q4raw[(r * (K_q / 32) + b32) * 9];
                    __half dh = __float2half(0.02f + 0.005f * (rand() % 12));
                    float d = __half2float(dh);
                    memcpy(&blk[0], &dh, 2);
                    uint8_t * qs = (uint8_t *)&blk[1];
                    for (int j = 0; j < 16; ++j) {
                        uint8_t lo = rand() % 16, hi = rand() % 16;
                        qs[j] = lo | (hi << 4);
                        w_q4_f32[r * K_q + b32 * 32 + j]      = ((float)lo - 8.0f) * d;
                        w_q4_f32[r * K_q + b32 * 32 + j + 16] = ((float)hi - 8.0f) * d;
                    }
                }
            }
            std::vector<float> yq_ref(M_q, 0.0f);
            for (int r = 0; r < M_q; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K_q; ++c) acc += (double)w_q4_f32[r * K_q + c] * (double)x_deq[c];
                yq_ref[r] = (float)acc;
            }
            uint16_t * d_q4raw = nullptr; uint32_t * d_q4soa = nullptr;
            Q8Blk128 * d_q8_f3 = nullptr;
            float * d_yq1 = nullptr, * d_yq2 = nullptr, * d_yq3 = nullptr;
            HIP_CHECK(hipMalloc(&d_q4raw, h_q4raw.size() * 2));
            HIP_CHECK(hipMalloc(&d_q4soa, (M_q / 32) * (K_q / 256) * 36 * 32 * 4));
            HIP_CHECK(hipMalloc(&d_q8_f3, h_q8.size() * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&d_yq1, M_q * 4)); HIP_CHECK(hipMalloc(&d_yq2, 2 * M_q * 4)); HIP_CHECK(hipMalloc(&d_yq3, 3 * M_q * 4));
            HIP_CHECK(hipMemcpy(d_q4raw, h_q4raw.data(), h_q4raw.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_q8_f3, h_q8.data(), h_q8.size() * sizeof(Q8Blk128), hipMemcpyHostToDevice));
            repack_q4_0_to_soa_kernel<<<dim3(M_q / 32, (K_q / 256 + 3) / 4), dim3(32, 4)>>>(d_q4raw, d_q4soa, M_q, K_q / 256);
            q4_0_gemv_kw_kernel<4, GEMV_STORE, 1><<<M_q / 32, dim3(32, 4)>>>(d_q4soa, d_q8_f3, d_yq1, K_q / 256);
            q4_0_gemv_k2_kernel<4, GEMV_STORE, 1><<<M_q / 32, dim3(32, 4)>>>(d_q4soa, d_q8_f3, d_q8_f3, d_yq2, d_yq2 + M_q, K_q / 256);
            q4_0_gemv_k3_kernel<4, GEMV_STORE, 1><<<M_q / 32, dim3(32, 4)>>>(d_q4soa, d_q8_f3, d_q8_f3, d_q8_f3, d_yq3, d_yq3 + M_q, d_yq3 + 2 * M_q, K_q / 256);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipFree(d_q8_f3));
            std::vector<float> h_yq1(M_q), h_yq2(2 * M_q), h_yq3(3 * M_q);
            HIP_CHECK(hipMemcpy(h_yq1.data(), d_yq1, M_q * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_yq2.data(), d_yq2, 2 * M_q * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_yq3.data(), d_yq3, 3 * M_q * 4, hipMemcpyDeviceToHost));
            double max_q4 = 0.0; int b12 = 0, b13 = 0;
            for (int r = 0; r < M_q; ++r) {
                max_q4 = std::max(max_q4, fabs((double)h_yq1[r] - (double)yq_ref[r]));
                uint32_t a, b, c; memcpy(&a, &h_yq1[r], 4); memcpy(&b, &h_yq2[M_q + r], 4); memcpy(&c, &h_yq3[2 * M_q + r], 4);
                if (a != b) b12++; if (a != c) b13++;
            }
            double wmma_q4_rel = 0.0;
            if (arch.has_hw_fp8) {
                std::vector<float> h_xq(N_q * K_q);
                for (auto & v : h_xq) v = ((rand() % 2001) - 1000) * 0.002f;
                float * d_xq = nullptr, * d_xscq = nullptr, * d_ywq = nullptr; int8_t * d_xi8q = nullptr;
                HIP_CHECK(hipMalloc(&d_xq, N_q * K_q * 4)); HIP_CHECK(hipMalloc(&d_xi8q, N_q * K_q));
                HIP_CHECK(hipMalloc(&d_xscq, (K_q / 64) * N_q * 4)); HIP_CHECK(hipMalloc(&d_ywq, N_q * M_q * 4));
                HIP_CHECK(hipMemcpy(d_xq, h_xq.data(), N_q * K_q * 4, hipMemcpyHostToDevice));
                batched_unrotated_to_i8_g64_kernel<false><<<dim3(K_q / 256, N_q), 128>>>(d_xq, nullptr, nullptr, d_xi8q, d_xscq, K_q, N_q);
                fused_q4_0_wmma_i8_gemm_kernel<<<dim3((M_q + 127) / 128, (N_q + 63) / 64), 128>>>(d_q4soa, d_xi8q, d_xscq, d_ywq, M_q, N_q, K_q, false);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> h_ywq(N_q * M_q);
                HIP_CHECK(hipMemcpy(h_ywq.data(), d_ywq, N_q * M_q * 4, hipMemcpyDeviceToHost));
                double ld_w = 0.0, lr_w = 0.0;
                for (int t = 0; t < N_q; ++t) for (int r = 0; r < M_q; ++r) {
                    double ref = 0.0;
                    for (int c = 0; c < K_q; ++c) ref += (double)w_q4_f32[r * K_q + c] * (double)h_xq[t * K_q + c];
                    double df = h_ywq[t * M_q + r] - ref; ld_w += df * df; lr_w += ref * ref;
                }
                wmma_q4_rel = sqrt(ld_w / (lr_w + 1e-12));
                HIP_CHECK(hipFree(d_xq)); HIP_CHECK(hipFree(d_xi8q)); HIP_CHECK(hipFree(d_xscq)); HIP_CHECK(hipFree(d_ywq));
            }
            bool ok_f3 = (max_q4 < 1e-4 && b12 == 0 && b13 == 0 && wmma_q4_rel < 0.015);
            printf("  [F3 Q4_0 SoA+WMMA] gemv_max=%.2e | K1==K2:%d K1==K3:%d | wmma_relL2=%.5f  %s\n",
                   max_q4, b12, b13, wmma_q4_rel, ok_f3 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_q4raw)); HIP_CHECK(hipFree(d_q4soa));
            HIP_CHECK(hipFree(d_yq1)); HIP_CHECK(hipFree(d_yq2)); HIP_CHECK(hipFree(d_yq3));
            if (!ok_f3) return false;
        }

        // F4. D1 Fused PTQ1_0 Exact Signed INT8 WMMA GEMM (N=137 SplitK1/SplitK2/MultiMat2/3 + N=12) + SwiGLU vs CPU FP64!
        if (arch.has_hw_fp8) {
            const int N_w = 137;
            std::vector<float> h_xw(N_w * K_p);
            for (auto & v : h_xw) v = ((rand() % 2001) - 1000) * 0.002f;
            float * d_xw = nullptr, * d_xscw = nullptr, * d_yw = nullptr, * d_yw_sk2 = nullptr, * d_ypart = nullptr, * d_yswg = nullptr, * d_yn16 = nullptr;
            float * d_ym0 = nullptr, * d_ym1 = nullptr, * d_ym2 = nullptr;
            int8_t * d_xi8w = nullptr;
            HIP_CHECK(hipMalloc(&d_xw, N_w * K_p * 4));
            HIP_CHECK(hipMalloc(&d_xi8w, N_w * K_p));
            HIP_CHECK(hipMalloc(&d_xscw, n128_p * N_w * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_yw, N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_yw_sk2, N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_ypart, 2 * N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_yswg, N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_yn16, 12 * M_p * 4));
            HIP_CHECK(hipMalloc(&d_ym0, N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_ym1, N_w * M_p * 4));
            HIP_CHECK(hipMalloc(&d_ym2, N_w * M_p * 4));
            HIP_CHECK(hipMemcpy(d_xw, h_xw.data(), N_w * K_p * 4, hipMemcpyHostToDevice));

            batched_fwht1024_prefill_kernel<false, false><<<dim3(K_p / 1024, N_w), 128>>>(d_xw, nullptr, d_sgp, nullptr, d_xi8w, d_xscw, nullptr, K_p, N_w);
            fused_ptq1_wmma_i8_gemm_kernel<1, 1><<<dim3((M_p + 127) / 128, (N_w + 63) / 64), 128>>>(d_wp_soa, nullptr, nullptr, d_xi8w, d_xscw, d_yw, nullptr, nullptr, M_p, 0, 0, N_w, K_p, false);
            fused_ptq1_wmma_i8_gemm_kernel<2, 1><<<dim3((M_p + 127) / 128, (N_w + 63) / 64, 2), 128>>>(d_wp_soa, nullptr, nullptr, d_xi8w, d_xscw, d_ypart, nullptr, nullptr, M_p, 0, 0, N_w, K_p, false);
            prefill_splitk2_reduce_f32_kernel<<<(int)((((size_t)N_w * M_p >> 2) + 255) / 256), 256>>>(d_ypart, d_yw_sk2, (size_t)N_w * M_p, false);
            fused_ptq1_wmma_i8_gemm_kernel<1, 3><<<dim3((3 * M_p) / 128, (N_w + 63) / 64), 128>>>(d_wp_soa, d_wp_soa, d_wp_soa, d_xi8w, d_xscw, d_ym0, d_ym1, d_ym2, M_p, M_p, M_p, N_w, K_p, false);
            fused_ptq1_wmma_i8_swiglu_kernel<<<dim3((M_p + 63) / 64, (N_w + 63) / 64), 128>>>(d_wp_soa, d_wp_soa, d_xi8w, d_xscw, d_yswg, M_p, N_w, K_p);

            // N=12 small-batch N16 kernel
            float * d_xsc12 = nullptr; HIP_CHECK(hipMalloc(&d_xsc12, n128_p * 12 * sizeof(float)));
            batched_fwht1024_prefill_kernel<false, false><<<dim3(K_p / 1024, 12), 128>>>(d_xw, nullptr, d_sgp, nullptr, d_xi8w, d_xsc12, nullptr, K_p, 12);
            fused_ptq1_wmma_i8_gemm_n16_kernel<<<dim3(M_p / 32, 1), 128>>>(d_wp_soa, d_xi8w, d_xsc12, d_yn16, M_p, 12, K_p, false);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> h_yw(N_w * M_p), h_yw_sk2(N_w * M_p), h_yswg(N_w * M_p), h_yn16(12 * M_p);
            std::vector<float> h_ym0(N_w * M_p), h_ym1(N_w * M_p), h_ym2(N_w * M_p);
            HIP_CHECK(hipMemcpy(h_yw.data(), d_yw, N_w * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_yw_sk2.data(), d_yw_sk2, N_w * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_yswg.data(), d_yswg, N_w * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_yn16.data(), d_yn16, 12 * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_ym0.data(), d_ym0, N_w * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_ym1.data(), d_ym1, N_w * M_p * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_ym2.data(), d_ym2, N_w * M_p * 4, hipMemcpyDeviceToHost));

            std::vector<float> wmat(M_p * K_p);
            for (int r = 0; r < M_p; ++r) cpu_dequant_ptq1(&h_wp[r * n128_p], &wmat[r * K_p], K_p);
            double ld_m = 0.0, lr_m = 0.0, ld_sk2 = 0.0, ld_s = 0.0, lr_s = 0.0, ld_12 = 0.0, lr_12 = 0.0;
            int m3_ulp = 0;
            for (int t = 0; t < N_w; ++t) {
                std::vector<float> xr(K_p);
                for (int i = 0; i < K_p; ++i) xr[i] = h_xw[t * K_p + i] * h_sgp[i];
                for (int blk = 0; blk < K_p; blk += 1024) cpu_fwht1024(&xr[blk]);
                for (int r = 0; r < M_p; ++r) {
                    int idx = t * M_p + r;
                    double ref = 0.0;
                    for (int c = 0; c < K_p; ++c) ref += (double)wmat[r * K_p + c] * (double)xr[c];
                    double df = h_yw[idx] - ref; ld_m += df * df; lr_m += ref * ref;
                    double d2 = h_yw_sk2[idx] - ref; ld_sk2 += d2 * d2;
                    if (h_ym0[idx] != h_yw[idx] || h_ym1[idx] != h_yw[idx] || h_ym2[idx] != h_yw[idx]) m3_ulp++;
                    double sref = (ref / (1.0 + exp(-ref))) * ref;
                    double dfs = h_yswg[idx] - sref; ld_s += dfs * dfs; lr_s += sref * sref;
                    if (t < 12) { double d12 = h_yn16[idx] - ref; ld_12 += d12 * d12; lr_12 += ref * ref; }
                }
            }
            double rel_m = sqrt(ld_m / (lr_m + 1e-12)), rel_sk2 = sqrt(ld_sk2 / (lr_m + 1e-12));
            double rel_s = sqrt(ld_s / (lr_s + 1e-12)), rel_12 = sqrt(ld_12 / (lr_12 + 1e-12));
            bool ok_f4 = (rel_m < 0.015 && rel_sk2 < 0.015 && m3_ulp == 0 && rel_s < 0.025 && rel_12 < 0.015);
            printf("  [F4 D1 PTQ1_0 INT8 WMMA] N137_gemm=%.5f | N137_sk2=%.5f | m3_ulp=%d | N137_swiglu=%.5f | N12_gemm=%.5f  %s\n",
                   rel_m, rel_sk2, m3_ulp, rel_s, rel_12, ok_f4 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_xw)); HIP_CHECK(hipFree(d_xi8w)); HIP_CHECK(hipFree(d_xscw));
            HIP_CHECK(hipFree(d_yw)); HIP_CHECK(hipFree(d_yw_sk2)); HIP_CHECK(hipFree(d_ypart));
            HIP_CHECK(hipFree(d_yswg)); HIP_CHECK(hipFree(d_yn16)); HIP_CHECK(hipFree(d_xsc12));
            HIP_CHECK(hipFree(d_ym0)); HIP_CHECK(hipFree(d_ym1)); HIP_CHECK(hipFree(d_ym2));
            if (!ok_f4) return false;
        }

        HIP_CHECK(hipFree(d_wp_raw)); HIP_CHECK(hipFree(d_wp_soa)); HIP_CHECK(hipFree(d_xp));
        HIP_CHECK(hipFree(d_sgp)); HIP_CHECK(hipFree(d_embp)); HIP_CHECK(hipFree(d_q8p));
        HIP_CHECK(hipFree(d_y1)); HIP_CHECK(hipFree(d_y2)); HIP_CHECK(hipFree(d_y3));
        HIP_CHECK(hipFree(d_ysub)); HIP_CHECK(hipFree(d_yfull1));
        HIP_CHECK(hipFree(d_skp0)); HIP_CHECK(hipFree(d_skp1)); HIP_CHECK(hipFree(d_skp2));
        HIP_CHECK(hipFree(d_tokp)); HIP_CHECK(hipFree(d_sub_idx));
        if (!ok_f1) return false;
    }

    // ---- Test M: MiniCPM5-15B-A2.5B (Q4_K/Q6_K SoA + WMMA + MoE Router/Decode/Grouped-WMMA + FA-128) ----
    {
        printf("\n=== MiniCPM5-15B-A2.5B (Q4_K, Q6_K, MoE Top-16, FA-128) Unit Tests ===\n");
        auto cpu_dequant_q4k = [](const uint8_t * raw, float * dst, int K) {
            int n256 = K / 256;
            for (int kb = 0; kb < n256; ++kb) {
                const uint8_t * blk = raw + (size_t)kb * 144;
                __half dh, dmh;
                memcpy(&dh, blk + 0, 2); memcpy(&dmh, blk + 2, 2);
                float d = __half2float(dh), dmin = __half2float(dmh);
                const uint8_t * sc = blk + 4;
                const uint8_t * qs = blk + 16;
                uint8_t s8[8], m8[8];
                for (int j = 0; j < 4; ++j) { s8[j] = sc[j] & 63; m8[j] = sc[j + 4] & 63; }
                for (int j = 4; j < 8; ++j) {
                    s8[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                    m8[j] = (sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4);
                }
                for (int c = 0; c < 4; ++c) {
                    float d1 = d * s8[c * 2 + 0], m1 = dmin * m8[c * 2 + 0];
                    float d2 = d * s8[c * 2 + 1], m2 = dmin * m8[c * 2 + 1];
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q = qs[c * 32 + l];
                        dst[kb * 256 + c * 64 +      l] = d1 * (float)(q & 0xFu) - m1;
                        dst[kb * 256 + c * 64 + 32 + l] = d2 * (float)(q >> 4)   - m2;
                    }
                }
            }
        };
        auto cpu_dequant_q6k = [](const uint8_t * raw, float * dst, int K) {
            int n256 = K / 256;
            for (int kb = 0; kb < n256; ++kb) {
                const uint8_t * blk = raw + (size_t)kb * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t  * sc = (const int8_t *)(blk + 192);
                __half dh; memcpy(&dh, blk + 208, 2);
                float d = __half2float(dh);
                for (int h = 0; h < 2; ++h) {
                    const uint8_t * ql_h = ql + h * 64, * qh_h = qh + h * 32;
                    const int8_t  * sc_h = sc + h * 8;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = (int)((ql_h[l]      & 0xFu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql_h[l + 32] & 0xFu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql_h[l]      >> 4)   | (((qh_h[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql_h[l + 32] >> 4)   | (((qh_h[l] >> 6) & 3u) << 4)) - 32;
                        dst[kb * 256 + h * 128 +  0 + l] = d * sc_h[is + 0] * q1;
                        dst[kb * 256 + h * 128 + 32 + l] = d * sc_h[is + 2] * q2;
                        dst[kb * 256 + h * 128 + 64 + l] = d * sc_h[is + 4] * q3;
                        dst[kb * 256 + h * 128 + 96 + l] = d * sc_h[is + 6] * q4;
                    }
                }
            }
        };
        auto fill_q4k_row = [](uint8_t * dst, int K) {
            for (int kb = 0; kb < K / 256; ++kb) {
                uint8_t * blk = dst + (size_t)kb * 144;
                __half dh = __float2half(0.004f + 0.001f * (rand() % 10));
                __half dm = __float2half(0.002f + 0.001f * (rand() % 8));
                memcpy(blk + 0, &dh, 2); memcpy(blk + 2, &dm, 2);
                for (int i = 4; i < 144; ++i) blk[i] = (uint8_t)(rand() & 255);
            }
        };
        auto fill_q6k_row = [](uint8_t * dst, int K) {
            for (int kb = 0; kb < K / 256; ++kb) {
                uint8_t * blk = dst + (size_t)kb * 210;
                for (int i = 0; i < 192; ++i) blk[i] = (uint8_t)(rand() & 255);
                for (int i = 192; i < 208; ++i) ((int8_t *)blk)[i] = (int8_t)((rand() % 61) - 30);
                __half dh = __float2half(0.003f + 0.001f * (rand() % 10));
                memcpy(blk + 208, &dh, 2);
            }
        };

        // M1. Q4_K & Q6_K Repack + GEMV K1==K3 (0 ULP) + Embed + RDNA 4 INT8 WMMA + Fused SwiGLU
        {
            const int Mm = 256, Km = 512, Nm = 37, n256m = Km / 256;
            std::vector<uint8_t> h_q4(Mm * n256m * 144), h_q6(Mm * n256m * 210);
            std::vector<float> w4_f32(Mm * Km), w6_f32(Mm * Km);
            for (int r = 0; r < Mm; ++r) {
                fill_q4k_row(&h_q4[(size_t)r * n256m * 144], Km);
                fill_q6k_row(&h_q6[(size_t)r * n256m * 210], Km);
                cpu_dequant_q4k(&h_q4[(size_t)r * n256m * 144], &w4_f32[(size_t)r * Km], Km);
                cpu_dequant_q6k(&h_q6[(size_t)r * n256m * 210], &w6_f32[(size_t)r * Km], Km);
            }
            uint32_t * d_q4_raw = nullptr, * d_q4_soa = nullptr, * d_q6_soa = nullptr;
            uint8_t  * d_q6_raw = nullptr;
            float * d_yq4_1 = nullptr, * d_yq4_3 = nullptr, * d_yq6_1 = nullptr, * d_yq6_3 = nullptr;
            float * d_e4 = nullptr, * d_e6 = nullptr;
            Q8Blk128 * d_q8m = nullptr;
            int32_t * d_tokm = nullptr;
            HIP_CHECK(hipMalloc(&d_q4_raw, h_q4.size()));
            HIP_CHECK(hipMalloc(&d_q6_raw, h_q6.size()));
            HIP_CHECK(hipMalloc(&d_q4_soa, (size_t)(Mm / 32) * n256m * RDNA_Q4K_SOA_NW * 32 * 4));
            HIP_CHECK(hipMalloc(&d_q6_soa, (size_t)(Mm / 32) * n256m * RDNA_Q6K_SOA_NW * 32 * 4));
            HIP_CHECK(hipMalloc(&d_q8m, h_q8.size() * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&d_yq4_1, Mm * 4)); HIP_CHECK(hipMalloc(&d_yq4_3, 3 * Mm * 4));
            HIP_CHECK(hipMalloc(&d_yq6_1, Mm * 4)); HIP_CHECK(hipMalloc(&d_yq6_3, 3 * Mm * 4));
            HIP_CHECK(hipMalloc(&d_e4, Km * 4)); HIP_CHECK(hipMalloc(&d_e6, Km * 4));
            HIP_CHECK(hipMalloc(&d_tokm, 4));
            HIP_CHECK(hipMemcpy(d_q4_raw, h_q4.data(), h_q4.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_q6_raw, h_q6.data(), h_q6.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_q8m, h_q8.data(), h_q8.size() * sizeof(Q8Blk128), hipMemcpyHostToDevice));
            int32_t tk = 19; HIP_CHECK(hipMemcpy(d_tokm, &tk, 4, hipMemcpyHostToDevice));

            dim3 rbl(32, 4), rgr(Mm / 32, (n256m + 3) / 4);
            repack_q4_k_to_soa_kernel<<<rgr, rbl>>>(d_q4_raw, d_q4_soa, Mm, n256m);
            repack_q6_k_to_soa_kernel<<<rgr, rbl>>>(d_q6_raw, d_q6_soa, Mm, n256m);
            embed_q4k_kernel<<<dim3(n256m, 1), 32>>>(d_q4_raw, Km, d_tokm, d_e4);
            embed_q6k_kernel<<<dim3(n256m, 1), 32>>>(d_q6_raw, Km, d_tokm, d_e6);
            kquant_gemv_kw_kernel<RDNA_TYPE_Q4_K, 4, GEMV_STORE, 1><<<Mm / 32, dim3(32, 4)>>>(d_q4_soa, d_q8m, d_yq4_1, n256m);
            kquant_gemv_k3_kernel<RDNA_TYPE_Q4_K, 4, GEMV_STORE, 1><<<Mm / 32, dim3(32, 4)>>>(d_q4_soa, d_q8m, d_q8m, d_q8m, d_yq4_3, d_yq4_3 + Mm, d_yq4_3 + 2 * Mm, n256m);
            kquant_gemv_kw_kernel<RDNA_TYPE_Q6_K, 4, GEMV_STORE, 1><<<Mm / 32, dim3(32, 4)>>>(d_q6_soa, d_q8m, d_yq6_1, n256m);
            kquant_gemv_k3_kernel<RDNA_TYPE_Q6_K, 4, GEMV_STORE, 1><<<Mm / 32, dim3(32, 4)>>>(d_q6_soa, d_q8m, d_q8m, d_q8m, d_yq6_3, d_yq6_3 + Mm, d_yq6_3 + 2 * Mm, n256m);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> hy4_1(Mm), hy4_3(3 * Mm), hy6_1(Mm), hy6_3(3 * Mm), he4(Km), he6(Km);
            HIP_CHECK(hipMemcpy(hy4_1.data(), d_yq4_1, Mm * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hy4_3.data(), d_yq4_3, 3 * Mm * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hy6_1.data(), d_yq6_1, Mm * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hy6_3.data(), d_yq6_3, 3 * Mm * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(he4.data(), d_e4, Km * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(he6.data(), d_e6, Km * 4, hipMemcpyDeviceToHost));

            double max_g4 = 0.0, max_g6 = 0.0, max_e4 = 0.0, max_e6 = 0.0;
            int u4 = 0, u6 = 0;
            for (int r = 0; r < Mm; ++r) {
                double r4 = 0.0, r6 = 0.0;
                for (int c = 0; c < Km; ++c) {
                    r4 += (double)w4_f32[(size_t)r * Km + c] * (double)x_deq[c];
                    r6 += (double)w6_f32[(size_t)r * Km + c] * (double)x_deq[c];
                }
                max_g4 = std::max(max_g4, fabs((double)hy4_1[r] - r4));
                max_g6 = std::max(max_g6, fabs((double)hy6_1[r] - r6));
                uint32_t a, b;
                memcpy(&a, &hy4_1[r], 4); memcpy(&b, &hy4_3[2 * Mm + r], 4); if (a != b) u4++;
                memcpy(&a, &hy6_1[r], 4); memcpy(&b, &hy6_3[2 * Mm + r], 4); if (a != b) u6++;
            }
            for (int c = 0; c < Km; ++c) {
                max_e4 = std::max(max_e4, fabs((double)he4[c] - (double)w4_f32[(size_t)tk * Km + c]));
                max_e6 = std::max(max_e6, fabs((double)he6[c] - (double)w6_f32[(size_t)tk * Km + c]));
            }

            double w4_rel = 0.0, w6_rel = 0.0, swg_rel = 0.0;
            if (arch.has_hw_fp8) {
                std::vector<float> h_xm(Nm * Km);
                for (auto & v : h_xm) v = ((rand() % 2001) - 1000) * 0.002f;
                float * d_xm = nullptr, * d_sc = nullptr, * d_fsum = nullptr, * d_yw4 = nullptr, * d_yw6 = nullptr, * d_ys = nullptr;
                int8_t * d_xi8 = nullptr;
                HIP_CHECK(hipMalloc(&d_xm, Nm * Km * 4)); HIP_CHECK(hipMalloc(&d_xi8, Nm * Km));
                HIP_CHECK(hipMalloc(&d_sc, (Km / 32) * Nm * 4)); HIP_CHECK(hipMalloc(&d_fsum, (Km / 32) * Nm * 4));
                HIP_CHECK(hipMalloc(&d_yw4, Nm * Mm * 4)); HIP_CHECK(hipMalloc(&d_yw6, Nm * Mm * 4)); HIP_CHECK(hipMalloc(&d_ys, Nm * Mm * 4));
                HIP_CHECK(hipMemcpy(d_xm, h_xm.data(), Nm * Km * 4, hipMemcpyHostToDevice));
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(Km / 128, Nm), 128>>>(d_xm, nullptr, nullptr, d_xi8, d_sc, d_fsum, Km, Nm);
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q4_K><<<dim3((Mm + 63) / 64, (Nm + 63) / 64), 128>>>(d_q4_soa, d_xi8, d_sc, d_fsum, d_yw4, Mm, Nm, Km, false);
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q6_K><<<dim3((Mm + 63) / 64, (Nm + 63) / 64), 128>>>(d_q6_soa, d_xi8, d_sc, d_fsum, d_yw6, Mm, Nm, Km, false);
                fused_q4k_wmma_i8_swiglu_kernel<<<dim3((Mm + 63) / 64, (Nm + 63) / 64), 128>>>(d_q4_soa, d_q4_soa, d_xi8, d_sc, d_fsum, d_ys, Mm, Nm, Km);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> hyw4(Nm * Mm), hyw6(Nm * Mm), hys(Nm * Mm);
                HIP_CHECK(hipMemcpy(hyw4.data(), d_yw4, Nm * Mm * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(hyw6.data(), d_yw6, Nm * Mm * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(hys.data(), d_ys, Nm * Mm * 4, hipMemcpyDeviceToHost));
                double l4d = 0, l4r = 0, l6d = 0, l6r = 0, lsd = 0, lsr = 0;
                for (int t = 0; t < Nm; ++t) for (int r = 0; r < Mm; ++r) {
                    double r4 = 0, r6 = 0;
                    for (int c = 0; c < Km; ++c) {
                        r4 += (double)w4_f32[(size_t)r * Km + c] * (double)h_xm[(size_t)t * Km + c];
                        r6 += (double)w6_f32[(size_t)r * Km + c] * (double)h_xm[(size_t)t * Km + c];
                    }
                    double d4 = hyw4[t * Mm + r] - r4; l4d += d4 * d4; l4r += r4 * r4;
                    double d6 = hyw6[t * Mm + r] - r6; l6d += d6 * d6; l6r += r6 * r6;
                    double sr = (r4 / (1.0 + exp(-r4))) * r4;
                    double ds = hys[t * Mm + r] - sr; lsd += ds * ds; lsr += sr * sr;
                }
                w4_rel = sqrt(l4d / (l4r + 1e-12)); w6_rel = sqrt(l6d / (l6r + 1e-12)); swg_rel = sqrt(lsd / (lsr + 1e-12));
                HIP_CHECK(hipFree(d_xm)); HIP_CHECK(hipFree(d_xi8)); HIP_CHECK(hipFree(d_sc)); HIP_CHECK(hipFree(d_fsum));
                HIP_CHECK(hipFree(d_yw4)); HIP_CHECK(hipFree(d_yw6)); HIP_CHECK(hipFree(d_ys));
            }
            bool ok_m1 = (max_g4 < 5e-4 && max_g6 < 5e-4 && max_e4 < 1e-5 && max_e6 < 1e-5 &&
                          u4 == 0 && u6 == 0 && w4_rel < 0.015 && w6_rel < 0.015 && swg_rel < 0.025);
            printf("  [M1 Q4_K+Q6_K SoA+Embed+WMMA] g4=%.2e g6=%.2e e4=%.2e e6=%.2e | K1==K3:%d/%d | wmma4=%.5f wmma6=%.5f swg=%.5f  %s\n",
                   max_g4, max_g6, max_e4, max_e6, u4, u6, w4_rel, w6_rel, swg_rel, ok_m1 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_q4_raw)); HIP_CHECK(hipFree(d_q6_raw)); HIP_CHECK(hipFree(d_q4_soa)); HIP_CHECK(hipFree(d_q6_soa));
            HIP_CHECK(hipFree(d_q8m)); HIP_CHECK(hipFree(d_yq4_1)); HIP_CHECK(hipFree(d_yq4_3));
            HIP_CHECK(hipFree(d_yq6_1)); HIP_CHECK(hipFree(d_yq6_3)); HIP_CHECK(hipFree(d_e4)); HIP_CHECK(hipFree(d_e6)); HIP_CHECK(hipFree(d_tokm));
            if (!ok_m1) return false;
        }

        // M2 & M3. MoE Router (+255.3 bias stress) + 17-Expert Decode Q8 + RDNA 4 Grouped INT8 WMMA (N=37)
        {
            const int N_E = 32, N_U = 4, D_E = 256, D_F = 256, N_T = 37;
            const float R_SCALE = 3.66f;
            std::vector<float> h_x(N_T * D_E), h_rw(N_E * D_E), h_bias(N_E);
            for (auto & v : h_x) v = ((rand() % 2001) - 1000) * 0.002f;
            for (auto & v : h_rw) v = ((rand() % 2001) - 1000) * 0.001f;
            for (int e = 0; e < N_E; ++e) h_bias[e] = 255.28f + 0.0025f * e; // real MiniCPM5 +255.3 bias stress!

            size_t gu_row_b = (D_E / 256) * 144;
            size_t dn_row_b = (D_F / 256) * 210; // Q6_K routed down + Q4_K shared down (mixed quant test!)
            size_t dn_sh_b  = (D_F / 256) * 144;
            std::vector<uint8_t> h_ge(N_E * D_F * gu_row_b), h_ue(N_E * D_F * gu_row_b), h_de(N_E * D_E * dn_row_b);
            std::vector<uint8_t> h_gs(D_F * gu_row_b), h_us(D_F * gu_row_b), h_ds(D_E * dn_sh_b);
            std::vector<float> wg_e(N_E * D_F * D_E), wu_e(N_E * D_F * D_E), wd_e(N_E * D_E * D_F);
            std::vector<float> wg_s(D_F * D_E), wu_s(D_F * D_E), wd_s(D_E * D_F);
            for (int e = 0; e < N_E; ++e) {
                for (int r = 0; r < D_F; ++r) {
                    fill_q4k_row(&h_ge[((size_t)e * D_F + r) * gu_row_b], D_E);
                    fill_q4k_row(&h_ue[((size_t)e * D_F + r) * gu_row_b], D_E);
                    cpu_dequant_q4k(&h_ge[((size_t)e * D_F + r) * gu_row_b], &wg_e[((size_t)e * D_F + r) * D_E], D_E);
                    cpu_dequant_q4k(&h_ue[((size_t)e * D_F + r) * gu_row_b], &wu_e[((size_t)e * D_F + r) * D_E], D_E);
                }
                for (int r = 0; r < D_E; ++r) {
                    fill_q6k_row(&h_de[((size_t)e * D_E + r) * dn_row_b], D_F);
                    cpu_dequant_q6k(&h_de[((size_t)e * D_E + r) * dn_row_b], &wd_e[((size_t)e * D_E + r) * D_F], D_F);
                }
            }
            for (int r = 0; r < D_F; ++r) {
                fill_q4k_row(&h_gs[(size_t)r * gu_row_b], D_E);
                fill_q4k_row(&h_us[(size_t)r * gu_row_b], D_E);
                cpu_dequant_q4k(&h_gs[(size_t)r * gu_row_b], &wg_s[(size_t)r * D_E], D_E);
                cpu_dequant_q4k(&h_us[(size_t)r * gu_row_b], &wu_s[(size_t)r * D_E], D_E);
            }
            for (int r = 0; r < D_E; ++r) {
                fill_q4k_row(&h_ds[(size_t)r * dn_sh_b], D_F);
                cpu_dequant_q4k(&h_ds[(size_t)r * dn_sh_b], &wd_s[(size_t)r * D_F], D_F);
            }

            // CPU FP64 Reference for all N_T tokens
            std::vector<int32_t> ref_idx(N_T * N_U);
            std::vector<float> ref_w(N_T * N_U), ref_out(N_T * D_E, 0.0f);
            for (int t = 0; t < N_T; ++t) {
                std::vector<float> prob(N_E), sc(N_E);
                for (int e = 0; e < N_E; ++e) {
                    double lg = 0.0;
                    for (int c = 0; c < D_E; ++c) lg += (double)h_x[t * D_E + c] * (double)h_rw[e * D_E + c];
                    prob[e] = (float)(1.0 / (1.0 + exp(-lg)));
                    sc[e]   = prob[e] + h_bias[e];
                }
                std::vector<int> ord(N_E); std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + N_U, ord.end(), [&](int a, int b) {
                    return (sc[a] > sc[b]) || (sc[a] == sc[b] && a < b);
                });
                double wsum = 0.0;
                for (int k = 0; k < N_U; ++k) { ref_idx[t * N_U + k] = ord[k]; wsum += prob[ord[k]]; }
                for (int k = 0; k < N_U; ++k) ref_w[t * N_U + k] = (float)((prob[ord[k]] / std::max(wsum, 1e-20)) * R_SCALE);
                auto eval_exp = [&](const float * wg, const float * wu, const float * wd, float w_mul) {
                    std::vector<double> mid(D_F);
                    for (int f = 0; f < D_F; ++f) {
                        double g = 0.0, u = 0.0;
                        for (int c = 0; c < D_E; ++c) {
                            g += (double)wg[f * D_E + c] * (double)h_x[t * D_E + c];
                            u += (double)wu[f * D_E + c] * (double)h_x[t * D_E + c];
                        }
                        mid[f] = (g / (1.0 + exp(-g))) * u;
                    }
                    for (int r = 0; r < D_E; ++r) {
                        double a = 0.0;
                        for (int f = 0; f < D_F; ++f) a += (double)wd[r * D_F + f] * mid[f];
                        ref_out[t * D_E + r] += (float)(w_mul * a);
                    }
                };
                eval_exp(wg_s.data(), wu_s.data(), wd_s.data(), 1.0f);
                for (int k = 0; k < N_U; ++k) {
                    int e = ref_idx[t * N_U + k];
                    eval_exp(&wg_e[(size_t)e * D_F * D_E], &wu_e[(size_t)e * D_F * D_E], &wd_e[(size_t)e * D_E * D_F], ref_w[t * N_U + k]);
                }
            }

            size_t gu_exp_u32 = (size_t)(D_F / 32) * (D_E / 256) * RDNA_Q4K_SOA_NW * 32;
            size_t dn_exp_u32 = (size_t)(D_E / 32) * (D_F / 256) * RDNA_Q6K_SOA_NW * 32;
            uint32_t * d_ge = nullptr, * d_ue = nullptr, * d_de = nullptr, * d_gs = nullptr, * d_us = nullptr, * d_ds = nullptr;
            uint8_t * d_raw_tmp = nullptr;
            HIP_CHECK(hipMalloc(&d_ge, N_E * gu_exp_u32 * 4)); HIP_CHECK(hipMalloc(&d_ue, N_E * gu_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_de, N_E * dn_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_gs, gu_exp_u32 * 4)); HIP_CHECK(hipMalloc(&d_us, gu_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_ds, (size_t)(D_E / 32) * (D_F / 256) * RDNA_Q4K_SOA_NW * 32 * 4));
            HIP_CHECK(hipMalloc(&d_raw_tmp, std::max({h_ge.size(), h_de.size()})));

            HIP_CHECK(hipMemcpy(d_raw_tmp, h_ge.data(), h_ge.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3((N_E * D_F) / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ge, N_E * D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_ue.data(), h_ue.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3((N_E * D_F) / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ue, N_E * D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_de.data(), h_de.size(), hipMemcpyHostToDevice));
            repack_q6_k_to_soa_kernel<<<dim3((N_E * D_E) / 32, 1), dim3(32, 4)>>>(d_raw_tmp, d_de, N_E * D_E, D_F / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_gs.data(), h_gs.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_gs, D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_us.data(), h_us.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_us, D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_ds.data(), h_ds.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_E / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ds, D_E, D_F / 256);

            float * d_x = nullptr, * d_rw = nullptr, * d_b = nullptr, * d_rl = nullptr, * d_mw = nullptr;
            float * d_out_q8 = nullptr, * d_part = nullptr;
            int32_t * d_midx = nullptr;
            Q8Blk128 * d_q8x = nullptr, * d_q8m = nullptr;
            HIP_CHECK(hipMalloc(&d_x, N_T * D_E * 4)); HIP_CHECK(hipMalloc(&d_rw, N_E * D_E * 4)); HIP_CHECK(hipMalloc(&d_b, N_E * 4));
            HIP_CHECK(hipMalloc(&d_rl, N_T * N_E * 4)); HIP_CHECK(hipMalloc(&d_midx, N_T * N_U * 4)); HIP_CHECK(hipMalloc(&d_mw, N_T * N_U * 4));
            HIP_CHECK(hipMalloc(&d_out_q8, N_T * D_E * 4)); HIP_CHECK(hipMalloc(&d_part, N_T * 4 * D_E * 4));
            HIP_CHECK(hipMalloc(&d_q8x, N_T * (D_E / 128) * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&d_q8m, N_T * (N_U + 1) * (D_F / 128) * sizeof(Q8Blk128)));
            HIP_CHECK(hipMemcpy(d_x, h_x.data(), N_T * D_E * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_rw, h_rw.data(), N_E * D_E * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_b, h_bias.data(), N_E * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(d_out_q8, 0, N_T * D_E * 4));

            mcpm_pp_router_gemm_kernel<<<dim3((N_E + 31) / 32, (N_T + 31) / 32), dim3(16, 16)>>>(d_x, nullptr, nullptr, d_rw, d_rl, N_E, N_T, D_E);
            mcpm_moe_topk_select_kernel<<<N_T, 32>>>(d_rl, d_b, d_midx, d_mw, N_E, N_U, true, R_SCALE);
            unrotated_to_q8_kernel<false><<<dim3(D_E / 128, N_T), 128>>>(d_x, nullptr, nullptr, d_q8x, D_E);
            mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q4_K, 2><<<dim3(D_F / 32, (N_U + 1) * N_T), dim3(32, 2)>>>(
                d_ge, d_ue, gu_exp_u32, d_gs, d_us, d_midx, d_q8x, d_q8m, N_U, D_F, D_E / 256, N_E);
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q4_K, 4><<<dim3(D_E / 32, 4, N_T), dim3(32, 2)>>>(
                d_de, dn_exp_u32, d_ds, d_midx, d_mw, d_q8m, d_part, D_E, N_U, D_F / 256, N_E);
            mcpm_split_reduce_batched_add_kernel<4><<<dim3((D_E + 255) / 256, N_T), 256>>>(d_part, d_out_q8, D_E);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<int32_t> h_idx(N_T * N_U);
            std::vector<float> h_mw(N_T * N_U), h_oq8(N_T * D_E);
            HIP_CHECK(hipMemcpy(h_idx.data(), d_midx, N_T * N_U * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_mw.data(), d_mw, N_T * N_U * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_oq8.data(), d_out_q8, N_T * D_E * 4, hipMemcpyDeviceToHost));
            int idx_err = 0; double w_err = 0.0, lqd = 0.0, lqr = 0.0;
            for (int i = 0; i < N_T * N_U; ++i) {
                if (h_idx[i] != ref_idx[i]) idx_err++;
                w_err = std::max(w_err, fabs((double)h_mw[i] - (double)ref_w[i]));
            }
            for (int i = 0; i < N_T * D_E; ++i) {
                double df = h_oq8[i] - ref_out[i]; lqd += df * df; lqr += ref_out[i] * ref_out[i];
            }
            double q8_moe_rel = sqrt(lqd / (lqr + 1e-12));

            double wmma_moe_rel = 0.0;
            if (arch.has_hw_fp8) {
                int tot_a = N_T * N_U, max_t = (tot_a / 32) + N_E + 4;
                int32_t * d_cnt = nullptr, * d_off = nullptr, * d_cur = nullptr, * d_tt = nullptr;
                int32_t * d_st = nullptr, * d_t2s = nullptr, * d_te = nullptr, * d_ts = nullptr, * d_tn = nullptr;
                float * d_sw = nullptr, * d_mid = nullptr, * d_sh = nullptr, * d_ow = nullptr, * d_dn_s = nullptr;
                float * d_xsc = nullptr, * d_xsm = nullptr, * d_msc = nullptr, * d_msm = nullptr;
                int8_t * d_xi8 = nullptr, * d_mi8 = nullptr;
                HIP_CHECK(hipMalloc(&d_cnt, N_E * 4)); HIP_CHECK(hipMalloc(&d_off, (N_E + 1) * 4));
                HIP_CHECK(hipMalloc(&d_cur, N_E * 4)); HIP_CHECK(hipMalloc(&d_tt, 4));
                HIP_CHECK(hipMalloc(&d_st, tot_a * 4)); HIP_CHECK(hipMalloc(&d_sw, tot_a * 4)); HIP_CHECK(hipMalloc(&d_t2s, tot_a * 4));
                HIP_CHECK(hipMalloc(&d_te, max_t * 4)); HIP_CHECK(hipMalloc(&d_ts, max_t * 4)); HIP_CHECK(hipMalloc(&d_tn, max_t * 4));
                HIP_CHECK(hipMalloc(&d_mid, tot_a * D_F * 4)); HIP_CHECK(hipMalloc(&d_sh, N_T * D_F * 4));
                HIP_CHECK(hipMalloc(&d_ow, N_T * D_E * 4)); HIP_CHECK(hipMemset(d_ow, 0, N_T * D_E * 4));
                HIP_CHECK(hipMalloc(&d_dn_s, tot_a * D_E * 4));
                HIP_CHECK(hipMalloc(&d_xi8, N_T * D_E)); HIP_CHECK(hipMalloc(&d_xsc, (D_E / 32) * N_T * 4)); HIP_CHECK(hipMalloc(&d_xsm, (D_E / 32) * N_T * 4));
                HIP_CHECK(hipMalloc(&d_mi8, tot_a * D_F)); HIP_CHECK(hipMalloc(&d_msc, (D_F / 32) * tot_a * 4)); HIP_CHECK(hipMalloc(&d_msm, (D_F / 32) * tot_a * 4));
                HIP_CHECK(hipMemset(d_cnt, 0, N_E * 4));
                mcpm_moe_count_experts_kernel<<<(tot_a + 255) / 256, 256>>>(d_midx, d_cnt, tot_a, N_E);
                mcpm_moe_prefix_and_tiles_kernel<32><<<1, 256>>>(d_cnt, d_off, d_cur, d_te, d_ts, d_tn, d_tt, N_E, max_t);
                mcpm_moe_scatter_tokens_kernel<<<(tot_a + 255) / 256, 256>>>(d_midx, d_mw, d_cur, d_st, d_sw, d_t2s, N_T, N_U, N_E);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_E / 128, N_T), 128>>>(d_x, nullptr, nullptr, d_xi8, d_xsc, d_xsm, D_E, N_T);
                fused_q4k_wmma_i8_swiglu_kernel<<<dim3(D_F / 64, (N_T + 63) / 64), 128>>>(d_gs, d_us, d_xi8, d_xsc, d_xsm, d_sh, D_F, N_T, D_E);
                fused_moe_q4k_wmma_i8_swiglu_kernel<<<dim3(D_F / 64, (tot_a / 32) + N_E), 128>>>(
                    d_ge, d_ue, gu_exp_u32, d_te, d_ts, d_tn, d_tt, d_st, d_xi8, d_xsc, d_xsm, d_mid, D_F, N_T, D_E);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_F / 128, N_T), 128>>>(d_sh, nullptr, nullptr, d_xi8, d_xsc, d_xsm, D_F, N_T);
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q4_K><<<dim3((D_E + 63) / 64, (N_T + 63) / 64), 128>>>(d_ds, d_xi8, d_xsc, d_xsm, d_ow, D_E, N_T, D_F, true);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_F / 128, tot_a), 128>>>(d_mid, nullptr, nullptr, d_mi8, d_msc, d_msm, D_F, tot_a);
                fused_moe_down_wmma_i8_kernel<RDNA_TYPE_Q6_K><<<dim3(D_E / 128, (tot_a / 32) + N_E), 128>>>(
                    d_de, dn_exp_u32, d_te, d_ts, d_tn, d_tt, d_sw, d_mi8, d_msc, d_msm, d_dn_s, D_E, tot_a, D_F);
                mcpm_moe_gather_add_kernel<<<dim3(((D_E >> 2) + 255) / 256, N_T), 256>>>(d_dn_s, d_t2s, d_ow, D_E, N_U);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> h_ow(N_T * D_E);
                HIP_CHECK(hipMemcpy(h_ow.data(), d_ow, N_T * D_E * 4, hipMemcpyDeviceToHost));
                double lwd = 0.0;
                for (int i = 0; i < N_T * D_E; ++i) { double df = h_ow[i] - ref_out[i]; lwd += df * df; }
                wmma_moe_rel = sqrt(lwd / (lqr + 1e-12));
                HIP_CHECK(hipFree(d_cnt)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_cur)); HIP_CHECK(hipFree(d_tt));
                HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_sw)); HIP_CHECK(hipFree(d_t2s));
                HIP_CHECK(hipFree(d_te)); HIP_CHECK(hipFree(d_ts)); HIP_CHECK(hipFree(d_tn));
                HIP_CHECK(hipFree(d_mid)); HIP_CHECK(hipFree(d_sh)); HIP_CHECK(hipFree(d_ow)); HIP_CHECK(hipFree(d_dn_s));
                HIP_CHECK(hipFree(d_xi8)); HIP_CHECK(hipFree(d_xsc)); HIP_CHECK(hipFree(d_xsm));
                HIP_CHECK(hipFree(d_mi8)); HIP_CHECK(hipFree(d_msc)); HIP_CHECK(hipFree(d_msm));
            }
            bool ok_m23 = (idx_err == 0 && w_err < 1e-5 && q8_moe_rel < 0.025 && wmma_moe_rel < 0.025);
            printf("  [M2/M3 MoE Router(+255.3b)+Q8+Grouped-WMMA] idx_err=%d w_err=%.2e | q8_relL2=%.5f | wmma_relL2=%.5f  %s\n",
                   idx_err, w_err, q8_moe_rel, wmma_moe_rel, ok_m23 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_ge)); HIP_CHECK(hipFree(d_ue)); HIP_CHECK(hipFree(d_de));
            HIP_CHECK(hipFree(d_gs)); HIP_CHECK(hipFree(d_us)); HIP_CHECK(hipFree(d_ds)); HIP_CHECK(hipFree(d_raw_tmp));
            HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_rw)); HIP_CHECK(hipFree(d_b));
            HIP_CHECK(hipFree(d_rl)); HIP_CHECK(hipFree(d_midx)); HIP_CHECK(hipFree(d_mw));
            HIP_CHECK(hipFree(d_out_q8)); HIP_CHECK(hipFree(d_part)); HIP_CHECK(hipFree(d_q8x)); HIP_CHECK(hipFree(d_q8m));
            if (!ok_m23) return false;
        }

        // M4. Head-Dim-128 NEOX RoPE + KVQ8HeadTok128 + Decode Split-KV K=1/K=3 + Prefill GQA & RDNA 4 WMMA
        {
            const int H = 16, HKV = 2, D = 128, N_S = 37;
            const float FBASE = 5000000.0f;
            std::vector<float> hq(N_S * H * D), hg(N_S * H * D), hk(N_S * HKV * D), hv(N_S * HKV * D);
            for (auto & v : hq) v = ((rand() % 2001) - 1000) * 0.002f;
            for (auto & v : hg) v = ((rand() % 2001) - 1000) * 0.002f;
            for (auto & v : hk) v = ((rand() % 2001) - 1000) * 0.002f;
            for (auto & v : hv) v = ((rand() % 2001) - 1000) * 0.002f;

            // CPU FP64 Reference (128-dim NEOX split-half RoPE + Causal GQA + sigmoid(gate))
            auto rope128_cpu = [&](const float * in, float * out, int pos) {
                for (int p = 0; p < 64; ++p) {
                    double th = (double)pos * pow((double)FBASE, -(2.0 * p) / 128.0);
                    double c = cos(th), s = sin(th);
                    out[p]      = (float)(in[p] * c - in[p + 64] * s);
                    out[p + 64] = (float)(in[p] * s + in[p + 64] * c);
                }
            };
            std::vector<float> qr(N_S * H * D), kr(N_S * HKV * D), ref_o(N_S * H * D);
            for (int t = 0; t < N_S; ++t) {
                for (int h = 0; h < H; ++h) rope128_cpu(&hq[(t * H + h) * D], &qr[(t * H + h) * D], t);
                for (int h = 0; h < HKV; ++h) rope128_cpu(&hk[(t * HKV + h) * D], &kr[(t * HKV + h) * D], t);
            }
            for (int t = 0; t < N_S; ++t) {
                for (int h = 0; h < H; ++h) {
                    int kh = h / (H / HKV);
                    std::vector<double> sc(t + 1);
                    double mx = -1e30;
                    for (int s = 0; s <= t; ++s) {
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += (double)qr[(t * H + h) * D + d] * (double)kr[(s * HKV + kh) * D + d];
                        sc[s] = dot / sqrt(128.0);
                        mx = std::max(mx, sc[s]);
                    }
                    double ls = 0.0;
                    for (int s = 0; s <= t; ++s) { sc[s] = exp(sc[s] - mx); ls += sc[s]; }
                    for (int d = 0; d < D; ++d) {
                        double o = 0.0;
                        for (int s = 0; s <= t; ++s) o += (sc[s] / ls) * (double)hv[(s * HKV + kh) * D + d];
                        float gv = hg[(t * H + h) * D + d];
                        ref_o[(t * H + h) * D + d] = (float)(o / (1.0 + exp(-(double)gv)));
                    }
                }
            }

            int n_pg = (N_S + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            size_t pgb = (size_t)HKV * KV_PAGE_SIZE * 2 * sizeof(KVQ8HeadTok128);
            uint8_t * d_kv = nullptr; KVQ8HeadTok128 ** d_pt = nullptr;
            std::vector<KVQ8HeadTok128 *> h_pt(n_pg);
            HIP_CHECK(hipMalloc(&d_kv, n_pg * pgb));
            for (int p = 0; p < n_pg; ++p) h_pt[p] = (KVQ8HeadTok128 *)(d_kv + p * pgb);
            HIP_CHECK(hipMalloc(&d_pt, n_pg * sizeof(KVQ8HeadTok128 *)));
            HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), n_pg * sizeof(KVQ8HeadTok128 *), hipMemcpyHostToDevice));

            float * dq = nullptr, * dg = nullptr, * dk = nullptr, * dv = nullptr, * dqr = nullptr;
            float * do_gqa = nullptr, * do_wmma = nullptr, * dpm = nullptr, * dpl = nullptr, * dpo = nullptr;
            Q8Blk128 * dq8_k3 = nullptr;
            int32_t * dpos = nullptr;
            HIP_CHECK(hipMalloc(&dq, hq.size() * 4)); HIP_CHECK(hipMalloc(&dg, hg.size() * 4));
            HIP_CHECK(hipMalloc(&dk, hk.size() * 4)); HIP_CHECK(hipMalloc(&dv, hv.size() * 4));
            HIP_CHECK(hipMalloc(&dqr, hq.size() * 4));
            HIP_CHECK(hipMalloc(&do_gqa, hq.size() * 4)); HIP_CHECK(hipMalloc(&do_wmma, hq.size() * 4));
            HIP_CHECK(hipMalloc(&dpm, 3 * H * FA_SPLIT_KV * 4));
            HIP_CHECK(hipMalloc(&dpl, 3 * H * FA_SPLIT_KV * 4));
            HIP_CHECK(hipMalloc(&dpo, 3 * H * FA_SPLIT_KV * D * 4));
            HIP_CHECK(hipMalloc(&dq8_k3, 3 * H * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&dpos, 12));
            HIP_CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));

            fa_rope128_kvstore_q8_kernel<false><<<dim3(H + HKV, N_S), 32>>>(dq, dk, dv, nullptr, 0, dqr, d_pt, H, HKV, FBASE);
            batched_fa_causal_prefill_128_gqa_kernel<8><<<dim3(H / 8, N_S), 32>>>(dqr, dg, d_pt, 0, do_gqa, H, HKV);
            if (arch.has_hw_fp8) {
                batched_fa_causal_prefill_128_wmma_rdna4_kernel<4, 2><<<dim3(H / 4, (N_S + 31) / 32), 256>>>(dqr, dg, d_pt, 0, do_wmma, H, HKV, N_S);
            }
            // Test Split-KV K=3 on last 3 tokens (pos = N_S-3, N_S-2, N_S-1)
            int32_t p3[3] = { N_S - 3, N_S - 2, N_S - 1 };
            HIP_CHECK(hipMemcpy(dpos, p3, 12, hipMemcpyHostToDevice));
            fa_decode_splitkv_q8_128_multi_kernel<3, 4, 2><<<dim3(H / 4, FA_SPLIT_KV), dim3(32, 6)>>>(
                dqr + (size_t)(N_S - 3) * H * D, d_pt, dpos, dpm, dpl, dpo, H, HKV);
            fa_splitkv_reduce_128_gate_q8_multi_kernel<3><<<dim3(H, 3), dim3(32, 4)>>>(
                dpm, dpl, dpo, dg + (size_t)(N_S - 3) * H * D, dpos, dq8_k3, H);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> ho_gqa(hq.size()), ho_wmma(hq.size());
            std::vector<Q8Blk128> hq8_k3(3 * H);
            HIP_CHECK(hipMemcpy(ho_gqa.data(), do_gqa, hq.size() * 4, hipMemcpyDeviceToHost));
            if (arch.has_hw_fp8) HIP_CHECK(hipMemcpy(ho_wmma.data(), do_wmma, hq.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hq8_k3.data(), dq8_k3, hq8_k3.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));

            double gd = 0, gr = 0, wd = 0, kd = 0, kr_s = 0;
            for (size_t i = 0; i < ref_o.size(); ++i) {
                double df = ho_gqa[i] - ref_o[i]; gd += df * df; gr += ref_o[i] * ref_o[i];
                if (arch.has_hw_fp8) { double dw = ho_wmma[i] - ref_o[i]; wd += dw * dw; }
            }
            for (int b = 0; b < 3; ++b) {
                int t = N_S - 3 + b;
                for (int h = 0; h < H; ++h) {
                    const Q8Blk128 & blk = hq8_k3[b * H + h];
                    for (int sk = 0; sk < 4; ++sk) {
                        float d8 = __low2float(blk.ds[sk]);
                        for (int w = 0; w < 8; ++w) {
                            uint32_t ww = (uint32_t)blk.q[sk * 8 + w];
                            for (int j = 0; j < 4; ++j) {
                                int d = sk * 32 + w * 4 + j;
                                float gv = (float)(int8_t)((ww >> (8 * j)) & 0xFFu) * d8;
                                float rv = ref_o[(t * H + h) * D + d];
                                double df = gv - rv; kd += df * df; kr_s += rv * rv;
                            }
                        }
                    }
                }
            }
            double rel_gqa = sqrt(gd / (gr + 1e-12)), rel_wmma = sqrt(wd / (gr + 1e-12)), rel_k3 = sqrt(kd / (kr_s + 1e-12));
            bool ok_m4 = (rel_gqa < 0.025 && rel_wmma < 0.025 && rel_k3 < 0.025);
            printf("  [M4 FA-128 NEOX+GQA+WMMA+SplitKV-K3] gqa_relL2=%.5f | wmma_relL2=%.5f | splitkv_k3_q8=%.5f  %s\n",
                   rel_gqa, rel_wmma, rel_k3, ok_m4 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_kv)); HIP_CHECK(hipFree(d_pt));
            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
            HIP_CHECK(hipFree(dqr)); HIP_CHECK(hipFree(do_gqa)); HIP_CHECK(hipFree(do_wmma));
            HIP_CHECK(hipFree(dpm)); HIP_CHECK(hipFree(dpl)); HIP_CHECK(hipFree(dpo));
            HIP_CHECK(hipFree(dq8_k3)); HIP_CHECK(hipFree(dpos));
            if (!ok_m4) return false;
        }
        // M5: Hybrid MoE CPU SIMD Parity (AVX-512-VNNI / AVX2 vs Exact Scalar on Q4_K + Q6_K)
        {
            CpuSimdIsa det_isa = CPU_ISA_SCALAR;
            float max_rel = 0.0f;
            bool ok_m5 = verify_moe_cpu_simd_parity(det_isa, max_rel);
            printf("  [M5 MoE CPU SIMD %s vs Scalar Q4_K/Q6_K] max_rel=%.2e  %s\n",
                   cpu_isa_name(det_isa), max_rel, ok_m5 ? "PASS" : "FAIL");
            if (!ok_m5) return false;
        }
        // M6: Dynamic GPU Hot-Expert Cache (2-Hit LFU-LRU Policy + Shuffled d_exp_slot Hybrid GPU+CPU Q8 & WMMA Parity)
        {
            bool ok_pol = MoECpuEngine::verify_cache_policy_invariants();
            const int N_E = 16, N_GPU = 8, N_U = 4, N_T = 16, D_E = 256, D_F = 256;
            const size_t gu_row_b = (D_E / 256) * 144ULL;
            const size_t dn_row_b = (D_F / 256) * 210ULL;
            const size_t gu_exp_b = (size_t)D_F * gu_row_b;
            const size_t dn_exp_b = (size_t)D_E * dn_row_b;
            const size_t gu_exp_u32 = (size_t)(D_F / 32) * (D_E / 256) * RDNA_Q4K_SOA_NW * 32;
            const size_t dn_exp_u32 = (size_t)(D_E / 32) * (D_F / 256) * RDNA_Q6K_SOA_NW * 32;

            // Non-trivial permuted GPU slot map: odd experts live in shuffled GPU slots, even experts live on CPU (-1)!
            std::vector<int16_t> h_slot(N_E, (int16_t)-1);
            const int perm_slots[8] = {5, 2, 7, 0, 4, 1, 6, 3};
            for (int k = 0; k < 8; ++k) h_slot[2 * k + 1] = (int16_t)perm_slots[k];

            std::vector<uint8_t> h_ge(N_E * gu_exp_b), h_ue(N_E * gu_exp_b), h_de(N_E * dn_exp_b);
            std::vector<uint8_t> h_gs(gu_exp_b), h_us(gu_exp_b), h_ds(D_E * (D_F / 256) * 144ULL);
            std::vector<float> wg_f(N_E * D_F * D_E), wu_f(N_E * D_F * D_E), wd_f(N_E * D_E * D_F);
            std::vector<float> wgs_f(D_F * D_E), wus_f(D_F * D_E), wds_f(D_E * D_F);
            for (int e = 0; e < N_E; ++e) {
                for (int r = 0; r < D_F; ++r) {
                    fill_q4k_row(&h_ge[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], D_E);
                    fill_q4k_row(&h_ue[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], D_E);
                    cpu_dequant_q4k(&h_ge[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], &wg_f[((size_t)e * D_F + r) * D_E], D_E);
                    cpu_dequant_q4k(&h_ue[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], &wu_f[((size_t)e * D_F + r) * D_E], D_E);
                }
                for (int r = 0; r < D_E; ++r) {
                    fill_q6k_row(&h_de[(size_t)e * dn_exp_b + (size_t)r * dn_row_b], D_F);
                    cpu_dequant_q6k(&h_de[(size_t)e * dn_exp_b + (size_t)r * dn_row_b], &wd_f[((size_t)e * D_E + r) * D_F], D_F);
                }
            }
            for (int r = 0; r < D_F; ++r) {
                fill_q4k_row(&h_gs[(size_t)r * gu_row_b], D_E);
                fill_q4k_row(&h_us[(size_t)r * gu_row_b], D_E);
                cpu_dequant_q4k(&h_gs[(size_t)r * gu_row_b], &wgs_f[(size_t)r * D_E], D_E);
                cpu_dequant_q4k(&h_us[(size_t)r * gu_row_b], &wus_f[(size_t)r * D_E], D_E);
            }
            for (int r = 0; r < D_E; ++r) {
                fill_q4k_row(&h_ds[(size_t)r * (D_F / 256) * 144ULL], D_F);
                cpu_dequant_q4k(&h_ds[(size_t)r * (D_F / 256) * 144ULL], &wds_f[(size_t)r * D_F], D_F);
            }
            std::vector<float> h_x(N_T * D_E), h_mw(N_T * N_U), ref_out(N_T * D_E, 0.0f);
            std::vector<int32_t> h_idx(N_T * N_U);
            for (int i = 0; i < N_T * D_E; ++i) h_x[i] = ((rand() % 2001) - 1000) * 0.001f;
            for (int t = 0; t < N_T; ++t) {
                // Mix 2 GPU (odd) + 2 CPU (even) experts per token!
                h_idx[t * N_U + 0] = ((2 * t + 0) % N_E);       // even -> CPU
                h_idx[t * N_U + 1] = ((2 * t + 1) % N_E);       // odd  -> GPU (shuffled slot!)
                h_idx[t * N_U + 2] = ((2 * t + 4) % N_E);       // even -> CPU
                h_idx[t * N_U + 3] = ((2 * t + 7) % N_E);       // odd  -> GPU (shuffled slot!)
                for (int k = 0; k < N_U; ++k) h_mw[t * N_U + k] = 0.25f * (1.0f + 0.1f * k);
                // Golden FP32 reference across ALL experts + shared expert
                std::vector<float> mid(D_F);
                for (int r = 0; r < D_F; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (int c = 0; c < D_E; ++c) { ag += wgs_f[(size_t)r * D_E + c] * h_x[(size_t)t * D_E + c]; au += wus_f[(size_t)r * D_E + c] * h_x[(size_t)t * D_E + c]; }
                    mid[r] = (float)((ag / (1.0 + exp(-ag))) * au);
                }
                for (int r = 0; r < D_E; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < D_F; ++c) acc += wds_f[(size_t)r * D_F + c] * mid[c];
                    ref_out[(size_t)t * D_E + r] += (float)acc;
                }
                for (int k = 0; k < N_U; ++k) {
                    int e = h_idx[t * N_U + k];
                    float w = h_mw[t * N_U + k];
                    for (int r = 0; r < D_F; ++r) {
                        double ag = 0.0, au = 0.0;
                        for (int c = 0; c < D_E; ++c) { ag += wg_f[((size_t)e * D_F + r) * D_E + c] * h_x[(size_t)t * D_E + c]; au += wu_f[((size_t)e * D_F + r) * D_E + c] * h_x[(size_t)t * D_E + c]; }
                        mid[r] = (float)((ag / (1.0 + exp(-ag))) * au);
                    }
                    for (int r = 0; r < D_E; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < D_F; ++c) acc += wd_f[((size_t)e * D_E + r) * D_F + c] * mid[c];
                        ref_out[(size_t)t * D_E + r] += w * (float)acc;
                    }
                }
            }

            // Upload ONLY the 8 GPU experts into their permuted slots (simulating post-promotion GPU VRAM!)
            uint32_t * d_ge = nullptr, * d_ue = nullptr, * d_de = nullptr, * d_gs = nullptr, * d_us = nullptr, * d_ds = nullptr;
            uint8_t * d_raw_tmp = nullptr;
            int16_t * d_slot = nullptr;
            HIP_CHECK(hipMalloc(&d_ge, N_GPU * gu_exp_u32 * 4)); HIP_CHECK(hipMalloc(&d_ue, N_GPU * gu_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_de, N_GPU * dn_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_gs, gu_exp_u32 * 4)); HIP_CHECK(hipMalloc(&d_us, gu_exp_u32 * 4));
            HIP_CHECK(hipMalloc(&d_ds, (size_t)(D_E / 32) * (D_F / 256) * RDNA_Q4K_SOA_NW * 32 * 4));
            HIP_CHECK(hipMalloc(&d_raw_tmp, std::max(gu_exp_b, dn_exp_b)));
            HIP_CHECK(hipMalloc(&d_slot, N_E * sizeof(int16_t)));
            HIP_CHECK(hipMemcpy(d_slot, h_slot.data(), N_E * sizeof(int16_t), hipMemcpyHostToDevice));
            for (int e = 0; e < N_E; ++e) {
                int sl = h_slot[e];
                if (sl < 0) continue;
                HIP_CHECK(hipMemcpy(d_raw_tmp, &h_ge[(size_t)e * gu_exp_b], gu_exp_b, hipMemcpyHostToDevice));
                repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ge + (size_t)sl * gu_exp_u32, D_F, D_E / 256);
                HIP_CHECK(hipMemcpy(d_raw_tmp, &h_ue[(size_t)e * gu_exp_b], gu_exp_b, hipMemcpyHostToDevice));
                repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ue + (size_t)sl * gu_exp_u32, D_F, D_E / 256);
                HIP_CHECK(hipMemcpy(d_raw_tmp, &h_de[(size_t)e * dn_exp_b], dn_exp_b, hipMemcpyHostToDevice));
                repack_q6_k_to_soa_kernel<<<dim3(D_E / 32, 1), dim3(32, 4)>>>(d_raw_tmp, d_de + (size_t)sl * dn_exp_u32, D_E, D_F / 256);
            }
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_gs.data(), gu_exp_b, hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_gs, D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_us.data(), gu_exp_b, hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_F / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_us, D_F, D_E / 256);
            HIP_CHECK(hipMemcpy(d_raw_tmp, h_ds.data(), h_ds.size(), hipMemcpyHostToDevice));
            repack_q4_k_to_soa_kernel<<<dim3(D_E / 32, 1), dim3(32, 4)>>>((const uint32_t *)d_raw_tmp, d_ds, D_E, D_F / 256);

            // Compute CPU partial for all CPU-resident experts (h_slot[e] < 0)
            std::vector<float> cpu_part(N_T * D_E, 0.0f);
#if !defined(__HIP_DEVICE_COMPILE__)
            CpuSimdIsa isa_m6 = detect_cpu_simd_isa();
            for (int t = 0; t < N_T; ++t) {
                CpuPackedX px; px.quant_pack_from_f32(&h_x[(size_t)t * D_E], D_E);
                const CpuPackedX * xptr[1] = {&px};
                for (int k = 0; k < N_U; ++k) {
                    int e = h_idx[t * N_U + k];
                    if (h_slot[e] >= 0) continue;
                    float w = h_mw[t * N_U + k];
                    std::vector<float> mid(D_F);
                    for (int r = 0; r < D_F; ++r) {
                        float gv = 0.0f, uv = 0.0f;
                        cpu_dot_row_batch(isa_m6, RDNA_TYPE_Q4_K, &h_ge[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], xptr, 1, &gv);
                        cpu_dot_row_batch(isa_m6, RDNA_TYPE_Q4_K, &h_ue[(size_t)e * gu_exp_b + (size_t)r * gu_row_b], xptr, 1, &uv);
                        mid[r] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                    CpuPackedX pm; pm.quant_pack_from_f32(mid.data(), D_F);
                    const CpuPackedX * mptr[1] = {&pm};
                    for (int r = 0; r < D_E; ++r) {
                        float dv = 0.0f;
                        cpu_dot_row_batch(isa_m6, RDNA_TYPE_Q6_K, &h_de[(size_t)e * dn_exp_b + (size_t)r * dn_row_b], mptr, 1, &dv);
                        cpu_part[(size_t)t * D_E + r] += w * dv;
                    }
                }
            }
#endif

            // Compute GPU partial (Decode Q8 + Prefill Grouped-WMMA) using d_slot!
            float * d_x = nullptr, * d_mw = nullptr, * d_out_q8 = nullptr, * d_part = nullptr;
            int32_t * d_midx = nullptr;
            Q8Blk128 * d_q8x = nullptr, * d_q8m = nullptr;
            HIP_CHECK(hipMalloc(&d_x, N_T * D_E * 4)); HIP_CHECK(hipMalloc(&d_midx, N_T * N_U * 4));
            HIP_CHECK(hipMalloc(&d_mw, N_T * N_U * 4)); HIP_CHECK(hipMalloc(&d_out_q8, N_T * D_E * 4));
            HIP_CHECK(hipMalloc(&d_part, N_T * 4 * D_E * 4));
            HIP_CHECK(hipMalloc(&d_q8x, N_T * (D_E / 128) * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&d_q8m, N_T * (N_U + 1) * (D_F / 128) * sizeof(Q8Blk128)));
            HIP_CHECK(hipMemcpy(d_x, h_x.data(), N_T * D_E * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_midx, h_idx.data(), N_T * N_U * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_mw, h_mw.data(), N_T * N_U * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(d_out_q8, 0, N_T * D_E * 4));

            unrotated_to_q8_kernel<false><<<dim3(D_E / 128, N_T), 128>>>(d_x, nullptr, nullptr, d_q8x, D_E);
            mcpm_moe_gate_up_swiglu_q8_kernel<RDNA_TYPE_Q4_K, RDNA_TYPE_Q4_K, 2><<<dim3(D_F / 32, (N_U + 1) * N_T), dim3(32, 2)>>>(
                d_ge, d_ue, gu_exp_u32, d_gs, d_us, d_midx, d_q8x, d_q8m, N_U, D_F, D_E / 256, N_GPU, d_slot);
            mcpm_moe_down_weighted_kernel<RDNA_TYPE_Q6_K, RDNA_TYPE_Q4_K, 4><<<dim3(D_E / 32, 4, N_T), dim3(32, 2)>>>(
                d_de, dn_exp_u32, d_ds, d_midx, d_mw, d_q8m, d_part, D_E, N_U, D_F / 256, N_GPU, d_slot);
            mcpm_split_reduce_batched_add_kernel<4><<<dim3((D_E + 255) / 256, N_T), 256>>>(d_part, d_out_q8, D_E);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> h_oq8(N_T * D_E);
            HIP_CHECK(hipMemcpy(h_oq8.data(), d_out_q8, N_T * D_E * 4, hipMemcpyDeviceToHost));
            double lqd = 0.0, lqr = 0.0;
            for (int i = 0; i < N_T * D_E; ++i) {
                double got = (double)h_oq8[i] + (double)cpu_part[i];
                double df = got - (double)ref_out[i];
                lqd += df * df; lqr += (double)ref_out[i] * (double)ref_out[i];
            }
            double q8_hyb_rel = sqrt(lqd / (lqr + 1e-12));

            double wmma_hyb_rel = 0.0;
            if (arch.has_hw_fp8) {
                int tot_a = N_T * N_U, max_t = (tot_a / 32) + N_E + 4;
                int32_t * d_cnt = nullptr, * d_off = nullptr, * d_cur = nullptr, * d_tt = nullptr;
                int32_t * d_st = nullptr, * d_t2s = nullptr, * d_te = nullptr, * d_ts = nullptr, * d_tn = nullptr;
                float * d_sw = nullptr, * d_mid = nullptr, * d_sh = nullptr, * d_ow = nullptr, * d_dn_s = nullptr;
                float * d_xsc = nullptr, * d_xsm = nullptr, * d_msc = nullptr, * d_msm = nullptr;
                int8_t * d_xi8 = nullptr, * d_mi8 = nullptr;
                HIP_CHECK(hipMalloc(&d_cnt, N_E * 4)); HIP_CHECK(hipMalloc(&d_off, (N_E + 1) * 4));
                HIP_CHECK(hipMalloc(&d_cur, N_E * 4)); HIP_CHECK(hipMalloc(&d_tt, 4));
                HIP_CHECK(hipMalloc(&d_st, tot_a * 4)); HIP_CHECK(hipMalloc(&d_sw, tot_a * 4)); HIP_CHECK(hipMalloc(&d_t2s, tot_a * 4));
                HIP_CHECK(hipMalloc(&d_te, max_t * 4)); HIP_CHECK(hipMalloc(&d_ts, max_t * 4)); HIP_CHECK(hipMalloc(&d_tn, max_t * 4));
                HIP_CHECK(hipMalloc(&d_mid, tot_a * D_F * 4)); HIP_CHECK(hipMalloc(&d_sh, N_T * D_F * 4));
                HIP_CHECK(hipMalloc(&d_ow, N_T * D_E * 4)); HIP_CHECK(hipMemset(d_ow, 0, N_T * D_E * 4));
                HIP_CHECK(hipMalloc(&d_dn_s, tot_a * D_E * 4));
                HIP_CHECK(hipMalloc(&d_xi8, N_T * D_E)); HIP_CHECK(hipMalloc(&d_xsc, (D_E / 32) * N_T * 4)); HIP_CHECK(hipMalloc(&d_xsm, (D_E / 32) * N_T * 4));
                HIP_CHECK(hipMalloc(&d_mi8, tot_a * D_F)); HIP_CHECK(hipMalloc(&d_msc, (D_F / 32) * tot_a * 4)); HIP_CHECK(hipMalloc(&d_msm, (D_F / 32) * tot_a * 4));
                HIP_CHECK(hipMemset(d_cnt, 0, N_E * 4));
                mcpm_moe_count_experts_kernel<<<(tot_a + 255) / 256, 256>>>(d_midx, d_cnt, tot_a, N_GPU, d_slot);
                mcpm_moe_prefix_and_tiles_kernel<32><<<1, 256>>>(d_cnt, d_off, d_cur, d_te, d_ts, d_tn, d_tt, N_E, max_t);
                mcpm_moe_scatter_tokens_kernel<<<(tot_a + 255) / 256, 256>>>(d_midx, d_mw, d_cur, d_st, d_sw, d_t2s, N_T, N_U, N_GPU, d_slot);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_E / 128, N_T), 128>>>(d_x, nullptr, nullptr, d_xi8, d_xsc, d_xsm, D_E, N_T);
                fused_q4k_wmma_i8_swiglu_kernel<<<dim3(D_F / 64, (N_T + 63) / 64), 128>>>(d_gs, d_us, d_xi8, d_xsc, d_xsm, d_sh, D_F, N_T, D_E);
                fused_moe_q4k_wmma_i8_swiglu_kernel<<<dim3(D_F / 64, max_t), 128>>>(
                    d_ge, d_ue, gu_exp_u32, d_te, d_ts, d_tn, d_tt, d_st, d_xi8, d_xsc, d_xsm, d_mid, D_F, N_T, D_E);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_F / 128, N_T), 128>>>(d_sh, nullptr, nullptr, d_xi8, d_xsc, d_xsm, D_F, N_T);
                fused_kquant_wmma_i8_gemm_kernel<RDNA_TYPE_Q4_K><<<dim3((D_E + 63) / 64, (N_T + 63) / 64), 128>>>(d_ds, d_xi8, d_xsc, d_xsm, d_ow, D_E, N_T, D_F, true);
                batched_unrotated_to_i8_g32_kernel<false><<<dim3(D_F / 128, tot_a), 128>>>(d_mid, nullptr, nullptr, d_mi8, d_msc, d_msm, D_F, tot_a);
                fused_moe_down_wmma_i8_kernel<RDNA_TYPE_Q6_K><<<dim3(D_E / 128, max_t), 128>>>(
                    d_de, dn_exp_u32, d_te, d_ts, d_tn, d_tt, d_sw, d_mi8, d_msc, d_msm, d_dn_s, D_E, tot_a, D_F);
                mcpm_moe_gather_add_kernel<<<dim3(((D_E >> 2) + 255) / 256, N_T), 256>>>(d_dn_s, d_t2s, d_ow, D_E, N_U);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> h_ow(N_T * D_E);
                HIP_CHECK(hipMemcpy(h_ow.data(), d_ow, N_T * D_E * 4, hipMemcpyDeviceToHost));
                double lwd = 0.0;
                for (int i = 0; i < N_T * D_E; ++i) {
                    double df = ((double)h_ow[i] + (double)cpu_part[i]) - (double)ref_out[i];
                    lwd += df * df;
                }
                wmma_hyb_rel = sqrt(lwd / (lqr + 1e-12));
                HIP_CHECK(hipFree(d_cnt)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_cur)); HIP_CHECK(hipFree(d_tt));
                HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_sw)); HIP_CHECK(hipFree(d_t2s));
                HIP_CHECK(hipFree(d_te)); HIP_CHECK(hipFree(d_ts)); HIP_CHECK(hipFree(d_tn));
                HIP_CHECK(hipFree(d_mid)); HIP_CHECK(hipFree(d_sh)); HIP_CHECK(hipFree(d_ow)); HIP_CHECK(hipFree(d_dn_s));
                HIP_CHECK(hipFree(d_xi8)); HIP_CHECK(hipFree(d_xsc)); HIP_CHECK(hipFree(d_xsm));
                HIP_CHECK(hipFree(d_mi8)); HIP_CHECK(hipFree(d_msc)); HIP_CHECK(hipFree(d_msm));
            }
            bool ok_m6 = ok_pol && (q8_hyb_rel < 0.025) && (wmma_hyb_rel < 0.025);
            printf("  [M6 Dynamic MoE Slot Bijection+2Hit-LFU-LRU] policy=%s | q8_hyb=%.5f | wmma_hyb=%.5f  %s\n",
                   ok_pol ? "OK" : "FAIL", q8_hyb_rel, wmma_hyb_rel, ok_m6 ? "PASS" : "FAIL");
            HIP_CHECK(hipFree(d_ge)); HIP_CHECK(hipFree(d_ue)); HIP_CHECK(hipFree(d_de));
            HIP_CHECK(hipFree(d_gs)); HIP_CHECK(hipFree(d_us)); HIP_CHECK(hipFree(d_ds));
            HIP_CHECK(hipFree(d_raw_tmp)); HIP_CHECK(hipFree(d_slot));
            HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_midx)); HIP_CHECK(hipFree(d_mw));
            HIP_CHECK(hipFree(d_out_q8)); HIP_CHECK(hipFree(d_part));
            HIP_CHECK(hipFree(d_q8x)); HIP_CHECK(hipFree(d_q8m));
            if (!ok_m6) return false;
        }
    }

    // ---- Test G1: Auto-dGPU Device Selection Policy (iGPU/dGPU reordering & pure-APU safety) ----
    {
        auto mk_cand = [](int id, const char * gcn, int gen, bool is_apu, int wgps, size_t vram_gb, bool has_bin) {
            RDNADeviceCandidate c;
            c.arch.device_id = id;
            c.arch.gcn_arch = gcn;
            c.arch.gen = gen;
            c.arch.is_apu = is_apu;
            c.arch.wgp_count = wgps;
            c.arch.cu_count = wgps * 2;
            c.arch.warp_size = 32;
            c.arch.total_vram_bytes = vram_gb * 1024ULL * 1024ULL * 1024ULL;
            c.has_binary = has_bin;
            return c;
        };
        bool prom = false;
        // 1. Ryzen 2-CU gfx1036 iGPU (dev 0, no binary) + RX 9070 dGPU (dev 1): both auto and legacy --device 0 promote to dev 1!
        std::vector<RDNADeviceCandidate> c1 = {
            mk_cand(0, "gfx1036", 20, true,  1, 12, false),
            mk_cand(1, "gfx1201", 40, false, 28, 16, true),
        };
        bool ok_g1 = (choose_rdna_device_index(c1, -1, false, &prom) == 1 && !prom);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c1, 0, false, &prom) == 1 && prom);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c1, 0, true,  &prom) == 0 && !prom);  // --strict-device respected
        ok_g1 = ok_g1 && (choose_rdna_device_index(c1, 1, false, &prom) == 1 && !prom);

        // 2. Supported APU (dev 0, gfx1150 WITH binary) + discrete GPU (dev 1): discrete still wins over APU!
        std::vector<RDNADeviceCandidate> c2 = {
            mk_cand(0, "gfx1150", 35, true,  8, 16, true),
            mk_cand(1, "gfx1201", 40, false, 28, 16, true),
        };
        ok_g1 = ok_g1 && (choose_rdna_device_index(c2, -1, false, &prom) == 1);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c2, 0,  false, &prom) == 1 && prom);

        // 3. Pure APU machine (Strix Halo gfx1151 alone): auto and --device 0 both select dev 0 cleanly!
        std::vector<RDNADeviceCandidate> c3 = {
            mk_cand(0, "gfx1151", 35, true, 20, 64, true),
        };
        ok_g1 = ok_g1 && (choose_rdna_device_index(c3, -1, false, &prom) == 0 && !prom);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c3, 0,  false, &prom) == 0 && !prom);

        // 4. Dual discrete GPUs: explicit --device 0 stays on 0, --device 1 stays on 1, auto picks stronger GPU (dev 1)!
        std::vector<RDNADeviceCandidate> c4 = {
            mk_cand(0, "gfx1101", 30, false, 24, 16, true),
            mk_cand(1, "gfx1201", 40, false, 28, 16, true),
        };
        ok_g1 = ok_g1 && (choose_rdna_device_index(c4, 0,  false, &prom) == 0 && !prom);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c4, 1,  false, &prom) == 1 && !prom);
        ok_g1 = ok_g1 && (choose_rdna_device_index(c4, -1, false, &prom) == 1 && !prom);

        // 5. Pinned to unsupported iGPU alone (HIP_VISIBLE_DEVICES=0 -> gfx1036): auto returns -1 (fail-fast)!
        std::vector<RDNADeviceCandidate> c5 = {
            mk_cand(0, "gfx1036", 20, true, 1, 12, false),
        };
        ok_g1 = ok_g1 && (choose_rdna_device_index(c5, -1, false, &prom) == -1);

        printf("\n=== Auto-dGPU Device Selection Policy Unit Test ===\n");
        printf("  [G1 Auto-dGPU vs iGPU/APU/Dual-dGPU/Strict/NoBin] policy=%s  %s\n",
               ok_g1 ? "OK" : "FAIL", ok_g1 ? "PASS" : "FAIL");
        if (!ok_g1) return false;
    }

    // ---- Test H1: Attention Optimizations (Fused Reduce+FWHT512/1024->Q8, 32-thr Q8 KVStore, 9B GQA=4 INT8 WMMA) + PASTA AttnFocusTable ----
    {
        printf("\n=== Attention Opts (Fused Reduce+FWHT, 9B GQA=4 INT8 WMMA) + PASTA AttnFocusTable Unit Test ===\n");
        const int nh = 8, nkv = 2, gqa = 4, D = 256;
        const int q_dim = nh * 2 * D, kv_dim = nkv * D, out_dim = nh * D;
        const int N_SEQ = 96;
        const int n_pages = (N_SEQ + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        const size_t pg_bytes = (size_t)2 * nkv * KV_PAGE_SIZE * sizeof(KVQ8HeadTok);
        const float freq_b = 10000000.0f, eps_t = 1e-6f;
        srand(20261213);
        auto rff = []() { return ((float)(rand() % 2001) / 1000.0f - 1.0f) * 0.35f; };

        std::vector<float> h_qn(D), h_kn(D), h_signs(out_dim);
        for (int i = 0; i < D; ++i) { h_qn[i] = 0.9f + 0.2f * fabsf(rff()); h_kn[i] = 0.9f + 0.2f * fabsf(rff()); }
        for (int i = 0; i < out_dim; ++i) h_signs[i] = (rand() & 1) ? 1.0f : -1.0f;

        std::vector<float> h_q((size_t)N_SEQ * q_dim), h_k((size_t)N_SEQ * kv_dim), h_v((size_t)N_SEQ * kv_dim);
        for (int t = 0; t < N_SEQ; ++t) {
            for (int h = 0; h < nh; ++h) {
                for (int d = 0; d < D; ++d) {
                    h_q[((size_t)t * nh + h) * 512 + d]       = rff();
                    h_q[((size_t)t * nh + h) * 512 + D + d]   = 1.5f; // positive gate so sigmoid(~0.82) preserves sign
                }
            }
            for (int h = 0; h < nkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    h_k[((size_t)t * nkv + h) * D + d] = rff();
                    // Span [4, 20) carries +0.5 mean V; later tokens [20, 96) carry -0.5 mean V -> clean focus signal!
                    float v_bias = (t >= 4 && t < 20) ? 0.5f : -0.5f;
                    h_v[((size_t)t * nkv + h) * D + d] = v_bias + 0.1f * rff();
                }
            }
        }

        float *d_qn, *d_kn, *d_signs, *d_q, *d_k, *d_v, *d_qrot_a, *d_qrot_b;
        float *d_out_pp0, *d_out_pp_dis, *d_out_pp_inact, *d_out_pp_foc, *d_out_gqa_foc, *d_out_dec0, *d_out_dec_foc;
        float *d_pm, *d_pl, *d_po;
        Q8Blk128 *d_q8_ref, *d_q8_f1, *d_q8_f3;
        int32_t *d_pos;
        uint8_t *d_pg_a, *d_pg_b;
        uint8_t **d_pt_a, **d_pt_b;
        AttnFocusTable *d_foc;

        HIP_CHECK(hipMalloc(&d_qn, D * 4)); HIP_CHECK(hipMalloc(&d_kn, D * 4)); HIP_CHECK(hipMalloc(&d_signs, out_dim * 4));
        HIP_CHECK(hipMalloc(&d_q, (size_t)N_SEQ * q_dim * 4));
        HIP_CHECK(hipMalloc(&d_k, (size_t)N_SEQ * kv_dim * 4));
        HIP_CHECK(hipMalloc(&d_v, (size_t)N_SEQ * kv_dim * 4));
        HIP_CHECK(hipMalloc(&d_qrot_a, (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_qrot_b, (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_pp0,      (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_pp_dis,   (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_pp_inact, (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_pp_foc,   (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_gqa_foc,  (size_t)N_SEQ * out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_dec0,     3 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_out_dec_foc,  3 * (size_t)out_dim * 4));
        HIP_CHECK(hipMalloc(&d_pm, 3 * (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_pl, 3 * (size_t)nh * FA_SPLIT_KV * 4));
        HIP_CHECK(hipMalloc(&d_po, 3 * (size_t)nh * FA_SPLIT_KV * D * 4));
        HIP_CHECK(hipMalloc(&d_q8_ref, 3 * (size_t)(out_dim / 128) * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_q8_f1,  3 * (size_t)(out_dim / 128) * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_q8_f3,  3 * (size_t)(out_dim / 128) * sizeof(Q8Blk128)));
        HIP_CHECK(hipMalloc(&d_pos, 4 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_pg_a, (size_t)n_pages * pg_bytes));
        HIP_CHECK(hipMalloc(&d_pg_b, (size_t)n_pages * pg_bytes));
        HIP_CHECK(hipMemset(d_pg_a, 0, (size_t)n_pages * pg_bytes));
        HIP_CHECK(hipMemset(d_pg_b, 0, (size_t)n_pages * pg_bytes));
        std::vector<uint8_t *> h_pta(n_pages), h_ptb(n_pages);
        for (int p = 0; p < n_pages; ++p) { h_pta[p] = d_pg_a + (size_t)p * pg_bytes; h_ptb[p] = d_pg_b + (size_t)p * pg_bytes; }
        HIP_CHECK(hipMalloc(&d_pt_a, (size_t)n_pages * sizeof(uint8_t *)));
        HIP_CHECK(hipMalloc(&d_pt_b, (size_t)n_pages * sizeof(uint8_t *)));
        HIP_CHECK(hipMemcpy(d_pt_a, h_pta.data(), (size_t)n_pages * sizeof(uint8_t *), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pt_b, h_ptb.data(), (size_t)n_pages * sizeof(uint8_t *), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_foc, sizeof(AttnFocusTable)));

        HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), D * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), D * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_signs, h_signs.data(), out_dim * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice));

        // 1. 0-ULP parity: fa_qknorm_rope_kvstore_batch_kernel<0> vs batched_fa_qknorm_rope_kvstore_kernel<0>
        batched_fa_qknorm_rope_kvstore_kernel<0><<<dim3(nh + nkv, N_SEQ), 32>>>(
            d_q, d_k, d_v, d_qn, d_kn, 0, d_qrot_a, d_pt_a, nh, nkv, freq_b, eps_t);
        int32_t zero_i = 0;
        HIP_CHECK(hipMemcpy(d_pos, &zero_i, 4, hipMemcpyHostToDevice));
        fa_qknorm_rope_kvstore_batch_kernel<0><<<dim3(nh + nkv, N_SEQ), 32>>>(
            d_q, d_k, d_v, d_qn, d_kn, d_pos, d_qrot_b, d_pt_b, nh, nkv, freq_b, eps_t);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> h_pga((size_t)n_pages * pg_bytes), h_pgb((size_t)n_pages * pg_bytes);
        std::vector<float> h_qra((size_t)N_SEQ * out_dim), h_qrb((size_t)N_SEQ * out_dim);
        HIP_CHECK(hipMemcpy(h_pga.data(), d_pg_a, h_pga.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_pgb.data(), d_pg_b, h_pgb.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_qra.data(), d_qrot_a, h_qra.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_qrb.data(), d_qrot_b, h_qrb.size() * 4, hipMemcpyDeviceToHost));
        size_t kvstore_diffs = (memcmp(h_pga.data(), h_pgb.data(), h_pga.size()) != 0) +
                               (memcmp(h_qra.data(), h_qrb.data(), h_qra.size() * 4) != 0);
        printf("  [H1a 32-thr Q8 KVStore Batch vs Prefill] diffs=%zu  %s\n", kvstore_diffs, kvstore_diffs == 0 ? "PASS" : "FAIL");
        if (kvstore_diffs != 0) return false;

        // 2. Fused 4-Warp Reduce + FWHT-512/1024 -> Q8Blk128 parity & 0-ULP K1==K3 (both n_sp==1 & n_sp>1)
        auto dequant_q8 = [](const std::vector<Q8Blk128> & q8, std::vector<float> & out_f) {
            out_f.resize(q8.size() * 128);
            for (size_t b = 0; b < q8.size(); ++b) {
                for (int sb = 0; sb < 4; ++sb) {
                    __half d_h = __low2half(q8[b].ds[sb]);
                    float d = __half2float(d_h);
                    for (int w = 0; w < 8; ++w) {
                        int32_t qw = q8[b].q[sb * 8 + w];
                        for (int k = 0; k < 4; ++k) {
                            int8_t v = (int8_t)((qw >> (8 * k)) & 0xFF);
                            out_f[b * 128 + sb * 32 + w * 4 + k] = (float)v * d;
                        }
                    }
                }
            }
        };
        const int test_p0[2] = { 7, 92 };
        int q8_per_tok = out_dim / 128;
        for (int ti = 0; ti < 2; ++ti) {
            int p0 = test_p0[ti];
            int32_t pv3[3] = { p0, p0 + 1, p0 + 2 };
            HIP_CHECK(hipMemcpy(d_pos, pv3, 12, hipMemcpyHostToDevice));
            fa_decode_splitkv_q8_multi_kernel<3, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 3)>>>(
                d_qrot_a + (size_t)p0 * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos, d_pm, d_pl, d_po, nh, nkv);
            // Reference: separate reduce + fwht512
            fa_splitkv_reduce_multi_kernel<false, 3><<<dim3(nh, 3), 32>>>(
                d_pm, d_pl, d_po, d_q + (size_t)p0 * q_dim, d_pos, d_out_dec0, nh);
            rmsnorm_fwht512_q8_batched_kernel<true><<<dim3(out_dim / 512, 3), 128>>>(
                d_out_dec0, nullptr, d_signs, nullptr, d_q8_ref, out_dim);
            // Fused K=3 FWHT-512
            fa_splitkv_reduce_fwht512_q8_multi_kernel<false, 3><<<dim3(nh / 2, 3), dim3(32, 4)>>>(
                d_pm, d_pl, d_po, d_q + (size_t)p0 * q_dim, d_signs, d_pos, d_q8_f3, nh);
            // Fused K=1 x 3 sequential (must be 0-ULP bit-identical to K=3!)
            for (int b = 0; b < 3; ++b) {
                fa_decode_splitkv_q8_multi_kernel<1, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 1)>>>(
                    d_qrot_a + (size_t)(p0 + b) * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos + b, d_pm, d_pl, d_po, nh, nkv);
                fa_splitkv_reduce_fwht512_q8_multi_kernel<false, 1><<<dim3(nh / 2, 1), dim3(32, 4)>>>(
                    d_pm, d_pl, d_po, d_q + (size_t)(p0 + b) * q_dim, d_signs, d_pos + b, d_q8_f1 + (size_t)b * q8_per_tok, nh);
            }
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<Q8Blk128> h_qr(3 * q8_per_tok), h_q1(3 * q8_per_tok), h_q3(3 * q8_per_tok);
            HIP_CHECK(hipMemcpy(h_qr.data(), d_q8_ref, h_qr.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_q1.data(), d_q8_f1,  h_q1.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_q3.data(), d_q8_f3,  h_q3.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            size_t k13_bdiff = (memcmp(h_q1.data(), h_q3.data(), h_q1.size() * sizeof(Q8Blk128)) != 0) ? 1 : 0;
            std::vector<float> fr, f3;
            dequant_q8(h_qr, fr); dequant_q8(h_q3, f3);
            double nd = 0, nr = 0;
            for (size_t i = 0; i < fr.size(); ++i) { double d = (double)f3[i] - (double)fr[i]; nd += d * d; nr += (double)fr[i] * (double)fr[i]; }
            double rel512 = sqrt(nd / (nr + 1e-12));

            // Also test FWHT-1024 fused path (K=3 vs separate + K1==K3)
            fa_decode_splitkv_q8_multi_kernel<3, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 3)>>>(
                d_qrot_a + (size_t)p0 * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos, d_pm, d_pl, d_po, nh, nkv);
            rmsnorm_fwht1024_q8_batched_kernel<true><<<dim3(out_dim / 1024, 3), 128>>>(
                d_out_dec0, nullptr, d_signs, nullptr, d_q8_ref, out_dim);
            fa_splitkv_reduce_fwht1024_q8_multi_kernel<false, 3><<<dim3(nh / 4, 3), dim3(32, 4)>>>(
                d_pm, d_pl, d_po, d_q + (size_t)p0 * q_dim, d_signs, d_pos, d_q8_f3, nh);
            for (int b = 0; b < 3; ++b) {
                fa_decode_splitkv_q8_multi_kernel<1, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 1)>>>(
                    d_qrot_a + (size_t)(p0 + b) * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos + b, d_pm, d_pl, d_po, nh, nkv);
                fa_splitkv_reduce_fwht1024_q8_multi_kernel<false, 1><<<dim3(nh / 4, 1), dim3(32, 4)>>>(
                    d_pm, d_pl, d_po, d_q + (size_t)(p0 + b) * q_dim, d_signs, d_pos + b, d_q8_f1 + (size_t)b * q8_per_tok, nh);
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(h_qr.data(), d_q8_ref, h_qr.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_q1.data(), d_q8_f1,  h_q1.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_q3.data(), d_q8_f3,  h_q3.size() * sizeof(Q8Blk128), hipMemcpyDeviceToHost));
            size_t k13_1024 = (memcmp(h_q1.data(), h_q3.data(), h_q1.size() * sizeof(Q8Blk128)) != 0) ? 1 : 0;
            dequant_q8(h_qr, fr); dequant_q8(h_q3, f3);
            nd = 0; nr = 0;
            for (size_t i = 0; i < fr.size(); ++i) { double d = (double)f3[i] - (double)fr[i]; nd += d * d; nr += (double)fr[i] * (double)fr[i]; }
            double rel1024 = sqrt(nd / (nr + 1e-12));
            bool ok_rf = (k13_bdiff == 0 && k13_1024 == 0 && rel512 < 1e-3 && rel1024 < 1e-3);
            printf("  [H1b Fused Reduce+FWHT512/1024 pos0=%2d] rel512=%.2e (K1==K3:%zu) | rel1024=%.2e (K1==K3:%zu)  %s\n",
                   p0, rel512, k13_bdiff, rel1024, k13_1024, ok_rf ? "PASS" : "FAIL");
            if (!ok_rf) return false;
        }

        // 3. PASTA AttnFocusTable GPU Invariants (9B GQA=4 INT8 WMMA Prefill + GQA Prefill + Decode K1/K3)
        AttnFocusTable tbl_dis{};
        AttnFocusTable tbl_act{};
        constexpr float LOG2E = 1.4426950408889634f;
        tbl_act.n_spans = 1;
        tbl_act.layer_mask_lo = 0b11111100u; // active on fa_idx 2..7, inactive on fa_idx 0,1
        tbl_act.layer_mask_hi = 0u;
        tbl_act.len_comp_gamma_ln = 0.25f;
        tbl_act.ref_len = 32.0f;
        tbl_act.max_boost_log2 = 3.0f * LOG2E;
        tbl_act.spans[0] = { 4, 20, 2.0f * LOG2E, 20 };

        auto run_pp = [&](float * dst, const AttnFocusTable * fp, int lidx) {
            if (arch.has_hw_fp8) {
                batched_fa_causal_prefill_wmma_rdna4_kernel<0, 4, 2><<<dim3(nh / 4, (N_SEQ + 31) / 32), 256>>>(
                    d_qrot_a, d_q, d_pt_a, 0, dst, nh, nkv, N_SEQ, fp, lidx);
            } else {
                batched_fa_causal_prefill_gqa_kernel<0, 4><<<dim3(nh / 4, N_SEQ), 32>>>(
                    d_qrot_a, d_q, d_pt_a, 0, dst, nh, nkv, fp, lidx);
            }
        };
        run_pp(d_out_pp0, nullptr, 2);
        HIP_CHECK(hipMemcpy(d_foc, &tbl_dis, sizeof(AttnFocusTable), hipMemcpyHostToDevice));
        run_pp(d_out_pp_dis, d_foc, 2);
        HIP_CHECK(hipMemcpy(d_foc, &tbl_act, sizeof(AttnFocusTable), hipMemcpyHostToDevice));
        run_pp(d_out_pp_inact, d_foc, 0); // fa_idx=0 is masked OFF!
        run_pp(d_out_pp_foc,   d_foc, 2); // fa_idx=2 is ACTIVE!
        batched_fa_causal_prefill_gqa_kernel<0, 4><<<dim3(nh / 4, N_SEQ), 32>>>(
            d_qrot_a, d_q, d_pt_a, 0, d_out_gqa_foc, nh, nkv, d_foc, 2);

        // Decode at pos0 = 93 (K=3 -> positions 93, 94, 95): baseline vs active focus!
        int32_t dec_p[3] = { 93, 94, 95 };
        HIP_CHECK(hipMemcpy(d_pos, dec_p, 12, hipMemcpyHostToDevice));
        fa_decode_splitkv_q8_multi_kernel<3, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 3)>>>(
            d_qrot_a + 93ULL * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos, d_pm, d_pl, d_po, nh, nkv, nullptr, 2);
        fa_splitkv_reduce_multi_kernel<false, 3><<<dim3(nh, 3), 32>>>(
            d_pm, d_pl, d_po, d_q + 93ULL * q_dim, d_pos, d_out_dec0, nh);
        fa_decode_splitkv_q8_multi_kernel<3, gqa><<<dim3(nh / gqa, FA_SPLIT_KV), dim3(32, 3)>>>(
            d_qrot_a + 93ULL * out_dim, (KVQ8HeadTok * const *)d_pt_a, d_pos, d_pm, d_pl, d_po, nh, nkv, d_foc, 2);
        fa_splitkv_reduce_multi_kernel<false, 3><<<dim3(nh, 3), 32>>>(
            d_pm, d_pl, d_po, d_q + 93ULL * q_dim, d_pos, d_out_dec_foc, nh);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> h_pp0((size_t)N_SEQ * out_dim), h_pp_dis((size_t)N_SEQ * out_dim),
                           h_pp_inact((size_t)N_SEQ * out_dim), h_pp_foc((size_t)N_SEQ * out_dim),
                           h_gqa_foc((size_t)N_SEQ * out_dim), h_d0(3 * out_dim), h_df(3 * out_dim);
        HIP_CHECK(hipMemcpy(h_pp0.data(),      d_out_pp0,      h_pp0.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_pp_dis.data(),   d_out_pp_dis,   h_pp_dis.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_pp_inact.data(), d_out_pp_inact, h_pp_inact.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_pp_foc.data(),   d_out_pp_foc,   h_pp_foc.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_gqa_foc.data(),  d_out_gqa_foc,  h_gqa_foc.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_d0.data(),       d_out_dec0,     h_d0.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_df.data(),       d_out_dec_foc,  h_df.size() * 4, hipMemcpyDeviceToHost));

        size_t dis_diff   = (memcmp(h_pp0.data(), h_pp_dis.data(),   h_pp0.size() * 4) != 0) ? 1 : 0;
        size_t inact_diff = (memcmp(h_pp0.data(), h_pp_inact.data(), h_pp0.size() * 4) != 0) ? 1 : 0;
        // System Prompt prefix [0..19] (q_pos < span.end=20) MUST be 0-ULP bit-identical!
        size_t sys_prefix_diff = (memcmp(h_pp0.data(), h_pp_foc.data(), 20ULL * out_dim * 4) != 0) ? 1 : 0;
        // Post-system tokens [93..95] must shift strongly positive toward +0.5 span V!
        double m0 = 0, mf = 0;
        for (size_t i = 0; i < h_d0.size(); ++i) { m0 += h_d0[i]; mf += h_df[i]; }
        m0 /= (double)h_d0.size(); mf /= (double)h_df.size();
        // Prefill WMMA (with active focus+gamma) vs Decode K=3 (with active focus+gamma) at [93..95]!
        double nd_f = 0, nr_f = 0, nd_gqa = 0;
        for (size_t i = 0; i < h_df.size(); ++i) {
            double pf = h_pp_foc[93ULL * out_dim + i];
            double pg = h_gqa_foc[93ULL * out_dim + i];
            double dfv = h_df[i];
            nd_f += (pf - dfv) * (pf - dfv);
            nd_gqa += (pg - dfv) * (pg - dfv);
            nr_f += dfv * dfv;
        }
        double rel_pp_dec_foc = sqrt(nd_f / (nr_f + 1e-12));
        double rel_gqa_dec_foc = sqrt(nd_gqa / (nr_f + 1e-12));
        bool ok_h1c = (dis_diff == 0 && inact_diff == 0 && sys_prefix_diff == 0 &&
                       (mf - m0) > 0.15 && rel_pp_dec_foc < 0.005 && rel_gqa_dec_foc < 1e-4);
        printf("  [H1c PASTA Focus+9B-GQA4] dis=%zu inact=%zu sys_invar=%zu | shift=%+.3f (%.3f->%.3f) | pp_vs_dec=%.5f gqa_vs_dec=%.2e  %s\n",
               dis_diff, inact_diff, sys_prefix_diff, mf - m0, m0, mf, rel_pp_dec_foc, rel_gqa_dec_foc, ok_h1c ? "PASS" : "FAIL");
        if (!ok_h1c) return false;

        HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn)); HIP_CHECK(hipFree(d_signs));
        HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_v));
        HIP_CHECK(hipFree(d_qrot_a)); HIP_CHECK(hipFree(d_qrot_b));
        HIP_CHECK(hipFree(d_out_pp0)); HIP_CHECK(hipFree(d_out_pp_dis)); HIP_CHECK(hipFree(d_out_pp_inact));
        HIP_CHECK(hipFree(d_out_pp_foc)); HIP_CHECK(hipFree(d_out_gqa_foc));
        HIP_CHECK(hipFree(d_out_dec0)); HIP_CHECK(hipFree(d_out_dec_foc));
        HIP_CHECK(hipFree(d_pm)); HIP_CHECK(hipFree(d_pl)); HIP_CHECK(hipFree(d_po));
        HIP_CHECK(hipFree(d_q8_ref)); HIP_CHECK(hipFree(d_q8_f1)); HIP_CHECK(hipFree(d_q8_f3));
        HIP_CHECK(hipFree(d_pos)); HIP_CHECK(hipFree(d_pg_a)); HIP_CHECK(hipFree(d_pg_b));
        HIP_CHECK(hipFree(d_pt_a)); HIP_CHECK(hipFree(d_pt_b)); HIP_CHECK(hipFree(d_foc));
    }

    // ---- Test I1 (v2.20.0 Opt #1 + P1-1 + Slice B P2): RDNA 4 WMMA FlashDecoding vs reference dp4a ----
    // Tests K=1, K=2, K=3 across ALL token offsets (0..K-1), ALL 3 KV modes (q8_0, rdna2, rdna2_k4),
    // GQA=2/4/6, edge positions pos0={0,14,15,16,192,1023,1024}, PASTA min_q_pos boundary invariance,
    // per-element isfinite(), 0-ULP K1==K2==K3 on ALL tokens, AND changing-position HIP-Graph replay!
    if (arch.has_hw_fp8) {
        std::mt19937 rng_i1(20261225u);
        std::normal_distribution<float> nd_i1(0.0f, 0.35f);
        const int gqa_cases[3] = {2, 4, 6};
        const int pos_cases[7] = {0, 14, 15, 16, 192, 1023, 1024};
        const int L_MAX = 1027; // covers pos0=1024 with K=3 -> tokens 1024,1025,1026 (crosses FA_SPLIT_KV=64!)
        const int n_pages = (L_MAX + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

        hipStream_t s_g = nullptr;
        HIP_CHECK(hipStreamCreate(&s_g));

        for (int gc = 0; gc < 3; ++gc) {
            const int nkv = 2, gqa = gqa_cases[gc], nh = nkv * gqa, D = 256;
            const size_t q_row = (size_t)nh * 2 * D;
            const size_t qr_row = (size_t)nh * D;

            std::vector<float> h_q((size_t)L_MAX * q_row), h_k((size_t)L_MAX * nkv * D), h_v((size_t)L_MAX * nkv * D);
            std::vector<float> h_qn(D, 1.0f), h_kn(D, 1.0f);
            for (float & x : h_q) x = nd_i1(rng_i1);
            for (float & x : h_k) x = nd_i1(rng_i1);
            for (float & x : h_v) x = nd_i1(rng_i1);

            float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_qn = nullptr, * d_kn = nullptr;
            float * d_qr_all = nullptr, * d_q3 = nullptr, * d_qr3 = nullptr;
            float * d_out_ref = nullptr, * d_out_wm3 = nullptr, * d_out_wm2 = nullptr, * d_out_wm1 = nullptr, * d_out_gr = nullptr;
            float * d_pm = nullptr, * d_pl = nullptr, * d_po = nullptr;
            int32_t * d_pos3 = nullptr;
            AttnFocusTable * d_foc = nullptr;
            HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4));
            HIP_CHECK(hipMalloc(&d_k, h_k.size() * 4));
            HIP_CHECK(hipMalloc(&d_v, h_v.size() * 4));
            HIP_CHECK(hipMalloc(&d_qn, D * 4));
            HIP_CHECK(hipMalloc(&d_kn, D * 4));
            HIP_CHECK(hipMalloc(&d_qr_all, (size_t)L_MAX * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_q3,  3 * q_row * 4));
            HIP_CHECK(hipMalloc(&d_qr3, 3 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_out_ref, 3 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_out_wm3, 3 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_out_wm2, 2 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_out_wm1, 3 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_out_gr,  3 * qr_row * 4));
            HIP_CHECK(hipMalloc(&d_pm, (size_t)3 * nh * FA_SPLIT_KV * 4));
            HIP_CHECK(hipMalloc(&d_pl, (size_t)3 * nh * FA_SPLIT_KV * 4));
            HIP_CHECK(hipMalloc(&d_po, (size_t)3 * nh * FA_SPLIT_KV * D * 4));
            HIP_CHECK(hipMalloc(&d_pos3, 12));
            HIP_CHECK(hipMalloc(&d_foc, sizeof(AttnFocusTable)));
            HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), D * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), D * 4, hipMemcpyHostToDevice));

            // P1-1 min_q_pos invariance: span [4, 192) with min_q_pos = 194 -> pos=192,193 unboosted; pos=194 boosted!
            AttnFocusTable foc_tbl{};
            foc_tbl.n_spans = 1;
            foc_tbl.layer_mask_lo = 1u;
            foc_tbl.len_comp_gamma_ln = 0.15f;
            foc_tbl.ref_len = 128.0f;
            foc_tbl.max_boost_log2 = 2.5f * 1.44269504f;
            foc_tbl.spans[0] = { 4, 192, 1.2f * 1.44269504f, 194 };
            HIP_CHECK(hipMemcpy(d_foc, &foc_tbl, sizeof(AttnFocusTable), hipMemcpyHostToDevice));

            const char * kv_names[3] = { "q8_0", "rdna2", "rdna2_k4" };
            for (int kvk = 0; kvk < 3; ++kvk) {
                size_t pg_b = (kvk == 0) ? ((size_t)nkv * KV_PAGE_SIZE * 2 * sizeof(KVQ8HeadTok))
                            : (kvk == 2) ? ((size_t)nkv * KV_PAGE_SIZE * (sizeof(KVRDNA4HeadTok) + sizeof(KVRDNA2HeadTok)))
                                         : ((size_t)nkv * KV_PAGE_SIZE * 2 * sizeof(KVRDNA2HeadTok));
                uint8_t * d_slab = nullptr;
                HIP_CHECK(hipMalloc(&d_slab, (size_t)n_pages * pg_b));
                std::vector<uint8_t *> h_pt((size_t)n_pages);
                for (int p = 0; p < n_pages; ++p) h_pt[(size_t)p] = d_slab + (size_t)p * pg_b;
                uint8_t ** d_pt = nullptr;
                HIP_CHECK(hipMalloc(&d_pt, (size_t)n_pages * sizeof(uint8_t *)));
                HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), (size_t)n_pages * sizeof(uint8_t *), hipMemcpyHostToDevice));

                // Fill ALL L_MAX KV slots & pre-rotated Q in a single batched launch!
                if      (kvk == 0) batched_fa_qknorm_rope_kvstore_kernel<0><<<dim3(nh + nkv, L_MAX), 32>>>(d_q, d_k, d_v, d_qn, d_kn, 0, d_qr_all, d_pt, nh, nkv, 1000000.0f, 1e-6f);
                else if (kvk == 2) batched_fa_qknorm_rope_kvstore_kernel<2><<<dim3(nh + nkv, L_MAX), 32>>>(d_q, d_k, d_v, d_qn, d_kn, 0, d_qr_all, d_pt, nh, nkv, 1000000.0f, 1e-6f);
                else               batched_fa_qknorm_rope_kvstore_kernel<1><<<dim3(nh + nkv, L_MAX), 32>>>(d_q, d_k, d_v, d_qn, d_kn, 0, d_qr_all, d_pt, nh, nkv, 1000000.0f, 1e-6f);

                auto run_ref_k3 = [&](const float * qr_p, const float * q_p, const AttnFocusTable * fptr) {
                    if (kvk == 0) {
                        if      (gqa == 2) fa_decode_splitkv_q8_multi_kernel<3, 2><<<dim3(nh / 2, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, (KVQ8HeadTok * const *)d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else if (gqa == 4) fa_decode_splitkv_q8_multi_kernel<3, 4><<<dim3(nh / 4, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, (KVQ8HeadTok * const *)d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else               fa_decode_splitkv_q8_multi_kernel<3, 6><<<dim3(nh / 6, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, (KVQ8HeadTok * const *)d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        fa_splitkv_reduce_multi_kernel<false, 3><<<dim3(nh, 3), 32>>>(d_pm, d_pl, d_po, q_p, d_pos3, d_out_ref, nh);
                    } else if (kvk == 2) {
                        if      (gqa == 2) fa_decode_splitkv_rdna_multi_kernel<true, 3, 2><<<dim3(nh / 2, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else if (gqa == 4) fa_decode_splitkv_rdna_multi_kernel<true, 3, 4><<<dim3(nh / 4, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else               fa_decode_splitkv_rdna_multi_kernel<true, 3, 6><<<dim3(nh / 6, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        fa_splitkv_reduce_multi_kernel<true, 3><<<dim3(nh, 3), 32>>>(d_pm, d_pl, d_po, q_p, d_pos3, d_out_ref, nh);
                    } else {
                        if      (gqa == 2) fa_decode_splitkv_rdna_multi_kernel<false, 3, 2><<<dim3(nh / 2, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else if (gqa == 4) fa_decode_splitkv_rdna_multi_kernel<false, 3, 4><<<dim3(nh / 4, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        else               fa_decode_splitkv_rdna_multi_kernel<false, 3, 6><<<dim3(nh / 6, FA_SPLIT_KV), dim3(32, 3)>>>(qr_p, d_pt, d_pos3, d_pm, d_pl, d_po, nh, nkv, fptr, 0);
                        fa_splitkv_reduce_multi_kernel<true, 3><<<dim3(nh, 3), 32>>>(d_pm, d_pl, d_po, q_p, d_pos3, d_out_ref, nh);
                    }
                };
                auto run_wmma = [&]<int K>(const float * qr_p, const float * q_p, const int32_t * p_ptr, float * dst, const AttnFocusTable * fptr, hipStream_t strm) {
                    if (kvk == 0) {
                        dispatch_fa_splitkv_stage1<K, 0>(qr_p, d_pt, p_ptr, d_pm, d_pl, d_po, nh, nkv, fptr, 0, arch, strm);
                        fa_splitkv_reduce_multi_kernel<false, K><<<dim3(nh, K), 32, 0, strm>>>(d_pm, d_pl, d_po, q_p, p_ptr, dst, nh);
                    } else if (kvk == 2) {
                        dispatch_fa_splitkv_stage1<K, 2>(qr_p, d_pt, p_ptr, d_pm, d_pl, d_po, nh, nkv, fptr, 0, arch, strm);
                        fa_splitkv_reduce_multi_kernel<true, K><<<dim3(nh, K), 32, 0, strm>>>(d_pm, d_pl, d_po, q_p, p_ptr, dst, nh);
                    } else {
                        dispatch_fa_splitkv_stage1<K, 1>(qr_p, d_pt, p_ptr, d_pm, d_pl, d_po, nh, nkv, fptr, 0, arch, strm);
                        fa_splitkv_reduce_multi_kernel<true, K><<<dim3(nh, K), 32, 0, strm>>>(d_pm, d_pl, d_po, q_p, p_ptr, dst, nh);
                    }
                };

                for (int pi = 0; pi < 7; ++pi) {
                    int pos0 = pos_cases[pi];
                    int32_t h_p3[3] = { pos0, pos0 + 1, pos0 + 2 };
                    HIP_CHECK(hipMemcpy(d_pos3, h_p3, 12, hipMemcpyHostToDevice));
                    const float * qr_p = d_qr_all + (size_t)pos0 * qr_row;
                    const float * q_p  = d_q      + (size_t)pos0 * q_row;

                    int foc_max = (pos0 == 192 || pos0 == 1024) ? 1 : 0;
                    for (int with_foc = 0; with_foc <= foc_max; ++with_foc) {
                        const AttnFocusTable * fptr = with_foc ? d_foc : nullptr;
                        run_ref_k3(qr_p, q_p, fptr);
                        run_wmma.template operator()<3>(qr_p, q_p, d_pos3, d_out_wm3, fptr, nullptr);
                        run_wmma.template operator()<2>(qr_p, q_p, d_pos3, d_out_wm2, fptr, nullptr);
                        // Run K=1 at ALL 3 token offsets (pos0, pos0+1, pos0+2) and compare each against K=3!
                        for (int tk = 0; tk < 3; ++tk) {
                            run_wmma.template operator()<1>(qr_p + (size_t)tk * qr_row, q_p + (size_t)tk * q_row,
                                                            d_pos3 + tk, d_out_wm1 + (size_t)tk * qr_row, fptr, nullptr);
                        }
                        HIP_CHECK(hipDeviceSynchronize());

                        std::vector<float> hr(3 * qr_row), hw3(3 * qr_row), hw2(2 * qr_row), hw1(3 * qr_row);
                        HIP_CHECK(hipMemcpy(hr.data(),  d_out_ref, hr.size() * 4,  hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(hw3.data(), d_out_wm3, hw3.size() * 4, hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(hw2.data(), d_out_wm2, hw2.size() * 4, hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(hw1.data(), d_out_wm1, hw1.size() * 4, hipMemcpyDeviceToHost));

                        double max_abs = 0.0;
                        int non_fin = 0, k1_k3_bits = 0, k2_k3_bits = 0;
                        for (size_t i = 0; i < hr.size(); ++i) {
                            if (!std::isfinite(hr[i]) || !std::isfinite(hw3[i]) || !std::isfinite(hw1[i])) non_fin++;
                            max_abs = std::max(max_abs, (double)std::fabs(hr[i] - hw3[i]));
                            uint32_t a, b; memcpy(&a, &hw1[i], 4); memcpy(&b, &hw3[i], 4);
                            if (a != b) k1_k3_bits++;
                        }
                        for (size_t i = 0; i < hw2.size(); ++i) {
                            if (!std::isfinite(hw2[i])) non_fin++;
                            uint32_t a, b; memcpy(&a, &hw2[i], 4); memcpy(&b, &hw3[i], 4);
                            if (a != b) k2_k3_bits++;
                        }
                        if (non_fin != 0 || max_abs > 1e-2 || k1_k3_bits != 0 || k2_k3_bits != 0) {
                            fprintf(stderr, "FAIL [I1 WMMA gqa=%d kv=%s pos0=%d foc=%d]: non_fin=%d max_abs=%.6f k1_k3=%d k2_k3=%d\n",
                                    gqa, kv_names[kvk], pos0, with_foc, non_fin, max_abs, k1_k3_bits, k2_k3_bits);
                            return false;
                        }
                    }
                }

                // P1-1 min_q_pos boundary invariance (end=192, min_q_pos=194) + changing-position HIP-Graph replay!
                if (kvk == 0) {
                    int32_t h_p192[3] = { 192, 193, 194 };
                    HIP_CHECK(hipMemcpy(d_pos3, h_p192, 12, hipMemcpyHostToDevice));
                    run_wmma.template operator()<3>(d_qr_all + 192ULL * qr_row, d_q + 192ULL * q_row, d_pos3, d_out_ref, nullptr, nullptr);
                    run_wmma.template operator()<3>(d_qr_all + 192ULL * qr_row, d_q + 192ULL * q_row, d_pos3, d_out_wm3, d_foc,   nullptr);
                    HIP_CHECK(hipDeviceSynchronize());
                    std::vector<float> hoff(3 * qr_row), hon(3 * qr_row);
                    HIP_CHECK(hipMemcpy(hoff.data(), d_out_ref, hoff.size() * 4, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(hon.data(),  d_out_wm3, hon.size() * 4,  hipMemcpyDeviceToHost));
                    int pre_diffs = 0; double post_diff = 0.0;
                    for (size_t i = 0; i < 2 * qr_row; ++i) {
                        uint32_t a, b; memcpy(&a, &hoff[i], 4); memcpy(&b, &hon[i], 4);
                        if (a != b) pre_diffs++;
                    }
                    for (size_t i = 2 * qr_row; i < 3 * qr_row; ++i) {
                        post_diff = std::max(post_diff, (double)std::fabs(hoff[i] - hon[i]));
                    }
                    if (pre_diffs != 0 || post_diff <= 1e-4) {
                        fprintf(stderr, "FAIL [I1 PASTA min_q_pos boundary gqa=%d]: pre_diffs=%d post_diff=%.6f\n",
                                gqa, pre_diffs, post_diff);
                        return false;
                    }

                    // Capture ONE hipGraph for WMMA K=3 and replay across changing positions {0, 15, 192, 1023, 1024}!
                    hipGraph_t gr = nullptr; hipGraphExec_t gre = nullptr;
                    HIP_CHECK(hipStreamBeginCapture(s_g, hipStreamCaptureModeGlobal));
                    run_wmma.template operator()<3>(d_qr3, d_q3, d_pos3, d_out_gr, d_foc, s_g);
                    HIP_CHECK(hipStreamEndCapture(s_g, &gr));
                    HIP_CHECK(hipGraphInstantiate(&gre, gr, nullptr, nullptr, 0));

                    const int gr_pos[5] = {0, 15, 192, 1023, 1024};
                    for (int gi = 0; gi < 5; ++gi) {
                        int gp = gr_pos[gi];
                        int32_t hp[3] = { gp, gp + 1, gp + 2 };
                        HIP_CHECK(hipMemcpyAsync(d_pos3, hp, 12, hipMemcpyHostToDevice, s_g));
                        HIP_CHECK(hipMemcpyAsync(d_qr3, d_qr_all + (size_t)gp * qr_row, 3 * qr_row * 4, hipMemcpyDeviceToDevice, s_g));
                        HIP_CHECK(hipMemcpyAsync(d_q3,  d_q      + (size_t)gp * q_row,  3 * q_row  * 4, hipMemcpyDeviceToDevice, s_g));
                        HIP_CHECK(hipGraphLaunch(gre, s_g));
                        run_wmma.template operator()<3>(d_qr3, d_q3, d_pos3, d_out_wm3, d_foc, s_g);
                        HIP_CHECK(hipStreamSynchronize(s_g));
                        std::vector<uint32_t> hgr(3 * qr_row), heg(3 * qr_row);
                        HIP_CHECK(hipMemcpy(hgr.data(), d_out_gr,  hgr.size() * 4, hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(heg.data(), d_out_wm3, heg.size() * 4, hipMemcpyDeviceToHost));
                        int gdiffs = 0;
                        for (size_t i = 0; i < hgr.size(); ++i) if (hgr[i] != heg[i]) gdiffs++;
                        if (gdiffs != 0) {
                            fprintf(stderr, "FAIL [I1 HIP-Graph dynamic pos0=%d gqa=%d]: gdiffs=%d\n", gp, gqa, gdiffs);
                            HIP_CHECK(hipGraphExecDestroy(gre)); HIP_CHECK(hipGraphDestroy(gr));
                            return false;
                        }
                    }
                    HIP_CHECK(hipGraphExecDestroy(gre));
                    HIP_CHECK(hipGraphDestroy(gr));
                }
                HIP_CHECK(hipFree(d_pt));
                HIP_CHECK(hipFree(d_slab));
            }
            HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_v));
            HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn)); HIP_CHECK(hipFree(d_qr_all));
            HIP_CHECK(hipFree(d_q3)); HIP_CHECK(hipFree(d_qr3));
            HIP_CHECK(hipFree(d_out_ref)); HIP_CHECK(hipFree(d_out_wm3));
            HIP_CHECK(hipFree(d_out_wm2)); HIP_CHECK(hipFree(d_out_wm1)); HIP_CHECK(hipFree(d_out_gr));
            HIP_CHECK(hipFree(d_pm)); HIP_CHECK(hipFree(d_pl)); HIP_CHECK(hipFree(d_po));
            HIP_CHECK(hipFree(d_pos3)); HIP_CHECK(hipFree(d_foc));
        }
        HIP_CHECK(hipStreamDestroy(s_g));
        printf("  [I1] RDNA4 WMMA FlashDecoding (K1/K2/K3 ALL toks, q8_0/rdna2/rdna2_k4, GQA=2/4/6, pos=0..1024, PASTA min_q_pos, HIP-Graph) PASS!\n");
    }

    // ---- Test I2 (v2.20.0 Opt #4 + Slice B P2): Fused 2-way/3-way QKV + SwiGLU + MiniCPM5 K=3 Q4_K/Q6_K ----
    // Verifies ALL tokens (0..K-1) at K=1024 across all 10 RDNA formats (150..159) + MiniCPM5 Q4_K/Q6_K Layer-0!
    {
        const uint32_t all_fmts[10] = {
            RDNA_TYPE_V4_64, RDNA_TYPE_Q2U, RDNA_TYPE_S4_8B, RDNA_TYPE_Q4I, RDNA_TYPE_Q3G_PERM,
            RDNA_TYPE_Q8I, RDNA_TYPE_Q4A, RDNA_TYPE_Q6I, RDNA_TYPE_Q5A, RDNA_TYPE_Q3A
        };
        const int M0 = 128, M1 = 64, M2 = 64, K = 1024, n256 = K / 256;
        std::mt19937 rng_i2(20261226u);
        std::uniform_int_distribution<uint32_t> ud32(0u, 0xFFFFFFFFu);

        RDNAModel dm{};
        uint32_t h_lut32[32], h_s16[16];
        for (int i = 0; i < 32; ++i) h_lut32[i] = ud32(rng_i2);
        for (int i = 0; i < 16; ++i) h_s16[i]   = ud32(rng_i2);
        uint32_t * d_l32 = nullptr, * d_s16 = nullptr;
        HIP_CHECK(hipMalloc(&d_l32, 32 * 4));
        HIP_CHECK(hipMalloc(&d_s16, 16 * 4));
        HIP_CHECK(hipMemcpy(d_l32, h_lut32, 32 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s16, h_s16,   16 * 4, hipMemcpyHostToDevice));
        dm.d_v4_64_lut32   = d_l32;
        dm.d_s4_8b_shape16 = d_s16;

        std::vector<Q8Blk128> h_x(3 * (K / 128));
        for (auto & b : h_x) {
            for (int i = 0; i < 32; ++i) b.q[i] = (int32_t)(ud32(rng_i2) & 0x7F7F7F7Fu);
            for (int i = 0; i < 4; ++i)  b.ds[i] = __halves2half2(__float2half(0.015f), __short_as_half((short)12));
        }
        Q8Blk128 * d_x3 = nullptr;
        HIP_CHECK(hipMalloc(&d_x3, h_x.size() * sizeof(Q8Blk128)));
        HIP_CHECK(hipMemcpy(d_x3, h_x.data(), h_x.size() * sizeof(Q8Blk128), hipMemcpyHostToDevice));
        int q8s = K / 128;

        int tot3 = M0 + M1 + M2;
        int tot2 = M0 + M1;
        float * d_ref = nullptr, * d_f1 = nullptr, * d_f2 = nullptr, * d_f3 = nullptr;
        HIP_CHECK(hipMalloc(&d_ref, (size_t)3 * tot3 * 4));
        HIP_CHECK(hipMalloc(&d_f1,  (size_t)3 * tot3 * 4));
        HIP_CHECK(hipMalloc(&d_f2,  (size_t)3 * tot3 * 4));
        HIP_CHECK(hipMalloc(&d_f3,  (size_t)3 * tot3 * 4));

        for (uint32_t fmt : all_fmts) {
            int nw = rdna_words_per_256(fmt);
            auto mk_mat = [&](int M, float ts) -> RDNAMatrix {
                size_t nu = (size_t)(M / 32) * n256 * nw * 32;
                std::vector<uint32_t> hw(nu);
                for (uint32_t & v : hw) v = ud32(rng_i2) & 0x7F7F7F7Fu;
                uint32_t * d_w = nullptr;
                HIP_CHECK(hipMalloc(&d_w, nu * 4));
                HIP_CHECK(hipMemcpy(d_w, hw.data(), nu * 4, hipMemcpyHostToDevice));
                return {d_w, fmt, M, K, ts};
            };
            RDNAMatrix mq = mk_mat(M0, 0.85f), mk = mk_mat(M1, 1.10f), mv = mk_mat(M2, 0.95f), mu = mk_mat(M0, 1.05f);

            // Reference separate K=1 for ALL 3 tokens (t = 0, 1, 2)
            for (int t = 0; t < 3; ++t) {
                float * rt = d_ref + (size_t)t * tot3;
                const Q8Blk128 * xt = d_x3 + (size_t)t * q8s;
                dispatch_rdna_gemv<GEMV_STORE>(mq, xt, dm, rt,           nullptr, 1000, nullptr);
                dispatch_rdna_gemv<GEMV_STORE>(mk, xt, dm, rt + M0,      nullptr, 1000, nullptr);
                dispatch_rdna_gemv<GEMV_STORE>(mv, xt, dm, rt + M0 + M1, nullptr, 1000, nullptr);
            }
            // 1) Fused 3-way QKV K=1/K=2/K=3 across ALL tokens
            for (int t = 0; t < 3; ++t) {
                float * ft = d_f1 + (size_t)t * tot3;
                dispatch_rdna_gemv_multi_k1(mq, ft, mk, ft + M0, &mv, ft + M0 + M1, d_x3 + (size_t)t * q8s, dm, nullptr);
            }
            dispatch_rdna_gemv_multi_k2(mq, d_f2, d_f2 + tot3,
                                        mk, d_f2 + M0, d_f2 + tot3 + M0,
                                        &mv, d_f2 + M0 + M1, d_f2 + tot3 + M0 + M1,
                                        d_x3, d_x3 + q8s, dm, nullptr);
            dispatch_rdna_gemv_multi_k3(mq, d_f3, d_f3 + tot3, d_f3 + 2 * tot3,
                                        mk, d_f3 + M0, d_f3 + tot3 + M0, d_f3 + 2 * tot3 + M0,
                                        &mv, d_f3 + M0 + M1, d_f3 + tot3 + M0 + M1, d_f3 + 2 * tot3 + M0 + M1,
                                        d_x3, d_x3 + q8s, d_x3 + 2 * q8s, dm, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint32_t> hr(3 * tot3), h1(3 * tot3), h2(2 * tot3), h3(3 * tot3);
            HIP_CHECK(hipMemcpy(hr.data(), d_ref, hr.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h1.data(), d_f1,  h1.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h2.data(), d_f2,  h2.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h3.data(), d_f3,  h3.size() * 4, hipMemcpyDeviceToHost));
            int diff_qkv = 0;
            for (int i = 0; i < 3 * tot3; ++i) {
                if (hr[i] != h1[i] || hr[i] != h3[i]) diff_qkv++;
                if (i < 2 * tot3 && hr[i] != h2[i]) diff_qkv++;
            }

            // 2) Fused 2-way (QKV+Gate, mv==nullptr) K=1/K=2/K=3 across ALL tokens
            for (int t = 0; t < 3; ++t) {
                float * ft = d_f1 + (size_t)t * tot2;
                dispatch_rdna_gemv_multi_k1(mq, ft, mk, ft + M0, nullptr, nullptr, d_x3 + (size_t)t * q8s, dm, nullptr);
            }
            dispatch_rdna_gemv_multi_k2(mq, d_f2, d_f2 + tot2,
                                        mk, d_f2 + M0, d_f2 + tot2 + M0,
                                        nullptr, nullptr, nullptr,
                                        d_x3, d_x3 + q8s, dm, nullptr);
            dispatch_rdna_gemv_multi_k3(mq, d_f3, d_f3 + tot2, d_f3 + 2 * tot2,
                                        mk, d_f3 + M0, d_f3 + tot2 + M0, d_f3 + 2 * tot2 + M0,
                                        nullptr, nullptr, nullptr, nullptr,
                                        d_x3, d_x3 + q8s, d_x3 + 2 * q8s, dm, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint32_t> g1(3 * tot2), g2(2 * tot2), g3(3 * tot2);
            HIP_CHECK(hipMemcpy(g1.data(), d_f1, g1.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(g2.data(), d_f2, g2.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(g3.data(), d_f3, g3.size() * 4, hipMemcpyDeviceToHost));
            int diff_2w = 0;
            for (int t = 0; t < 3; ++t) {
                for (int i = 0; i < tot2; ++i) {
                    uint32_t ref_v = hr[t * tot3 + i];
                    if (g1[t * tot2 + i] != ref_v || g3[t * tot2 + i] != ref_v) diff_2w++;
                    if (t < 2 && g2[t * tot2 + i] != ref_v) diff_2w++;
                }
            }

            // 3) Fused (Gate, Up) + SwiGLU K=1/K=2/K=3 across ALL 3 tokens
            // Use dedicated d_ref_g/d_ref_u scratch so saved fused K1 outputs in d_f1 are NEVER overwritten!
            float * d_ref_g = nullptr, * d_ref_u = nullptr;
            HIP_CHECK(hipMalloc(&d_ref_g, (size_t)M0 * 4));
            HIP_CHECK(hipMalloc(&d_ref_u, (size_t)M0 * 4));
            for (int t = 0; t < 3; ++t) {
                const Q8Blk128 * xt = d_x3 + (size_t)t * q8s;
                dispatch_rdna_gemv<GEMV_STORE>(mq, xt, dm, d_ref_g, nullptr, 1000, nullptr);
                dispatch_rdna_gemv<GEMV_STORE>(mu, xt, dm, d_ref_u, nullptr, 1000, nullptr);
                swiglu_mul_kernel<<<(M0 + 255) / 256, 256>>>(d_ref_g, d_ref_u, d_ref + (size_t)t * M0, M0);
                dispatch_rdna_ffn_swiglu_k1(mq, mu, xt, dm, d_f1 + (size_t)t * M0, nullptr);
            }
            dispatch_rdna_ffn_swiglu_k2(mq, mu, d_x3, d_x3 + q8s, dm, d_f2, d_f2 + M0, nullptr);
            dispatch_rdna_ffn_swiglu_k3(mq, mu, d_x3, d_x3 + q8s, d_x3 + 2 * q8s, dm, d_f3, d_f3 + M0, d_f3 + 2 * M0, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipFree(d_ref_g)); HIP_CHECK(hipFree(d_ref_u));
            std::vector<uint32_t> sr(3 * M0), s1(3 * M0), s2(2 * M0), s3(3 * M0);
            HIP_CHECK(hipMemcpy(sr.data(), d_ref, sr.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(s1.data(), d_f1,  s1.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(s2.data(), d_f2,  s2.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(s3.data(), d_f3,  s3.size() * 4, hipMemcpyDeviceToHost));
            int diff_sw = 0;
            for (int i = 0; i < 3 * M0; ++i) {
                if (sr[i] != s1[i] || sr[i] != s3[i]) diff_sw++;
                if (i < 2 * M0 && sr[i] != s2[i]) diff_sw++;
            }

            HIP_CHECK(hipFree(const_cast<uint32_t *>(mq.soa))); HIP_CHECK(hipFree(const_cast<uint32_t *>(mk.soa)));
            HIP_CHECK(hipFree(const_cast<uint32_t *>(mv.soa))); HIP_CHECK(hipFree(const_cast<uint32_t *>(mu.soa)));
            if (diff_qkv != 0 || diff_2w != 0 || diff_sw != 0) {
                fprintf(stderr, "FAIL [I2 Fused QKV/2W/SwiGLU fmt=%u]: diff_qkv=%d diff_2w=%d diff_sw=%d\n",
                        fmt, diff_qkv, diff_2w, diff_sw);
                return false;
            }
        }

        // 4) MiniCPM5 Layer-0 single-weight-read K=3 Dense SwiGLU (Q4_K & Q6_K) vs batch-3 mcpm_dense_swiglu_q8_kernel!
        {
            const int M_ff = 256;
            const int n_q8_out = 3 * (M_ff / 128);
            Q8Blk128 * d_q8_ref = nullptr, * d_q8_k3 = nullptr;
            HIP_CHECK(hipMalloc(&d_q8_ref, (size_t)n_q8_out * sizeof(Q8Blk128)));
            HIP_CHECK(hipMalloc(&d_q8_k3,  (size_t)n_q8_out * sizeof(Q8Blk128)));

            auto test_mcpm_k3 = [&]<uint32_t KQ_FMT>(const char * fname) -> bool {
                constexpr int NW = mcpm_soa_nw_v<KQ_FMT>;
                size_t nu = (size_t)(M_ff / 32) * n256 * NW * 32;
                std::vector<uint32_t> hwg(nu), hwu(nu);
                if constexpr (KQ_FMT == RDNA_TYPE_Q4_K) {
                    for (uint32_t & v : hwg) v = ud32(rng_i2) & 0x3F3F3F3Fu;
                    for (uint32_t & v : hwu) v = ud32(rng_i2) & 0x3F3F3F3Fu;
                } else {
                    // Q6_K unpacks 4-bit lo + 2-bit hi across full uint32 words; keep balanced signed 6-bit quants
                    for (uint32_t & v : hwg) v = ud32(rng_i2);
                    for (uint32_t & v : hwu) v = ud32(rng_i2);
                }
                // Set clean non-NaN F16 scales in word 32 (Q4_K d/dmin, rdna_minicpm5.cuh:316) or word 52 (Q6_K d)
                uint32_t sc_pair = (uint32_t)__half_as_ushort(__float2half(0.03125f)) |
                                   ((uint32_t)__half_as_ushort(__float2half(0.015625f)) << 16);
                for (int tl = 0; tl < M_ff / 32; ++tl) {
                    for (int kb = 0; kb < n256; ++kb) {
                        size_t base = ((size_t)tl * n256 + kb) * NW * 32;
                        if constexpr (KQ_FMT == RDNA_TYPE_Q6_K) {
                            // Set moderate mixed-sign int8 scales in words 48..51 so gate/up dot products stay well-scaled
                            for (int sw = 48; sw < 52; ++sw) {
                                for (int ln = 0; ln < 32; ++ln) {
                                    hwg[base + (size_t)sw * 32 + ln] = 0x05FC0307u;
                                    hwu[base + (size_t)sw * 32 + ln] = 0x04FB0602u;
                                }
                            }
                        }
                        int sc_w = (KQ_FMT == RDNA_TYPE_Q4_K) ? 32 : (NW - 1);
                        for (int ln = 0; ln < 32; ++ln) {
                            hwg[base + (size_t)sc_w * 32 + ln] = sc_pair;
                            hwu[base + (size_t)sc_w * 32 + ln] = sc_pair;
                        }
                    }
                }
                uint32_t * d_wg = nullptr, * d_wu = nullptr;
                HIP_CHECK(hipMalloc(&d_wg, nu * 4)); HIP_CHECK(hipMalloc(&d_wu, nu * 4));
                HIP_CHECK(hipMemcpy(d_wg, hwg.data(), nu * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_wu, hwu.data(), nu * 4, hipMemcpyHostToDevice));
                mcpm_dense_swiglu_q8_kernel<KQ_FMT, 4><<<dim3(M_ff / 32, 3), dim3(32, 4)>>>(d_wg, d_wu, d_x3, d_q8_ref, M_ff, n256);
                mcpm_dense_swiglu_q8_k3_kernel<KQ_FMT, 4><<<M_ff / 32, dim3(32, 4)>>>(d_wg, d_wu, d_x3, d_x3 + q8s, d_x3 + 2 * q8s, d_q8_k3, M_ff, n256);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<uint8_t> br((size_t)n_q8_out * sizeof(Q8Blk128)), bk((size_t)n_q8_out * sizeof(Q8Blk128));
                HIP_CHECK(hipMemcpy(br.data(), d_q8_ref, br.size(), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(bk.data(), d_q8_k3,  bk.size(), hipMemcpyDeviceToHost));
                HIP_CHECK(hipFree(d_wg)); HIP_CHECK(hipFree(d_wu));
                size_t nz_cnt = 0;
                for (uint8_t b : br) if (b != 0) nz_cnt++;
                int bdiff = (memcmp(br.data(), bk.data(), br.size()) != 0) ? 1 : 0;
                if (bdiff != 0 || nz_cnt == 0) {
                    fprintf(stderr, "FAIL [I2 MiniCPM5 %s K=3 Dense SwiGLU]: packed Q8Blk128 mismatch (bdiff=%d nz=%zu)!\n",
                            fname, bdiff, nz_cnt);
                    return false;
                }
                return true;
            };
            bool ok_m4 = test_mcpm_k3.template operator()<RDNA_TYPE_Q4_K>("Q4_K");
            bool ok_m6 = test_mcpm_k3.template operator()<RDNA_TYPE_Q6_K>("Q6_K");
            HIP_CHECK(hipFree(d_q8_ref)); HIP_CHECK(hipFree(d_q8_k3));
            if (!ok_m4 || !ok_m6) return false;
        }

        HIP_CHECK(hipFree(d_l32)); HIP_CHECK(hipFree(d_s16)); HIP_CHECK(hipFree(d_x3));
        HIP_CHECK(hipFree(d_ref)); HIP_CHECK(hipFree(d_f1)); HIP_CHECK(hipFree(d_f2)); HIP_CHECK(hipFree(d_f3));
        printf("  [I2] Fused 2W/3W QKV + SwiGLU 10 formats (150..159) + MiniCPM5 Q4_K/Q6_K K=3 ALL toks (0-ULP bit_diffs=0) PASS!\n");
    }

    printf("\nALL RDNA9070 ENGINE + ROTATED KV UNIT TESTS PASSED!\n");
    return true;
}

__global__ __launch_bounds__(32) void rdna_probe_noop_kernel() {}

static bool probe_device_has_binary(int dev) {
    if (hipSetDevice(dev) != hipSuccess) { (void)hipGetLastError(); return false; }
    hipFuncAttributes attr{};
    if (hipFuncGetAttributes(&attr, (const void *)rdna_probe_noop_kernel) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    rdna_probe_noop_kernel<<<1, 32>>>();
    if (hipGetLastError() != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

static bool select_and_activate_rdna_device(
        int req_device, bool strict_device, bool arch_info_only, RDNAArchInfo & out_arch) {
    int n_devs = 0;
    hipError_t rc = hipGetDeviceCount(&n_devs);
    if (rc != hipSuccess || n_devs <= 0) {
        fprintf(stderr, "[RDNA-GPU] ERROR: No compatible AMD ROCm/HIP GPU detected (hip_rc=%d, visible_devices=%d).\n",
                (int)rc, n_devs);
        return false;
    }
    std::vector<RDNADeviceCandidate> cands((size_t)n_devs);
    for (int i = 0; i < n_devs; ++i) {
        if (probe_rdna_arch(i, cands[(size_t)i].arch)) {
            cands[(size_t)i].has_binary = (cands[(size_t)i].arch.warp_size == 32 && cands[(size_t)i].arch.gen > 0)
                                          ? probe_device_has_binary(i) : false;
        }
    }

    bool promoted = false;
    int chosen = choose_rdna_device_index(cands, req_device, strict_device, &promoted);
    if (chosen < 0 || chosen >= n_devs || !rdna_candidate_eligible(cands[(size_t)chosen])) {
        if (arch_info_only && req_device >= 0 && req_device < n_devs) {
            out_arch = cands[(size_t)req_device].arch;
            print_rdna_arch_banner(out_arch);
            fprintf(stderr,
                    "[RDNA-GPU] WARNING: device %d (arch=%s, integrated=%d, WGPs=%d, has_binary=%d) is not executable by this binary.\n",
                    req_device, out_arch.gcn_arch.c_str(), (int)out_arch.is_apu, out_arch.wgp_count,
                    (int)cands[(size_t)req_device].has_binary);
            return false;
        }
        std::string req_label = (req_device < 0) ? "auto" : std::to_string(req_device);
        const char * hv = std::getenv("HIP_VISIBLE_DEVICES");
        const char * hv_state = (hv && hv[0]) ? "set" : "unset";
        fprintf(stderr,
                "[RDNA-GPU] ERROR: No executable AMD RDNA GPU for --device %s (visible_devices=%d, HIP_VISIBLE_DEVICES=%s",
                req_label.c_str(), n_devs, hv_state);
        for (int i = 0; i < n_devs; ++i) {
            const auto & ci = cands[(size_t)i];
            fprintf(stderr, "; dev%d={arch=%s, integrated=%d, WGPs=%d, wave=%d, has_binary=%d}",
                    i, ci.arch.gcn_arch.c_str(), (int)ci.arch.is_apu, ci.arch.wgp_count, ci.arch.warp_size, (int)ci.has_binary);
        }
        fprintf(stderr, "). If HIP_VISIBLE_DEVICES pins an integrated GPU, unset it or select a discrete Radeon GPU.\n");
        return false;
    }

    if (promoted && n_devs > 1) {
        const auto & c0 = cands[0];
        const auto & cs = cands[(size_t)chosen];
        fprintf(stderr,
                "[RDNA-GPU] Auto-selected discrete device %d (arch=%s, WGPs=%d, VRAM=%.0f MiB) over device 0 (arch=%s, integrated=%d, WGPs=%d, has_binary=%d).\n",
                chosen, cs.arch.gcn_arch.c_str(), cs.arch.wgp_count, cs.arch.total_vram_bytes / (1024.0 * 1024.0),
                c0.arch.gcn_arch.c_str(), (int)c0.arch.is_apu, c0.arch.wgp_count, (int)c0.has_binary);
    }
    HIP_CHECK(hipSetDevice(chosen));
    out_arch = cands[(size_t)chosen].arch;
    return true;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool unit_test = false, bench_mode = false, profile_mode = false, use_graph = true, pp_verify = false, pp_fp8 = false;
    bool no_eos_stop = false, bench_real_fill = false, arch_info_only = false, daemon_mode = false, use_fr_spec = true, cpu_embd = false;
    bool dflash_verify = false, bench_dflash = false, no_mtp = false, moe_dynamic_cache = true, strict_device = false;
    std::string model_path, mtp_path, dflash_path, dflash_dump_seq, dflash_dump_out, dflash_batch_gen, dflash_batch_out;
    std::string kv_str = "q8_0", dump_logits_path, pp_mode_str = "auto", moe_cpu_spec = "0";
    DFlashConfig df_cfg;
    std::vector<int32_t> prompt_tokens, stop_ids;
    int n_predict = 32, n_gen = 128, depth = 0, n_pp = 0, device_id = -1, max_ctx = 16384, mtp_k = 3, moe_cpu_threads = 0;
    if (const char * sd_env = std::getenv("RDNA_STRICT_DEVICE")) {
        if (sd_env[0] == '1' && sd_env[1] == '\0') strict_device = true;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--unit-test") unit_test = true;
        else if (a == "--arch-info") arch_info_only = true;
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--cpu-embd") cpu_embd = true;
        else if (a == "--moe-cpu-experts" && i + 1 < argc) moe_cpu_spec = argv[++i];
        else if (a == "--moe-cpu-threads" && i + 1 < argc) moe_cpu_threads = atoi(argv[++i]);
        else if (a == "--moe-cache" && i + 1 < argc) moe_dynamic_cache = (atoi(argv[++i]) != 0);
        else if (a == "--mtp-k" && i + 1 < argc) mtp_k = atoi(argv[++i]);
        else if (a == "--fr-spec" && i + 1 < argc) use_fr_spec = (atoi(argv[++i]) != 0);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (a == "--bench") bench_mode = true;
        else if (a == "--profile") profile_mode = true;
        else if (a == "--pp-verify") pp_verify = true;
        else if (a == "--pp-fp8") { pp_fp8 = true; pp_mode_str = "fp8"; }
        else if (a == "--pp-mode" && i + 1 < argc) { pp_mode_str = argv[++i]; pp_fp8 = (pp_mode_str == "fp8"); }
        else if (a == "--device" && i + 1 < argc) {
            std::string dv = argv[++i];
            if (dv == "auto" || dv == "AUTO" || dv == "-1") {
                device_id = -1;
            } else {
                char * ep = nullptr;
                long v = std::strtol(dv.c_str(), &ep, 10);
                if (!ep || *ep != '\0' || v < 0 || v > 64) {
                    fprintf(stderr, "[RDNA-GPU] ERROR: Invalid --device '%s' (expected 'auto' or non-negative GPU index)\n", dv.c_str());
                    return 1;
                }
                device_id = (int)v;
            }
        } else if (a == "--strict-device") strict_device = true;
        else if (a == "--no-eos-stop") no_eos_stop = true;
        else if (a == "--bench-real-fill") bench_real_fill = true;
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--no-mtp") no_mtp = true;
        else if (a == "--dflash" && i + 1 < argc) dflash_path = argv[++i];
        else if (a == "--dflash-verify") dflash_verify = true;
        else if (a == "--bench-dflash") bench_dflash = true;
        else if (a == "--dflash-adaptive" && i + 1 < argc) df_cfg.adaptive = (atoi(argv[++i]) != 0);
        else if (a == "--dflash-conf" && i + 1 < argc) df_cfg.conf_thresh = (float)atof(argv[++i]);
        else if (a == "--dflash-min-k" && i + 1 < argc) df_cfg.min_k = atoi(argv[++i]);
        else if (a == "--dflash-max-k" && i + 1 < argc) df_cfg.max_k = atoi(argv[++i]);
        else if (a == "--dflash-auto-k1" && i + 1 < argc) df_cfg.auto_k1 = (atoi(argv[++i]) != 0);
        else if (a == "--dflash-k1-thresh" && i + 1 < argc) df_cfg.k1_tau_thresh = (float)atof(argv[++i]);
        else if (a == "--dflash-k1-burst" && i + 1 < argc) df_cfg.k1_burst = atoi(argv[++i]);
        else if (a == "--dflash-dump-seq" && i + 1 < argc) dflash_dump_seq = argv[++i];
        else if (a == "--dflash-dump-out" && i + 1 < argc) dflash_dump_out = argv[++i];
        else if (a == "--dflash-batch-gen" && i + 1 < argc) dflash_batch_gen = argv[++i];
        else if (a == "--dflash-batch-out" && i + 1 < argc) dflash_batch_out = argv[++i];
        else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
        else if (a == "--dump-step0-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--n-predict" && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (a == "--n-gen" && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (a == "--depth" && i + 1 < argc) depth = atoi(argv[++i]);
        else if (a == "--pp" && i + 1 < argc) n_pp = atoi(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) use_graph = (atoi(argv[++i]) != 0);
        else if (a == "--tokens" && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) prompt_tokens.push_back(atoi(item.c_str()));
        } else if (a == "--stop-ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) stop_ids.push_back(atoi(item.c_str()));
        }
    }

    if (!is_valid_pp_mode(pp_mode_str)) {
        fprintf(stderr, "Unknown --pp-mode '%s' (valid: auto | i8-fused | i8 | fp8-fused | fp8 | fp8-lt | fp16 | native)\n", pp_mode_str.c_str());
        return 1;
    }

    FILE * rpc_in = stdin;
    FILE * rpc_out = nullptr;
    if (daemon_mode) {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
        int saved_out = _dup(1);
        _setmode(saved_out, _O_BINARY);
        _dup2(2, 1); // redirect ALL diagnostic stdout prints cleanly to stderr!
        rpc_out = _fdopen(saved_out, "wb");
#else
        int saved_out = dup(1);
        dup2(2, 1);
        rpc_out = fdopen(saved_out, "wb");
#endif
    }
    RDNAArchInfo arch;
    if (!select_and_activate_rdna_device(device_id, strict_device, arch_info_only, arch)) {
        return 1;
    }
    device_id = arch.device_id;
    print_rdna_arch_banner(arch);
    if (arch_info_only) return 0;

    KVMode kv_mode = KV_Q8_0;
    if (kv_str == "rdna2") kv_mode = KV_RDNA2;
    else if (kv_str == "rdna2_k4") kv_mode = KV_RDNA2_K4;
    else if (kv_str != "q8_0") { fprintf(stderr, "Unknown --kv %s (use q8_0 | rdna2 | rdna2_k4)\n", kv_str.c_str()); return 1; }

    if (unit_test) return run_unit_tests(arch) ? 0 : 1;
    if (model_path.empty()) {
        fprintf(stderr, "Usage: rdna9070.exe [--arch-info] [--unit-test] [--device auto|0] [--strict-device] [--pp-mode auto|fp8|fp8-fused|fp8-lt|fp16|native] [--model <rdna.gguf> [--mtp <mtp.gguf>] --kv q8_0|rdna2|rdna2_k4 --tokens \"...\" --n-predict 32] [--bench --n-gen 128 --depth 0 --profile]\n");
        return 1;
    }

    size_t vram_free0 = 0, vram_tot0 = 0;
    HIP_CHECK(hipMemGetInfo(&vram_free0, &vram_tot0));
    auto t0 = std::chrono::high_resolution_clock::now();
    RDNAModel model;
    if (!load_rdna_model(model_path.c_str(), model, false, cpu_embd, moe_cpu_spec)) return 1;
    if (model.is_minicpm5_moe && kv_mode != KV_Q8_0) {
        fprintf(stderr, "[RDNA-MINICPM5] Note: head_dim=128 uses compact 136B KVQ8HeadTok128 -> switching --kv %s to q8_0.\n", kv_str.c_str());
        kv_mode = KV_Q8_0;
        kv_str  = "q8_0";
    }
    RDNAMTPModel mtp;
    if (!mtp_path.empty()) {
        if (!load_rdna_mtp_model(mtp_path.c_str(), mtp, model)) return 1;
    } else if (model.has_embedded_mtp && dflash_path.empty() && !no_mtp) {
        if (!load_embedded_mtp_from_gguf(model_path.c_str(), mtp, model)) return 1;
    }
    RDNADFlashModel df;
    if (!dflash_path.empty()) {
        if (mtp.loaded) {
            fprintf(stderr, "ERROR: --mtp and --dflash are mutually exclusive; pass only one speculative sidecar.\n");
            return 1;
        }
        if (!load_rdna_dflash_model(dflash_path.c_str(), df, model)) return 1;
    }
    const char * mtp_tag = "OFF";
    if (mtp.loaded) {
        if (mtp.fc.type == RDNA_TYPE_Q4_0) mtp_tag = (mtp_k >= 3 ? "ON(Q4_0-K3)" : "ON(Q4_0-K2)");
        else                               mtp_tag = (mtp_k >= 3 ? "ON(Q4I-K3)"  : "ON(Q4I-K2)");
    }
    printf("Load time: %.2f s | KV mode: %s | MTP: %s | DFlash: %s\n",
           std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(),
           kv_str.c_str(), mtp_tag,
           df.loaded ? (df_cfg.adaptive ? "ON(Adaptive-K)" : "ON(Fixed-K)") : "OFF");

    int total_len = std::max({(int)prompt_tokens.size() + n_predict, (int)prompt_tokens.size() + n_gen, depth + n_gen, n_pp}) + 64;
    int eff_max_ctx = std::max(512, max_ctx);
    int ctx_pages  = (eff_max_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE + 4;
    int init_pages = daemon_mode ? std::min(64, (eff_max_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE)
                                 : std::max(16, (total_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE);
    int max_pages  = daemon_mode ? std::max(64, ctx_pages)
                                 : std::max({init_pages + 64, ctx_pages, 1024});
    int req_out_toks = daemon_mode ? 2048 : std::max({2048, n_predict + 16, n_gen + 16});
    InferenceState st;
    st.init(model, init_pages, max_pages, kv_mode, moe_cpu_threads, moe_dynamic_cache, req_out_toks);
    size_t vram_free1 = 0, vram_tot1 = 0;
    HIP_CHECK(hipMemGetInfo(&vram_free1, &vram_tot1));
    double kv_mib = (double)st.n_fa_layers * st.allocated_pages * st.kv_page_bytes() / (1024.0 * 1024.0);
    double gdn_mib = (double)st.n_gdn_layers * ((size_t)model.gdn_conv_channels * 3 + (size_t)model.gdn_num_v_heads * 128 * 128) * 4.0 / (1024.0 * 1024.0);
    double w_mib = (double)model.total_vram_weights / (1024.0 * 1024.0);
    double used_delta_mib = (vram_free0 >= vram_free1) ? ((double)(vram_free0 - vram_free1) / (1024.0 * 1024.0)) : 0.0;
    printf("VRAM_REPORT(kv=%s, pages=%d, cap_toks=%d): weights=%.2f MiB | kv=%.2f MiB | gdn_states=%.2f MiB | gpu_delta=%.2f MiB (used=%.2f / %.2f MiB)\n",
           kv_str.c_str(), st.allocated_pages, st.allocated_pages * KV_PAGE_SIZE,
           w_mib, kv_mib, gdn_mib, used_delta_mib,
           (double)(vram_tot1 - vram_free1) / (1024.0 * 1024.0), (double)vram_tot1 / (1024.0 * 1024.0));

    // ---- Resident Binary RPC Daemon Mode (--daemon) ----
    if (daemon_mode) {
        int rc = run_daemon_loop(rpc_in, rpc_out, model, mtp, df, st, arch, pp_mode_str, use_graph, max_pages, eff_max_ctx, use_fr_spec);
        if (rpc_out) fclose(rpc_out);
        return rc;
    }

    // ---- Native DFlash Modes: Feature Dump / Batch Rollout / Lossless Verify / Benchmark / Generate ----
    if (df.loaded) {
        if (!no_eos_stop) {
            auto add_stop = [&](int id) {
                if (id >= 0 && std::find(stop_ids.begin(), stop_ids.end(), id) == stop_ids.end())
                    stop_ids.push_back(id);
            };
            add_stop(model.eos_token_id);
            add_stop(model.eot_token_id);
        }

        int df_ctx_cap = !dflash_batch_gen.empty()
            ? eff_max_ctx
            : std::min(eff_max_ctx, std::max(2048, total_len + 128));
        PrefillWorkspace pw_df;
        pw_df.init(model, st.stream, arch, DFlashWorkspace::FC_CHUNK, pp_mode_str,
                   df.fc_in_dim, (size_t)df.fc.M * df.fc.K);
        DFlashWorkspace dw;
        dw.init(model, df, st, df_ctx_cap);
        printf("[RDNA-DFLASH] backend=%s | ws=%.2f MiB | pw=%.2f MiB | kv_cap=%d | adaptive=%d (conf=%.2f, min_k=%d, max_k=%d)\n",
               prefill_backend_name(pw_df.backend), dw.total_bytes / (1024.0 * 1024.0),
               pw_df.total_bytes / (1024.0 * 1024.0), dw.kv_cap, (int)df_cfg.adaptive, df_cfg.conf_thresh,
               df_cfg.min_k, std::min(df_cfg.max_k, df.block_size));

        // Mode 1: Ultra-fast 8-layer target hidden feature dumper for offline ZH-TW DFlash training
        if (!dflash_dump_seq.empty() && !dflash_dump_out.empty()) {
            return run_dflash_dump_features(model, df, st, arch, pw_df, dw, dflash_dump_seq, dflash_dump_out) ? 0 : 1;
        }

        // Mode 2: Batch rollout generator (comma-separated prompt token lines -> prompt+completion token lines)
        if (!dflash_batch_gen.empty() && !dflash_batch_out.empty()) {
            FILE * fin = fopen(dflash_batch_gen.c_str(), "r");
            if (!fin) { fprintf(stderr, "[DFLASH-GEN] Cannot open %s\n", dflash_batch_gen.c_str()); return 1; }
            FILE * fout = fopen(dflash_batch_out.c_str(), "w");
            if (!fout) { fclose(fin); fprintf(stderr, "[DFLASH-GEN] Cannot create %s\n", dflash_batch_out.c_str()); return 1; }
            std::string line;
            char buf[4096];
            int idx_p = 0, tot_toks = 0, fail_p = 0;
            auto tg0 = std::chrono::high_resolution_clock::now();
            auto process_line = [&](const std::string & ln) {
                std::vector<int32_t> ptoks;
                std::stringstream ss(ln); std::string item;
                while (std::getline(ss, item, ',')) {
                    size_t p0 = item.find_first_not_of(" \t\r\n");
                    if (p0 != std::string::npos) ptoks.push_back(atoi(item.c_str() + p0));
                }
                if (ptoks.empty()) return;
                std::vector<int32_t> gen; int seos = -1; DFlashStats dst;
                if (!run_dflash_generate(model, df, st, arch, pw_df, dw, ptoks, n_predict, stop_ids, df_cfg, gen, seos, dst)) {
                    fprintf(stderr, "[DFLASH-GEN] ERROR: prompt #%d (len=%zu) exceeded DFlash KV capacity (%d); aborting batch.\n",
                            idx_p, ptoks.size(), dw.kv_cap);
                    fail_p++;
                    return;
                }
                std::vector<int32_t> full = ptoks;
                full.insert(full.end(), gen.begin(), gen.end());
                for (size_t k = 0; k < full.size(); ++k) fprintf(fout, "%s%d", k ? "," : "", full[k]);
                fprintf(fout, "\n");
                tot_toks += (int)gen.size();
                idx_p++;
            };
            while (fgets(buf, sizeof(buf), fin)) {
                line += buf;
                if (!line.empty() && line.back() == '\n') { process_line(line); line.clear(); if (fail_p > 0) break; }
            }
            if (fail_p == 0 && !line.empty()) process_line(line);
            fclose(fin); fclose(fout);
            if (fail_p > 0) return 1;
            double sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
            printf("DFLASH_BATCH_GEN_OK: prompts=%d gen_toks=%d time=%.2fs (%.1f tok/s) -> %s\n",
                   idx_p, tot_toks, sec, sec > 0 ? tot_toks / sec : 0.0, dflash_batch_out.c_str());
            return 0;
        }

        if (prompt_tokens.empty()) prompt_tokens = {9707,11,358,1079,264,5629,11017,13,358,646,1492,498,448,3897,323,2038,13,198,60,198,510,2208,29,198};

        auto print_df_stats = [&](const char * tag, const DFlashStats & ds, double dec_ms) {
            int df_toks = ds.total_produced - ds.k1_fallback_toks;
            double mean_tau = ds.steps > 0 ? (double)df_toks / ds.steps : 0.0;
            double mean_k   = ds.steps > 0 ? (double)ds.total_verify_toks / ds.steps : 0.0;
            double tps      = dec_ms > 0.0 ? (ds.total_produced * 1000.0 / dec_ms) : 0.0;
            printf("%s: toks=%d (df=%d k1_cb=%d) steps=%d mean_tau=%.3f mean_K=%.2f speed=%.2f t/s | draft=%.1fms verify=%.1fms rollback=%.1fms k1_cb=%.1fms\n",
                   tag, ds.total_produced, df_toks, ds.k1_fallback_toks, ds.steps, mean_tau, mean_k, tps,
                   ds.draft_ms, ds.verify_ms, ds.rollback_ms, ds.k1_fallback_ms);
            printf("  HIST:");
            for (int k = 1; k <= df.block_size; ++k) if (ds.hist[k] > 0) printf(" %d:%d", k, ds.hist[k]);
            printf("\n");
        };

        // Mode 3: Lossless Parity Verification (--dflash-verify)
        if (dflash_verify) {
            int n_ver = std::max(32, n_predict);
            std::vector<int32_t> ref_k1, out_fixed, out_adapt;
            int eos_r = -1, eos_f = -1, eos_a = -1;
            DFlashStats st_r, st_f, st_a;

            // 1. Exact K=1 target verify reference (pure WMMA path, auto_k1=false for 0-ULP parity!)
            DFlashConfig cfg_fix = df_cfg; cfg_fix.adaptive = false; cfg_fix.auto_k1 = false;
            DFlashConfig cfg_adp = df_cfg; cfg_adp.adaptive = true;  cfg_adp.auto_k1 = false;
            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_ver, stop_ids, cfg_fix, ref_k1, eos_r, st_r, 1)) {
                fprintf(stderr, "DFLASH_VERIFY: FAIL (K=1 reference run aborted)\n");
                return 1;
            }
            // 2. DFlash Fixed K=16
            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_ver, stop_ids, cfg_fix, out_fixed, eos_f, st_f)) {
                fprintf(stderr, "DFLASH_VERIFY: FAIL (Fixed K=16 run aborted)\n");
                return 1;
            }
            double ms_f = st_f.draft_ms + st_f.verify_ms + st_f.rollback_ms + st_f.k1_fallback_ms;
            // 3. DFlash Adaptive-K
            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_ver, stop_ids, cfg_adp, out_adapt, eos_a, st_a)) {
                fprintf(stderr, "DFLASH_VERIFY: FAIL (Adaptive-K run aborted)\n");
                return 1;
            }
            double ms_a = st_a.draft_ms + st_a.verify_ms + st_a.rollback_ms + st_a.k1_fallback_ms;

            auto count_match = [](const std::vector<int32_t> & a, const std::vector<int32_t> & b) -> int {
                int m = 0, n = (int)std::min(a.size(), b.size());
                for (int i = 0; i < n; ++i) { if (a[i] == b[i]) m++; else break; }
                return m;
            };
            bool ok_fix = (ref_k1 == out_fixed && eos_r == eos_f);
            bool ok_adp = (ref_k1 == out_adapt && eos_r == eos_a);
            printf("DFLASH_VERIFY_FIXED: %d/%zu prefix match (exact=%s) | ",
                   count_match(ref_k1, out_fixed), ref_k1.size(), ok_fix ? "PASS" : "FAIL");
            print_df_stats("FIXED_K16", st_f, ms_f);
            printf("DFLASH_VERIFY_ADAPT: %d/%zu prefix match (exact=%s) | ",
                   count_match(ref_k1, out_adapt), ref_k1.size(), ok_adp ? "PASS" : "FAIL");
            print_df_stats("ADAPTIVE_K", st_a, ms_a);
            return (ok_fix && ok_adp) ? 0 : 1;
        }

        // Mode 4: Real RX 9070 A/B/C Benchmark (--bench-dflash or --bench --dflash)
        if (bench_dflash || bench_mode) {
            int n_b = std::max(32, n_gen);
            int need_b_pages = ((int)prompt_tokens.size() + n_b + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE + 1;
            if (need_b_pages > st.max_pages || (int)prompt_tokens.size() + n_b > dw.kv_cap) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: prompt(%zu) + n_gen(%d) exceeds KV capacity (max_pages=%d, dw.kv_cap=%d)\n",
                        prompt_tokens.size(), n_b, st.max_pages, dw.kv_cap);
                return 1;
            }
            // 4a. Baseline K=1 Graphed Decode on the exact same prompt
            st.ensure_pages(need_b_pages);
            st.reset(model);
            int32_t * d_pt = nullptr;
            HIP_CHECK(hipMalloc(&d_pt, prompt_tokens.size() * 4));
            HIP_CHECK(hipMemcpy(d_pt, prompt_tokens.data(), prompt_tokens.size() * 4, hipMemcpyHostToDevice));
            for (int pos0 = 0; pos0 < (int)prompt_tokens.size(); pos0 += dw.fc_chunk) {
                int take = std::min(dw.fc_chunk, (int)prompt_tokens.size() - pos0);
                dispatch_prefill_chunk(model, st, arch, pw_df, d_pt + pos0, take, pos0, pos0 + take >= (int)prompt_tokens.size());
            }
            int32_t last_p = (int)prompt_tokens.size() - 1;
            HIP_CHECK(hipMemcpyAsync(st.d_pos, &last_p, 4, hipMemcpyHostToDevice, st.stream));
            argmax_stage1_kernel<<<256, 256, 0, st.stream>>>(st.d_logits, model.n_vocab, st.d_part_val, st.d_part_idx);
            argmax_stage2_kernel<<<1, 256, 0, st.stream>>>(st.d_part_val, st.d_part_idx, 256, st.d_tok, st.d_pos, nullptr, nullptr, 0);
            HIP_CHECK(hipStreamSynchronize(st.stream));
            HIP_CHECK(hipFree(d_pt));
            if (st.check_and_reset_cpu_moe_error()) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: Hybrid CPU MoE failure during K=1 baseline prefill\n");
                return 1;
            }
            if (use_graph) capture_decode_graph(model, st, arch, false);
            auto tk0 = std::chrono::high_resolution_clock::now();
            for (int si = 1; si < n_b; ++si) {
                if (use_graph) HIP_CHECK(hipGraphLaunch(st.graph_exec, st.stream));
                else dispatch_forward_pass(model, st, arch, false, true, nullptr);
            }
            HIP_CHECK(hipStreamSynchronize(st.stream));
            if (st.check_and_reset_cpu_moe_error()) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: Hybrid CPU MoE failure during K=1 baseline decode\n");
                return 1;
            }
            double k1_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tk0).count();
            double k1_tps = (n_b - 1) * 1000.0 / std::max(1e-6, k1_ms);
            printf("DFLASH_BENCH_BASELINE_K1(graph=%d): toks=%d in %.1f ms -> %.2f t/s\n", (int)use_graph, n_b - 1, k1_ms, k1_tps);

            // Warmup + Fixed K=16 + Adaptive-K (+ Auto-K1 Circuit Breaker)
            std::vector<int32_t> out_w, out_f, out_a;
            int ew = -1, ef = -1, ea = -1;
            DFlashStats sw, sf, sa;
            DFlashConfig cfix = df_cfg; cfix.adaptive = false; cfix.auto_k1 = false;
            DFlashConfig cadp = df_cfg; cadp.adaptive = true;
            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, std::min(32, n_b), stop_ids, cfix, out_w, ew, sw)) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: DFlash warmup failed\n");
                return 1;
            }
            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_b, stop_ids, cfix, out_f, ef, sf)) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: DFlash Fixed K=16 benchmark failed\n");
                return 1;
            }
            double sf_ms = sf.draft_ms + sf.verify_ms + sf.rollback_ms + sf.k1_fallback_ms;
            double sf_tps = sf_ms > 0 ? sf.total_produced * 1000.0 / sf_ms : 0.0;
            print_df_stats("DFLASH_BENCH_FIXED_K16", sf, sf_ms);
            printf("  SPEEDUP_VS_K1(FIXED_K16): %.2fx\n", k1_tps > 0 ? sf_tps / k1_tps : 0.0);

            if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_b, stop_ids, cadp, out_a, ea, sa)) {
                fprintf(stderr, "[DFLASH-BENCH] ERROR: DFlash Adaptive-K benchmark failed\n");
                return 1;
            }
            double sa_ms = sa.draft_ms + sa.verify_ms + sa.rollback_ms + sa.k1_fallback_ms;
            double sa_tps = sa_ms > 0 ? sa.total_produced * 1000.0 / sa_ms : 0.0;
            print_df_stats("DFLASH_BENCH_ADAPTIVE_K", sa, sa_ms);
            printf("  SPEEDUP_VS_K1(ADAPTIVE_K): %.2fx\n", k1_tps > 0 ? sa_tps / k1_tps : 0.0);
            return 0;
        }

        // Mode 5: Standard Generation with DFlash
        std::vector<int32_t> out_toks;
        int stopped_eos_id = -1;
        DFlashStats ds;
        if (!run_dflash_generate(model, df, st, arch, pw_df, dw, prompt_tokens, n_predict, stop_ids, df_cfg, out_toks, stopped_eos_id, ds)) {
            fprintf(stderr, "[RDNA-DFLASH] ERROR: Generation aborted (KV capacity or runtime error)\n");
            return 1;
        }
        double dec_ms = ds.draft_ms + ds.verify_ms + ds.rollback_ms + ds.k1_fallback_ms;
        print_df_stats("DFLASH_STATS", ds, dec_ms);
        printf("GENERATED_TOKENS(%zu):", out_toks.size());
        for (size_t i = 0; i < out_toks.size(); ++i) printf("%s%d", i ? "," : " ", out_toks[i]);
        if (stopped_eos_id >= 0) printf("\nSTOP_REASON: eos(id=%d)\n", stopped_eos_id);
        else printf("\nSTOP_REASON: length\n");
        printf("DECODE_SPEED: %d toks in %.4f s -> %.2f t/s (graph=0, dflash=1)\n",
               std::max(1, ds.total_produced), dec_ms / 1000.0,
               (ds.total_produced > 0 && dec_ms > 0.0) ? (ds.total_produced * 1000.0 / dec_ms) : 0.0);
        return 0;
    }

    // ---- Batched Prefill Parity Verification (--pp-verify) ----
    if (pp_verify) {
        if (prompt_tokens.empty()) prompt_tokens = {9707,11,358,1079,264,5629,11017,13,358,646,1492,498,448,3897,323,2038,13,198,60,198,510,2208,29,198};
        int N = (int)prompt_tokens.size();
        int32_t * d_ptoks = nullptr;
        HIP_CHECK(hipMalloc(&d_ptoks, N * 4));
        HIP_CHECK(hipMemcpy(d_ptoks, prompt_tokens.data(), N * 4, hipMemcpyHostToDevice));

        // 1. Token-by-token reference
        int need_ppv = (N + KV_PAGE_SIZE) / KV_PAGE_SIZE + 4;
        if (need_ppv > st.max_pages) {
            fprintf(stderr, "[PP-VERIFY] ERROR: prompt length %d requires %d KV pages > max_pages=%d\n", N, need_ppv, st.max_pages);
            HIP_CHECK(hipFree(d_ptoks));
            return 1;
        }
        st.ensure_pages(need_ppv);
        st.reset(model);
        HIP_CHECK(hipMemcpyAsync(st.d_tok, &prompt_tokens[0], 4, hipMemcpyHostToDevice, st.stream));
        for (int idx = 0; idx < N; ++idx) {
            bool is_last = (idx + 1 == N);
            dispatch_forward_pass(model, st, arch, false, false, nullptr);
            if (!is_last) advance_pos_only_kernel<<<1, 1, 0, st.stream>>>(d_ptoks, idx + 1, st.d_tok, st.d_pos);
        }
        HIP_CHECK(hipStreamSynchronize(st.stream));
        if (st.check_and_reset_cpu_moe_error()) {
            fprintf(stderr, "[PP-VERIFY] ERROR: Hybrid CPU MoE failure during sequential reference\n");
            HIP_CHECK(hipFree(d_ptoks));
            return 1;
        }
        std::vector<float> logits_seq(model.n_vocab);
        HIP_CHECK(hipMemcpy(logits_seq.data(), st.d_logits, model.n_vocab * 4, hipMemcpyDeviceToHost));

        // 2. Batched Prefill (FP8 hipBLASLt / FP16 rocBLAS / Native HIP tiled, chunked by 512!)
        int pp_chunk = std::min(512, N);
        PrefillWorkspace pw;
        pw.init(model, st.stream, arch, pp_chunk, pp_mode_str);
        printf("[RDNA-PREFILL] active_backend=%s (requested=%s)\n", prefill_backend_name(pw.backend), pp_mode_str.c_str());
        st.reset(model);
        for (int pos0 = 0; pos0 < N; pos0 += pp_chunk) {
            int take = std::min(pp_chunk, N - pos0);
            dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + pos0, take, pos0, pos0 + take >= N);
        }
        HIP_CHECK(hipStreamSynchronize(st.stream));
        if (st.check_and_reset_cpu_moe_error()) {
            fprintf(stderr, "[PP-VERIFY] ERROR: Hybrid CPU MoE failure during batched prefill\n");
            HIP_CHECK(hipFree(d_ptoks));
            return 1;
        }
        std::vector<float> logits_pp(model.n_vocab);
        HIP_CHECK(hipMemcpy(logits_pp.data(), st.d_logits, model.n_vocab * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_ptoks));

        double max_d = 0.0, mean_d = 0.0, dot = 0.0, ns = 0.0, np = 0.0;
        for (int i = 0; i < model.n_vocab; ++i) {
            double a = (double)logits_seq[i], b = (double)logits_pp[i], d = fabs(b - a);
            max_d = std::max(max_d, d); mean_d += d;
            dot += a * b; ns += a * a; np += b * b;
        }
        mean_d /= model.n_vocab;
        double cos_sim = dot / (sqrt(ns * np) + 1e-12);
        int top_seq = (int)(std::max_element(logits_seq.begin(), logits_seq.end()) - logits_seq.begin());
        int top_pp  = (int)(std::max_element(logits_pp.begin(),  logits_pp.end())  - logits_pp.begin());
        if (model.is_minicpm5_moe) {
            double mean_tol = pw.use_i8 ? 0.45 : 0.55;
            double max_tol  = pw.use_i8 ? 3.00 : 3.50;
            bool ok = (cos_sim >= 0.990 && mean_d < mean_tol && max_d < max_tol);
            printf("PP_VERIFY(N=%d, kv=%s, backend=%s): top1_seq=%d (%.4f) vs top1_pp=%d (%.4f) | cos=%.5f full_vocab_max_diff=%.4f mean_diff=%.5f (mean<%.2f max<%.2f)  %s\n",
                   N, kv_str.c_str(), prefill_backend_name(pw.backend), top_seq, logits_seq[top_seq], top_pp, logits_pp[top_pp],
                   cos_sim, max_d, mean_d, mean_tol, max_tol, ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
        double tol = pw.use_fp8 ? 1.0 : (pw.use_i8 ? 0.50 : 0.35);
        bool ok = (top_seq == top_pp && max_d < tol);
        printf("PP_VERIFY(N=%d, kv=%s, backend=%s): top1_seq=%d (%.4f) vs top1_pp=%d (%.4f) | cos=%.5f full_vocab_max_diff=%.4f mean_diff=%.5f (tol=%.2f)  %s\n",
               N, kv_str.c_str(), prefill_backend_name(pw.backend), top_seq, logits_seq[top_seq], top_pp, logits_pp[top_pp], cos_sim, max_d, mean_d, tol,
               ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    // ---- Batched Prefill Benchmark (--pp N, e.g. --pp 512 or --pp 2048, optional --pp-mode / --pp-fp8) ----
    if (n_pp > 0) {
        int chunk = std::min(512, n_pp);
        int need_pp = (n_pp + KV_PAGE_SIZE) / KV_PAGE_SIZE + 4;
        if (need_pp > st.max_pages) {
            fprintf(stderr, "[PP-BENCH] ERROR: --pp %d requires %d KV pages > max_pages=%d\n", n_pp, need_pp, st.max_pages);
            return 1;
        }
        st.ensure_pages(need_pp);
        PrefillWorkspace pw;
        pw.init(model, st.stream, arch, chunk, pp_mode_str);
        printf("[RDNA-PREFILL] active_backend=%s (requested=%s)\n", prefill_backend_name(pw.backend), pp_mode_str.c_str());
        size_t vf_pp = 0, vt_pp = 0;
        HIP_CHECK(hipMemGetInfo(&vf_pp, &vt_pp));
        double pp_delta = (vram_free0 >= vf_pp) ? ((double)(vram_free0 - vf_pp) / (1024.0 * 1024.0)) : 0.0;
        printf("PREFILL_VRAM_REPORT(pp=%d, chunk=%d, kv=%s, fp8=%d): weights=%.2f MiB | kv=%.2f MiB | gdn=%.2f MiB | prefill_scratch=%.2f MiB | total_gpu_delta=%.2f MiB\n",
               n_pp, chunk, kv_str.c_str(), (int)pw.use_fp8, w_mib, kv_mib, gdn_mib, pw.total_bytes / (1024.0 * 1024.0), pp_delta);

        std::vector<int32_t> h_toks(n_pp);
        for (int i = 0; i < n_pp; ++i) h_toks[i] = 100 + (i * 131) % 30000;
        int32_t * d_toks = nullptr;
        HIP_CHECK(hipMalloc(&d_toks, n_pp * 4));
        HIP_CHECK(hipMemcpy(d_toks, h_toks.data(), n_pp * 4, hipMemcpyHostToDevice));

        auto run_pp_once = [&]() -> double {
            st.reset(model);
            HIP_CHECK(hipStreamSynchronize(st.stream));
            auto ts0 = std::chrono::high_resolution_clock::now();
            for (int pos0 = 0; pos0 < n_pp; pos0 += chunk) {
                int take = std::min(chunk, n_pp - pos0);
                bool is_last = (pos0 + take >= n_pp);
                dispatch_prefill_chunk(model, st, arch, pw, d_toks + pos0, take, pos0, is_last);
            }
            HIP_CHECK(hipStreamSynchronize(st.stream));
            if (st.check_and_reset_cpu_moe_error()) {
                fprintf(stderr, "[PP-BENCH] ERROR: Hybrid CPU MoE failure during batched prefill\n");
                return -1.0;
            }
            return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ts0).count();
        };
        if (run_pp_once() < 0.0 || run_pp_once() < 0.0) { HIP_CHECK(hipFree(d_toks)); return 1; }
        std::vector<double> tps;
        for (int r = 0; r < 5; ++r) {
            double dt = run_pp_once();
            if (dt < 0.0) { HIP_CHECK(hipFree(d_toks)); return 1; }
            double v = n_pp / dt; tps.push_back(v);
            printf("  PP Run %d (pp=%d, fp8=%d): %.4f s -> %.2f t/s\n", r + 1, n_pp, (int)pw.use_fp8, dt, v);
        }
        std::sort(tps.begin(), tps.end());
        printf("PP_BENCH_MEDIAN(pp=%d, kv=%s, fp8=%d): %.2f t/s\n", n_pp, kv_str.c_str(), (int)pw.use_fp8, tps[2]);
        if (profile_mode) {
            st.reset(model);
            PrefillProfile pp_prof;
            for (int pos0 = 0; pos0 < n_pp; pos0 += chunk) {
                int take = std::min(chunk, n_pp - pos0);
                dispatch_prefill_chunk(model, st, arch, pw, d_toks + pos0, take, pos0, pos0 + take >= n_pp, &pp_prof);
            }
            HIP_CHECK(hipStreamSynchronize(st.stream));
            if (st.check_and_reset_cpu_moe_error()) {
                fprintf(stderr, "[PP-PROFILE] ERROR: Hybrid CPU MoE failure during profiled prefill\n");
                HIP_CHECK(hipFree(d_toks));
                return 1;
            }
            float tot = pp_prof.embed_ms + pp_prof.norm_fwht_ms + pp_prof.qkv_gemm_ms + pp_prof.gdn_ab_ms +
                        pp_prof.gdn_rec_ms + pp_prof.fa_attn_ms + pp_prof.out_gemm_ms + pp_prof.ffn_gu_ms +
                        pp_prof.ffn_down_ms + pp_prof.lm_head_ms;
            printf("\n=== PREFILL STAGE PROFILE (pp=%d, backend=%s, total=%.2f ms -> %.1f t/s) ===\n",
                   n_pp, prefill_backend_name(pw.backend), tot, (n_pp * 1000.0f) / tot);
            printf("  embed:      %6.2f ms (%4.1f%%)\n", pp_prof.embed_ms,     100*pp_prof.embed_ms/tot);
            printf("  norm+fwht:  %6.2f ms (%4.1f%%)\n", pp_prof.norm_fwht_ms, 100*pp_prof.norm_fwht_ms/tot);
            printf("  qkv_gemm:   %6.2f ms (%4.1f%%)\n", pp_prof.qkv_gemm_ms,  100*pp_prof.qkv_gemm_ms/tot);
            printf("  gdn_ab:     %6.2f ms (%4.1f%%)\n", pp_prof.gdn_ab_ms,    100*pp_prof.gdn_ab_ms/tot);
            printf("  gdn_rec:    %6.2f ms (%4.1f%%)\n", pp_prof.gdn_rec_ms,   100*pp_prof.gdn_rec_ms/tot);
            printf("  fa_attn:    %6.2f ms (%4.1f%%)\n", pp_prof.fa_attn_ms,   100*pp_prof.fa_attn_ms/tot);
            printf("  out_gemm:   %6.2f ms (%4.1f%%)\n", pp_prof.out_gemm_ms,  100*pp_prof.out_gemm_ms/tot);
            printf("  ffn_gu:     %6.2f ms (%4.1f%%)\n", pp_prof.ffn_gu_ms,    100*pp_prof.ffn_gu_ms/tot);
            printf("  ffn_down:   %6.2f ms (%4.1f%%)\n", pp_prof.ffn_down_ms,  100*pp_prof.ffn_down_ms/tot);
            printf("  lm_head:    %6.2f ms (%4.1f%%)\n", pp_prof.lm_head_ms,   100*pp_prof.lm_head_ms/tot);
        }
        HIP_CHECK(hipFree(d_toks));
        if (!bench_mode) return 0;
    }

    if (!bench_mode) {
        if (prompt_tokens.empty()) prompt_tokens = {1};
        int n_prompt = (int)prompt_tokens.size();
        int need_pages = (n_prompt + n_predict + KV_PAGE_SIZE + 4) / KV_PAGE_SIZE;
        st.ensure_pages(need_pages);
        MTPWorkspace mw;
        if (mtp.loaded) {
            mw.init(model, st.n_gdn_layers, std::max(16, need_pages), std::max(need_pages + 64, 1024), st.kv_page_bytes(), use_fr_spec);
        }
        int32_t * d_ptoks = nullptr;
        HIP_CHECK(hipMalloc(&d_ptoks, n_prompt * 4));
        HIP_CHECK(hipMemcpy(d_ptoks, prompt_tokens.data(), n_prompt * 4, hipMemcpyHostToDevice));
        float * d_last_h = nullptr; // saves h_{n_prompt-1} for initial MTP draft!
        if (mtp.loaded) HIP_CHECK(hipMalloc(&d_last_h, (size_t)model.n_embd * 4));

        if (n_prompt >= 32) {
            int pp_chunk = std::min(512, n_prompt);
            PrefillWorkspace pw;
            pw.init(model, st.stream, arch, pp_chunk, pp_mode_str);
            for (int pos0 = 0; pos0 < n_prompt; pos0 += pp_chunk) {
                int take = std::min(pp_chunk, n_prompt - pos0);
                bool is_last_chunk = (pos0 + take >= n_prompt);
                dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + pos0, take, pos0, is_last_chunk);
                if (mtp.loaded) {
                    // Batched WMMA MTP KV warmup (+0.00 MiB VRAM, ~300x faster than sequential pairs!)
                    int n_warm = is_last_chunk ? (take - 1) : take;
                    if (n_warm > 0) {
                        dispatch_mtp_kv_prefill_chunk(model, mtp, st, arch, pw, mw,
                                                      d_ptoks + pos0 + 1, prompt_tokens.data() + pos0 + 1,
                                                      pw.d_x, n_warm, pos0);
                    }
                    if (is_last_chunk) {
                        HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(take - 1) * model.n_embd,
                                                 (size_t)model.n_embd * 4, hipMemcpyDeviceToDevice, st.stream));
                    }
                }
            }
            int32_t last_pos = n_prompt - 1;
            HIP_CHECK(hipMemcpyAsync(st.d_pos, &last_pos, 4, hipMemcpyHostToDevice, st.stream));
            argmax_stage1_kernel<<<256, 256, 0, st.stream>>>(st.d_logits, model.n_vocab, st.d_part_val, st.d_part_idx);
            argmax_stage2_kernel<<<1, 256, 0, st.stream>>>(st.d_part_val, st.d_part_idx, 256, st.d_tok, st.d_pos, st.d_out_toks, st.d_step, st.max_out_toks);
        } else {
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &prompt_tokens[0], 4, hipMemcpyHostToDevice, st.stream));
            for (int idx = 0; idx < n_prompt; ++idx) {
                bool is_last = (idx + 1 == n_prompt);
                dispatch_forward_pass(model, st, arch, is_last, is_last, nullptr);
                if (mtp.loaded) {
                    if (!is_last) {
                        int32_t nt = prompt_tokens[idx + 1], mp = idx;
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &nt, 4, hipMemcpyHostToDevice, st.stream));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, st.stream));
                        dispatch_mtp_step(model, mtp, st, arch, mw, st.d_x, 1, false);
                    } else {
                        HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * 4, hipMemcpyDeviceToDevice, st.stream));
                    }
                }
                if (!is_last) advance_pos_only_kernel<<<1, 1, 0, st.stream>>>(d_ptoks, idx + 1, st.d_tok, st.d_pos);
            }
        }
        HIP_CHECK(hipStreamSynchronize(st.stream));
        HIP_CHECK(hipFree(d_ptoks));
        if (st.check_and_reset_cpu_moe_error()) {
            if (d_last_h) HIP_CHECK(hipFree(d_last_h));
            fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during prompt prefill; aborting.\n");
            return 1;
        }
        st.flush_prefill_moe_promotions(model);
        st.flush_decode_moe_promotions(model, 16);

        std::vector<float> logits_h(model.n_vocab);
        HIP_CHECK(hipMemcpy(logits_h.data(), st.d_logits, model.n_vocab * 4, hipMemcpyDeviceToHost));
        if (!dump_logits_path.empty()) {
            FILE * lf = fopen(dump_logits_path.c_str(), "wb");
            if (lf) { fwrite(logits_h.data(), 4, model.n_vocab, lf); fclose(lf); }
        }
        std::vector<int> idx_top(model.n_vocab); std::iota(idx_top.begin(), idx_top.end(), 0);
        std::partial_sort(idx_top.begin(), idx_top.begin() + 5, idx_top.end(), [&](int a, int b) { return logits_h[a] > logits_h[b]; });
        printf("STEP0_TOP5:");
        for (int k = 0; k < 5; ++k) printf(" %d:%.4f", idx_top[k], logits_h[idx_top[k]]);
        printf("\n");

        if (!no_eos_stop) {
            auto add_stop = [&](int id) {
                if (id >= 0 && std::find(stop_ids.begin(), stop_ids.end(), id) == stop_ids.end())
                    stop_ids.push_back(id);
            };
            add_stop(model.eos_token_id);
            add_stop(model.eot_token_id);
        }
        auto is_stop_tok = [&](int32_t t) -> bool {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };

        int32_t * h_tok_pin = nullptr;
        if (!stop_ids.empty() && !mtp.loaded) HIP_CHECK(hipHostMalloc(&h_tok_pin, 4));
        int32_t first_tok = -1;
        HIP_CHECK(hipMemcpy(&first_tok, st.d_tok, 4, hipMemcpyDeviceToHost));

        int n_emitted = 0;
        int decode_steps = 0;
        int stopped_eos_id = -1;
        bool cli_moe_failed = false;
        double dt = 0.0;
        std::vector<int32_t> out_toks;

        if (!stop_ids.empty() && is_stop_tok(first_tok)) {
            stopped_eos_id = first_tok;
            n_emitted = 0;
        } else if (mtp.loaded && mtp_k >= 3) {
            // ---- Lossless MTP3 (K=3) + Chained 2-Step Graphed Speculative Decode Loop ----
            out_toks.reserve(n_predict);
            if (n_predict > 0) { out_toks.push_back(first_tok); n_emitted = 1; }
            if (n_emitted < n_predict) {
                if (use_graph) {
                    capture_trunk_k3_graph(model, st, arch, mw);
                    capture_mtp3_graphs(model, mtp, st, arch, mw);
                }

                // Initial 2-step MTP draft from (h_{n_prompt-1}, first_tok) at mtp_pos = n_prompt - 1
                int32_t cur_tok = first_tok;
                int32_t trunk_pos = n_prompt;
                int32_t init_mp = n_prompt - 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &cur_tok, 4, hipMemcpyHostToDevice, st.stream));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &init_mp, 4, hipMemcpyHostToDevice, st.stream));
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, mw.d_mtp_draft + 0);
                mtp_chain_draft2_setup_kernel<<<1, 1, 0, st.stream>>>(mw.d_mtp_draft + 0, mw.d_mtp_pos2 + 0, mw.d_mtp_toks2, mw.d_mtp_pos2);
                dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2, 1, true, mw.d_mtp_draft + 1);
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, st.stream));
                HIP_CHECK(hipStreamSynchronize(st.stream));
                int32_t d1 = mw.h_pair_pin[3], d2 = mw.h_pair_pin[4];

                int mtp_steps = 0, d1_acc = 0, d2_acc = 0, toks_gen = 0;
                auto tg0 = std::chrono::high_resolution_clock::now();
                while (n_emitted < n_predict) {
                    int32_t in_toks[3] = { cur_tok, d1, d2 };
                    int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, st.stream));
                    else dispatch_trunk_k3_verify(model, st, arch, mw);
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) { cli_moe_failed = true; break; }

                    int32_t tv0 = mw.h_pair_pin[0], tv1 = mw.h_pair_pin[1], tb = mw.h_pair_pin[2];
                    int n_acc = (tv0 != d1) ? 0 : ((tv1 != d2) ? 1 : 2);
                    mtp_steps++;
                    if (n_acc >= 1) d1_acc++;
                    if (n_acc == 2) d2_acc++;

                    toks_gen++;
                    if (!stop_ids.empty() && is_stop_tok(tv0)) { stopped_eos_id = tv0; break; }
                    out_toks.push_back(tv0); n_emitted++;
                    if (n_emitted >= n_predict) break;

                    if (n_acc >= 1) {
                        toks_gen++;
                        if (!stop_ids.empty() && is_stop_tok(tv1)) { stopped_eos_id = tv1; break; }
                        out_toks.push_back(tv1); n_emitted++;
                        if (n_emitted >= n_predict) break;
                    }
                    if (n_acc == 2) {
                        toks_gen++;
                        if (!stop_ids.empty() && is_stop_tok(tb)) { stopped_eos_id = tb; break; }
                        out_toks.push_back(tb); n_emitted++;
                        if (n_emitted >= n_predict) break;
                    }

                    int32_t mt[3] = { tv0, tv1, tb };
                    int32_t mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) {
                        hipGraphExec_t ge = (n_acc == 2) ? mw.graph_mtp3_acc2_exec : ((n_acc == 1) ? mw.graph_mtp3_acc1_exec : mw.graph_mtp3_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge, st.stream));
                    } else {
                        dispatch_mtp3_commit_and_draft_greedy(model, mtp, st, arch, mw, n_acc);
                    }
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    d1 = mw.h_pair_pin[3]; d2 = mw.h_pair_pin[4];
                    cur_tok = (n_acc == 2) ? tb : ((n_acc == 1) ? tv1 : tv0);
                    trunk_pos += (n_acc + 1);
                }
                dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
                decode_steps = toks_gen;
                printf("MTP3_STATS(steps=%d, d1_acc=%d [%.1f%%], d2_cond=%d/%d [%.1f%%], avg_draft_acc=%.1f%%, mean_toks_per_step=%.3f, ms_per_step=%.2f)\n",
                       mtp_steps, d1_acc, mtp_steps > 0 ? (100.0 * d1_acc / mtp_steps) : 0.0,
                       d2_acc, d1_acc, d1_acc > 0 ? (100.0 * d2_acc / d1_acc) : 0.0,
                       mtp_steps > 0 ? (50.0 * (d1_acc + d2_acc) / mtp_steps) : 0.0,
                       mtp_steps > 0 ? ((double)toks_gen / mtp_steps) : 0.0,
                       mtp_steps > 0 ? (1000.0 * dt / mtp_steps) : 0.0);
            }
        } else if (mtp.loaded) {
            // ---- Lossless MTP2 + Fused Single-Weight-Read K=2 Speculative Decode Loop ----
            out_toks.reserve(n_predict);
            if (n_predict > 0) { out_toks.push_back(first_tok); n_emitted = 1; }
            if (n_emitted < n_predict) {
                if (use_graph) {
                    capture_trunk_k2_graph(model, st, arch, mw);
                    capture_mtp_graphs(model, mtp, st, arch, mw);
                }

                // Initial MTP draft from (h_{n_prompt-1}, first_tok) at mtp_pos = n_prompt - 1
                int32_t cur_tok = first_tok;
                int32_t trunk_pos = n_prompt;
                int32_t init_mp = n_prompt - 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &cur_tok, 4, hipMemcpyHostToDevice, st.stream));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &init_mp, 4, hipMemcpyHostToDevice, st.stream));
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true);
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
                HIP_CHECK(hipStreamSynchronize(st.stream));
                int32_t draft_tok = mw.h_pair_pin[2];

                int mtp_steps = 0, mtp_accepted = 0, toks_gen = 0;
                auto tg0 = std::chrono::high_resolution_clock::now();
                while (n_emitted < n_predict) {
                    int32_t in_toks[2] = { cur_tok, draft_tok };
                    int32_t in_pos[2]  = { trunk_pos, trunk_pos + 1 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 8, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  8, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_k2_exec, st.stream));
                    else dispatch_trunk_k2_verify(model, st, arch, mw);
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 8, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) { cli_moe_failed = true; break; }

                    int32_t tok_verify = mw.h_pair_pin[0];
                    int32_t tok_bonus  = mw.h_pair_pin[1];
                    mtp_steps++;

                    if (tok_verify == draft_tok) {
                        mtp_accepted++;
                        toks_gen++;
                        if (!stop_ids.empty() && is_stop_tok(tok_verify)) { stopped_eos_id = tok_verify; break; }
                        out_toks.push_back(tok_verify); n_emitted++;
                        if (n_emitted >= n_predict) break;

                        toks_gen++;
                        if (!stop_ids.empty() && is_stop_tok(tok_bonus)) { stopped_eos_id = tok_bonus; break; }
                        out_toks.push_back(tok_bonus); n_emitted++;
                        if (n_emitted >= n_predict) break;

                        int32_t mt[2] = { tok_verify, tok_bonus };
                        int32_t mp[2] = { trunk_pos, trunk_pos + 1 };
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, 8, hipMemcpyHostToDevice, st.stream));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, 8, hipMemcpyHostToDevice, st.stream));
                        if (use_graph) {
                            HIP_CHECK(hipGraphLaunch(mw.graph_mtp_acc_exec, st.stream));
                        } else {
                            dispatch_gdn_commit(model, st, mw, 1, st.stream);
                            dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 2, true);
                        }
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
                        HIP_CHECK(hipStreamSynchronize(st.stream));
                        draft_tok = mw.h_pair_pin[2];
                        cur_tok = tok_bonus;
                        trunk_pos += 2;
                    } else {
                        toks_gen++;
                        if (!stop_ids.empty() && is_stop_tok(tok_verify)) { stopped_eos_id = tok_verify; break; }
                        out_toks.push_back(tok_verify); n_emitted++;
                        if (n_emitted >= n_predict) break;

                        int32_t mt = tok_verify, mp = trunk_pos;
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, st.stream));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, st.stream));
                        if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_rej_exec, st.stream));
                        else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, true);
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
                        HIP_CHECK(hipStreamSynchronize(st.stream));
                        draft_tok = mw.h_pair_pin[2];
                        cur_tok = tok_verify;
                        trunk_pos += 1;
                    }
                }
                dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
                decode_steps = toks_gen;
                printf("MTP_STATS(steps=%d, accepted=%d, accept_rate=%.1f%%, mean_toks_per_step=%.3f, ms_per_step=%.2f)\n",
                       mtp_steps, mtp_accepted,
                       mtp_steps > 0 ? (100.0 * mtp_accepted / mtp_steps) : 0.0,
                       mtp_steps > 0 ? ((double)toks_gen / mtp_steps) : 0.0,
                       mtp_steps > 0 ? (1000.0 * dt / mtp_steps) : 0.0);
            }
        } else {
            n_emitted = (n_predict > 0) ? 1 : 0;
            if (use_graph) capture_decode_graph(model, st, arch, true);
            st.wake_cpu_moe();
            auto tg0 = std::chrono::high_resolution_clock::now();
            if (stop_ids.empty()) {
                for (int si = 1; si < n_predict; ++si) {
                    if (use_graph) HIP_CHECK(hipGraphLaunch(st.graph_exec, st.stream));
                    else dispatch_forward_pass(model, st, arch, true, true, nullptr);
                    if (st.has_dynamic_moe_cache() && ((si & 7) == 0)) {
                        HIP_CHECK(hipStreamSynchronize(st.stream));
                        if (st.check_and_reset_cpu_moe_error()) { cli_moe_failed = true; break; }
                        st.flush_decode_moe_promotions(model);
                    }
                }
                if (!cli_moe_failed) {
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) {
                        cli_moe_failed = true;
                    } else {
                        st.flush_decode_moe_promotions(model);
                        n_emitted = n_predict;
                        decode_steps = std::max(0, n_predict - 1);
                    }
                }
            } else {
                for (int si = 1; si < n_predict; ++si) {
                    if (use_graph) HIP_CHECK(hipGraphLaunch(st.graph_exec, st.stream));
                    else dispatch_forward_pass(model, st, arch, true, true, nullptr);
                    HIP_CHECK(hipMemcpyAsync(h_tok_pin, st.d_tok, 4, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) { cli_moe_failed = true; break; }
                    st.flush_decode_moe_promotions(model);
                    decode_steps++;
                    if (is_stop_tok(*h_tok_pin)) {
                        stopped_eos_id = *h_tok_pin;
                        break;
                    }
                    n_emitted++;
                }
            }
            dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        }
        if (d_last_h) HIP_CHECK(hipFree(d_last_h));
        if (h_tok_pin) HIP_CHECK(hipHostFree(h_tok_pin));
        if (cli_moe_failed) {
            fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during decode; aborting.\n");
            return 1;
        }

        if (!mtp.loaded) {
            int n_copy = std::min(n_emitted, st.max_out_toks);
            out_toks.resize(n_copy);
            if (n_copy > 0) HIP_CHECK(hipMemcpy(out_toks.data(), st.d_out_toks, (size_t)n_copy * 4, hipMemcpyDeviceToHost));
            n_emitted = n_copy;
        }
        printf("GENERATED_TOKENS(%d):", n_emitted);
        for (int i = 0; i < n_emitted; ++i) printf("%s%d", i ? "," : " ", out_toks[i]);
        if (stopped_eos_id >= 0) printf("\nSTOP_REASON: eos(id=%d)\n", stopped_eos_id);
        else printf("\nSTOP_REASON: length\n");
        printf("DECODE_SPEED: %d toks in %.4f s -> %.2f t/s (graph=%d, mtp=%d)\n",
               std::max(1, decode_steps), dt, (decode_steps > 0 && dt > 0.0 ? decode_steps / dt : 0.0), (int)use_graph, (int)mtp.loaded);
        st.print_moe_cache_stats();
    } else if (mtp.loaded) {
        // ---- MTP2 Speculative Decode Benchmark (--bench --mtp <mtp.gguf> [--tokens "..."] [--n-gen 128]) ----
        if (prompt_tokens.empty()) prompt_tokens = {9707,11,358,1079,264,5629,11017,13,358,646,1492,498,448,3897,323,2038,13,198,60,198,510,2208,29,198};
        int n_prompt = (int)prompt_tokens.size();
        int need_pages = (n_prompt + n_gen + KV_PAGE_SIZE + 4) / KV_PAGE_SIZE;
        st.ensure_pages(need_pages);
        MTPWorkspace mw;
        mw.init(model, st.n_gdn_layers, std::max(16, need_pages), std::max(need_pages + 64, 1024), st.kv_page_bytes(), use_fr_spec);
        int32_t * d_ptoks = nullptr;
        float * d_last_h = nullptr;
        HIP_CHECK(hipMalloc(&d_ptoks, n_prompt * 4));
        HIP_CHECK(hipMalloc(&d_last_h, (size_t)model.n_embd * 4));
        HIP_CHECK(hipMemcpy(d_ptoks, prompt_tokens.data(), n_prompt * 4, hipMemcpyHostToDevice));

        st.reset(model);
        if (n_prompt >= 32) {
            int pp_chunk = std::min(512, n_prompt);
            PrefillWorkspace pw;
            pw.init(model, st.stream, arch, pp_chunk, pp_mode_str);
            for (int pos0 = 0; pos0 < n_prompt; pos0 += pp_chunk) {
                int take = std::min(pp_chunk, n_prompt - pos0);
                bool is_last_chunk = (pos0 + take >= n_prompt);
                dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + pos0, take, pos0, is_last_chunk);
                int n_warm = is_last_chunk ? (take - 1) : take;
                if (n_warm > 0) {
                    dispatch_mtp_kv_prefill_chunk(model, mtp, st, arch, pw, mw,
                                                  d_ptoks + pos0 + 1, prompt_tokens.data() + pos0 + 1,
                                                  pw.d_x, n_warm, pos0);
                }
                if (is_last_chunk) {
                    HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(take - 1) * model.n_embd,
                                             (size_t)model.n_embd * 4, hipMemcpyDeviceToDevice, st.stream));
                }
            }
            argmax_stage1_kernel<<<256, 256, 0, st.stream>>>(st.d_logits, model.n_vocab, st.d_part_val, st.d_part_idx);
            argmax_stage2_kernel<<<1, 256, 0, st.stream>>>(st.d_part_val, st.d_part_idx, 256, st.d_tok, st.d_pos, nullptr, nullptr);
        } else {
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &prompt_tokens[0], 4, hipMemcpyHostToDevice, st.stream));
            for (int idx = 0; idx < n_prompt; ++idx) {
                bool is_last = (idx + 1 == n_prompt);
                dispatch_forward_pass(model, st, arch, false, is_last, nullptr);
                if (!is_last) {
                    int32_t nt = prompt_tokens[idx + 1], mp = idx;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &nt, 4, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, st.stream));
                    dispatch_mtp_step(model, mtp, st, arch, mw, st.d_x, 1, false);
                    advance_pos_only_kernel<<<1, 1, 0, st.stream>>>(d_ptoks, idx + 1, st.d_tok, st.d_pos);
                } else {
                    HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * 4, hipMemcpyDeviceToDevice, st.stream));
                }
            }
        }
        HIP_CHECK(hipStreamSynchronize(st.stream));
        HIP_CHECK(hipFree(d_ptoks));
        if (st.check_and_reset_cpu_moe_error()) {
            if (d_last_h) HIP_CHECK(hipFree(d_last_h));
            fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during prompt prefill; aborting.\n");
            return 1;
        }
        st.flush_prefill_moe_promotions(model);
        st.flush_decode_moe_promotions(model, 16);

        int32_t first_tok = -1;
        HIP_CHECK(hipMemcpy(&first_tok, st.d_tok, 4, hipMemcpyDeviceToHost));
        int32_t init_mp = n_prompt - 1;
        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &first_tok, 4, hipMemcpyHostToDevice, st.stream));
        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &init_mp,   4, hipMemcpyHostToDevice, st.stream));
        dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, mw.d_mtp_draft + 0);
        int32_t init_draft = 0, init_draft2 = 0;
        if (mtp_k >= 3) {
            mtp_chain_draft2_setup_kernel<<<1, 1, 0, st.stream>>>(mw.d_mtp_draft + 0, mw.d_mtp_pos2 + 0, mw.d_mtp_toks2, mw.d_mtp_pos2);
            dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2, 1, true, mw.d_mtp_draft + 1);
            HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, st.stream));
            HIP_CHECK(hipStreamSynchronize(st.stream));
            init_draft = mw.h_pair_pin[3]; init_draft2 = mw.h_pair_pin[4];
        } else {
            HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
            HIP_CHECK(hipStreamSynchronize(st.stream));
            init_draft = mw.h_pair_pin[2];
        }
        HIP_CHECK(hipFree(d_last_h));

        if (use_graph) {
            if (mtp_k >= 3) {
                capture_trunk_k3_graph(model, st, arch, mw);
                capture_mtp3_graphs(model, mtp, st, arch, mw);
            } else {
                capture_trunk_k2_graph(model, st, arch, mw);
                capture_mtp_graphs(model, mtp, st, arch, mw);
            }
        }
        std::vector<uint8_t> h_gdn_snap;
        st.snapshot_gdn_to_host(h_gdn_snap);

        if (mtp_k >= 3) {
            auto run_mtp3_window = [&](int & out_steps, int & out_d1, int & out_d2, int & out_toks) -> double {
                st.restore_gdn_from_host(h_gdn_snap);
                HIP_CHECK(hipStreamSynchronize(st.stream));
                int32_t cur_tok = first_tok, d1 = init_draft, d2 = init_draft2, trunk_pos = n_prompt;
                int steps = 0, a1 = 0, a2 = 0, toks = 0;
                auto ts0 = std::chrono::high_resolution_clock::now();
                while (toks < n_gen) {
                    int32_t in_toks[3] = { cur_tok, d1, d2 };
                    int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, st.stream));
                    else dispatch_trunk_k3_verify(model, st, arch, mw);
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) return -1.0;
                    int32_t tv0 = mw.h_pair_pin[0], tv1 = mw.h_pair_pin[1], tb = mw.h_pair_pin[2];
                    int n_acc = (tv0 != d1) ? 0 : ((tv1 != d2) ? 1 : 2);
                    steps++;
                    if (n_acc >= 1) a1++;
                    if (n_acc == 2) a2++;
                    toks += std::min(n_acc + 1, n_gen - toks);
                    if (toks >= n_gen) break;

                    int32_t mt[3] = { tv0, tv1, tb };
                    int32_t mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) {
                        hipGraphExec_t ge = (n_acc == 2) ? mw.graph_mtp3_acc2_exec : ((n_acc == 1) ? mw.graph_mtp3_acc1_exec : mw.graph_mtp3_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge, st.stream));
                    } else {
                        dispatch_mtp3_commit_and_draft_greedy(model, mtp, st, arch, mw, n_acc);
                    }
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    d1 = mw.h_pair_pin[3]; d2 = mw.h_pair_pin[4];
                    cur_tok = (n_acc == 2) ? tb : ((n_acc == 1) ? tv1 : tv0);
                    trunk_pos += (n_acc + 1);
                }
                out_steps = steps; out_d1 = a1; out_d2 = a2; out_toks = toks;
                return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ts0).count();
            };
            int ws = 0, w1 = 0, w2 = 0, wt = 0;
            if (run_mtp3_window(ws, w1, w2, wt) < 0.0) {
                fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during MTP3 bench warmup; aborting.\n");
                return 1;
            }
            std::vector<double> tps;
            double last_d1 = 0.0, last_d2c = 0.0, last_avg = 0.0;
            for (int r = 0; r < 3; ++r) {
                int s_cnt = 0, a1_cnt = 0, a2_cnt = 0, t_cnt = 0;
                double dt_r = run_mtp3_window(s_cnt, a1_cnt, a2_cnt, t_cnt);
                if (dt_r < 0.0) {
                    fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during MTP3 bench run %d; aborting.\n", r + 1);
                    return 1;
                }
                double v = t_cnt / dt_r; tps.push_back(v);
                last_d1  = s_cnt > 0 ? (100.0 * a1_cnt / s_cnt) : 0.0;
                last_d2c = a1_cnt > 0 ? (100.0 * a2_cnt / a1_cnt) : 0.0;
                last_avg = s_cnt > 0 ? (50.0 * (a1_cnt + a2_cnt) / s_cnt) : 0.0;
                printf("  MTP3 Run %d (prompt=%d, toks=%d, steps=%d, d1=%.1f%%, d2_cond=%.1f%%, avg_acc=%.1f%%, ms/step=%.2f): %.4f s -> %.2f t/s\n",
                       r + 1, n_prompt, t_cnt, s_cnt, last_d1, last_d2c, last_avg, s_cnt > 0 ? 1000.0 * dt_r / s_cnt : 0.0, dt_r, v);
            }
            std::sort(tps.begin(), tps.end());
            printf("MTP3_BENCH_MEDIAN(prompt=%d, n_gen=%d, kv=%s, graph=%d, d1=%.1f%%, d2_cond=%.1f%%, avg_acc=%.1f%%): %.2f t/s\n",
                   n_prompt, n_gen, kv_str.c_str(), (int)use_graph, last_d1, last_d2c, last_avg, tps[1]);
        } else {
        auto run_mtp_window = [&](int & out_steps, int & out_acc, int & out_toks) -> double {
            st.restore_gdn_from_host(h_gdn_snap);
            HIP_CHECK(hipStreamSynchronize(st.stream));
            int32_t cur_tok = first_tok, draft_tok = init_draft, trunk_pos = n_prompt;
            int steps = 0, acc = 0, toks = 0;
            auto ts0 = std::chrono::high_resolution_clock::now();
            while (toks < n_gen) {
                int32_t in_toks[2] = { cur_tok, draft_tok };
                int32_t in_pos[2]  = { trunk_pos, trunk_pos + 1 };
                HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 8, hipMemcpyHostToDevice, st.stream));
                HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  8, hipMemcpyHostToDevice, st.stream));
                if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_k2_exec, st.stream));
                else dispatch_trunk_k2_verify(model, st, arch, mw);
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 8, hipMemcpyDeviceToHost, st.stream));
                HIP_CHECK(hipStreamSynchronize(st.stream));
                if (st.check_and_reset_cpu_moe_error()) return -1.0;
                int32_t tv = mw.h_pair_pin[0], tb = mw.h_pair_pin[1];
                steps++;
                if (tv == draft_tok) {
                    acc++;
                    toks += std::min(2, n_gen - toks);
                    if (toks >= n_gen) break;
                    int32_t mt[2] = { tv, tb }, mp[2] = { trunk_pos, trunk_pos + 1 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, 8, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, 8, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_acc_exec, st.stream));
                    else {
                        dispatch_gdn_commit(model, st, mw, 1, st.stream);
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 2, true);
                    }
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    draft_tok = mw.h_pair_pin[2]; cur_tok = tb; trunk_pos += 2;
                } else {
                    toks += 1;
                    if (toks >= n_gen) break;
                    int32_t mt = tv, mp = trunk_pos;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, st.stream));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, st.stream));
                    if (use_graph) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_rej_exec, st.stream));
                    else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, true);
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, st.stream));
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    draft_tok = mw.h_pair_pin[2]; cur_tok = tv; trunk_pos += 1;
                }
            }
            out_steps = steps; out_acc = acc; out_toks = toks;
            return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ts0).count();
        };
        int ws = 0, wa = 0, wt = 0;
        if (run_mtp_window(ws, wa, wt) < 0.0) {
            fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during MTP2 bench warmup; aborting.\n");
            return 1;
        }
        std::vector<double> tps;
        double last_acc = 0.0;
        for (int r = 0; r < 3; ++r) {
            int s_cnt = 0, a_cnt = 0, t_cnt = 0;
            double dt_r = run_mtp_window(s_cnt, a_cnt, t_cnt);
            if (dt_r < 0.0) {
                fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during MTP2 bench run %d; aborting.\n", r + 1);
                return 1;
            }
            double v = t_cnt / dt_r; tps.push_back(v);
            last_acc = s_cnt > 0 ? (100.0 * a_cnt / s_cnt) : 0.0;
            printf("  MTP Run %d (prompt=%d, toks=%d, steps=%d, acc=%.1f%%, ms/step=%.2f): %.4f s -> %.2f t/s\n",
                   r + 1, n_prompt, t_cnt, s_cnt, last_acc, s_cnt > 0 ? 1000.0 * dt_r / s_cnt : 0.0, dt_r, v);
        }
        std::sort(tps.begin(), tps.end());
        printf("MTP_BENCH_MEDIAN(prompt=%d, n_gen=%d, kv=%s, graph=%d, acc=%.1f%%): %.2f t/s\n",
               n_prompt, n_gen, kv_str.c_str(), (int)use_graph, last_acc, tps[1]);
        }
    } else {
        st.ensure_pages((depth + n_gen + KV_PAGE_SIZE) / KV_PAGE_SIZE + 4);
        if (use_graph) capture_decode_graph(model, st, arch, false);
        // Fill real KV + GDN state up to `depth`.
        // Default for depth > 512: run real 512-tok prefill (chunk=256 to minimize VRAM spike), free scratch,
        // then tile those 32 authentic quantized KV pages across remaining pages (zero-padding avoided!).
        // Pass --bench-real-fill to force full O(depth^2) prefill over all `depth` tokens.
        st.reset(model);
        auto tf0 = std::chrono::high_resolution_clock::now();
        if (depth >= 64) {
            bool use_tiled = (!bench_real_fill && depth > 512);
            int seed_toks = use_tiled ? 512 : depth;
            int chunk = use_tiled ? 256 : std::min(512, seed_toks);
            std::vector<int32_t> h_dtoks(seed_toks);
            for (int i = 0; i < seed_toks; ++i) h_dtoks[i] = 100 + (i * 131) % 30000;
            int32_t * d_dtoks = nullptr;
            HIP_CHECK(hipMalloc(&d_dtoks, (size_t)seed_toks * 4));
            HIP_CHECK(hipMemcpy(d_dtoks, h_dtoks.data(), (size_t)seed_toks * 4, hipMemcpyHostToDevice));
            {
                PrefillWorkspace pw_fill;
                pw_fill.init(model, st.stream, arch, chunk, pp_mode_str);
                for (int pos0 = 0; pos0 < seed_toks; pos0 += chunk) {
                    int take = std::min(chunk, seed_toks - pos0);
                    dispatch_prefill_chunk(model, st, arch, pw_fill, d_dtoks + pos0, take, pos0, false);
                }
                HIP_CHECK(hipStreamSynchronize(st.stream));
                if (st.check_and_reset_cpu_moe_error()) {
                    HIP_CHECK(hipFree(d_dtoks));
                    fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during bench prefill; aborting.\n");
                    return 1;
                }
            }
            HIP_CHECK(hipFree(d_dtoks));
            st.flush_prefill_moe_promotions(model);
            if (use_tiled) {
                int seed_pages = seed_toks / KV_PAGE_SIZE; // 32 authentic quantized pages
                int need_pages = (depth + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
                size_t pbytes = st.kv_page_bytes();
                for (int fi = 0; fi < st.n_fa_layers; ++fi) {
                    bool contig = (need_pages <= (int)st.h_pages[fi].size()) &&
                                  (st.h_pages[fi][need_pages - 1] == st.h_pages[fi][0] + (size_t)(need_pages - 1) * pbytes);
                    if (contig) {
                        int filled = seed_pages;
                        while (filled < need_pages) {
                            int copy_p = std::min(filled, need_pages - filled);
                            HIP_CHECK(hipMemcpyAsync(st.h_pages[fi][filled], st.h_pages[fi][0],
                                                     (size_t)copy_p * pbytes, hipMemcpyDeviceToDevice, st.stream));
                            filled += copy_p;
                        }
                    } else {
                        for (int p = seed_pages; p < need_pages; ++p) {
                            HIP_CHECK(hipMemcpyAsync(st.h_pages[fi][p], st.h_pages[fi][p % seed_pages],
                                                     pbytes, hipMemcpyDeviceToDevice, st.stream));
                        }
                    }
                }
                HIP_CHECK(hipStreamSynchronize(st.stream));
            }
            double fill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tf0).count();
            printf("BENCH_FILL(depth=%d, mode=%s, seed_toks=%d, fill_s=%.3f)\n",
                   depth, use_tiled ? "real_512_tiled_kv" : "full_prefill", seed_toks, fill_s);
        } else {
            int init_tok = 1;
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &init_tok, 4, hipMemcpyHostToDevice, st.stream));
            st.wake_cpu_moe();
            for (int t = 0; t < depth; ++t) {
                if (use_graph) HIP_CHECK(hipGraphLaunch(st.graph_exec, st.stream));
                else dispatch_forward_pass(model, st, arch, false, true, nullptr);
            }
            HIP_CHECK(hipStreamSynchronize(st.stream));
        }
        // Snapshot GDN state slabs in HOST RAM (saves ~150 MiB GPU VRAM during --bench!)
        std::vector<uint8_t> h_gdn_snap;
        st.snapshot_gdn_to_host(h_gdn_snap);
        auto restore_depth_state = [&](int seed_tok) {
            st.restore_gdn_from_host(h_gdn_snap);
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &seed_tok, 4, hipMemcpyHostToDevice, st.stream));
            HIP_CHECK(hipMemcpyAsync(st.d_pos, &depth, 4, hipMemcpyHostToDevice, st.stream));
            HIP_CHECK(hipStreamSynchronize(st.stream));
        };
        auto run_gen_window = [&](int seed_tok) -> double {
            restore_depth_state(seed_tok);
            st.wake_cpu_moe();
            auto ts0 = std::chrono::high_resolution_clock::now();
            for (int t = 0; t < n_gen; ++t) {
                if (use_graph) HIP_CHECK(hipGraphLaunch(st.graph_exec, st.stream));
                else dispatch_forward_pass(model, st, arch, false, true, nullptr);
                if (st.has_dynamic_moe_cache() && ((t & 7) == 7)) {
                    HIP_CHECK(hipStreamSynchronize(st.stream));
                    if (st.check_and_reset_cpu_moe_error()) return -1.0;
                    st.flush_decode_moe_promotions(model);
                }
            }
            HIP_CHECK(hipStreamSynchronize(st.stream));
            if (st.check_and_reset_cpu_moe_error()) return -1.0;
            st.flush_decode_moe_promotions(model);
            return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ts0).count();
        };
        if (run_gen_window(1) < 0.0 || run_gen_window(2) < 0.0) {
            fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during bench warmup; aborting.\n");
            return 1;
        }
        if (st.cpu_moe) st.cpu_moe->reset_stats();
        std::vector<double> tps;
        for (int r = 0; r < 3; ++r) {
            double dt = run_gen_window(100 + r);
            if (dt < 0.0) {
                fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during bench run %d; aborting.\n", r + 1);
                return 1;
            }
            double v = n_gen / dt; tps.push_back(v);
            printf("  Run %d (depth=%d, n_gen=%d): %.4f s -> %.2f t/s\n", r + 1, depth, n_gen, dt, v);
        }
        std::sort(tps.begin(), tps.end());
        printf("BENCH_MEDIAN(depth=%d, n_gen=%d, kv=%s, graph=%d): %.2f t/s\n", depth, n_gen, kv_str.c_str(), (int)use_graph, tps[1]);
        st.print_moe_cache_stats();
        if (profile_mode) {
            restore_depth_state(42);
            StageProfile prof;
            dispatch_forward_pass(model, st, arch, false, true, &prof);
            HIP_CHECK(hipStreamSynchronize(st.stream));
            if (st.check_and_reset_cpu_moe_error()) {
                fprintf(stderr, "[RDNA-CLI] ERROR: Hybrid CPU+GPU MoE mailbox error during profile; aborting.\n");
                return 1;
            }
            float tot = prof.embed_us + prof.norm_fwht_us + prof.qkv_us + prof.gdn_us + prof.fa_us +
                        prof.out_proj_us + prof.ffn_gu_us + prof.ffn_down_us + prof.lm_head_us + prof.argmax_us;
            printf("\n=== 1-TOKEN END-TO-END STAGE PROFILE (depth=%d, total=%.1f us -> %.1f t/s ungraphed) ===\n", depth, tot, 1e6f / tot);
            printf("  embed:      %7.1f us (%4.1f%%)\n", prof.embed_us,     100*prof.embed_us/tot);
            printf("  norm+fwht:  %7.1f us (%4.1f%%)\n", prof.norm_fwht_us, 100*prof.norm_fwht_us/tot);
            printf("  qkv_gemv:   %7.1f us (%4.1f%%)\n", prof.qkv_us,       100*prof.qkv_us/tot);
            printf("  gdn_ops:    %7.1f us (%4.1f%%)\n", prof.gdn_us,       100*prof.gdn_us/tot);
            printf("  fa_ops:     %7.1f us (%4.1f%%)\n", prof.fa_us,        100*prof.fa_us/tot);
            printf("  out_proj:   %7.1f us (%4.1f%%)\n", prof.out_proj_us,  100*prof.out_proj_us/tot);
            printf("  ffn_gu:     %7.1f us (%4.1f%%)\n", prof.ffn_gu_us,    100*prof.ffn_gu_us/tot);
            printf("  ffn_down:   %7.1f us (%4.1f%%)\n", prof.ffn_down_us,  100*prof.ffn_down_us/tot);
            printf("  lm_head:    %7.1f us (%4.1f%%)\n", prof.lm_head_us,   100*prof.lm_head_us/tot);
            printf("  argmax:     %7.1f us (%4.1f%%)\n", prof.argmax_us,    100*prof.argmax_us/tot);
        }
    }
    return 0;
}
