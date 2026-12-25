#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"

// ============================================================================
// Lossless MTP2 Speculative Decoding + Fused Single-Weight-Read K=2 Decode
//
// Key properties:
//   1. 100% mathematically greedy-equivalent to single-token K=1 decode!
//   2. Fused K=2 GEMV reads every compressed weight word ONCE from GDDR6 and
//      dots against BOTH x0_q8 and x1_q8 (0 VGPR/SGPR spill across all 13 archs!).
//   3. Zero-Shadow-Slab GDN K=2: commits tok_0 (always accepted!) in-place to S_0,
//      computes out_1 in registers without overwriting S_0, saves only 3.5 MiB of
//      (x1, k1, v1, ge1, beta1) across all 48 layers -> 1 single commit kernel on accept,
//      0 rollback on reject, and keeps S pointers immutable for hipGraph capture!
//   4. Standalone RDNA-Q4I MTP sidecar (~209 MiB) compatible with ALL FIVE 27B models!
// ============================================================================

struct RDNAMTPModel {
    bool loaded = false;
    int n_embd = 5120, n_ff = 17408, n_head = 24, n_head_kv = 4, head_dim = 256;

    // 7 1-centered RMSNorm weights (F32)
    const float * pre_fc_norm_embd   = nullptr; // [n_embd]
    const float * pre_fc_norm_hidden = nullptr; // [n_embd]
    const float * attn_norm          = nullptr; // [n_embd]
    const float * attn_q_norm        = nullptr; // [head_dim]
    const float * attn_k_norm        = nullptr; // [head_dim]
    const float * post_attn_norm     = nullptr; // [n_embd]
    const float * norm               = nullptr; // [n_embd]

    // 8 unrotated RDNA-Q4I matrices (Wave32 SoA)
    RDNAMatrix fc;          // [5120, 10240]
    RDNAMatrix attn_q;      // [12288, 5120]
    RDNAMatrix attn_k;      // [1024, 5120]
    RDNAMatrix attn_v;      // [1024, 5120]
    RDNAMatrix attn_output; // [5120, 6144]
    RDNAMatrix ffn_gate;    // [17408, 5120]
    RDNAMatrix ffn_up;      // [17408, 5120]
    RDNAMatrix ffn_down;    // [5120, 17408]

    std::vector<void *> device_allocations;
    size_t total_vram_weights = 0;

    static constexpr size_t SLAB_ALIGN = 256;
    static constexpr size_t MAX_SLAB_BYTES = 32ULL * 1024 * 1024; // 32 MiB WDDM fragmented-VRAM-friendly cap!
    uint8_t * cur_slab = nullptr;
    size_t cur_slab_used = 0, cur_slab_cap = 0;
    std::vector<size_t> planned_caps;
    size_t next_cap = 0, plan_used = 0;

    void plan_alloc(size_t bytes) {
        size_t a = (bytes + SLAB_ALIGN - 1) & ~(SLAB_ALIGN - 1);
        if (plan_used > 0 && plan_used + a > MAX_SLAB_BYTES) {
            planned_caps.push_back(plan_used); plan_used = 0;
        }
        plan_used += a;
    }
    void finish_plan() { if (plan_used > 0) { planned_caps.push_back(plan_used); plan_used = 0; } }

    template <typename T>
    T * alloc_gpu(size_t count) {
        size_t bytes = count * sizeof(T);
        size_t a = (bytes + SLAB_ALIGN - 1) & ~(SLAB_ALIGN - 1);
        if (!cur_slab || cur_slab_used + a > cur_slab_cap) {
            size_t want = (next_cap < planned_caps.size() && planned_caps[next_cap] >= a)
                        ? planned_caps[next_cap++] : std::max(a, MAX_SLAB_BYTES);
            void * p = nullptr;
            HIP_CHECK(hipMalloc(&p, want));
            device_allocations.push_back(p);
            cur_slab = (uint8_t *)p; cur_slab_used = 0; cur_slab_cap = want;
        }
        T * out = (T *)(cur_slab + cur_slab_used);
        cur_slab_used += a;
        total_vram_weights += bytes;
        return out;
    }

    ~RDNAMTPModel() {
        for (void * p : device_allocations) if (p) (void)hipFree(p);
    }
};

static inline bool load_rdna_mtp_model_impl(
        const char * path, RDNAMTPModel & mtp, const RDNAModel & trunk,
        int embedded_layer, bool quiet) {
    RDNAGGUFFile gg;
    std::string err;
    if (!gg.open_and_parse(path, err)) {
        fprintf(stderr, "MTP GGUF parse error (%s): %s\n", path, err.c_str());
        return false;
    }
    FILE * fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot reopen MTP GGUF: %s\n", path); return false; }

    mtp.n_embd = trunk.n_embd; mtp.n_ff = trunk.n_ff;
    mtp.n_head = trunk.n_head; mtp.n_head_kv = trunk.n_head_kv; mtp.head_dim = trunk.head_dim;

    std::string pfx = (embedded_layer >= 0) ? ("blk." + std::to_string(embedded_layer) + ".") : "mtp.";
    std::string nm_fc     = (embedded_layer >= 0) ? (pfx + "nextn.eh_proj.weight")          : "mtp.fc.weight";
    std::string nm_q      = pfx + "attn_q.weight";
    std::string nm_k      = pfx + "attn_k.weight";
    std::string nm_v      = pfx + "attn_v.weight";
    std::string nm_o      = pfx + "attn_output.weight";
    std::string nm_fg     = pfx + "ffn_gate.weight";
    std::string nm_fu     = pfx + "ffn_up.weight";
    std::string nm_fd     = pfx + "ffn_down.weight";
    std::string nm_ne     = (embedded_layer >= 0) ? (pfx + "nextn.enorm.weight")            : "mtp.pre_fc_norm_embd.weight";
    std::string nm_nh     = (embedded_layer >= 0) ? (pfx + "nextn.hnorm.weight")            : "mtp.pre_fc_norm_hidden.weight";
    std::string nm_an     = pfx + "attn_norm.weight";
    std::string nm_qn     = pfx + "attn_q_norm.weight";
    std::string nm_kn     = pfx + "attn_k_norm.weight";
    std::string nm_pn     = (embedded_layer >= 0) ? (pfx + "post_attention_norm.weight")    : "mtp.post_attn_norm.weight";
    std::string nm_shn    = (embedded_layer >= 0) ? (pfx + "nextn.shared_head_norm.weight") : "mtp.norm.weight";

    const std::string q_names[8] = { nm_fc, nm_q, nm_k, nm_v, nm_o, nm_fg, nm_fu, nm_fd };
    const int64_t q_exp_k[8] = {
        (int64_t)2 * (int64_t)mtp.n_embd, (int64_t)mtp.n_embd, (int64_t)mtp.n_embd, (int64_t)mtp.n_embd,
        (int64_t)mtp.n_head * (int64_t)mtp.head_dim, (int64_t)mtp.n_embd, (int64_t)mtp.n_embd, (int64_t)mtp.n_ff
    };
    const int64_t q_exp_m[8] = {
        (int64_t)mtp.n_embd, (int64_t)mtp.n_head * (int64_t)2 * (int64_t)mtp.head_dim,
        (int64_t)mtp.n_head_kv * (int64_t)mtp.head_dim, (int64_t)mtp.n_head_kv * (int64_t)mtp.head_dim,
        (int64_t)mtp.n_embd, (int64_t)mtp.n_ff, (int64_t)mtp.n_ff, (int64_t)mtp.n_embd
    };
    const std::string f_names[7] = { nm_ne, nm_nh, nm_an, nm_qn, nm_kn, nm_pn, nm_shn };
    const size_t f_exp_cnt[7] = {
        (size_t)mtp.n_embd, (size_t)mtp.n_embd, (size_t)mtp.n_embd,
        (size_t)mtp.head_dim, (size_t)mtp.head_dim, (size_t)mtp.n_embd, (size_t)mtp.n_embd
    };

    const size_t STAGE = 16ULL * 1024 * 1024;
    for (int i = 0; i < 8; ++i) {
        if (q_exp_k[i] <= 0 || q_exp_k[i] > (int64_t)INT_MAX || q_exp_m[i] <= 0 || q_exp_m[i] > (int64_t)INT_MAX) {
            fprintf(stderr, "MTP %s expected dims overflow\n", q_names[i].c_str());
            fclose(fp); return false;
        }
        const auto & ti = gg.get(q_names[i]);
        if (ti.n_dims != 2 || ti.dims[0] != q_exp_k[i] || ti.dims[1] != q_exp_m[i]) {
            fprintf(stderr, "MTP %s shape mismatch: got [%lld,%lld] expected [%lld,%lld]\n",
                    q_names[i].c_str(), (long long)ti.dims[0], (long long)ti.dims[1],
                    (long long)q_exp_k[i], (long long)q_exp_m[i]);
            fclose(fp); return false;
        }
        int K = (int)q_exp_k[i], M = (int)q_exp_m[i];
        if ((M % 32) != 0 || (K % 256) != 0) {
            fprintf(stderr, "MTP %s unaligned shape [%d,%d]\n", q_names[i].c_str(), K, M);
            fclose(fp); return false;
        }
        size_t row_b = 0;
        if (ti.type == RDNA_TYPE_Q4_0) {
            row_b = (size_t)(K / 32) * 18;
        } else {
            int nw = rdna_words_per_256(ti.type);
            if (nw <= 0) {
                fprintf(stderr, "Unsupported MTP matrix type %u on %s\n", ti.type, q_names[i].c_str());
                fclose(fp); return false;
            }
            row_b = (size_t)(K / 256) * (size_t)nw * 4;
        }
        if (row_b == 0 || row_b > STAGE / 32 || ti.n_bytes() != (size_t)M * row_b) {
            fprintf(stderr, "MTP %s row_bytes=%zu / byte-size validation failed\n", q_names[i].c_str(), row_b);
            fclose(fp); return false;
        }
        mtp.plan_alloc(ti.n_bytes());
    }
    for (int i = 0; i < 7; ++i) {
        const auto & ti = gg.get(f_names[i]);
        if (ti.type != RDNA_TYPE_F32 || ti.n_elements() != f_exp_cnt[i] || ti.n_bytes() != f_exp_cnt[i] * 4) {
            fprintf(stderr, "MTP norm %s mismatch: type=%u elems=%zu expected F32x%zu\n",
                    f_names[i].c_str(), ti.type, ti.n_elements(), f_exp_cnt[i]);
            fclose(fp); return false;
        }
        mtp.plan_alloc(ti.n_bytes());
    }
    mtp.finish_plan();

    void * h_stage = nullptr, * d_raw = nullptr;
    HIP_CHECK(hipHostMalloc(&h_stage, 8ULL * 1024 * 1024));
    HIP_CHECK(hipMalloc(&d_raw, STAGE));

    auto read_slice = [&](const std::string & name, size_t off, size_t len, void * dst) {
        const auto & ti = gg.get(name);
        _fseeki64(fp, (long long)(gg.data_offset + ti.offset + off), SEEK_SET);
        size_t rem = len; char * out = (char *)dst;
        while (rem > 0) {
            size_t take = std::min(rem, 8ULL * 1024 * 1024);
            if (fread(h_stage, 1, take, fp) != take) { fprintf(stderr, "Short read MTP %s\n", name.c_str()); exit(1); }
            HIP_CHECK(hipMemcpy(out, h_stage, take, hipMemcpyHostToDevice));
            out += take; rem -= take;
        }
    };
    auto load_mat = [&](const std::string & name) -> RDNAMatrix {
        const auto & ti = gg.get(name);
        int K = (int)ti.dims[0], M = (int)ti.dims[1];
        if (ti.type == RDNA_TYPE_Q4_0) {
            int n256 = K / 256;
            size_t row_b = (size_t)(K / 32) * 18;
            uint32_t * d_soa = mtp.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * 36 * 32);
            int chunk_rows = (int)((STAGE / row_b) & ~31ULL);
            for (int r0 = 0; r0 < M; r0 += chunk_rows) {
                int take = std::min(chunk_rows, M - r0);
                read_slice(name, (size_t)r0 * row_b, (size_t)take * row_b, d_raw);
                uint32_t * dst = d_soa + ((size_t)(r0 >> 5) * n256) * (36 * 32);
                dim3 bl(32, 4), gr((take + 31) / 32, (n256 + 3) / 4);
                repack_q4_0_to_soa_kernel<<<gr, bl>>>((const uint16_t *)d_raw, dst, take, n256);
                HIP_CHECK(hipGetLastError());
                HIP_CHECK(hipDeviceSynchronize());
            }
            return {d_soa, ti.type, M, K, 1.0f};
        }
        int nw = rdna_words_per_256(ti.type);
        int n256 = K / 256;
        size_t row_b = (size_t)n256 * nw * 4;
        uint32_t * d_soa = mtp.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * nw * 32);
        int chunk_rows = (int)((STAGE / row_b) & ~31ULL);
        for (int r0 = 0; r0 < M; r0 += chunk_rows) {
            int take = std::min(chunk_rows, M - r0);
            read_slice(name, (size_t)r0 * row_b, (size_t)take * row_b, d_raw);
            uint32_t * dst = d_soa + ((size_t)(r0 >> 5) * n256) * (nw * 32);
            dim3 bl(32, 4), gr((take + 31) / 32, (n256 + 3) / 4);
            if      (nw == 13) repack_words_to_soa_kernel<13><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 17) repack_words_to_soa_kernel<17><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 25) repack_words_to_soa_kernel<25><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 28) repack_words_to_soa_kernel<28><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 36) repack_words_to_soa_kernel<36><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 44) repack_words_to_soa_kernel<44><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 50) repack_words_to_soa_kernel<50><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else if (nw == 65) repack_words_to_soa_kernel<65><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            else               repack_words_to_soa_kernel<33><<<gr, bl>>>((const uint32_t *)d_raw, dst, take, n256);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
        }
        return {d_soa, ti.type, M, K, gg.get_tscale(name)};
    };
    auto load_f32 = [&](const std::string & name, size_t cnt) -> const float * {
        float * d = mtp.alloc_gpu<float>(cnt);
        read_slice(name, 0, cnt * 4, d);
        return d;
    };

    mtp.fc          = load_mat(nm_fc);
    mtp.attn_q      = load_mat(nm_q);
    mtp.attn_k      = load_mat(nm_k);
    mtp.attn_v      = load_mat(nm_v);
    mtp.attn_output = load_mat(nm_o);
    mtp.ffn_gate    = load_mat(nm_fg);
    mtp.ffn_up      = load_mat(nm_fu);
    mtp.ffn_down    = load_mat(nm_fd);

    mtp.pre_fc_norm_embd   = load_f32(nm_ne,  mtp.n_embd);
    mtp.pre_fc_norm_hidden = load_f32(nm_nh,  mtp.n_embd);
    mtp.attn_norm          = load_f32(nm_an,  mtp.n_embd);
    mtp.attn_q_norm        = load_f32(nm_qn,  mtp.head_dim);
    mtp.attn_k_norm        = load_f32(nm_kn,  mtp.head_dim);
    mtp.post_attn_norm     = load_f32(nm_pn,  mtp.n_embd);
    mtp.norm               = load_f32(nm_shn, mtp.n_embd);

    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw));
    HIP_CHECK(hipHostFree(h_stage));
    fclose(fp);
    mtp.loaded = true;
    if (!quiet) {
        printf("Loaded %s MTP (type=%u, slabs=%zu): %.2f MiB GPU weights\n",
               (embedded_layer >= 0) ? "Embedded" : "Sidecar",
               mtp.fc.type, mtp.device_allocations.size(), mtp.total_vram_weights / (1024.0 * 1024.0));
    }
    return true;
}

static inline bool load_rdna_mtp_model(const char * path, RDNAMTPModel & mtp, const RDNAModel & trunk, bool quiet = false) {
    return load_rdna_mtp_model_impl(path, mtp, trunk, -1, quiet);
}

static inline bool load_embedded_mtp_from_gguf(const char * path, RDNAMTPModel & mtp, const RDNAModel & trunk, bool quiet = false) {
    if (!trunk.has_embedded_mtp || trunk.embedded_mtp_layer < 0) return false;
    return load_rdna_mtp_model_impl(path, mtp, trunk, trunk.embedded_mtp_layer, quiet);
}

// ============================================================================
// 1. Fused Single-Weight-Read K=2 GEMV Primitives (ALL 5 Formats 150..154!)
//    Unpacks each weight word ONCE, computes BOTH dot(W, x0) and dot(W, x1)!
// ============================================================================
__device__ __forceinline__ void dot_v4_64_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        uint32_t v_lut, float dw, float & out0, float & out1) {
    uint32_t w0 = wp[0*32], w1 = wp[1*32], w2 = wp[2*32];
    int a0 = 0, a1 = 0;
    auto step2 = [&](uint32_t wi, int bp, uint32_t ws, int sp, int q0v, int q1v) {
        uint32_t idx = __builtin_amdgcn_ubfe(wi, bp, 5);
        int b4 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(idx << 2), (int)v_lut) ^ (uint32_t)__builtin_amdgcn_sbfe((int)ws, sp, 1));
        a0 = dp4a_ss(b4, q0v, a0);
        a1 = dp4a_ss(b4, q1v, a1);
    };
    int4 p0 = *(const int4 *)(x0q + 0), q0 = *(const int4 *)(x1q + 0);
    step2(w0,  0, w2, 20, p0.x, q0.x); step2(w0,  5, w2, 21, p0.y, q0.y);
    step2(w0, 10, w2, 22, p0.z, q0.z); step2(w0, 15, w2, 23, p0.w, q0.w);
    int4 p1 = *(const int4 *)(x0q + 4), q1 = *(const int4 *)(x1q + 4);
    step2(w0, 20, w2, 24, p1.x, q1.x); step2(w0, 25, w2, 25, p1.y, q1.y);
    step2(w1,  0, w2, 26, p1.z, q1.z); step2(w1,  5, w2, 27, p1.w, q1.w);
    float f0 = __low2float(ds00) * (float)(2 * a0 + (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 + (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
    int4 p2 = *(const int4 *)(x0q + 8), q2 = *(const int4 *)(x1q + 8);
    step2(w1, 10, w2, 28, p2.x, q2.x); step2(w1, 15, w2, 29, p2.y, q2.y);
    step2(w1, 20, w2, 30, p2.z, q2.z); step2(w1, 25, w2, 31, p2.w, q2.w);
    int4 p3 = *(const int4 *)(x0q + 12), q3 = *(const int4 *)(x1q + 12);
    step2(w2,  0, w0, 30, p3.x, q3.x); step2(w2,  5, w0, 31, p3.y, q3.y);
    step2(w2, 10, w1, 30, p3.z, q3.z); step2(w2, 15, w1, 31, p3.w, q3.w);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 + (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 + (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void dot_q2u_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw, float & out0, float & out1) {
    auto step_w = [](uint32_t p, int4 qv0, int4 qv1, int & s0, int & s1) {
        uint32_t m0 =  p       & 0x03030303u, m1 = (p >> 2) & 0x03030303u;
        uint32_t m2 = (p >> 4) & 0x03030303u, m3 = (p >> 6) & 0x03030303u;
        s0 = dp4a_us(m0, qv0.x, s0); s1 = dp4a_us(m0, qv1.x, s1);
        s0 = dp4a_us(m1, qv0.y, s0); s1 = dp4a_us(m1, qv1.y, s1);
        s0 = dp4a_us(m2, qv0.z, s0); s1 = dp4a_us(m2, qv1.z, s1);
        s0 = dp4a_us(m3, qv0.w, s0); s1 = dp4a_us(m3, qv1.w, s1);
    };
    int a0 = 0, a1 = 0;
    step_w(wp[0*32], *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0), a0, a1);
    step_w(wp[1*32], *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4), a0, a1);
    float f0 = __low2float(ds00) * (float)(2 * a0 - 3 * (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 - 3 * (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
    step_w(wp[2*32], *(const int4 *)(x0q + 8),  *(const int4 *)(x1q + 8),  a0, a1);
    step_w(wp[3*32], *(const int4 *)(x0q + 12), *(const int4 *)(x1q + 12), a0, a1);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 - 3 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 - 3 * (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void dot_s4_8b_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        uint32_t v_sh, float dw, float & out0, float & out1) {
    auto step_w = [&](uint32_t p, int4 qv0, int4 qv1, int & s0, int & s1) {
        int b0 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)((p & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 4) & 0x0Fu));
        int b1 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 8) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 12) & 0x0Fu));
        int b2 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 16) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask((p >> 20) & 0x0Fu));
        int b3 = (int)((uint32_t)__builtin_amdgcn_ds_bpermute((int)(((p >> 24) & 0x0Fu) << 2), (int)v_sh) ^ sign4_to_xormask(p >> 28));
        s0 = dp4a_ss(b0, qv0.x, s0); s1 = dp4a_ss(b0, qv1.x, s1);
        s0 = dp4a_ss(b1, qv0.y, s0); s1 = dp4a_ss(b1, qv1.y, s1);
        s0 = dp4a_ss(b2, qv0.z, s0); s1 = dp4a_ss(b2, qv1.z, s1);
        s0 = dp4a_ss(b3, qv0.w, s0); s1 = dp4a_ss(b3, qv1.w, s1);
    };
    int a0 = 0, a1 = 0;
    step_w(wp[0*32], *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0), a0, a1);
    step_w(wp[1*32], *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4), a0, a1);
    float f0 = __low2float(ds00) * (float)(2 * a0 + (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(2 * a1 + (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
    step_w(wp[2*32], *(const int4 *)(x0q + 8),  *(const int4 *)(x1q + 8),  a0, a1);
    step_w(wp[3*32], *(const int4 *)(x0q + 12), *(const int4 *)(x1q + 12), a0, a1);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(2 * a0 + (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(2 * a1 + (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void dot_q4i_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + k * 4), qv1 = *(const int4 *)(x1q + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, qv0.x, a0); a1 = dp4a_us(m0, qv1.x, a1);
        a0 = dp4a_us(m1, qv0.y, a0); a1 = dp4a_us(m1, qv1.y, a1);
        a0 = dp4a_us(m2, qv0.z, a0); a1 = dp4a_us(m2, qv1.z, a1);
        a0 = dp4a_us(m3, qv0.w, a0); a1 = dp4a_us(m3, qv1.w, a1);
    }
    float f0 = __low2float(ds00) * (float)(a0 - 8 * (int)__half_as_short(__high2half(ds00)));
    float f1 = __low2float(ds10) * (float)(a1 - 8 * (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + 8 + k * 4), qv1 = *(const int4 *)(x1q + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, qv0.x, a0); a1 = dp4a_us(m0, qv1.x, a1);
        a0 = dp4a_us(m1, qv0.y, a0); a1 = dp4a_us(m1, qv1.y, a1);
        a0 = dp4a_us(m2, qv0.z, a0); a1 = dp4a_us(m2, qv1.z, a1);
        a0 = dp4a_us(m3, qv0.w, a0); a1 = dp4a_us(m3, qv1.w, a1);
    }
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)(a0 - 8 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)(a1 - 8 * (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void q3g_perm_32_k2(
        uint32_t A, uint32_t B, uint32_t C,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, int & s0, int & s1) {
    int4 p0 = *(const int4 *)(x0q + 0), q0 = *(const int4 *)(x1q + 0);
    int4 p1 = *(const int4 *)(x0q + 4), q1 = *(const int4 *)(x1q + 4);
    int w;
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  A       & 0x07070707u); s0 = dp4a_ss(w, p0.x, s0); s1 = dp4a_ss(w, q0.x, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (A >> 3) & 0x07070707u); s0 = dp4a_ss(w, p0.y, s0); s1 = dp4a_ss(w, q0.y, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  B       & 0x07070707u); s0 = dp4a_ss(w, p0.z, s0); s1 = dp4a_ss(w, q0.z, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (B >> 3) & 0x07070707u); s0 = dp4a_ss(w, p0.w, s0); s1 = dp4a_ss(w, q0.w, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO,  C       & 0x07070707u); s0 = dp4a_ss(w, p1.x, s0); s1 = dp4a_ss(w, q1.x, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, (C >> 3) & 0x07070707u); s0 = dp4a_ss(w, p1.y, s0); s1 = dp4a_ss(w, q1.y, s1);
    uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
    uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s6); s0 = dp4a_ss(w, p1.z, s0); s1 = dp4a_ss(w, q1.z, s1);
    w = (int)__builtin_amdgcn_perm(Q3G_LUT_HI, Q3G_LUT_LO, s7); s0 = dp4a_ss(w, p1.w, s0); s1 = dp4a_ss(w, q1.w, s1);
}

__device__ __forceinline__ void dot_q3g_perm_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
    q3g_perm_32_k2(wp[0*32], wp[1*32], wp[2*32], x0q + 0, x1q + 0, a0, a1);
    float f0 = __low2float(ds00) * (float)a0, f1 = __low2float(ds10) * (float)a1;
    a0 = 0; a1 = 0;
    q3g_perm_32_k2(wp[3*32], wp[4*32], wp[5*32], x0q + 8, x1q + 8, a0, a1);
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)a0, f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)a1, f1);
}

__device__ __forceinline__ void dot_q8i_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + k * 4), qv1 = *(const int4 *)(x1q + k * 4);
        int w0 = (int)wp[(k * 4 + 0) * 32], w1 = (int)wp[(k * 4 + 1) * 32];
        int w2 = (int)wp[(k * 4 + 2) * 32], w3 = (int)wp[(k * 4 + 3) * 32];
        a0 = dp4a_ss(w0, qv0.x, a0); a1 = dp4a_ss(w0, qv1.x, a1);
        a0 = dp4a_ss(w1, qv0.y, a0); a1 = dp4a_ss(w1, qv1.y, a1);
        a0 = dp4a_ss(w2, qv0.z, a0); a1 = dp4a_ss(w2, qv1.z, a1);
        a0 = dp4a_ss(w3, qv0.w, a0); a1 = dp4a_ss(w3, qv1.w, a1);
    }
    float f0 = __low2float(ds00) * (float)a0, f1 = __low2float(ds10) * (float)a1;
    a0 = 0; a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + 8 + k * 4), qv1 = *(const int4 *)(x1q + 8 + k * 4);
        int w0 = (int)wp[(8 + k * 4 + 0) * 32], w1 = (int)wp[(8 + k * 4 + 1) * 32];
        int w2 = (int)wp[(8 + k * 4 + 2) * 32], w3 = (int)wp[(8 + k * 4 + 3) * 32];
        a0 = dp4a_ss(w0, qv0.x, a0); a1 = dp4a_ss(w0, qv1.x, a1);
        a0 = dp4a_ss(w1, qv0.y, a0); a1 = dp4a_ss(w1, qv1.y, a1);
        a0 = dp4a_ss(w2, qv0.z, a0); a1 = dp4a_ss(w2, qv1.z, a1);
        a0 = dp4a_ss(w3, qv0.w, a0); a1 = dp4a_ss(w3, qv1.w, a1);
    }
    out0 += dw * __fmaf_rn(__low2float(ds01), (float)a0, f0);
    out1 += dw * __fmaf_rn(__low2float(ds11), (float)a1, f1);
}

__device__ __forceinline__ void dot_q4a_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + k * 4), qv1 = *(const int4 *)(x1q + k * 4);
        uint32_t p0 = wp[(k * 2 + 0) * 32], p1 = wp[(k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, qv0.x, a0); a1 = dp4a_us(m0, qv1.x, a1);
        a0 = dp4a_us(m1, qv0.y, a0); a1 = dp4a_us(m1, qv1.y, a1);
        a0 = dp4a_us(m2, qv0.z, a0); a1 = dp4a_us(m2, qv1.z, a1);
        a0 = dp4a_us(m3, qv0.w, a0); a1 = dp4a_us(m3, qv1.w, a1);
    }
    float nz0 = -(float)z0 * 0.125f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    a0 = 0; a1 = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int4 qv0 = *(const int4 *)(x0q + 8 + k * 4), qv1 = *(const int4 *)(x1q + 8 + k * 4);
        uint32_t p0 = wp[(4 + k * 2 + 0) * 32], p1 = wp[(4 + k * 2 + 1) * 32];
        uint32_t m0 = p0 & 0x0F0F0F0Fu, m1 = (p0 >> 4) & 0x0F0F0F0Fu;
        uint32_t m2 = p1 & 0x0F0F0F0Fu, m3 = (p1 >> 4) & 0x0F0F0F0Fu;
        a0 = dp4a_us(m0, qv0.x, a0); a1 = dp4a_us(m0, qv1.x, a1);
        a0 = dp4a_us(m1, qv0.y, a0); a1 = dp4a_us(m1, qv1.y, a1);
        a0 = dp4a_us(m2, qv0.z, a0); a1 = dp4a_us(m2, qv1.z, a1);
        a0 = dp4a_us(m3, qv0.w, a0); a1 = dp4a_us(m3, qv1.w, a1);
    }
    float nz1 = -(float)z1 * 0.125f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
}

__device__ __forceinline__ void q6i_half32_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, int & s0, int & s1) {
    auto do4 = [&](uint32_t lo0, uint32_t lo1, uint32_t hi, int4 p, int4 q) {
        uint32_t m0 = ( lo0       & 0x0F0F0F0Fu) | (( hi       & 0x03030303u) << 4);
        uint32_t m1 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> 2) & 0x03030303u) << 4);
        uint32_t m2 = ( lo1       & 0x0F0F0F0Fu) | (((hi >> 4) & 0x03030303u) << 4);
        uint32_t m3 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> 6) & 0x03030303u) << 4);
        s0 = dp4a_us(m0, p.x, s0); s1 = dp4a_us(m0, q.x, s1);
        s0 = dp4a_us(m1, p.y, s0); s1 = dp4a_us(m1, q.y, s1);
        s0 = dp4a_us(m2, p.z, s0); s1 = dp4a_us(m2, q.z, s1);
        s0 = dp4a_us(m3, p.w, s0); s1 = dp4a_us(m3, q.w, s1);
    };
    do4(wp[0*32], wp[1*32], wp[4*32], *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0));
    do4(wp[2*32], wp[3*32], wp[5*32], *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4));
}

__device__ __forceinline__ void dot_q6i_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw0, float dw1, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
    q6i_half32_k2(wp + 0*32, x0q + 0, x1q + 0, a0, a1);
    float f0 = (dw0 * __low2float(ds00)) * (float)(a0 - 32 * (int)__half_as_short(__high2half(ds00)));
    float f1 = (dw0 * __low2float(ds10)) * (float)(a1 - 32 * (int)__half_as_short(__high2half(ds10)));
    a0 = 0; a1 = 0;
    q6i_half32_k2(wp + 6*32, x0q + 8, x1q + 8, a0, a1);
    out0 += __fmaf_rn(dw1 * __low2float(ds01), (float)(a0 - 32 * (int)__half_as_short(__high2half(ds01))), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), (float)(a1 - 32 * (int)__half_as_short(__high2half(ds11))), f1);
}

__device__ __forceinline__ void q5a_half32_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, int & s0, int & s1) {
    uint32_t hi = wp[4*32];
    auto do4 = [&](uint32_t lo0, uint32_t lo1, int hsh, int4 p, int4 q) {
        uint32_t m0 = ( lo0       & 0x0F0F0F0Fu) | (((hi >> (hsh + 0)) & 0x01010101u) << 4);
        uint32_t m1 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (((hi >> (hsh + 1)) & 0x01010101u) << 4);
        uint32_t m2 = ( lo1       & 0x0F0F0F0Fu) | (((hi >> (hsh + 2)) & 0x01010101u) << 4);
        uint32_t m3 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (((hi >> (hsh + 3)) & 0x01010101u) << 4);
        s0 = dp4a_us(m0, p.x, s0); s1 = dp4a_us(m0, q.x, s1);
        s0 = dp4a_us(m1, p.y, s0); s1 = dp4a_us(m1, q.y, s1);
        s0 = dp4a_us(m2, p.z, s0); s1 = dp4a_us(m2, q.z, s1);
        s0 = dp4a_us(m3, p.w, s0); s1 = dp4a_us(m3, q.w, s1);
    };
    do4(wp[0*32], wp[1*32], 0, *(const int4 *)(x0q + 0), *(const int4 *)(x1q + 0));
    do4(wp[2*32], wp[3*32], 4, *(const int4 *)(x0q + 4), *(const int4 *)(x1q + 4));
}

__device__ __forceinline__ void dot_q5a_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
    q5a_half32_k2(wp + 0*32, x0q + 0, x1q + 0, a0, a1);
    float nz0 = -(float)z0 * 0.25f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    a0 = 0; a1 = 0;
    q5a_half32_k2(wp + 5*32, x0q + 8, x1q + 8, a0, a1);
    float nz1 = -(float)z1 * 0.25f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
}

__device__ __forceinline__ void q3a_half32_k2(
        uint32_t A, uint32_t B, uint32_t C,
        const int32_t * __restrict__ x0q, const int32_t * __restrict__ x1q, int & s0, int & s1) {
    int4 p0 = *(const int4 *)(x0q + 0), q0 = *(const int4 *)(x1q + 0);
    int4 p1 = *(const int4 *)(x0q + 4), q1 = *(const int4 *)(x1q + 4);
    uint32_t w;
    w =  A       & 0x07070707u; s0 = dp4a_us(w, p0.x, s0); s1 = dp4a_us(w, q0.x, s1);
    w = (A >> 3) & 0x07070707u; s0 = dp4a_us(w, p0.y, s0); s1 = dp4a_us(w, q0.y, s1);
    w =  B       & 0x07070707u; s0 = dp4a_us(w, p0.z, s0); s1 = dp4a_us(w, q0.z, s1);
    w = (B >> 3) & 0x07070707u; s0 = dp4a_us(w, p0.w, s0); s1 = dp4a_us(w, q0.w, s1);
    w =  C       & 0x07070707u; s0 = dp4a_us(w, p1.x, s0); s1 = dp4a_us(w, q1.x, s1);
    w = (C >> 3) & 0x07070707u; s0 = dp4a_us(w, p1.y, s0); s1 = dp4a_us(w, q1.y, s1);
    uint32_t s6 = ((A >> 6) & 0x03030303u) | (((B >> 6) & 0x01010101u) << 2);
    uint32_t s7 = ((B >> 7) & 0x01010101u) | (((C >> 6) & 0x03030303u) << 1);
    s0 = dp4a_us(s6, p1.z, s0); s1 = dp4a_us(s6, q1.z, s1);
    s0 = dp4a_us(s7, p1.w, s0); s1 = dp4a_us(s7, q1.w, s1);
}

__device__ __forceinline__ void dot_q3a_g64_k2(
        const uint32_t * __restrict__ wp,
        const int32_t * __restrict__ x0q, __half2 ds00, __half2 ds01,
        const int32_t * __restrict__ x1q, __half2 ds10, __half2 ds11,
        float dw0, float dw1, uint32_t z0, uint32_t z1, float & out0, float & out1) {
    int a0 = 0, a1 = 0;
    q3a_half32_k2(wp[0*32], wp[1*32], wp[2*32], x0q + 0, x1q + 0, a0, a1);
    float nz0 = -(float)z0 * 0.0625f;
    float f0 = (dw0 * __low2float(ds00)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds00)), (float)a0);
    float f1 = (dw0 * __low2float(ds10)) * __fmaf_rn(nz0, (float)(int)__half_as_short(__high2half(ds10)), (float)a1);
    a0 = 0; a1 = 0;
    q3a_half32_k2(wp[3*32], wp[4*32], wp[5*32], x0q + 8, x1q + 8, a0, a1);
    float nz1 = -(float)z1 * 0.0625f;
    out0 += __fmaf_rn(dw1 * __low2float(ds01), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds01)), (float)a0), f0);
    out1 += __fmaf_rn(dw1 * __low2float(ds11), __fmaf_rn(nz1, (float)(int)__half_as_short(__high2half(ds11)), (float)a1), f1);
}

#if RDNA_HAS_SDOT4
#define RDNA_GEMV_K2_LAUNCH_MIN_WAVES RDNA_GEMV_LAUNCH_MIN_WAVES
#else
#define RDNA_GEMV_K2_LAUNCH_MIN_WAVES 4
#endif

template <uint32_t FMT, int K_WARPS, int OUT_MODE, int SPLIT_K>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K2_LAUNCH_MIN_WAVES)
void rdna_gemv_k2_kernel(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8,
        const Q8Blk128 * __restrict__ x1_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ dst0,
        float * __restrict__ dst1,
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

    float acc0 = 0.0f, acc1 = 0.0f;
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
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    dot_q6i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, acc0, acc1);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu, z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        dot_q4a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        dot_q5a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    } else {
                        dot_q3a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    }
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16;
                int dsoff = (g & 1) * 2;
                float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_V4_64) {
                    dot_v4_64_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], v_lut, dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    dot_q2u_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    dot_s4_8b_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], v_lut, dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    dot_q3g_perm_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                        xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    dot_q8i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else {
                    dot_q4i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                }
            }
        }
    }
    acc0 *= t_scale;
    acc1 *= t_scale;

    if constexpr (K_WARPS > 1) {
        __shared__ float red0[K_WARPS][32];
        __shared__ float red1[K_WARPS][32];
        red0[w][lane] = acc0; red1[w][lane] = acc1;
        __syncthreads();
        if (w != 0) return;
        acc0 = 0.0f; acc1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { acc0 += red0[k][lane]; acc1 += red1[k][lane]; }
    }
    if constexpr (SPLIT_K == 1) {
        if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[row] += acc0; dst1[row] += acc1; }
        else                                         { dst0[row]  = acc0; dst1[row]  = acc1; }
    } else {
        size_t stride = (size_t)gridDim.x << 5;
        dst0[(size_t)blockIdx.y * stride + row] = acc0;
        dst1[(size_t)blockIdx.y * stride + row] = acc1;
    }
}

template <uint32_t FMT, int K_WARPS>
__device__ __forceinline__ void rdna_gemv_k2_loop(
        const uint32_t * __restrict__ w_soa,
        const Q8Blk128 * __restrict__ x0_q8,
        const Q8Blk128 * __restrict__ x1_q8,
        uint32_t v_lut,
        int tile, int w, int lane, int n_kblk256, float t_scale,
        float & acc0, float & acc1) {
    constexpr int NW = rdna_nw_v<FMT>;
    constexpr int GW = rdna_gw_v<FMT>;
    acc0 = 0.0f; acc1 = 0.0f;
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
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                uint32_t scw = (g < 2) ? sc0 : sc1;
                int sh = (g & 1) * 16;
                float d0 = decode_e4m4_rel((scw >> (sh + 0)) & 0xFFu);
                float d1 = decode_e4m4_rel((scw >> (sh + 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_Q6I) {
                    dot_q6i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, acc0, acc1);
                } else {
                    uint32_t zpw = (g < 2) ? zp0 : zp1;
                    uint32_t z0 = (zpw >> (sh + 0)) & 0xFFu, z1 = (zpw >> (sh + 8)) & 0xFFu;
                    if constexpr (FMT == RDNA_TYPE_Q4A) {
                        dot_q4a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    } else if constexpr (FMT == RDNA_TYPE_Q5A) {
                        dot_q5a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    } else {
                        dot_q3a_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                       xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], d0, d1, z0, z1, acc0, acc1);
                    }
                }
            }
        } else {
            uint32_t sc4 = wp[(NW - 1) * 32];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const Q8Blk128 & xb0 = x0_q8[kb * 2 + (g >> 1)];
                const Q8Blk128 & xb1 = x1_q8[kb * 2 + (g >> 1)];
                int qoff = (g & 1) * 16, dsoff = (g & 1) * 2;
                float dg = decode_e4m4_rel((sc4 >> (g * 8)) & 0xFFu);
                if constexpr (FMT == RDNA_TYPE_V4_64) {
                    dot_v4_64_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], v_lut, dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q2U) {
                    dot_q2u_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_S4_8B) {
                    dot_s4_8b_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                     xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], v_lut, dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q3G_PERM) {
                    dot_q3g_perm_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                        xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else if constexpr (FMT == RDNA_TYPE_Q8I) {
                    dot_q8i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                } else {
                    dot_q4i_g64_k2(wp + g*GW*32, xb0.q + qoff, xb0.ds[dsoff], xb0.ds[dsoff+1],
                                   xb1.q + qoff, xb1.ds[dsoff], xb1.ds[dsoff+1], dg, acc0, acc1);
                }
            }
        }
    }
    acc0 *= t_scale;
    acc1 *= t_scale;
}

template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K2_LAUNCH_MIN_WAVES)
void rdna_gemv_multi_k2_kernel(
        const uint32_t * __restrict__ w0, const uint32_t * __restrict__ w1, const uint32_t * __restrict__ w2,
        float * __restrict__ d0a, float * __restrict__ d0b,
        float * __restrict__ d1a, float * __restrict__ d1b,
        float * __restrict__ d2a, float * __restrict__ d2b,
        float ts0, float ts1, float ts2,
        int tiles0, int tiles1,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8,
        const uint32_t * __restrict__ lut,
        int n_kblk256) {
    int gtile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    const uint32_t * w_soa;
    float * da, * db;
    float ts;
    int tile;
    if (gtile < tiles0) {
        w_soa = w0; da = d0a; db = d0b; ts = ts0; tile = gtile;
    } else if (gtile < tiles0 + tiles1) {
        w_soa = w1; da = d1a; db = d1b; ts = ts1; tile = gtile - tiles0;
    } else {
        w_soa = w2; da = d2a; db = d2b; ts = ts2; tile = gtile - tiles0 - tiles1;
    }
    float acc0, acc1;
    rdna_gemv_k2_loop<FMT, K_WARPS>(w_soa, x0_q8, x1_q8, v_lut, tile, w, lane, n_kblk256, ts, acc0, acc1);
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

template <uint32_t FMT, int K_WARPS>
__global__ __launch_bounds__(32 * K_WARPS, RDNA_GEMV_K2_LAUNCH_MIN_WAVES)
void rdna_ffn_swiglu_k2_kernel(
        const uint32_t * __restrict__ w_gate,
        const uint32_t * __restrict__ w_up,
        const Q8Blk128 * __restrict__ x0_q8, const Q8Blk128 * __restrict__ x1_q8,
        const uint32_t * __restrict__ lut,
        float * __restrict__ out0, float * __restrict__ out1,
        int n_kblk256,
        float ts_gate, float ts_up) {
    int tile = blockIdx.x, w = threadIdx.y, lane = threadIdx.x, row = (tile << 5) + lane;
    uint32_t v_lut = 0;
    if constexpr (FMT == RDNA_TYPE_V4_64) v_lut = lut[lane];
    if constexpr (FMT == RDNA_TYPE_S4_8B) v_lut = lut[lane & 15];

    float g0, g1;
    rdna_gemv_k2_loop<FMT, K_WARPS>(w_gate, x0_q8, x1_q8, v_lut, tile, w, lane, n_kblk256, ts_gate, g0, g1);
    __shared__ float s0[K_WARPS][32], s1[K_WARPS][32];
    if constexpr (K_WARPS > 1) {
        s0[w][lane] = g0; s1[w][lane] = g1; __syncthreads();
        if (w == 0) {
            g0 = 0.0f; g1 = 0.0f;
#pragma unroll
            for (int k = 0; k < K_WARPS; ++k) { g0 += s0[k][lane]; g1 += s1[k][lane]; }
        }
        __syncthreads();
    }
    float u0, u1;
    rdna_gemv_k2_loop<FMT, K_WARPS>(w_up, x0_q8, x1_q8, v_lut, tile, w, lane, n_kblk256, ts_up, u0, u1);
    if constexpr (K_WARPS > 1) {
        s0[w][lane] = u0; s1[w][lane] = u1; __syncthreads();
        if (w != 0) return;
        u0 = 0.0f; u1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) { u0 += s0[k][lane]; u1 += s1[k][lane]; }
    }
    out0[row] = silu_f(g0) * u0;
    out1[row] = silu_f(g1) * u1;
}

template <int SPLIT_K, int OUT_MODE>
__global__ __launch_bounds__(256, 4)
void splitk_reduce_k2_kernel(
        const float * __restrict__ part0, const float * __restrict__ part1,
        float * __restrict__ dst0, float * __restrict__ dst1, int M) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= M) return;
    float s0 = part0[r], s1 = part1[r];
#pragma unroll
    for (int k = 1; k < SPLIT_K; ++k) {
        s0 += part0[(size_t)k * M + r];
        s1 += part1[(size_t)k * M + r];
    }
    if constexpr (OUT_MODE == GEMV_ADD_RESIDUAL) { dst0[r] += s0; dst1[r] += s1; }
    else                                         { dst0[r]  = s0; dst1[r]  = s1; }
}

// ============================================================================
// 2. Unrotated Q8 Quantization Kernels (for MTP's unrotated RDNA-Q4I layers!)
//    Each CTA (128 threads = 4 warps) quantizes 1 Q8Blk128 (4 sub-blocks x 32 elems)!
// ============================================================================
__device__ __forceinline__ void warp_quant_32_to_q8blk(float val, Q8Blk128 * dst, int blk128, int sub, int lane) {
    float amax = warp_reduce_max32(fabsf(val));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 1e-12f) ? max(-127, min(127, (int)rintf(val / d))) : 0;
    int isum = warp_reduce_sum32_i(q);
    uint32_t b = (uint32_t)(uint8_t)(int8_t)q;
    uint32_t p = b | (__shfl_xor(b, 1, 32) << 8) | (__shfl_xor(b, 2, 32) << 16) | (__shfl_xor(b, 3, 32) << 24);
    if ((lane & 3) == 0) dst[blk128].q[sub * 8 + (lane >> 2)] = (int32_t)p;
    if (lane == 0) dst[blk128].ds[sub] = __halves2half2(__float2half(d), __short_as_half((short)isum));
}

// Quantize f32 vector [width] -> Q8Blk128 [width/128] (optionally applying rms_scale * norm_w!)
// grid = dim3(width / 128, batch), block = 128
template <bool APPLY_NORM>
__global__ __launch_bounds__(128, 8)
void unrotated_to_q8_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ d_rms_scales, Q8Blk128 * __restrict__ q8_out, int width) {
    int blk128 = blockIdx.x, b = blockIdx.y;
    int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31;
    int idx = blk128 * 128 + tid;
    float v = src_x[(size_t)b * width + idx];
    if constexpr (APPLY_NORM) v *= d_rms_scales[b] * norm_w[idx];
    warp_quant_32_to_q8blk(v, q8_out + (size_t)b * (width >> 7), blk128, sub, lane);
}

// MTP pre-FC concat: [rms_norm(embd, pre_fc_norm_embd), rms_norm(hidden, pre_fc_norm_hidden)] -> Q8Blk128[2*width/128]
// grid = dim3(2 * width / 128, batch), block = 128
__global__ __launch_bounds__(128, 8)
void mtp_concat_norm_to_q8_kernel(
        const float * __restrict__ embd, const float * __restrict__ hidden,
        const float * __restrict__ w_embd, const float * __restrict__ w_hidden,
        const float * __restrict__ sc_embd, const float * __restrict__ sc_hidden,
        Q8Blk128 * __restrict__ q8_out, int width) {
    int blk128 = blockIdx.x, b = blockIdx.y;
    int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31;
    int half_blks = width >> 7;
    int idx;
    float v;
    if (blk128 < half_blks) {
        idx = blk128 * 128 + tid;
        v = embd[(size_t)b * width + idx] * sc_embd[b] * w_embd[idx];
    } else {
        idx = (blk128 - half_blks) * 128 + tid;
        v = hidden[(size_t)b * width + idx] * sc_hidden[b] * w_hidden[idx];
    }
    warp_quant_32_to_q8blk(v, q8_out + (size_t)b * (2 * half_blks), blk128, sub, lane);
}

// ============================================================================
// 3. K=2 Trunk Helpers (Embed, RMSNorm+FWHT, GDN K=2 + Zero-Shadow-Slab Commit!)
// ============================================================================
// grid = dim3(n_embd / 512, 2), block = 128
__global__ __launch_bounds__(128, 8)
void embed_rdna_inv_fwht512_k2_kernel(
        const uint32_t * __restrict__ emb_raw, uint32_t emb_type, float t_scale, int n_embd,
        const int32_t * __restrict__ d_toks2, const float * __restrict__ signs,
        const uint32_t * __restrict__ lut32, const uint32_t * __restrict__ shape16,
        float * __restrict__ x_out2) {
    int blk512 = blockIdx.x, b = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int tok = d_toks2[b];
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
    float * row_out = x_out2 + (size_t)b * n_embd;
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        float val = sub[sk];
#pragma unroll
        for (int st = 16; st >= 1; st >>= 1) { float pr = __shfl_xor(val, st, 32); val = (lane & st) ? (pr - val) : (val + pr); }
        int gidx = blk512 * 512 + warp_id * 128 + sk * 32 + lane;
        row_out[gidx] = val * 0.044194173824159216f * signs[gidx];
    }
}

// Batched RMSNorm scale (grid = batch, block = 256)
template <bool WRITE_NORM>
__global__ __launch_bounds__(256, 4)
void rmsnorm_scale_batched_f32_kernel(
        const float * __restrict__ x, const float * __restrict__ norm_w,
        float * __restrict__ x_norm, float * __restrict__ d_rms_scales, int n_embd, float eps) {
    int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n4 = n_embd >> 2;
    const float4 * x4 = (const float4 *)(x + (size_t)b * n_embd);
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
        wr[0] = sc; d_rms_scales[b] = sc;
    }
    if constexpr (WRITE_NORM) {
        __syncthreads();
        float sc = wr[0];
        const float4 * nw4 = (const float4 *)norm_w;
        float4 * o4 = (float4 *)(x_norm + (size_t)b * n_embd);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], w = nw4[i];
            o4[i] = make_float4(v.x*sc*w.x, v.y*sc*w.y, v.z*sc*w.z, v.w*sc*w.w);
        }
    }
}

// Batched RMSNorm + FWHT-512 -> Q8Blk128 (grid = dim3(width / 512, batch), block = 128)
template <bool FROM_X_NORM>
__global__ __launch_bounds__(128, 8)
void rmsnorm_fwht512_q8_batched_kernel(
        const float * __restrict__ src_x, const float * __restrict__ norm_w,
        const float * __restrict__ signs, const float * __restrict__ d_rms_scales,
        Q8Blk128 * __restrict__ q8_out, int width) {
    int blk512 = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float * xr = src_x + (size_t)b * width;
    float sc = FROM_X_NORM ? 1.0f : d_rms_scales[b];
    float v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int idx = blk512 * 512 + g * 128 + tid;
        v[g] = FROM_X_NORM ? (xr[idx] * signs[idx]) : (xr[idx] * sc * norm_w[idx] * signs[idx]);
    }
    __shared__ float s[512];
    fwht_512_q8_1barrier(v, s, q8_out + (size_t)b * (width >> 7), blk512, tid, warp_id, lane);
}

// GDN K=2 Alpha/Beta (reads w_beta/w_alpha ONCE for BOTH tokens! grid = dim3(n_v_heads, 2), block = 256)
__global__ __launch_bounds__(256, 4)
void gdn_alpha_beta_k2_kernel(
        const float * __restrict__ x_norm2, const __half * __restrict__ w_beta, const __half * __restrict__ w_alpha,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        float * __restrict__ beta_out2, float * __restrict__ g_out2, int n_embd, int n_v_heads) {
    int h = blockIdx.x, kind = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n4 = n_embd >> 2;
    const float4 * x0 = (const float4 *)(x_norm2);
    const float4 * x1 = (const float4 *)(x_norm2 + n_embd);
    const __half2 * w2 = (const __half2 *)((kind == 0 ? w_beta : w_alpha) + (size_t)h * n_embd);
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float2 lo = __half22float2(w2[2 * i + 0]), hi = __half22float2(w2[2 * i + 1]);
        float4 a = x0[i], b = x1[i];
        s0 = __fmaf_rn(a.x, lo.x, __fmaf_rn(a.y, lo.y, __fmaf_rn(a.z, hi.x, __fmaf_rn(a.w, hi.y, s0))));
        s1 = __fmaf_rn(b.x, lo.x, __fmaf_rn(b.y, lo.y, __fmaf_rn(b.z, hi.x, __fmaf_rn(b.w, hi.y, s1))));
    }
    s0 = warp_reduce_sum32(s0); s1 = warp_reduce_sum32(s1);
    __shared__ float wr0[8], wr1[8];
    if (lane == 0) { wr0[wid] = s0; wr1[wid] = s1; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int w = 0; w < 8; ++w) { t0 += wr0[w]; t1 += wr1[w]; }
        if (kind == 0) {
            beta_out2[h]             = 1.0f / (1.0f + expf(-t0));
            beta_out2[n_v_heads + h] = 1.0f / (1.0f + expf(-t1));
        } else {
            float u0 = t0 + dt_bias[h], u1 = t1 + dt_bias[h];
            g_out2[h]             = ((u0 > 20.0f) ? u0 : log1pf(expf(u0))) * ssm_a[h];
            g_out2[n_v_heads + h] = ((u1 > 20.0f) ? u1 : log1pf(expf(u1))) * ssm_a[h];
        }
    }
}

// GDN K=2 Conv1D + SiLU + QK L2 norm:
// Commits tok_0 in-place into conv_state ([s1, s2, x0]), saves x1 into d_x1_save (for commit on accept!)
// grid = conv_ch / 128, block = 128
__global__ __launch_bounds__(128, 4)
void gdn_conv1d_silu_qk_l2_k2_kernel(
        const float * __restrict__ qkv_in2, const float * __restrict__ w_conv,
        float * __restrict__ conv_state, float * __restrict__ d_x1_save,
        float * __restrict__ qkv_out2, int conv_ch, int n_qk_heads, float eps) {
    int h = blockIdx.x, tid = threadIdx.x, c = h * 128 + tid;
    float * st = conv_state + (size_t)c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x0 = qkv_in2[c];
    float x1 = qkv_in2[conv_ch + c];
    const float * wc = w_conv + (size_t)c * 4;
    float y0 = silu_f(s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + x0 * wc[3]);
    float y1 = silu_f(s1 * wc[0] + s2 * wc[1] + x0 * wc[2] + x1 * wc[3]);
    // Permanently commit tok_0 (always accepted!) and save x1 for conditional step-1 commit!
    st[0] = s1; st[1] = s2; st[2] = x0;
    d_x1_save[c] = x1;

    if (h < n_qk_heads) {
        int wid = tid >> 5, lane = tid & 31;
        float ss0 = warp_reduce_sum32(y0 * y0), ss1 = warp_reduce_sum32(y1 * y1);
        __shared__ float wr0[4], wr1[4];
        if (lane == 0) { wr0[wid] = ss0; wr1[wid] = ss1; }
        __syncthreads();
        if (tid == 0) {
            wr0[0] = rsqrtf(wr0[0] + wr0[1] + wr0[2] + wr0[3] + eps);
            wr1[0] = rsqrtf(wr1[0] + wr1[1] + wr1[2] + wr1[3] + eps);
        }
        __syncthreads();
        y0 *= wr0[0]; y1 *= wr1[0];
    }
    qkv_out2[c]           = y0;
    qkv_out2[conv_ch + c] = y1;
}

// GDN K=2 Recurrence (ZERO 150 MiB SHADOW SLAB!!):
//   - Reads S ONCE, advances S -> S_0 (for tok_0), WRITES S_0 in-place to s_state!
//   - Continues in registers with tok_1 -> computes out_1 WITHOUT overwriting S_0!
//   - Saves tiny step-1 params (k1, v1, ge1, beta1) (~32 KB/layer -> 1.55 MiB total for 48 layers!)
// grid = dim3(n_v_heads, 8), block = dim3(32, 4)
__global__ __launch_bounds__(128, 4)
void gdn_recurrence_k2_kernel(
        const float * __restrict__ qkv_conv2, const float * __restrict__ g_vec2, const float * __restrict__ beta_vec2,
        float * __restrict__ s_state, float * __restrict__ s_out_raw2,
        float * __restrict__ d_k1_save, float * __restrict__ d_v1_save,
        float * __restrict__ d_ge1_save, float * __restrict__ d_beta1_save,
        int conv_ch, int n_k_heads, int n_v_heads, bool grouped_heads) {
    int h = blockIdx.x, warp_id = threadIdx.y, lane = threadIdx.x;
    int col = (blockIdx.y * 4 + warp_id) * 4 + (lane >> 3);
    int lane_in_col = lane & 7;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int d_inner = n_v_heads * 128;

    const float * qc0 = qkv_conv2;
    const float * qc1 = qkv_conv2 + conv_ch;
    float4 * S_col = (float4 *)(s_state + ((size_t)h * 128 + col) * 128);
    float4 sr[4], qr0[4], kr0[4];
    const float4 * q0_4 = (const float4 *)(qc0 + k_head * 128);
    const float4 * k0_4 = (const float4 *)(qc0 + key_dim + k_head * 128);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i4 = r * 8 + lane_in_col;
        sr[r] = S_col[i4]; qr0[r] = q0_4[i4]; kr0[r] = k0_4[i4];
    }

    // Step 0 (tok_0 — ALWAYS ACCEPTED -> commit sr_0 back to S_col!)
    float ge0 = expf(g_vec2[h]), beta0 = beta_vec2[h], v0 = qc0[2 * key_dim + h * 128 + col];
    float kv0 = gdn_dot16_fma(sr, kr0);
    float delta0 = gdn_delta_fma(v0, ge0, kv0, beta0);
    gdn_state_update_fma(sr, kr0, ge0, delta0);
#pragma unroll
    for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r]; // Commit S_0!
    float o0 = gdn_dot16_fma(sr, qr0);
    if (lane_in_col == 0) s_out_raw2[h * 128 + col] = __fmul_rn(o0, 0.08838834764831843f);

    // Step 1 (tok_1 — SPECULATIVE -> compute out_1 in registers, do NOT overwrite S_col yet!)
    const float4 * q1_4 = (const float4 *)(qc1 + k_head * 128);
    const float4 * k1_4 = (const float4 *)(qc1 + key_dim + k_head * 128);
    float4 qr1[4], kr1[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i4 = r * 8 + lane_in_col;
        qr1[r] = q1_4[i4]; kr1[r] = k1_4[i4];
    }
    float ge1 = expf(g_vec2[n_v_heads + h]), beta1 = beta_vec2[n_v_heads + h];
    float v1 = qc1[2 * key_dim + h * 128 + col];
    float kv1 = gdn_dot16_fma(sr, kr1);
    float delta1 = gdn_delta_fma(v1, ge1, kv1, beta1);
    gdn_state_update_fma(sr, kr1, ge1, delta1);
    float o1 = gdn_dot16_fma(sr, qr1);
    if (lane_in_col == 0) {
        s_out_raw2[d_inner + h * 128 + col] = __fmul_rn(o1, 0.08838834764831843f);
        d_v1_save[h * 128 + col] = v1;
        if (col == 0) {
            d_ge1_save[h] = ge1;
            d_beta1_save[h] = beta1;
        }
    }
    // Save k1 once per k_head (first head in group, col==0)
    if (col == 0 && (grouped_heads ? ((h % rep) == 0) : (h < n_k_heads))) {
        float4 * ks4 = (float4 *)(d_k1_save + k_head * 128);
#pragma unroll
        for (int r = 0; r < 4; ++r) ks4[r * 8 + lane_in_col] = kr1[r];
    }
}

// Single-launch commit of ALL 48 GDN layers' S_1 states when tok_draft is ACCEPTED (~0.50 ms total!)
// grid = dim3(n_v_heads, 8, n_gdn_layers), block = dim3(32, 4)
__global__ __launch_bounds__(128, 4)
void gdn_commit_step1_ssm_all_kernel(
        float * const * __restrict__ d_ssm_ptrs,
        const float * __restrict__ d_k1_all, const float * __restrict__ d_v1_all,
        const float * __restrict__ d_ge1_all, const float * __restrict__ d_beta1_all,
        int n_k_heads, int n_v_heads, bool grouped_heads) {
    int h = blockIdx.x, warp_id = threadIdx.y, lane = threadIdx.x, gi = blockIdx.z;
    int col = (blockIdx.y * 4 + warp_id) * 4 + (lane >> 3);
    int lane_in_col = lane & 7;
    int rep = n_v_heads / n_k_heads;
    int k_head = grouped_heads ? (h / rep) : (h % n_k_heads);
    int key_dim = n_k_heads * 128;
    int d_inner = n_v_heads * 128;

    float * s_state = d_ssm_ptrs[gi];
    const float * k1_layer = d_k1_all + (size_t)gi * key_dim;
    const float * v1_layer = d_v1_all + (size_t)gi * d_inner;
    float ge1   = d_ge1_all[(size_t)gi * n_v_heads + h];
    float beta1 = d_beta1_all[(size_t)gi * n_v_heads + h];

    float4 * S_col = (float4 *)(s_state + ((size_t)h * 128 + col) * 128);
    const float4 * k1_4 = (const float4 *)(k1_layer + k_head * 128);
    float4 sr[4], kr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i4 = r * 8 + lane_in_col;
        sr[r] = S_col[i4]; kr[r] = k1_4[i4];
    }
    float v1 = v1_layer[h * 128 + col];
    float kv = gdn_dot16_fma(sr, kr);
    float delta = gdn_delta_fma(v1, ge1, kv, beta1);
    gdn_state_update_fma(sr, kr, ge1, delta);
#pragma unroll
    for (int r = 0; r < 4; ++r) S_col[r * 8 + lane_in_col] = sr[r];
}

// Single-launch commit of ALL 48 GDN layers' conv_state step-1 when tok_draft is ACCEPTED (~0.01 ms!)
// grid = dim3((conv_ch + 255) / 256, n_gdn_layers), block = 256
__global__ __launch_bounds__(256, 4)
void gdn_commit_step1_conv_all_kernel(
        float * const * __restrict__ d_conv_ptrs,
        const float * __restrict__ d_x1_all, int conv_ch) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= conv_ch) return;
    float * conv_state = d_conv_ptrs[gi];
    float * st = conv_state + (size_t)c * 3;
    float s1 = st[1], s2 = st[2];
    st[0] = s1; st[1] = s2; st[2] = d_x1_all[(size_t)gi * conv_ch + c];
}

// K=2 Argmax stage 2: reads 2 partial arrays (for logits_0 and logits_1), writes d_out_pair[2]
__global__ __launch_bounds__(256, 1)
void argmax_pair_stage2_kernel(
        const float * __restrict__ pv0, const int32_t * __restrict__ pi0,
        const float * __restrict__ pv1, const int32_t * __restrict__ pi1,
        int np, int32_t * __restrict__ d_out_pair) {
    int b = blockIdx.x; // 0 or 1
    const float * pv = (b == 0) ? pv0 : pv1;
    const int32_t * pi = (b == 0) ? pi0 : pi1;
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
        d_out_pair[b] = si[0];
    }
}

// ============================================================================
// 4. MTP + K=2 Runtime Workspace (only allocated when `--mtp <path>` is used!)
//    Total extra scratch VRAM: ~18 MiB (+ ~6 MiB for 1-layer MTP KV cache)!
// ============================================================================
struct MTPWorkspace {
    uint8_t * d_slab = nullptr;
    size_t slab_bytes = 0;

    // Trunk K=2/K=3 activation buffers (3 contiguous slots!)
    float    * d_x2            = nullptr; // [3, n_embd]
    float    * d_x_norm2       = nullptr; // [3, n_embd]
    float    * d_rms2          = nullptr; // [3]
    Q8Blk128 * d_q8_embd2      = nullptr; // [3, n_embd/128]
    Q8Blk128 * d_q8_gdn2       = nullptr; // [3, gdn_d_inner/128]
    Q8Blk128 * d_q8_ff2        = nullptr; // [3, n_ff/128]
    float    * d_gdn_qkv2      = nullptr; // [3, conv_ch]
    float    * d_gdn_gate2     = nullptr; // [3, gdn_d_inner]
    float    * d_gdn_qkv_conv2 = nullptr; // [3, conv_ch]
    float    * d_gdn_beta2     = nullptr; // [3, n_v_heads]
    float    * d_gdn_g2        = nullptr; // [3, n_v_heads]
    float    * d_gdn_s_out2    = nullptr; // [3, gdn_d_inner]
    float    * d_gdn_norm_out2 = nullptr; // [3, gdn_d_inner]
    float    * d_fa_q2         = nullptr; // [3, n_head * 512] (or [3, n_head * head_dim] for MiniCPM5)
    float    * d_fa_gate2      = nullptr; // [3, n_head * head_dim] (MiniCPM5 separate attn_gate)
    float    * d_fa_k2         = nullptr; // [3, n_kv * head_dim]
    float    * d_fa_v2         = nullptr; // [3, n_kv * head_dim]
    float    * d_fa_q_rot2     = nullptr; // [3, n_head * head_dim]
    float    * d_fa_out2       = nullptr; // [3, n_head * head_dim]
    float    * d_fa_part_m3    = nullptr; // [3, n_head, FA_SPLIT_KV] (Single-KV-Read K=2/K=3 FA!)
    float    * d_fa_part_l3    = nullptr; // [3, n_head, FA_SPLIT_KV]
    float    * d_fa_part_o3    = nullptr; // [3, n_head, FA_SPLIT_KV, head_dim]
    float    * d_ffn_gate2     = nullptr; // [3, n_ff]
    float    * d_ffn_up2       = nullptr; // [3, n_ff]
    float    * d_ffn_mid2      = nullptr; // [3, n_ff]
    // MiniCPM5 K=3 MoE scratch (0 bytes for non-MoE!)
    float    * d_router_logits3 = nullptr; // [3, n_expert]
    int32_t  * d_moe_idx3       = nullptr; // [3, n_expert_used]
    float    * d_moe_w3         = nullptr; // [3, n_expert_used]
    Q8Blk128 * d_q8_moe3        = nullptr; // [3 * (n_expert_used + 1), n_ff_exp / 128]
    float    * d_logits2       = nullptr; // [3, n_vocab]
    float    * d_pv0 = nullptr, * d_pv1 = nullptr, * d_pv2 = nullptr;
    int32_t  * d_pi0 = nullptr, * d_pi1 = nullptr, * d_pi2 = nullptr;
    int32_t  * d_toks2         = nullptr; // [3] input tokens [tok_cur, d1, d2]
    int32_t  * d_pos2          = nullptr; // [3] [pos, pos+1, pos+2]
    int32_t  * d_verify_out    = nullptr; // [3] [tv0, tv1, tb]

    // GDN step-1 & step-2 deferred commit buffers across all n_gdn_layers (~7.0 MiB total!)
    float * d_gdn_x1_all    = nullptr; // [n_gdn, conv_ch]
    float * d_gdn_k1_all    = nullptr; // [n_gdn, key_dim]
    float * d_gdn_v1_all    = nullptr; // [n_gdn, d_inner]
    float * d_gdn_ge1_all   = nullptr; // [n_gdn, n_v_heads]
    float * d_gdn_beta1_all = nullptr; // [n_gdn, n_v_heads]
    float * d_gdn_x2_all    = nullptr; // [n_gdn, conv_ch]
    float * d_gdn_k2_all    = nullptr; // [n_gdn, key_dim]
    float * d_gdn_v2_all    = nullptr; // [n_gdn, d_inner]
    float * d_gdn_ge2_all   = nullptr; // [n_gdn, n_v_heads]
    float * d_gdn_beta2_all = nullptr; // [n_gdn, n_v_heads]

    // Deterministic SPLIT_K partial buffers for K=2 / K=3 (0 atomicAdd!)
    float * d_splitk0 = nullptr; // [4 * max_M]
    float * d_splitk1 = nullptr; // [4 * max_M]
    float * d_splitk2 = nullptr; // [4 * max_M]

    // MTP 1-layer scratch & paged KV cache (reuses KVMode of trunk!)
    static constexpr int DRAFT_SUB_TILES = 2048;
    static constexpr int DRAFT_SUB_VOCAB = DRAFT_SUB_TILES * 32; // 65,536 tokens (26.4% of 248,320!)

    float    * d_mtp_embd2      = nullptr; // [3, n_embd]
    float    * d_mtp_rms_e2     = nullptr; // [3]
    float    * d_mtp_rms_h2     = nullptr; // [3]
    Q8Blk128 * d_mtp_q8_2d2     = nullptr; // [3, 2*n_embd/128]
    float    * d_mtp_x2         = nullptr; // [3, n_embd]
    int32_t  * d_mtp_toks2      = nullptr; // [3]
    int32_t  * d_mtp_pos2       = nullptr; // [3]
    int32_t  * d_mtp_draft      = nullptr; // [2] [d1, d2]
    int32_t  * d_draft_tiles    = nullptr; // [DRAFT_SUB_TILES] tile indices into m.output_head
    int32_t  * d_draft_tile_rev = nullptr; // [n_vocab / 32] reverse map tile -> out_tile (-1 if absent)
    float    * d_draft_logits   = nullptr; // [DRAFT_SUB_VOCAB] compact draft logits (256 KB)
    bool       trunk_k3_ready   = false;
    bool       use_fr_spec      = false;
    int        n_vocab_tiles    = 0;
    std::vector<int32_t> h_draft_tiles;

    // MTP 1-layer KV cache
    int max_pages = 0, allocated_pages = 0;
    size_t kv_pg_bytes = 0;
    std::vector<uint8_t *> h_pages;
    std::vector<uint8_t *> kv_slabs;
    uint8_t ** d_page_table = nullptr;

    // Pinned host comms (zero-overhead D2H/H2D)
    int32_t * h_pair_pin = nullptr; // [8]: [tv0, tv1, tb/d1, d2, ...]

    // hipGraphs for K=2 and K=3 trunk verify + chained MTP accept/reject!
    hipGraph_t graph_k2 = nullptr;
    hipGraphExec_t graph_k2_exec = nullptr;
    hipGraph_t graph_mtp_acc = nullptr;
    hipGraphExec_t graph_mtp_acc_exec = nullptr;
    hipGraph_t graph_mtp_rej = nullptr;
    hipGraphExec_t graph_mtp_rej_exec = nullptr;
    hipGraph_t graph_k3_nologit = nullptr;
    hipGraphExec_t graph_k3_nologit_exec = nullptr;

    hipGraph_t graph_k3 = nullptr;
    hipGraphExec_t graph_k3_exec = nullptr;
    hipGraph_t graph_mtp3_acc0 = nullptr;
    hipGraphExec_t graph_mtp3_acc0_exec = nullptr;
    hipGraph_t graph_mtp3_acc1 = nullptr;
    hipGraphExec_t graph_mtp3_acc1_exec = nullptr;
    hipGraph_t graph_mtp3_acc2 = nullptr;
    hipGraphExec_t graph_mtp3_acc2_exec = nullptr;
    // Graphed MTP3 step-1 (GDN commit + MTP draft-1 logits) & step-2 (MTP draft-2 logits) for Grammar & Stochastic!
    hipGraph_t graph_mtp3_s1_acc0 = nullptr, graph_mtp3_s1_acc1 = nullptr, graph_mtp3_s1_acc2 = nullptr;
    hipGraphExec_t graph_mtp3_s1_acc0_exec = nullptr, graph_mtp3_s1_acc1_exec = nullptr, graph_mtp3_s1_acc2_exec = nullptr;
    hipGraph_t graph_mtp3_s2_acc0 = nullptr, graph_mtp3_s2_acc1 = nullptr, graph_mtp3_s2_acc2 = nullptr;
    hipGraphExec_t graph_mtp3_s2_acc0_exec = nullptr, graph_mtp3_s2_acc1_exec = nullptr, graph_mtp3_s2_acc2_exec = nullptr;

    void init(const RDNAModel & m, int n_gdn_layers, int init_pages, int max_p, size_t page_bytes, bool enable_fr_spec = true) {
        max_pages = max_p; kv_pg_bytes = page_bytes;
        n_vocab_tiles = m.n_vocab / 32;
        use_fr_spec = enable_fr_spec && (n_vocab_tiles > DRAFT_SUB_TILES);
        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto resv = [&](size_t nb) -> size_t { size_t o = off; off += a256(nb); return o; };
        int key_dim = m.gdn_num_k_heads * 128;

        size_t o_x2      = resv(3ULL * m.n_embd * 4);
        size_t o_xn2     = resv(3ULL * m.n_embd * 4);
        size_t o_rms2    = resv(16);
        size_t o_q8e2    = resv(3ULL * (m.n_embd / 128) * sizeof(Q8Blk128));
        size_t o_q8g2    = resv(3ULL * (m.gdn_d_inner / 128) * sizeof(Q8Blk128));
        size_t o_q8f2    = resv(3ULL * (m.n_ff / 128) * sizeof(Q8Blk128));
        size_t o_gqkv2   = resv(3ULL * m.gdn_conv_channels * 4);
        size_t o_ggate2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_gconv2  = resv(3ULL * m.gdn_conv_channels * 4);
        size_t o_gbeta2  = resv(3ULL * m.gdn_num_v_heads * 4);
        size_t o_gg2     = resv(3ULL * m.gdn_num_v_heads * 4);
        size_t o_gsout2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_gnout2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_fq2     = resv(3ULL * m.n_head * 512 * 4);
        size_t o_fk2     = resv(3ULL * m.n_head_kv * 256 * 4);
        size_t o_fv2     = resv(3ULL * m.n_head_kv * 256 * 4);
        size_t o_fqrot2  = resv(3ULL * m.n_head * 256 * 4);
        size_t o_fout2   = resv(3ULL * m.n_head * 256 * 4);
        size_t o_fpm3    = resv(3ULL * m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpl3    = resv(3ULL * m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpo3    = resv(3ULL * m.n_head * FA_SPLIT_KV * 256 * 4);
        size_t o_ffg2    = resv(3ULL * m.n_ff * 4);
        size_t o_ffu2    = resv(3ULL * m.n_ff * 4);
        size_t o_ffm2    = resv(3ULL * m.n_ff * 4);
        size_t o_log2    = resv(3ULL * m.n_vocab * 4);
        size_t o_pv0     = resv(256 * 4), o_pv1 = resv(256 * 4), o_pv2 = resv(256 * 4);
        size_t o_pi0     = resv(256 * 4), o_pi1 = resv(256 * 4), o_pi2 = resv(256 * 4);
        size_t o_toks2   = resv(16), o_pos2 = resv(16), o_vout = resv(16);
        size_t o_x1all   = resv((size_t)n_gdn_layers * m.gdn_conv_channels * 4);
        size_t o_k1all   = resv((size_t)n_gdn_layers * key_dim * 4);
        size_t o_v1all   = resv((size_t)n_gdn_layers * m.gdn_d_inner * 4);
        size_t o_ge1all  = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_b1all   = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_x2all   = resv((size_t)n_gdn_layers * m.gdn_conv_channels * 4);
        size_t o_k2all   = resv((size_t)n_gdn_layers * key_dim * 4);
        size_t o_v2all   = resv((size_t)n_gdn_layers * m.gdn_d_inner * 4);
        size_t o_ge2all  = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_b2all   = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        int max_sk_m = std::max({m.n_embd, m.n_ff, m.gdn_conv_channels, m.n_head * 512});
        size_t o_sk0     = resv(4ULL * max_sk_m * 4);
        size_t o_sk1     = resv(4ULL * max_sk_m * 4);
        size_t o_sk2     = resv(4ULL * max_sk_m * 4);
        size_t o_me2     = resv(3ULL * m.n_embd * 4);
        size_t o_mre2    = resv(16), o_mrh2 = resv(16);
        size_t o_mq82d   = resv(3ULL * (2 * m.n_embd / 128) * sizeof(Q8Blk128));
        size_t o_mx2     = resv(3ULL * m.n_embd * 4);
        size_t o_mt2     = resv(16), o_mp2 = resv(16), o_md = resv(16);
        size_t o_dtiles  = resv((size_t)DRAFT_SUB_TILES * 4);
        size_t o_drev    = resv((size_t)std::max(1, n_vocab_tiles) * 4);
        size_t o_dlog    = resv((size_t)DRAFT_SUB_VOCAB * 4);
        size_t o_pt      = resv((size_t)max_pages * sizeof(uint8_t *));

        slab_bytes = off;
        HIP_CHECK(hipMalloc(&d_slab, slab_bytes));
        HIP_CHECK(hipMemset(d_slab, 0, slab_bytes));
        auto p = [&](size_t o) -> uint8_t * { return d_slab + o; };
        d_x2 = (float *)p(o_x2); d_x_norm2 = (float *)p(o_xn2); d_rms2 = (float *)p(o_rms2);
        d_q8_embd2 = (Q8Blk128 *)p(o_q8e2); d_q8_gdn2 = (Q8Blk128 *)p(o_q8g2); d_q8_ff2 = (Q8Blk128 *)p(o_q8f2);
        d_gdn_qkv2 = (float *)p(o_gqkv2); d_gdn_gate2 = (float *)p(o_ggate2); d_gdn_qkv_conv2 = (float *)p(o_gconv2);
        d_gdn_beta2 = (float *)p(o_gbeta2); d_gdn_g2 = (float *)p(o_gg2);
        d_gdn_s_out2 = (float *)p(o_gsout2); d_gdn_norm_out2 = (float *)p(o_gnout2);
        d_fa_q2 = (float *)p(o_fq2); d_fa_k2 = (float *)p(o_fk2); d_fa_v2 = (float *)p(o_fv2);
        d_fa_q_rot2 = (float *)p(o_fqrot2); d_fa_out2 = (float *)p(o_fout2);
        d_fa_part_m3 = (float *)p(o_fpm3); d_fa_part_l3 = (float *)p(o_fpl3); d_fa_part_o3 = (float *)p(o_fpo3);
        d_ffn_gate2 = (float *)p(o_ffg2); d_ffn_up2 = (float *)p(o_ffu2); d_ffn_mid2 = (float *)p(o_ffm2);
        d_logits2 = (float *)p(o_log2);
        d_pv0 = (float *)p(o_pv0); d_pv1 = (float *)p(o_pv1); d_pv2 = (float *)p(o_pv2);
        d_pi0 = (int32_t *)p(o_pi0); d_pi1 = (int32_t *)p(o_pi1); d_pi2 = (int32_t *)p(o_pi2);
        d_toks2 = (int32_t *)p(o_toks2); d_pos2 = (int32_t *)p(o_pos2); d_verify_out = (int32_t *)p(o_vout);
        d_gdn_x1_all = (float *)p(o_x1all); d_gdn_k1_all = (float *)p(o_k1all); d_gdn_v1_all = (float *)p(o_v1all);
        d_gdn_ge1_all = (float *)p(o_ge1all); d_gdn_beta1_all = (float *)p(o_b1all);
        d_gdn_x2_all = (float *)p(o_x2all); d_gdn_k2_all = (float *)p(o_k2all); d_gdn_v2_all = (float *)p(o_v2all);
        d_gdn_ge2_all = (float *)p(o_ge2all); d_gdn_beta2_all = (float *)p(o_b2all);
        d_splitk0 = (float *)p(o_sk0); d_splitk1 = (float *)p(o_sk1); d_splitk2 = (float *)p(o_sk2);
        d_mtp_embd2 = (float *)p(o_me2); d_mtp_rms_e2 = (float *)p(o_mre2); d_mtp_rms_h2 = (float *)p(o_mrh2);
        d_mtp_q8_2d2 = (Q8Blk128 *)p(o_mq82d); d_mtp_x2 = (float *)p(o_mx2);
        d_mtp_toks2 = (int32_t *)p(o_mt2); d_mtp_pos2 = (int32_t *)p(o_mp2); d_mtp_draft = (int32_t *)p(o_md);
        d_draft_tiles = (int32_t *)p(o_dtiles); d_draft_tile_rev = (int32_t *)p(o_drev); d_draft_logits = (float *)p(o_dlog);
        d_page_table = (uint8_t **)p(o_pt);

        HIP_CHECK(hipHostMalloc(&h_pair_pin, 32));
        trunk_k3_ready = true;
        ensure_pages(init_pages);

        if (use_fr_spec) {
            // Default bilingual EN+CJK+Special FR-Spec tile subset (2048 tiles = 65,536 tokens = 26.4% of 248K)
            std::vector<int32_t> def_tiles;
            def_tiles.reserve(DRAFT_SUB_TILES);
            std::vector<uint8_t> seen(n_vocab_tiles, 0);
            auto add_t = [&](int t) {
                if (t >= 0 && t < n_vocab_tiles && !seen[t] && (int)def_tiles.size() < DRAFT_SUB_TILES) {
                    seen[t] = 1; def_tiles.push_back(t);
                }
            };
            if (m.eos_token_id >= 0) add_t(m.eos_token_id / 32);
            if (m.eot_token_id >= 0) add_t(m.eot_token_id / 32);
            if (7751 < n_vocab_tiles) add_t(7751);
            if (7752 < n_vocab_tiles) add_t(7752);
            for (int t = 0; t < 1024; ++t) add_t(t);           // top 32K EN/ASCII/Code/JSON
            for (int t = 2992; t < 4016; ++t) add_t(t);        // top 32K CJK
            for (int t = 1024; (int)def_tiles.size() < DRAFT_SUB_TILES && t < n_vocab_tiles; ++t) add_t(t);
            set_draft_tiles(def_tiles.data(), (int)def_tiles.size(), nullptr);
        }
    }

    bool set_draft_tiles(const int32_t * tiles, int n, hipStream_t s) {
        if (!use_fr_spec || !tiles || n <= 0) return false;
        std::vector<int32_t> clean;
        clean.reserve(DRAFT_SUB_TILES);
        std::vector<int32_t> rev(n_vocab_tiles, -1);
        for (int i = 0; i < n && (int)clean.size() < DRAFT_SUB_TILES; ++i) {
            int32_t t = tiles[i];
            if (t < 0 || t >= n_vocab_tiles) return false;
            if (rev[t] < 0) {
                rev[t] = (int32_t)clean.size();
                clean.push_back(t);
            }
        }
        for (int t = 0; (int)clean.size() < DRAFT_SUB_TILES && t < n_vocab_tiles; ++t) {
            if (rev[t] < 0) {
                rev[t] = (int32_t)clean.size();
                clean.push_back(t);
            }
        }
        h_draft_tiles = std::move(clean);
        if (s) {
            HIP_CHECK(hipMemcpyAsync(d_draft_tiles,    h_draft_tiles.data(), (size_t)DRAFT_SUB_TILES * 4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(d_draft_tile_rev, rev.data(),           (size_t)n_vocab_tiles * 4,   hipMemcpyHostToDevice, s));
        } else {
            HIP_CHECK(hipMemcpy(d_draft_tiles,    h_draft_tiles.data(), (size_t)DRAFT_SUB_TILES * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_draft_tile_rev, rev.data(),           (size_t)n_vocab_tiles * 4,   hipMemcpyHostToDevice));
        }
        return true;
    }

    // Lightweight Trunk-K3-only init for No-MTP models (~8.2 MiB on 9B, 0 MTP weights, 0 MTP KV!)
    void init_trunk_verify_only(const RDNAModel & m, int n_gdn_layers) {
        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto resv = [&](size_t nb) -> size_t { size_t o = off; off += a256(nb); return o; };
        int key_dim = m.gdn_num_k_heads * 128;

        size_t o_x2      = resv(3ULL * m.n_embd * 4);
        size_t o_xn2     = resv(3ULL * m.n_embd * 4);
        size_t o_rms2    = resv(16);
        size_t o_q8e2    = resv(3ULL * (m.n_embd / 128) * sizeof(Q8Blk128));
        size_t o_q8g2    = resv(3ULL * (std::max(m.gdn_d_inner, m.n_head * m.head_dim) / 128) * sizeof(Q8Blk128));
        size_t o_q8f2    = resv(3ULL * (m.n_ff / 128) * sizeof(Q8Blk128));
        size_t o_gqkv2   = resv(3ULL * m.gdn_conv_channels * 4);
        size_t o_ggate2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_gconv2  = resv(3ULL * m.gdn_conv_channels * 4);
        size_t o_gbeta2  = resv(3ULL * m.gdn_num_v_heads * 4);
        size_t o_gg2     = resv(3ULL * m.gdn_num_v_heads * 4);
        size_t o_gsout2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_gnout2  = resv(3ULL * m.gdn_d_inner * 4);
        size_t o_fq2     = resv(3ULL * m.n_head * (m.is_minicpm5_moe ? m.head_dim : (2 * m.head_dim)) * 4);
        size_t o_fgate2  = m.is_minicpm5_moe ? resv(3ULL * m.n_head * m.head_dim * 4) : 0;
        size_t o_fk2     = resv(3ULL * m.n_head_kv * m.head_dim * 4);
        size_t o_fv2     = resv(3ULL * m.n_head_kv * m.head_dim * 4);
        size_t o_fqrot2  = resv(3ULL * m.n_head * m.head_dim * 4);
        size_t o_fout2   = resv(3ULL * m.n_head * m.head_dim * 4);
        size_t o_fpm3    = resv(3ULL * m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpl3    = resv(3ULL * m.n_head * FA_SPLIT_KV * 4);
        size_t o_fpo3    = resv(3ULL * m.n_head * FA_SPLIT_KV * m.head_dim * 4);
        size_t o_ffg2    = resv(3ULL * m.n_ff * 4);
        size_t o_ffu2    = resv(3ULL * m.n_ff * 4);
        size_t o_ffm2    = resv(3ULL * m.n_ff * 4);
        size_t o_rlog3   = m.is_minicpm5_moe ? resv(3ULL * m.n_expert * 4) : 0;
        size_t o_midx3   = m.is_minicpm5_moe ? resv(3ULL * m.n_expert_used * 4) : 0;
        size_t o_mw3     = m.is_minicpm5_moe ? resv(3ULL * m.n_expert_used * 4) : 0;
        size_t o_q8m3    = m.is_minicpm5_moe ? resv(3ULL * (m.n_expert_used + 1) * (m.n_ff_exp / 128) * sizeof(Q8Blk128)) : 0;
        size_t o_log2    = resv(3ULL * m.n_vocab * 4);
        size_t o_pv0     = resv(256 * 4), o_pv1 = resv(256 * 4), o_pv2 = resv(256 * 4);
        size_t o_pi0     = resv(256 * 4), o_pi1 = resv(256 * 4), o_pi2 = resv(256 * 4);
        size_t o_toks2   = resv(16), o_pos2 = resv(16), o_vout = resv(16);
        size_t o_x1all   = resv((size_t)n_gdn_layers * m.gdn_conv_channels * 4);
        size_t o_k1all   = resv((size_t)n_gdn_layers * key_dim * 4);
        size_t o_v1all   = resv((size_t)n_gdn_layers * m.gdn_d_inner * 4);
        size_t o_ge1all  = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_b1all   = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_x2all   = resv((size_t)n_gdn_layers * m.gdn_conv_channels * 4);
        size_t o_k2all   = resv((size_t)n_gdn_layers * key_dim * 4);
        size_t o_v2all   = resv((size_t)n_gdn_layers * m.gdn_d_inner * 4);
        size_t o_ge2all  = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        size_t o_b2all   = resv((size_t)n_gdn_layers * m.gdn_num_v_heads * 4);
        int max_sk_m = std::max({m.n_embd, m.n_ff, m.gdn_conv_channels, m.n_head * 2 * m.head_dim});
        size_t sk_elems  = std::max((size_t)4ULL * max_sk_m, (size_t)3ULL * 9ULL * m.n_embd);
        size_t o_sk0     = resv(sk_elems * 4);
        size_t o_sk1     = resv(sk_elems * 4);
        size_t o_sk2     = resv(sk_elems * 4);

        slab_bytes = off;
        HIP_CHECK(hipMalloc(&d_slab, slab_bytes));
        HIP_CHECK(hipMemset(d_slab, 0, slab_bytes));
        auto p = [&](size_t o) -> uint8_t * { return d_slab + o; };
        d_x2 = (float *)p(o_x2); d_x_norm2 = (float *)p(o_xn2); d_rms2 = (float *)p(o_rms2);
        d_q8_embd2 = (Q8Blk128 *)p(o_q8e2); d_q8_gdn2 = (Q8Blk128 *)p(o_q8g2); d_q8_ff2 = (Q8Blk128 *)p(o_q8f2);
        d_gdn_qkv2 = (float *)p(o_gqkv2); d_gdn_gate2 = (float *)p(o_ggate2); d_gdn_qkv_conv2 = (float *)p(o_gconv2);
        d_gdn_beta2 = (float *)p(o_gbeta2); d_gdn_g2 = (float *)p(o_gg2);
        d_gdn_s_out2 = (float *)p(o_gsout2); d_gdn_norm_out2 = (float *)p(o_gnout2);
        d_fa_q2 = (float *)p(o_fq2); d_fa_gate2 = m.is_minicpm5_moe ? (float *)p(o_fgate2) : nullptr;
        d_fa_k2 = (float *)p(o_fk2); d_fa_v2 = (float *)p(o_fv2);
        d_fa_q_rot2 = (float *)p(o_fqrot2); d_fa_out2 = (float *)p(o_fout2);
        d_fa_part_m3 = (float *)p(o_fpm3); d_fa_part_l3 = (float *)p(o_fpl3); d_fa_part_o3 = (float *)p(o_fpo3);
        d_ffn_gate2 = (float *)p(o_ffg2); d_ffn_up2 = (float *)p(o_ffu2); d_ffn_mid2 = (float *)p(o_ffm2);
        if (m.is_minicpm5_moe) {
            d_router_logits3 = (float    *)p(o_rlog3);
            d_moe_idx3       = (int32_t  *)p(o_midx3);
            d_moe_w3         = (float    *)p(o_mw3);
            d_q8_moe3        = (Q8Blk128 *)p(o_q8m3);
        }
        d_logits2 = (float *)p(o_log2);
        d_pv0 = (float *)p(o_pv0); d_pv1 = (float *)p(o_pv1); d_pv2 = (float *)p(o_pv2);
        d_pi0 = (int32_t *)p(o_pi0); d_pi1 = (int32_t *)p(o_pi1); d_pi2 = (int32_t *)p(o_pi2);
        d_toks2 = (int32_t *)p(o_toks2); d_pos2 = (int32_t *)p(o_pos2); d_verify_out = (int32_t *)p(o_vout);
        d_gdn_x1_all = (float *)p(o_x1all); d_gdn_k1_all = (float *)p(o_k1all); d_gdn_v1_all = (float *)p(o_v1all);
        d_gdn_ge1_all = (float *)p(o_ge1all); d_gdn_beta1_all = (float *)p(o_b1all);
        d_gdn_x2_all = (float *)p(o_x2all); d_gdn_k2_all = (float *)p(o_k2all); d_gdn_v2_all = (float *)p(o_v2all);
        d_gdn_ge2_all = (float *)p(o_ge2all); d_gdn_beta2_all = (float *)p(o_b2all);
        d_splitk0 = (float *)p(o_sk0); d_splitk1 = (float *)p(o_sk1); d_splitk2 = (float *)p(o_sk2);

        HIP_CHECK(hipHostMalloc(&h_pair_pin, 32));
        use_fr_spec = false;
        trunk_k3_ready = true;
    }

    void ensure_pages(int needed) {
        if (needed <= allocated_pages) return;
        if (needed > max_pages || kv_pg_bytes == 0 || (size_t)needed > SIZE_MAX / kv_pg_bytes) {
            fprintf(stderr, "ERROR: MTP KV ensure_pages(%d) invalid (max_pages=%d, pg_bytes=%zu)\n", needed, max_pages, kv_pg_bytes);
            exit(1);
        }
        int add_p = needed - allocated_pages;
        uint8_t * sl = nullptr;
        HIP_CHECK(hipMalloc(&sl, (size_t)add_p * kv_pg_bytes));
        kv_slabs.push_back(sl);
        for (int i = 0; i < add_p; ++i) h_pages.push_back(sl + (size_t)i * kv_pg_bytes);
        HIP_CHECK(hipMemcpy(d_page_table, h_pages.data(), (size_t)needed * sizeof(uint8_t *), hipMemcpyHostToDevice));
        allocated_pages = needed;
    }

    void snapshot_kv_to_host(int n_pages, std::vector<uint8_t> & h_buf) const {
        int np = std::max(0, std::min(n_pages, allocated_pages));
        if (np == 0 || kv_pg_bytes == 0 || (size_t)np > SIZE_MAX / kv_pg_bytes) { h_buf.clear(); return; }
        h_buf.resize((size_t)np * kv_pg_bytes);
        size_t off = 0;
        int p = 0;
        while (p < np) {
            uint8_t * base = h_pages[p];
            int run = 1;
            while (p + run < np && h_pages[p + run] == base + (size_t)run * kv_pg_bytes) run++;
            size_t nb = (size_t)run * kv_pg_bytes;
            HIP_CHECK(hipMemcpy(h_buf.data() + off, base, nb, hipMemcpyDeviceToHost));
            off += nb;
            p += run;
        }
    }

    void restore_kv_from_host(int n_pages, const std::vector<uint8_t> & h_buf, hipStream_t s) {
        if (n_pages <= 0 || n_pages > max_pages || !d_page_table || kv_pg_bytes == 0) return;
        if ((size_t)n_pages > SIZE_MAX / kv_pg_bytes) return;
        size_t need = (size_t)n_pages * kv_pg_bytes;
        if (h_buf.size() < need) return;
        ensure_pages(n_pages);
        int np = n_pages;
        size_t off = 0;
        int p = 0;
        while (p < np) {
            uint8_t * base = h_pages[p];
            int run = 1;
            while (p + run < np && h_pages[p + run] == base + (size_t)run * kv_pg_bytes) run++;
            size_t nb = (size_t)run * kv_pg_bytes;
            HIP_CHECK(hipMemcpyAsync(base, h_buf.data() + off, nb, hipMemcpyHostToDevice, s));
            off += nb;
            p += run;
        }
    }

    // B12: Single-page async snapshot/restore for per-page CoW checkpoints
    void snapshot_kv_page_to_host(int page_idx, std::vector<uint8_t> & h_buf, hipStream_t s) const {
        if (page_idx < 0 || page_idx >= allocated_pages || kv_pg_bytes == 0) { h_buf.clear(); return; }
        h_buf.resize(kv_pg_bytes);
        HIP_CHECK(hipMemcpyAsync(h_buf.data(), h_pages[page_idx], kv_pg_bytes, hipMemcpyDeviceToHost, s));
    }

    void restore_kv_page_from_host(int page_idx, const std::vector<uint8_t> & h_buf, hipStream_t s) {
        if (page_idx < 0 || page_idx >= max_pages || !d_page_table || kv_pg_bytes == 0) return;
        if (h_buf.size() < kv_pg_bytes) return;
        ensure_pages(page_idx + 1);
        HIP_CHECK(hipMemcpyAsync(h_pages[page_idx], h_buf.data(), kv_pg_bytes, hipMemcpyHostToDevice, s));
    }

    // Coalesced Pinned-Staging Batch CoW MTP KV Save/Restore (1 pinned DMA per contiguous slab!)
    void snapshot_kv_runs_to_host(
            int p0, int run, const std::vector<std::vector<uint8_t> *> & dsts,
            uint8_t * h_pin, size_t pin_cap, hipStream_t s) const {
        if (run <= 0 || p0 < 0 || p0 + run > allocated_pages || kv_pg_bytes == 0 || (int)dsts.size() < run || !h_pin || pin_cap < kv_pg_bytes) {
            for (auto * v : dsts) if (v) v->clear();
            return;
        }
        int chunk_p = std::max(1, std::min(run, (int)(pin_cap / kv_pg_bytes)));
        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            int k = 0;
            while (k < take) {
                uint8_t * gpu_base = h_pages[p0 + off_p + k];
                int sub = 1;
                while (k + sub < take && h_pages[p0 + off_p + k + sub] == gpu_base + (size_t)sub * kv_pg_bytes) sub++;
                HIP_CHECK(hipMemcpyAsync(h_pin + (size_t)k * kv_pg_bytes, gpu_base, (size_t)sub * kv_pg_bytes,
                                         hipMemcpyDeviceToHost, s));
                k += sub;
            }
            HIP_CHECK(hipStreamSynchronize(s));
            for (int j = 0; j < take; ++j) {
                auto & v = *dsts[(size_t)(off_p + j)];
                v.resize(kv_pg_bytes);
                std::memcpy(v.data(), h_pin + (size_t)j * kv_pg_bytes, kv_pg_bytes);
            }
        }
    }

    void restore_kv_runs_from_host(
            int p0, int run, const std::vector<const std::vector<uint8_t> *> & srcs,
            uint8_t * h_pin, size_t pin_cap, hipStream_t s) {
        if (run <= 0 || p0 < 0 || p0 + run > max_pages || !d_page_table || kv_pg_bytes == 0 || (int)srcs.size() < run || !h_pin || pin_cap < kv_pg_bytes) {
            return;
        }
        ensure_pages(p0 + run);
        if (p0 + run > allocated_pages) return;
        int chunk_p = std::max(1, std::min(run, (int)(pin_cap / kv_pg_bytes)));
        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            for (int j = 0; j < take; ++j) {
                const auto * vp = srcs[(size_t)(off_p + j)];
                if (!vp || vp->size() < kv_pg_bytes) return;
                std::memcpy(h_pin + (size_t)j * kv_pg_bytes, vp->data(), kv_pg_bytes);
            }
            int k = 0;
            while (k < take) {
                uint8_t * gpu_base = h_pages[p0 + off_p + k];
                int sub = 1;
                while (k + sub < take && h_pages[p0 + off_p + k + sub] == gpu_base + (size_t)sub * kv_pg_bytes) sub++;
                HIP_CHECK(hipMemcpyAsync(gpu_base, h_pin + (size_t)k * kv_pg_bytes, (size_t)sub * kv_pg_bytes,
                                         hipMemcpyHostToDevice, s));
                k += sub;
            }
            HIP_CHECK(hipStreamSynchronize(s));
        }
    }

    // Opt #5: Zero-memcpy direct DMA into/from CowHostPagePool pinned blocks on async dma_stream!
    void snapshot_kv_pooled_async(int p0, int run, uint8_t * const * dst_ptrs, hipStream_t dma_s) const {
        if (run <= 0 || p0 < 0 || p0 + run > allocated_pages || kv_pg_bytes == 0 || !dst_ptrs) return;
        for (int k = 0; k < run; ++k) {
            if (!dst_ptrs[k]) continue;
            HIP_CHECK(hipMemcpyAsync(dst_ptrs[k], h_pages[p0 + k], kv_pg_bytes, hipMemcpyDeviceToHost, dma_s));
        }
    }

    void restore_kv_pooled_async(int p0, int run, const uint8_t * const * src_ptrs, hipStream_t s) {
        if (run <= 0 || p0 < 0 || p0 + run > max_pages || !d_page_table || kv_pg_bytes == 0 || !src_ptrs) return;
        ensure_pages(p0 + run);
        if (p0 + run > allocated_pages) return;
        for (int k = 0; k < run; ++k) {
            if (!src_ptrs[k]) continue;
            HIP_CHECK(hipMemcpyAsync(h_pages[p0 + k], src_ptrs[k], kv_pg_bytes, hipMemcpyHostToDevice, s));
        }
    }

    ~MTPWorkspace() {
        auto dg = [](hipGraph_t & g, hipGraphExec_t & e) {
            if (e) { (void)hipGraphExecDestroy(e); e = nullptr; }
            if (g) { (void)hipGraphDestroy(g); g = nullptr; }
        };
        dg(graph_k3_nologit, graph_k3_nologit_exec);
        dg(graph_mtp3_s2_acc2, graph_mtp3_s2_acc2_exec);
        dg(graph_mtp3_s2_acc1, graph_mtp3_s2_acc1_exec);
        dg(graph_mtp3_s2_acc0, graph_mtp3_s2_acc0_exec);
        dg(graph_mtp3_s1_acc2, graph_mtp3_s1_acc2_exec);
        dg(graph_mtp3_s1_acc1, graph_mtp3_s1_acc1_exec);
        dg(graph_mtp3_s1_acc0, graph_mtp3_s1_acc0_exec);
        dg(graph_mtp3_acc2, graph_mtp3_acc2_exec);
        dg(graph_mtp3_acc1, graph_mtp3_acc1_exec);
        dg(graph_mtp3_acc0, graph_mtp3_acc0_exec);
        dg(graph_k3, graph_k3_exec);
        dg(graph_mtp_rej, graph_mtp_rej_exec);
        dg(graph_mtp_acc, graph_mtp_acc_exec);
        dg(graph_k2, graph_k2_exec);
        if (h_pair_pin)           (void)hipHostFree(h_pair_pin);
        for (auto p : kv_slabs) if (p) (void)hipFree(p);
        if (d_slab)               (void)hipFree(d_slab);
    }
};
