#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "rdna_isa.cuh"
#include "rdna_gguf_loader.hpp"
#include "rdna_kernels.cuh"
#include "rdna_prefill.cuh"

// ============================================================================
// Native RDNA 4 HIP DFlash Block-Diffusion Speculative Decoding Sidecar
// ============================================================================
// Supports `RDNA-DFLASH` GGUF v3 sidecars (e.g. Ornith-1.5-9B-DFlash-RDNA-Q4A)
// with:
//   - 8-layer target hidden capture + fc (Q6I/Q4A) + hidden_norm
//   - 6-layer mixed sliding-causal / full-bidirectional draft transformer
//   - Incremental FP16 Draft KV cache with O(1) crop(start)
//   - Zero-spill RDNA 4 kernels (VGPR_Spill=0, SGPR_Spill=0)
//   - Confidence-Gated Adaptive Verify Length K_eff in [min_k .. block_size]
//   - Bit-exact GDN + FA rollback on partial block acceptance
// ============================================================================

struct RDNADFlashLayer {
    const float * input_layernorm = nullptr;
    const float * post_attention_layernorm = nullptr;
    const float * q_norm = nullptr;
    const float * k_norm = nullptr;

    RDNAMatrix q_proj;
    RDNAMatrix k_proj;
    RDNAMatrix v_proj;
    RDNAMatrix o_proj;

    RDNAMatrix gate_proj;
    RDNAMatrix up_proj;
    RDNAMatrix down_proj;

    bool is_causal = true;
    int sliding_window = 0; // 0 = no window
};

struct RDNADFlashModel {
    bool loaded = false;
    int n_layer = 6;
    int n_target_layers = 32;
    int hidden_size = 4096;
    int intermediate_size = 12288;
    int n_head = 32;
    int n_kv = 8;
    int head_dim = 128;
    int block_size = 16;
    int mask_token_id = 248077;
    int sliding_window = 4096;
    int vocab_size = 248320;
    int hadamard_block = 512;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    std::vector<int> target_layer_ids;
    int fc_in_dim = 0; // target_layer_ids.size() * hidden_size

    // Explicit FWHT-512 signs on GPU
    const float * signs_fc   = nullptr; // [fc_in_dim]
    const float * signs_embd = nullptr; // [hidden_size]
    const float * signs_ff   = nullptr; // [intermediate_size]

    // Codebooks (for V4_64 / S4_8B if ever used in DFlash sidecar)
    const uint32_t * d_v4_64_lut32 = nullptr;
    const uint32_t * d_s4_8b_shape16 = nullptr;

    RDNAMatrix fc;
    const float * hidden_norm = nullptr;
    const float * norm = nullptr;

    std::vector<RDNADFlashLayer> layers;
    std::vector<void *> device_allocations;
    size_t total_vram_weights = 0;

    static constexpr size_t SLAB_ALIGN = 256;
    static constexpr size_t MAX_SLAB_BYTES = 64ULL * 1024 * 1024;
    uint8_t * cur_slab = nullptr;
    size_t cur_slab_used = 0;
    size_t cur_slab_cap = 0;

    ~RDNADFlashModel() {
        for (void * p : device_allocations) {
            if (p) (void)hipFree(p);
        }
    }

    template <typename T>
    T * alloc_gpu(size_t count) {
        size_t bytes = count * sizeof(T);
        size_t aligned = (bytes + SLAB_ALIGN - 1) & ~(SLAB_ALIGN - 1);
        if (!cur_slab || cur_slab_used + aligned > cur_slab_cap) {
            size_t want = std::max(aligned, MAX_SLAB_BYTES);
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

// Optional hook passed into dispatch_prefill_chunk() for DFlash target hidden capture,
// GDN input recording (for bit-exact rollback), and all-token verify logits.
struct DFlashVerifyHook {
    const int * layer_to_slot = nullptr; // host array [target.n_layer], -1 if not captured, else 0..n_cap-1
    int n_capture_layers = 0;
    float * d_ctx_hidden = nullptr;      // [N, n_capture_layers * n_embd] (if capture_hidden)
    bool capture_hidden = false;

    bool record_gdn = false;
    float * const * d_rec_qkv  = nullptr; // [n_gdn_layers] each [max_block, conv_ch]
    float * const * d_rec_g    = nullptr; // [n_gdn_layers] each [max_block, n_v_heads]
    float * const * d_rec_beta = nullptr; // [n_gdn_layers] each [max_block, n_v_heads]

    bool all_logits = false;
    float * d_verify_logits = nullptr;    // [N, n_vocab]
};

// Lightweight hipGraph-safe hook for dispatch_forward_pass() when DFlash circuit breaker falls back to Graphed K=1
struct DFlashK1Capture {
    const int * layer_to_slot = nullptr; // host array [target.n_layer], -1 or 0..n_cap-1
    int n_capture_layers = 0;
    int max_slots = 0;
    float * d_ctx_hidden = nullptr;      // [max_slots, n_capture_layers * n_embd]
};

// ============================================================================
// 1. GGUF v3 Loader for `qwen35_dflash` Sidecar
// ============================================================================
static inline bool load_rdna_dflash_model(
        const char * path, RDNADFlashModel & df, const RDNAModel & target, bool quiet = false) {
    FILE * fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[RDNA-DFLASH] Failed to open sidecar: %s\n", path);
        return false;
    }
    char magic[4];
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Invalid GGUF magic in %s\n", path);
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    fread(&version, 4, 1, fp);
    fread(&n_tensors, 8, 1, fp);
    fread(&n_kv, 8, 1, fp);
    if (version != 3) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Unsupported GGUF version %u\n", version);
        return false;
    }

    auto read_u32 = [&]() -> uint32_t { uint32_t v = 0; fread(&v, 4, 1, fp); return v; };
    auto read_i32 = [&]() -> int32_t  { int32_t  v = 0; fread(&v, 4, 1, fp); return v; };
    auto read_f32 = [&]() -> float    { float    v = 0; fread(&v, 4, 1, fp); return v; };
    auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; fread(&v, 8, 1, fp); return v; };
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

    uint32_t alignment = 32;
    std::string arch_str;
    std::vector<uint32_t> sign_widths;
    std::vector<int32_t>  sign_values;
    std::vector<uint32_t> lut32, shape16;
    std::vector<std::string> ts_names, layer_types;
    std::vector<float> ts_vals;
    std::vector<int32_t> tgt_ids;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_str();
        uint32_t vt = read_u32();
        if (vt == 8) {
            std::string sv = read_str();
            if (key == "general.architecture") arch_str = sv;
        } else if (vt == 9) {
            uint32_t at = read_u32();
            uint64_t al = read_u64();
            if (key == "rdnaq.sign_widths" && (at == 4 || at == 5)) {
                sign_widths.resize(al);
                if (al) fread(sign_widths.data(), 4, al, fp);
            } else if (key == "rdnaq.sign_values" && at == 5) {
                sign_values.resize(al);
                if (al) fread(sign_values.data(), 4, al, fp);
            } else if (key == "rdnaq.v4_64_lut32" && at == 4) {
                lut32.resize(al);
                if (al) fread(lut32.data(), 4, al, fp);
            } else if (key == "rdnaq.s4_8b_shape16" && at == 4) {
                shape16.resize(al);
                if (al) fread(shape16.data(), 4, al, fp);
            } else if (key == "rdnaq.tscale_names" && at == 8) {
                ts_names.resize(al);
                for (uint64_t j = 0; j < al; ++j) ts_names[j] = read_str();
            } else if (key == "rdnaq.tscale_values" && at == 6) {
                ts_vals.resize(al);
                if (al) fread(ts_vals.data(), 4, al, fp);
            } else if (key == "dflash.target_layer_ids" && (at == 4 || at == 5)) {
                tgt_ids.resize(al);
                if (al) fread(tgt_ids.data(), 4, al, fp);
            } else if (key == "dflash.layer_types" && at == 8) {
                layer_types.resize(al);
                for (uint64_t j = 0; j < al; ++j) layer_types[j] = read_str();
            } else {
                if (at == 8) {
                    for (uint64_t j = 0; j < al; ++j) {
                        uint64_t sl = read_u64();
                        _fseeki64(fp, (long long)sl, SEEK_CUR);
                    }
                } else {
                    _fseeki64(fp, (long long)(scalar_size(at) * al), SEEK_CUR);
                }
            }
        } else {
            if      (key == "general.alignment"           && vt == 4) alignment = read_u32();
            else if ((key == "rdnaq.hadamard_block" || key == "rdnaq.hadamard_block_size") && vt == 4) df.hadamard_block = (int)read_u32();
            else if (key == "dflash.num_hidden_layers"    && vt == 4) df.n_layer = (int)read_u32();
            else if (key == "dflash.num_target_layers"    && vt == 4) df.n_target_layers = (int)read_u32();
            else if (key == "dflash.hidden_size"          && vt == 4) df.hidden_size = (int)read_u32();
            else if (key == "dflash.intermediate_size"    && vt == 4) df.intermediate_size = (int)read_u32();
            else if (key == "dflash.num_attention_heads"  && vt == 4) df.n_head = (int)read_u32();
            else if (key == "dflash.num_key_value_heads"  && vt == 4) df.n_kv = (int)read_u32();
            else if (key == "dflash.head_dim"             && vt == 4) df.head_dim = (int)read_u32();
            else if (key == "dflash.block_size"           && vt == 4) df.block_size = (int)read_u32();
            else if (key == "dflash.mask_token_id"        && (vt == 4 || vt == 5)) df.mask_token_id = (vt == 4) ? (int)read_u32() : (int)read_i32();
            else if (key == "dflash.sliding_window"       && vt == 4) df.sliding_window = (int)read_u32();
            else if (key == "dflash.vocab_size"           && vt == 4) df.vocab_size = (int)read_u32();
            else if (key == "dflash.rope_theta"           && vt == 6) df.rope_theta = read_f32();
            else if (key == "dflash.rms_norm_eps"         && vt == 6) df.rms_eps = read_f32();
            else _fseeki64(fp, (long long)scalar_size(vt), SEEK_CUR);
        }
    }

    if (arch_str != "qwen35_dflash") {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Expected general.architecture='qwen35_dflash', got '%s'\n", arch_str.c_str());
        return false;
    }
    if (df.hidden_size != target.n_embd) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] hidden_size mismatch: sidecar=%d vs target=%d\n", df.hidden_size, target.n_embd);
        return false;
    }
    if (df.head_dim != 128) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Currently requires head_dim=128 (got %d)\n", df.head_dim);
        return false;
    }
    if (df.hadamard_block != 512) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Currently requires rdnaq.hadamard_block=512 (got %d)\n", df.hadamard_block);
        return false;
    }
    if (tgt_ids.empty() || df.block_size < 2 || df.block_size > 32) {
        fclose(fp);
        fprintf(stderr, "[RDNA-DFLASH] Invalid target_layer_ids (%zu) or block_size (%d)\n", tgt_ids.size(), df.block_size);
        return false;
    }
    df.target_layer_ids.assign(tgt_ids.begin(), tgt_ids.end());
    for (int lid : df.target_layer_ids) {
        if (lid < 0 || lid >= target.n_layer) {
            fclose(fp);
            fprintf(stderr, "[RDNA-DFLASH] target_layer_id %d out of range [0, %d)\n", lid, target.n_layer);
            return false;
        }
    }
    df.fc_in_dim = (int)df.target_layer_ids.size() * df.hidden_size;

    std::unordered_map<std::string, float> tscales;
    for (size_t i = 0; i < std::min(ts_names.size(), ts_vals.size()); ++i) {
        tscales[ts_names[i]] = ts_vals[i];
    }
    auto get_tscale = [&](const std::string & name) -> float {
        auto it = tscales.find(name);
        return (it != tscales.end()) ? it->second : 1.0f;
    };

    std::unordered_map<int, std::vector<float>> signs_by_width;
    size_t soff = 0;
    for (uint32_t w : sign_widths) {
        std::vector<float> sv(w);
        for (uint32_t j = 0; j < w; ++j) sv[j] = (float)sign_values[soff + j];
        signs_by_width[(int)w] = std::move(sv);
        soff += w;
    }

    std::unordered_map<std::string, TensorInfo> tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = read_str();
        ti.n_dims = read_u32();
        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = (int64_t)read_u64();
        ti.type = read_u32();
        ti.offset = read_u64();
        tensors[ti.name] = ti;
    }
    uint64_t pos = (uint64_t)_ftelli64(fp);
    uint64_t data_offset = ((pos + alignment - 1) / alignment) * alignment;

    // Upload signs & codebooks
    auto up_sign = [&](int w) -> const float * {
        auto it = signs_by_width.find(w);
        if (it == signs_by_width.end()) {
            fprintf(stderr, "[RDNA-DFLASH] Missing FWHT signs for width %d\n", w);
            exit(1);
        }
        float * d = df.alloc_gpu<float>(w);
        HIP_CHECK(hipMemcpy(d, it->second.data(), (size_t)w * 4, hipMemcpyHostToDevice));
        return d;
    };
    df.signs_fc   = up_sign(df.fc_in_dim);
    df.signs_embd = up_sign(df.hidden_size);
    df.signs_ff   = up_sign(df.intermediate_size);

    if (lut32.size() >= 32) {
        uint32_t * dl = df.alloc_gpu<uint32_t>(32);
        HIP_CHECK(hipMemcpy(dl, lut32.data(), 32 * 4, hipMemcpyHostToDevice));
        df.d_v4_64_lut32 = dl;
    }
    if (shape16.size() >= 16) {
        uint32_t * ds = df.alloc_gpu<uint32_t>(16);
        HIP_CHECK(hipMemcpy(ds, shape16.data(), 16 * 4, hipMemcpyHostToDevice));
        df.d_s4_8b_shape16 = ds;
    }

    constexpr size_t CHUNK_BYTES = 16ULL * 1024 * 1024;
    void * h_stage = nullptr;
    void * d_raw_tmp = nullptr;
    HIP_CHECK(hipHostMalloc(&h_stage, CHUNK_BYTES));
    size_t max_raw_chunk = 32ULL * 1024 * 1024;
    HIP_CHECK(hipMalloc(&d_raw_tmp, max_raw_chunk));

    auto read_slice_to_gpu = [&](const TensorInfo & ti, size_t byte_off, size_t nb, void * d_dst) {
        _fseeki64(fp, (long long)(data_offset + ti.offset + byte_off), SEEK_SET);
        size_t done = 0;
        while (done < nb) {
            size_t take = std::min(CHUNK_BYTES, nb - done);
            if (fread(h_stage, 1, take, fp) != take) {
                fprintf(stderr, "[RDNA-DFLASH] Short read on %s\n", ti.name.c_str());
                exit(1);
            }
            HIP_CHECK(hipMemcpy((uint8_t *)d_dst + done, h_stage, take, hipMemcpyHostToDevice));
            done += take;
        }
    };

    auto load_f32 = [&](const std::string & name, size_t n_expected) -> const float * {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "[RDNA-DFLASH] Missing F32 tensor: %s\n", name.c_str());
            exit(1);
        }
        const TensorInfo & ti = it->second;
        if (ti.type != RDNA_TYPE_F32 || ti.n_elements() != n_expected) {
            fprintf(stderr, "[RDNA-DFLASH] Tensor %s mismatch (type=%u, elems=%zu, exp=%zu)\n",
                    name.c_str(), ti.type, ti.n_elements(), n_expected);
            exit(1);
        }
        float * d = df.alloc_gpu<float>(n_expected);
        read_slice_to_gpu(ti, 0, n_expected * 4, d);
        return d;
    };

    auto load_rdna_mat = [&](const std::string & name) -> RDNAMatrix {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "[RDNA-DFLASH] Missing RDNA matrix: %s\n", name.c_str());
            exit(1);
        }
        const TensorInfo & ti = it->second;
        int nw = rdna_words_per_256(ti.type);
        if (nw <= 0) {
            fprintf(stderr, "[RDNA-DFLASH] Unsupported matrix type %u for %s\n", ti.type, name.c_str());
            exit(1);
        }
        int K = (int)ti.dims[0];
        int M = (int)ti.dims[1];
        int n256 = K / 256;
        size_t total_words = (size_t)M * n256 * nw;
        size_t row_bytes = (size_t)n256 * nw * 4;
        uint32_t * d_soa = df.alloc_gpu<uint32_t>(total_words);
        int chunk_rows = (int)std::max<size_t>(32, (max_raw_chunk / row_bytes) & ~31ULL);
        for (int r0 = 0; r0 < M; r0 += chunk_rows) {
            int take_rows = std::min(chunk_rows, M - r0);
            read_slice_to_gpu(ti, (size_t)r0 * row_bytes, (size_t)take_rows * row_bytes, d_raw_tmp);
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
        return {d_soa, ti.type, M, K, get_tscale(name)};
    };

    df.fc          = load_rdna_mat("fc.weight");
    df.hidden_norm = load_f32("hidden_norm.weight", df.hidden_size);
    df.norm        = load_f32("norm.weight", df.hidden_size);

    df.layers.resize(df.n_layer);
    for (int i = 0; i < df.n_layer; ++i) {
        RDNADFlashLayer & lw = df.layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        std::string ltype = (i < (int)layer_types.size()) ? layer_types[i] : "full_attention";
        lw.is_causal = (ltype == "sliding_attention");
        lw.sliding_window = (lw.is_causal && df.sliding_window > 0) ? df.sliding_window : 0;

        lw.input_layernorm          = load_f32(p + "input_layernorm.weight", df.hidden_size);
        lw.post_attention_layernorm = load_f32(p + "post_attention_layernorm.weight", df.hidden_size);
        lw.q_norm                   = load_f32(p + "self_attn.q_norm.weight", df.head_dim);
        lw.k_norm                   = load_f32(p + "self_attn.k_norm.weight", df.head_dim);

        lw.q_proj    = load_rdna_mat(p + "self_attn.q_proj.weight");
        lw.k_proj    = load_rdna_mat(p + "self_attn.k_proj.weight");
        lw.v_proj    = load_rdna_mat(p + "self_attn.v_proj.weight");
        lw.o_proj    = load_rdna_mat(p + "self_attn.o_proj.weight");
        lw.gate_proj = load_rdna_mat(p + "mlp.gate_proj.weight");
        lw.up_proj   = load_rdna_mat(p + "mlp.up_proj.weight");
        lw.down_proj = load_rdna_mat(p + "mlp.down_proj.weight");
    }

    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw_tmp));
    HIP_CHECK(hipHostFree(h_stage));
    fclose(fp);
    df.loaded = true;

    if (!quiet) {
        int n_causal = 0, n_bidir = 0;
        for (const auto & lw : df.layers) { if (lw.is_causal) n_causal++; else n_bidir++; }
        printf("Loaded RDNA-DFLASH (%dL [%dcausal+%dbidir], d=%d, ff=%d, h=%d/%d, hd=%d, block=%d, mask=%d, sw=%d, fc=%dx%d): %.2f MiB GPU weights\n",
               df.n_layer, n_causal, n_bidir, df.hidden_size, df.intermediate_size,
               df.n_head, df.n_kv, df.head_dim, df.block_size, df.mask_token_id, df.sliding_window,
               df.fc.M, df.fc.K, df.total_vram_weights / (1024.0 * 1024.0));
    }
    return true;
}

// ============================================================================
// 2. Zero-Spill RDNA 4 HIP Kernels for DFlash Draft & Verify
// ============================================================================

// Scatter captured target layer hidden [N, D] into d_ctx_hidden [N, n_cap * D] at slot*D
__global__ __launch_bounds__(256, 4)
void dflash_capture_hidden_kernel(
        const float * __restrict__ src_x, float * __restrict__ dst_ctx,
        int N, int D, int n_cap, int slot) {
    int t = blockIdx.y;
    int idx4 = blockIdx.x * 256 + threadIdx.x;
    int d4 = D >> 2;
    if (t >= N || idx4 >= d4) return;
    const float4 * s4 = (const float4 *)(src_x + (size_t)t * D);
    float4 * o4 = (float4 *)(dst_ctx + ((size_t)t * n_cap + slot) * D);
    o4[idx4] = s4[idx4];
}

// Single-token hipGraph-safe target hidden capture indexed by *d_step (for Graphed K=1 circuit-breaker bursts!)
__global__ __launch_bounds__(256, 4)
void dflash_k1_capture_hidden_kernel(
        const float * __restrict__ src_x, float * __restrict__ dst_ctx,
        const int32_t * __restrict__ d_step, int max_slots, int D, int n_cap, int slot) {
    int t = *d_step;
    int idx4 = blockIdx.x * 256 + threadIdx.x;
    int d4 = D >> 2;
    if (t < 0 || t >= max_slots || idx4 >= d4) return;
    const float4 * s4 = (const float4 *)src_x;
    float4 * o4 = (float4 *)(dst_ctx + ((size_t)t * n_cap + slot) * D);
    o4[idx4] = s4[idx4];
}

// In-place / out-of-place RMSNorm for [N, D] (for hidden_norm on fc(ctx) & final norm)
__global__ __launch_bounds__(256, 4)
void dflash_rmsnorm_f32_kernel(
        const float * __restrict__ src, const float * __restrict__ w,
        float * __restrict__ dst, int D, float eps) {
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int d4 = D >> 2;
    const float4 * s4 = (const float4 *)(src + (size_t)t * D);
    const float4 * w4 = (const float4 *)w;
    float4 * o4 = (float4 *)(dst + (size_t)t * D);
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 v = s4[i];
        ss = __fmaf_rn(v.x, v.x, __fmaf_rn(v.y, v.y, __fmaf_rn(v.z, v.z, __fmaf_rn(v.w, v.w, ss))));
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float wr[8];
    if (lane == 0) wr[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += wr[i];
        wr[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float sc = wr[0];
    for (int i = tid; i < d4; i += 256) {
        float4 v = s4[i], ww = w4[i];
        o4[i] = make_float4(v.x * sc * ww.x, v.y * sc * ww.y, v.z * sc * ww.z, v.w * sc * ww.w);
    }
}

// QKNorm + Full NeoX RoPE-128 for Q [N, n_head, 128] -> float (1 Wave32 per (h, t), 0 shuffles!)
// grid = dim3(n_head, N), block = 32
__global__ __launch_bounds__(32, 16)
void dflash_q_norm_rope128_kernel(
        const float * __restrict__ q_in, const float * __restrict__ q_norm_w,
        float * __restrict__ q_out, int pos0, int n_head, float rope_theta, float eps) {
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    int pos = pos0 + t;
    const float * src = q_in + ((size_t)t * n_head + h) * 128;
    float * dst = q_out + ((size_t)t * n_head + h) * 128;

    float e0 = src[lane], e1 = src[lane + 32], e2 = src[lane + 64], e3 = src[lane + 96];
    float ss = __fmaf_rn(e0, e0, __fmaf_rn(e1, e1, __fmaf_rn(e2, e2, e3 * e3)));
    float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 128.0f) + eps);
    e0 *= inv_rms * q_norm_w[lane];
    e1 *= inv_rms * q_norm_w[lane + 32];
    e2 *= inv_rms * q_norm_w[lane + 64];
    e3 *= inv_rms * q_norm_w[lane + 96];

    float th0 = (float)pos * powf(rope_theta, -(2.0f * (float)lane) / 128.0f);
    float c0 = cosf(th0), s0 = sinf(th0);
    float r0 = e0 * c0 - e2 * s0;
    float r2 = e2 * c0 + e0 * s0;

    float th1 = (float)pos * powf(rope_theta, -(2.0f * (float)(lane + 32)) / 128.0f);
    float c1 = cosf(th1), s1 = sinf(th1);
    float r1 = e1 * c1 - e3 * s1;
    float r3 = e3 * c1 + e1 * s1;

    dst[lane]      = r0;
    dst[lane + 32] = r1;
    dst[lane + 64] = r2;
    dst[lane + 96] = r3;
}

// KNorm + Full NeoX RoPE-128 + FP16 KV Cache Store at [slot0 + t, kvh, 128]
// grid = dim3(n_kv, N), block = 32
__global__ __launch_bounds__(32, 16)
void dflash_kv_norm_rope128_store_kernel(
        const float * __restrict__ k_in, const float * __restrict__ v_in,
        const float * __restrict__ k_norm_w,
        __half * __restrict__ k_cache, __half * __restrict__ v_cache,
        int pos0, int slot0, int n_kv, float rope_theta, float eps) {
    int kvh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    int pos  = pos0 + t;
    int slot = slot0 + t;
    const float * ks = k_in + ((size_t)t * n_kv + kvh) * 128;
    const float * vs = v_in + ((size_t)t * n_kv + kvh) * 128;

    float e0 = ks[lane], e1 = ks[lane + 32], e2 = ks[lane + 64], e3 = ks[lane + 96];
    float ss = __fmaf_rn(e0, e0, __fmaf_rn(e1, e1, __fmaf_rn(e2, e2, e3 * e3)));
    float inv_rms = rsqrtf(warp_reduce_sum32(ss) * (1.0f / 128.0f) + eps);
    e0 *= inv_rms * k_norm_w[lane];
    e1 *= inv_rms * k_norm_w[lane + 32];
    e2 *= inv_rms * k_norm_w[lane + 64];
    e3 *= inv_rms * k_norm_w[lane + 96];

    float th0 = (float)pos * powf(rope_theta, -(2.0f * (float)lane) / 128.0f);
    float c0 = cosf(th0), s0 = sinf(th0);
    float r0 = e0 * c0 - e2 * s0;
    float r2 = e2 * c0 + e0 * s0;

    float th1 = (float)pos * powf(rope_theta, -(2.0f * (float)(lane + 32)) / 128.0f);
    float c1 = cosf(th1), s1 = sinf(th1);
    float r1 = e1 * c1 - e3 * s1;
    float r3 = e3 * c1 + e1 * s1;

    // Layout: [slot, kvh, 128] -> contiguous 128 halves per (slot, kvh) for 256B coalesced SDPA reads!
    __half * kd = k_cache + ((size_t)slot * n_kv + kvh) * 128;
    __half * vd = v_cache + ((size_t)slot * n_kv + kvh) * 128;
    kd[lane]      = __float2half_rn(r0);
    kd[lane + 32] = __float2half_rn(r1);
    kd[lane + 64] = __float2half_rn(r2);
    kd[lane + 96] = __float2half_rn(r3);

    vd[lane]      = __float2half_rn(vs[lane]);
    vd[lane + 32] = __float2half_rn(vs[lane + 32]);
    vd[lane + 64] = __float2half_rn(vs[lane + 64]);
    vd[lane + 96] = __float2half_rn(vs[lane + 96]);
}

// Exact DFlash GQA SDPA supporting BOTH causal+sliding_window (Layers 0..4) AND full bidirectional (Layer 5)!
// 1 Wave32 per (qh, qi), 4 contiguous dims per lane (float4 / uint2 = 100% coalesced, 0 LDS, 0 spills!)
// grid = dim3(n_head, q_len), block = 32
__global__ __launch_bounds__(32, 16)
void dflash_sdpa_f16kv_kernel(
        const float  * __restrict__ q_rot,    // [q_len, n_head, 128]
        const __half * __restrict__ k_cache,  // [k_len, n_kv, 128]
        const __half * __restrict__ v_cache,  // [k_len, n_kv, 128]
        float        * __restrict__ out,      // [q_len, n_head, 128]
        int n_head, int n_kv, int start_pos, int q_len,
        int is_causal, int sliding_window) {
    int qh = blockIdx.x, qi = blockIdx.y, lane = threadIdx.x;
    int kvh = qh / (n_head / n_kv);
    int k_len = start_pos + q_len;
    int q_pos = start_pos + qi;

    int ki_min = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
    int ki_max = is_causal
        ? q_pos
        : ((sliding_window > 0) ? min(k_len - 1, q_pos + sliding_window - 1) : (k_len - 1));

    int d0 = lane * 4;
    float4 q4 = *(const float4 *)(q_rot + ((size_t)qi * n_head + qh) * 128 + d0);
    // LOG2E / sqrt(128) = 1.4426950408889634 / 11.313708498984761
    constexpr float SCALE_LOG2 = 0.12751743083395264f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    size_t kv_stride = (size_t)n_kv * 128;
    const __half * k_base = k_cache + (size_t)kvh * 128 + d0;
    const __half * v_base = v_cache + (size_t)kvh * 128 + d0;

    for (int ki = ki_min; ki <= ki_max; ++ki) {
        uint2 ku = *(const uint2 *)(k_base + (size_t)ki * kv_stride);
        __half2 kh0 = *reinterpret_cast<const __half2 *>(&ku.x);
        __half2 kh1 = *reinterpret_cast<const __half2 *>(&ku.y);
        float2 kf0 = __half22float2(kh0);
        float2 kf1 = __half22float2(kh1);

        float dot = __fmaf_rn(q4.x, kf0.x, __fmaf_rn(q4.y, kf0.y, __fmaf_rn(q4.z, kf1.x, q4.w * kf1.y)));
        float sc = warp_reduce_sum32(dot) * SCALE_LOG2;

        float mn = fmaxf(m_run, sc);
        float al = exp2f(m_run - mn);
        float p  = exp2f(sc - mn);
        l_run = __fmaf_rn(l_run, al, p);
        m_run = mn;

        uint2 vu = *(const uint2 *)(v_base + (size_t)ki * kv_stride);
        __half2 vh0 = *reinterpret_cast<const __half2 *>(&vu.x);
        __half2 vh1 = *reinterpret_cast<const __half2 *>(&vu.y);
        float2 vf0 = __half22float2(vh0);
        float2 vf1 = __half22float2(vh1);

        o0 = __fmaf_rn(o0, al, p * vf0.x);
        o1 = __fmaf_rn(o1, al, p * vf0.y);
        o2 = __fmaf_rn(o2, al, p * vf1.x);
        o3 = __fmaf_rn(o3, al, p * vf1.y);
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    *(float4 *)(out + ((size_t)qi * n_head + qh) * 128 + d0) =
        make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

// Single-pass Batched Argmax + Exact Online LogSumExp -> top1_id + exact p_top1 = 1 / sum(exp(z - m))
// Stage 1: grid = dim3(256, B), block = 256
__global__ __launch_bounds__(256, 4)
void dflash_logits_argmax_lse_stage1_kernel(
        const float * __restrict__ logits, int n_vocab,
        float * __restrict__ part_m, float * __restrict__ part_l, int32_t * __restrict__ part_idx) {
    int blk = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float * row = logits + (size_t)b * n_vocab;

    float m = -1e30f;
    float l = 0.0f;
    int32_t best_i = 0;

    int stride = gridDim.x * 256;
    for (int i = blk * 256 + tid; i < n_vocab; i += stride) {
        float v = row[i];
        if (v > m) {
            l = l * expf(m - v) + 1.0f;
            m = v;
            best_i = i;
        } else {
            l += expf(v - m);
        }
    }

    // Warp reduce (m, l, best_i)
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float om = __shfl_xor(m, off, 32);
        float ol = __shfl_xor(l, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (om > m || (om == m && oi < best_i)) {
            l = ol + l * expf(m - om);
            m = om;
            best_i = oi;
        } else {
            l = l + ol * expf(om - m);
        }
    }

    __shared__ float sm[8], sl[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sm[wid] = m; sl[wid] = l; si[wid] = best_i; }
    __syncthreads();

    if (tid == 0) {
        float gm = sm[0], gl = sl[0];
        int32_t gi = si[0];
        for (int w = 1; w < 8; ++w) {
            float om = sm[w], ol = sl[w];
            int32_t oi = si[w];
            if (om > gm || (om == gm && oi < gi)) {
                gl = ol + gl * expf(gm - om);
                gm = om;
                gi = oi;
            } else {
                gl = gl + ol * expf(om - gm);
            }
        }
        size_t o = (size_t)b * gridDim.x + blk;
        part_m[o] = gm;
        part_l[o] = gl;
        part_idx[o] = gi;
    }
}

// Stage 2: grid = B, block = 256
__global__ __launch_bounds__(256, 4)
void dflash_logits_argmax_lse_stage2_kernel(
        const float * __restrict__ part_m, const float * __restrict__ part_l, const int32_t * __restrict__ part_idx,
        int n_parts, int32_t * __restrict__ out_tok, float * __restrict__ out_p1) {
    int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    size_t base = (size_t)b * n_parts;
    float m = (tid < n_parts) ? part_m[base + tid] : -1e30f;
    float l = (tid < n_parts) ? part_l[base + tid] : 0.0f;
    int32_t best_i = (tid < n_parts) ? part_idx[base + tid] : 0;

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float om = __shfl_xor(m, off, 32);
        float ol = __shfl_xor(l, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (om > m || (om == m && oi < best_i)) {
            l = ol + l * expf(m - om);
            m = om;
            best_i = oi;
        } else {
            l = l + ol * expf(om - m);
        }
    }

    __shared__ float sm[8], sl[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sm[wid] = m; sl[wid] = l; si[wid] = best_i; }
    __syncthreads();

    if (tid == 0) {
        float gm = sm[0], gl = sl[0];
        int32_t gi = si[0];
        for (int w = 1; w < 8; ++w) {
            float om = sm[w], ol = sl[w];
            int32_t oi = si[w];
            if (om > gm || (om == gm && oi < gi)) {
                gl = ol + gl * expf(gm - om);
                gm = om;
                gi = oi;
            } else {
                gl = gl + ol * expf(om - gm);
            }
        }
        out_tok[b] = gi;
        if (out_p1) out_p1[b] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
}

// ============================================================================
// 3. Persistent DFlash Workspace (Draft KV + Rollback Snapshots + Verify Buffers)
// ============================================================================
struct DFlashConfig {
    bool adaptive = true;        // Confidence-gated adaptive verify length K_eff
    float conf_thresh = 0.08f;   // Stop extending K_eff once cumulative top-1 prob < conf_thresh
    int min_k = 6;               // Minimum verify block size (cur_tok + 5 draft toks)
    int max_k = 16;              // Maximum verify block size (capped by sidecar block_size)
    bool auto_k1 = true;         // Auto circuit-breaker to Graphed K=1 when rolling tau drops below breakeven
    float k1_tau_thresh = 1.50f; // Conservative breakeven tau below which Graphed K=1 is faster
    int k1_burst = 32;           // Tokens decoded in Graphed K=1 before re-probing DFlash
};

struct DFlashStats {
    int steps = 0;
    int total_produced = 0;
    int total_verify_toks = 0;
    int k1_fallback_toks = 0;
    int hist[33] = {}; // hist[produced]
    double prefill_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    double k1_fallback_ms = 0.0;
};

struct DFlashWorkspace {
    static constexpr int FC_CHUNK = 512; // Max tokens projected through fc(32768->4096) per chunk (<= 64 MiB WDDM slab!)

    int n_layer = 0;
    int n_gdn_layers = 0;
    int n_kv = 0;
    int head_dim = 128;
    int kv_cap = 0;
    int max_ctx = 0;
    int max_block = 16;
    int fc_chunk = FC_CHUNK; // Dynamically WDDM-capped <= 64 MiB for d_ctx_hidden!
    int draft_kv_len = 0;
    size_t total_bytes = 0;

    std::vector<int> h_layer_to_slot; // [target.n_layer] -> -1 or 0..n_cap-1

    // Draft FP16 KV Cache: [n_layer] each [max_ctx + max_block, n_kv, 128]
    std::vector<__half *> d_k_cache;
    std::vector<__half *> d_v_cache;

    // Context & Draft activation buffers
    float * d_ctx_hidden = nullptr;   // [FC_CHUNK, fc_in_dim] (also used for verify block capture <= max_block)
    float * d_ctx_proj   = nullptr;   // [FC_CHUNK, hidden_size]
    float * d_h          = nullptr;   // [max_block, hidden_size]
    float * d_q          = nullptr;   // [max_block, n_head * 128]
    float * d_q_rot      = nullptr;   // [max_block, n_head * 128]
    float * d_k          = nullptr;   // [FC_CHUNK, n_kv * 128]
    float * d_v          = nullptr;   // [FC_CHUNK, n_kv * 128]
    float * d_attn_out   = nullptr;   // [max_block, n_head * 128]
    float * d_ffn_gate   = nullptr;   // [max_block, intermediate_size]
    float * d_ffn_up     = nullptr;   // [max_block, intermediate_size]
    float * d_h_norm_out = nullptr;   // [max_block, hidden_size]

    // Target verify logits [max_block, n_vocab] & draft logits [max_block, n_vocab]
    float   * d_verify_logits = nullptr;
    float   * d_draft_logits  = nullptr;
    float   * d_part_m        = nullptr; // [max_block, 256]
    float   * d_part_l        = nullptr; // [max_block, 256]
    int32_t * d_part_idx      = nullptr; // [max_block, 256]
    int32_t * d_out_toks      = nullptr; // [max_block]
    float   * d_out_p1        = nullptr; // [max_block]
    int32_t * d_block_toks    = nullptr; // [max_block]

    // Pinned host staging for fast sync-free D2H/H2D
    int32_t * h_toks_pin = nullptr;      // [max_block]
    float   * h_p1_pin   = nullptr;      // [max_block]

    // Bit-exact GDN rollback snapshots (mirrors InferenceState::gdn_state_slabs) + recorded block inputs
    std::vector<uint8_t *> gdn_snap_slabs;
    std::vector<size_t>    gdn_snap_sizes;
    uint8_t * d_rec_slab = nullptr;
    std::vector<float *> d_rec_qkv;   // [n_gdn_layers] each [max_block, conv_ch]
    std::vector<float *> d_rec_g;     // [n_gdn_layers] each [max_block, n_v_heads]
    std::vector<float *> d_rec_beta;  // [n_gdn_layers] each [max_block, n_v_heads]

    // Dedicated scratch slab for draft activations
    uint8_t * d_act_slab = nullptr;

    // Graphed K=1 circuit-breaker capture (captures 8-layer target hidden inside hipGraph at 0 ms overhead!)
    hipGraph_t     k1_graph = nullptr;
    hipGraphExec_t k1_graph_exec = nullptr;

    void init(const RDNAModel & target, const RDNADFlashModel & df, const InferenceState & st, int eff_max_ctx) {
        n_layer = df.n_layer;
        n_gdn_layers = st.n_gdn_layers;
        n_kv = df.n_kv;
        head_dim = df.head_dim;
        max_ctx = std::max(512, eff_max_ctx);
        max_block = df.block_size;
        draft_kv_len = 0;
        total_bytes = 0;

        h_layer_to_slot.assign(target.n_layer, -1);
        for (int s = 0; s < (int)df.target_layer_ids.size(); ++s) {
            h_layer_to_slot[df.target_layer_ids[s]] = s;
        }

        // 1. Draft FP16 KV cache (1 slab per layer, WDDM-safe <= 32 MiB/slab at 8K ctx!)
        kv_cap = max_ctx + max_block + 16;
        size_t kv_half_elems = (size_t)kv_cap * df.n_kv * df.head_dim;
        size_t kv_bytes = kv_half_elems * sizeof(__half);
        d_k_cache.resize(n_layer, nullptr);
        d_v_cache.resize(n_layer, nullptr);
        for (int i = 0; i < n_layer; ++i) {
            HIP_CHECK(hipMalloc(&d_k_cache[i], kv_bytes));
            HIP_CHECK(hipMalloc(&d_v_cache[i], kv_bytes));
            total_bytes += 2 * kv_bytes;
        }

        // 2. Draft activation & logits buffers (split into WDDM-safe <= 64 MiB slabs!)
        // Allocate d_ctx_hidden in its own strictly <= 64 MiB slab so fc_chunk never exceeds WDDM cap!
        constexpr size_t MAX_DFLASH_SLAB = 64ULL * 1024 * 1024;
        size_t tok_h_bytes = std::max<size_t>(1ULL, (size_t)df.fc_in_dim * sizeof(float));
        size_t max_h_toks = MAX_DFLASH_SLAB / tok_h_bytes;
        if (max_h_toks < (size_t)max_block) {
            fprintf(stderr,
                    "[RDNA-DFLASH] ERROR: fc_in_dim=%d requires %zu B/tok (>64 MiB WDDM slab for max_block=%d)\n",
                    df.fc_in_dim, tok_h_bytes, max_block);
            std::exit(1);
        }
        int capped_chunk = (max_h_toks >= 64ULL)
            ? (int)((max_h_toks / 64ULL) * 64ULL)
            : (int)max_h_toks;
        fc_chunk = std::min((int)FC_CHUNK, std::max(max_block, capped_chunk));
        size_t ctx_h_bytes = (size_t)fc_chunk * (size_t)df.fc_in_dim * 4ULL;
        HIP_CHECK(hipMalloc(&d_ctx_hidden, ctx_h_bytes));
        total_bytes += ctx_h_bytes;

        auto a256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto resv = [&](size_t nb) -> size_t { size_t o = off; off += a256(nb); return o; };
        size_t o_ctx_p  = resv((size_t)fc_chunk * df.hidden_size * 4);
        size_t o_h      = resv((size_t)max_block * df.hidden_size * 4);
        size_t o_q      = resv((size_t)max_block * df.n_head * df.head_dim * 4);
        size_t o_qrot   = resv((size_t)max_block * df.n_head * df.head_dim * 4);
        size_t o_k      = resv((size_t)fc_chunk * df.n_kv * df.head_dim * 4);
        size_t o_v      = resv((size_t)fc_chunk * df.n_kv * df.head_dim * 4);
        size_t o_aout   = resv((size_t)max_block * df.n_head * df.head_dim * 4);
        size_t o_ffg    = resv((size_t)max_block * df.intermediate_size * 4);
        size_t o_ffu    = resv((size_t)max_block * df.intermediate_size * 4);
        size_t o_hno    = resv((size_t)max_block * df.hidden_size * 4);
        size_t o_pm     = resv((size_t)max_block * 256 * 4);
        size_t o_pl     = resv((size_t)max_block * 256 * 4);
        size_t o_pi     = resv((size_t)max_block * 256 * 4);
        size_t o_ot     = resv((size_t)max_block * 4);
        size_t o_op     = resv((size_t)max_block * 4);
        size_t o_bt     = resv((size_t)max_block * 4);

        HIP_CHECK(hipMalloc(&d_act_slab, off));
        total_bytes += off;
        auto pa = [&](size_t o) -> uint8_t * { return d_act_slab + o; };
        d_ctx_proj   = (float   *)pa(o_ctx_p);
        d_h          = (float   *)pa(o_h);
        d_q          = (float   *)pa(o_q);
        d_q_rot      = (float   *)pa(o_qrot);
        d_k          = (float   *)pa(o_k);
        d_v          = (float   *)pa(o_v);
        d_attn_out   = (float   *)pa(o_aout);
        d_ffn_gate   = (float   *)pa(o_ffg);
        d_ffn_up     = (float   *)pa(o_ffu);
        d_h_norm_out = (float   *)pa(o_hno);
        d_part_m     = (float   *)pa(o_pm);
        d_part_l     = (float   *)pa(o_pl);
        d_part_idx   = (int32_t *)pa(o_pi);
        d_out_toks   = (int32_t *)pa(o_ot);
        d_out_p1     = (float   *)pa(o_op);
        d_block_toks = (int32_t *)pa(o_bt);

        size_t logits_bytes = (size_t)max_block * target.n_vocab * sizeof(float);
        HIP_CHECK(hipMalloc(&d_verify_logits, logits_bytes));
        HIP_CHECK(hipMalloc(&d_draft_logits,  logits_bytes));
        total_bytes += 2 * logits_bytes;

        HIP_CHECK(hipHostMalloc(&h_toks_pin, (size_t)max_block * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_p1_pin,   (size_t)max_block * sizeof(float)));

        // 3. Bit-exact GDN rollback snapshots (exact same slab sizes as InferenceState)
        gdn_snap_sizes = st.gdn_state_slab_sizes;
        gdn_snap_slabs.resize(gdn_snap_sizes.size(), nullptr);
        for (size_t i = 0; i < gdn_snap_sizes.size(); ++i) {
            HIP_CHECK(hipMalloc(&gdn_snap_slabs[i], gdn_snap_sizes[i]));
            total_bytes += gdn_snap_sizes[i];
        }

        // 4. Recorded per-layer GDN inputs for replay on partial acceptance
        d_rec_qkv.resize(n_gdn_layers, nullptr);
        d_rec_g.resize(n_gdn_layers, nullptr);
        d_rec_beta.resize(n_gdn_layers, nullptr);
        if (n_gdn_layers > 0) {
            size_t qkv_b  = a256((size_t)max_block * target.gdn_conv_channels * 4);
            size_t gb_b   = a256((size_t)max_block * target.gdn_num_v_heads * 4);
            size_t stride = qkv_b + 2 * gb_b;
            size_t rec_nb = (size_t)n_gdn_layers * stride;
            HIP_CHECK(hipMalloc(&d_rec_slab, rec_nb));
            total_bytes += rec_nb;
            for (int i = 0; i < n_gdn_layers; ++i) {
                uint8_t * base = d_rec_slab + (size_t)i * stride;
                d_rec_qkv[i]  = (float *)base;
                d_rec_g[i]    = (float *)(base + qkv_b);
                d_rec_beta[i] = (float *)(base + qkv_b + gb_b);
            }
        }
    }

    void reset() {
        draft_kv_len = 0;
    }

    // Per-page (KV_PAGE_SIZE=16 tokens) FP16 Draft KV Host-RAM snapshot/restore for CoW prefix caching
    void snapshot_kv_page_to_host(int page_idx, std::vector<uint8_t> & dst, hipStream_t s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        size_t off_elems = (size_t)page_idx * one_elems;
        dst.resize((size_t)n_layer * 2ULL * one_bytes);
        uint8_t * ptr = dst.data();
        for (int il = 0; il < n_layer; ++il) {
            HIP_CHECK(hipMemcpyAsync(ptr, d_k_cache[il] + off_elems, one_bytes, hipMemcpyDeviceToHost, s));
            ptr += one_bytes;
            HIP_CHECK(hipMemcpyAsync(ptr, d_v_cache[il] + off_elems, one_bytes, hipMemcpyDeviceToHost, s));
            ptr += one_bytes;
        }
        HIP_CHECK(hipStreamSynchronize(s));
    }

    void restore_kv_page_from_host(int page_idx, const std::vector<uint8_t> & src, hipStream_t s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        size_t off_elems = (size_t)page_idx * one_elems;
        const uint8_t * ptr = src.data();
        for (int il = 0; il < n_layer; ++il) {
            HIP_CHECK(hipMemcpyAsync(d_k_cache[il] + off_elems, ptr, one_bytes, hipMemcpyHostToDevice, s));
            ptr += one_bytes;
            HIP_CHECK(hipMemcpyAsync(d_v_cache[il] + off_elems, ptr, one_bytes, hipMemcpyHostToDevice, s));
            ptr += one_bytes;
        }
    }

    // Coalesced Pinned-Staging Batch CoW Draft KV Save/Restore (2 pinned DMAs per layer instead of N_pages syncs!)
    void snapshot_kv_runs_to_host(
            int p0, int run, const std::vector<std::vector<uint8_t> *> & dsts,
            uint8_t * h_pin, size_t pin_cap, hipStream_t s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        size_t page_all_b = (size_t)n_layer * 2ULL * one_bytes;
        if (run <= 0 || p0 < 0 || (size_t)(p0 + run) * (size_t)KV_PAGE_SIZE > (size_t)kv_cap ||
                page_all_b == 0 || (int)dsts.size() < run || !h_pin || pin_cap < page_all_b) {
            for (auto * v : dsts) if (v) v->clear();
            return;
        }
        int chunk_p = std::max(1, std::min(run, (int)(pin_cap / page_all_b)));
        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            size_t run_b = (size_t)take * one_bytes;
            size_t gpu_off = (size_t)(p0 + off_p) * one_elems;
            for (int il = 0; il < n_layer; ++il) {
                uint8_t * pk = h_pin + ((size_t)il * 2ULL + 0ULL) * run_b;
                uint8_t * pv = h_pin + ((size_t)il * 2ULL + 1ULL) * run_b;
                HIP_CHECK(hipMemcpyAsync(pk, d_k_cache[il] + gpu_off, run_b, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipMemcpyAsync(pv, d_v_cache[il] + gpu_off, run_b, hipMemcpyDeviceToHost, s));
            }
            HIP_CHECK(hipStreamSynchronize(s));
            for (int k = 0; k < take; ++k) {
                auto & v = *dsts[(size_t)(off_p + k)];
                v.resize(page_all_b);
                uint8_t * dst_p = v.data();
                for (int il = 0; il < n_layer; ++il) {
                    std::memcpy(dst_p + ((size_t)il * 2ULL + 0ULL) * one_bytes,
                                h_pin + ((size_t)il * 2ULL + 0ULL) * run_b + (size_t)k * one_bytes, one_bytes);
                    std::memcpy(dst_p + ((size_t)il * 2ULL + 1ULL) * one_bytes,
                                h_pin + ((size_t)il * 2ULL + 1ULL) * run_b + (size_t)k * one_bytes, one_bytes);
                }
            }
        }
    }

    void restore_kv_runs_from_host(
            int p0, int run, const std::vector<const std::vector<uint8_t> *> & srcs,
            uint8_t * h_pin, size_t pin_cap, hipStream_t s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        size_t page_all_b = (size_t)n_layer * 2ULL * one_bytes;
        if (run <= 0 || p0 < 0 || (size_t)(p0 + run) * (size_t)KV_PAGE_SIZE > (size_t)kv_cap ||
                page_all_b == 0 || (int)srcs.size() < run || !h_pin || pin_cap < page_all_b) {
            return;
        }
        int chunk_p = std::max(1, std::min(run, (int)(pin_cap / page_all_b)));
        for (int off_p = 0; off_p < run; off_p += chunk_p) {
            int take = std::min(chunk_p, run - off_p);
            size_t run_b = (size_t)take * one_bytes;
            size_t gpu_off = (size_t)(p0 + off_p) * one_elems;
            for (int k = 0; k < take; ++k) {
                const auto * vp = srcs[(size_t)(off_p + k)];
                if (!vp || vp->size() < page_all_b) return;
                const uint8_t * src_p = vp->data();
                for (int il = 0; il < n_layer; ++il) {
                    std::memcpy(h_pin + ((size_t)il * 2ULL + 0ULL) * run_b + (size_t)k * one_bytes,
                                src_p + ((size_t)il * 2ULL + 0ULL) * one_bytes, one_bytes);
                    std::memcpy(h_pin + ((size_t)il * 2ULL + 1ULL) * run_b + (size_t)k * one_bytes,
                                src_p + ((size_t)il * 2ULL + 1ULL) * one_bytes, one_bytes);
                }
            }
            for (int il = 0; il < n_layer; ++il) {
                const uint8_t * pk = h_pin + ((size_t)il * 2ULL + 0ULL) * run_b;
                const uint8_t * pv = h_pin + ((size_t)il * 2ULL + 1ULL) * run_b;
                HIP_CHECK(hipMemcpyAsync(d_k_cache[il] + gpu_off, pk, run_b, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(d_v_cache[il] + gpu_off, pv, run_b, hipMemcpyHostToDevice, s));
            }
            HIP_CHECK(hipStreamSynchronize(s));
        }
    }

    // Opt #5: Zero-memcpy direct DMA into/from CowHostPagePool pinned blocks on async dma_stream!
    size_t kv_page_all_bytes() const {
        return (size_t)n_layer * 2ULL * (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim * sizeof(__half);
    }

    void snapshot_kv_pooled_async(int p0, int run, uint8_t * const * dst_ptrs, hipStream_t dma_s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        if (run <= 0 || p0 < 0 || (size_t)(p0 + run) * (size_t)KV_PAGE_SIZE > (size_t)kv_cap || !dst_ptrs) return;
        for (int k = 0; k < run; ++k) {
            uint8_t * dst_p = dst_ptrs[k];
            if (!dst_p) continue;
            size_t gpu_off = (size_t)(p0 + k) * one_elems;
            for (int il = 0; il < n_layer; ++il) {
                HIP_CHECK(hipMemcpyAsync(dst_p + ((size_t)il * 2ULL + 0ULL) * one_bytes,
                                         d_k_cache[il] + gpu_off, one_bytes, hipMemcpyDeviceToHost, dma_s));
                HIP_CHECK(hipMemcpyAsync(dst_p + ((size_t)il * 2ULL + 1ULL) * one_bytes,
                                         d_v_cache[il] + gpu_off, one_bytes, hipMemcpyDeviceToHost, dma_s));
            }
        }
    }

    void restore_kv_pooled_async(int p0, int run, const uint8_t * const * src_ptrs, hipStream_t s) const {
        size_t one_elems = (size_t)KV_PAGE_SIZE * (size_t)n_kv * (size_t)head_dim;
        size_t one_bytes = one_elems * sizeof(__half);
        if (run <= 0 || p0 < 0 || (size_t)(p0 + run) * (size_t)KV_PAGE_SIZE > (size_t)kv_cap || !src_ptrs) return;
        for (int k = 0; k < run; ++k) {
            const uint8_t * src_p = src_ptrs[k];
            if (!src_p) continue;
            size_t gpu_off = (size_t)(p0 + k) * one_elems;
            for (int il = 0; il < n_layer; ++il) {
                HIP_CHECK(hipMemcpyAsync(d_k_cache[il] + gpu_off,
                                         src_p + ((size_t)il * 2ULL + 0ULL) * one_bytes, one_bytes, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(d_v_cache[il] + gpu_off,
                                         src_p + ((size_t)il * 2ULL + 1ULL) * one_bytes, one_bytes, hipMemcpyHostToDevice, s));
            }
        }
    }

    ~DFlashWorkspace() {
        if (k1_graph_exec) (void)hipGraphExecDestroy(k1_graph_exec);
        if (k1_graph)      (void)hipGraphDestroy(k1_graph);
        for (__half * p : d_k_cache) if (p) (void)hipFree(p);
        for (__half * p : d_v_cache) if (p) (void)hipFree(p);
        for (uint8_t * p : gdn_snap_slabs) if (p) (void)hipFree(p);
        if (d_rec_slab)      (void)hipFree(d_rec_slab);
        if (d_verify_logits) (void)hipFree(d_verify_logits);
        if (d_draft_logits)  (void)hipFree(d_draft_logits);
        if (d_ctx_hidden)    (void)hipFree(d_ctx_hidden);
        if (d_act_slab)      (void)hipFree(d_act_slab);
        if (h_toks_pin)      (void)hipHostFree(h_toks_pin);
        if (h_p1_pin)        (void)hipHostFree(h_p1_pin);
    }
};

// ============================================================================
// 4. DFlash Context Ingestion + 6-Layer Draft Step + Adaptive-K + GDN Rollback
// ============================================================================

// Ingest `N_ctx` captured target hidden states `d_ctx_in [N_ctx, fc_in_dim]` at positions
// `[pos0 .. pos0 + N_ctx - 1]` permanently into the 6-layer Draft FP16 KV cache.
// Enforces `N_ctx <= dw.fc_chunk` and `0 <= pos0, pos0 + N_ctx <= dw.kv_cap` (P0 OOB guard!).
static inline bool dispatch_dflash_ingest_context(
        const RDNAModel & target, const RDNADFlashModel & df,
        PrefillWorkspace & pw, DFlashWorkspace & dw,
        const float * d_ctx_in, int N_ctx, int pos0, hipStream_t s) {
    if (N_ctx <= 0) return true;
    if (pos0 < 0 || N_ctx > dw.fc_chunk || (int64_t)pos0 + (int64_t)N_ctx > (int64_t)dw.kv_cap) {
        fprintf(stderr,
                "[RDNA-DFLASH] ERROR: ingest_context OOB (pos0=%d, N_ctx=%d, fc_chunk=%d, kv_cap=%d)\n",
                pos0, N_ctx, dw.fc_chunk, dw.kv_cap);
        return false;
    }
    // 1. ctx = rms_norm(fc(target_hidden), hidden_norm)
    prepare_rotated_x_prefill<false>(d_ctx_in, nullptr, df.signs_fc, nullptr, pw, N_ctx, df.fc_in_dim, s);
    dispatch_rdna_gemm(df.fc, target, pw, dw.d_ctx_proj, N_ctx, false, s);
    dflash_rmsnorm_f32_kernel<<<N_ctx, 256, 0, s>>>(dw.d_ctx_proj, df.hidden_norm, dw.d_ctx_proj, df.hidden_size, df.rms_eps);

    // 2. Rotate ctx ONCE and project k_proj/v_proj across all 6 layers into permanent Draft KV slots [pos0 .. pos0+N_ctx-1]
    prepare_rotated_x_prefill<false>(dw.d_ctx_proj, nullptr, df.signs_embd, nullptr, pw, N_ctx, df.hidden_size, s);
    for (int il = 0; il < df.n_layer; ++il) {
        const RDNADFlashLayer & lw = df.layers[il];
        dispatch_rdna_gemm(lw.k_proj, target, pw, dw.d_k, N_ctx, false, s);
        dispatch_rdna_gemm(lw.v_proj, target, pw, dw.d_v, N_ctx, false, s);
        dflash_kv_norm_rope128_store_kernel<<<dim3(df.n_kv, N_ctx), 32, 0, s>>>(
            dw.d_k, dw.d_v, lw.k_norm, dw.d_k_cache[il], dw.d_v_cache[il],
            pos0, pos0, df.n_kv, df.rope_theta, df.rms_eps);
    }
    dw.draft_kv_len = pos0 + N_ctx;
    return true;
}

// Run 6-layer DFlash block-diffusion draft at `start_pos` (`dw.draft_kv_len == start_pos`):
// Input: `cur_tok` at slot 0, `df.mask_token_id` at slots 1..K_draft-1 (`K_draft = min(block_size, remain)`).
// Output: `out_draft_toks[0..K_draft-2]`, `out_draft_p1[0..K_draft-2]` (host), and `K_eff` after adaptive-K gating.
// Draft KV length remains `start_pos` (O(1) instant crop!). Returns -2 on OOB.
static inline int dispatch_dflash_draft_block(
        const RDNAModel & target, const RDNADFlashModel & df,
        PrefillWorkspace & pw, DFlashWorkspace & dw,
        int32_t cur_tok, int start_pos, int K_draft, const DFlashConfig & cfg,
        int32_t * out_draft_toks, float * out_draft_p1, hipStream_t s) {
    if (K_draft <= 1) return 1;
    if (start_pos < 0 || K_draft > dw.max_block || (int64_t)start_pos + (int64_t)K_draft > (int64_t)dw.kv_cap) {
        fprintf(stderr,
                "[RDNA-DFLASH] ERROR: draft_block OOB (start_pos=%d, K_draft=%d, max_block=%d, kv_cap=%d)\n",
                start_pos, K_draft, dw.max_block, dw.kv_cap);
        return -2;
    }

    // 1. Prepare block input IDs: [cur_tok, mask_token_id, ..., mask_token_id]
    dw.h_toks_pin[0] = cur_tok;
    for (int i = 1; i < K_draft; ++i) dw.h_toks_pin[i] = df.mask_token_id;
    HIP_CHECK(hipMemcpyAsync(dw.d_block_toks, dw.h_toks_pin, (size_t)K_draft * 4, hipMemcpyHostToDevice, s));

    // 2. Target embeddings for the noise block
    batched_embed_rdna_inv_fwht512_kernel<<<dim3(target.n_embd / 512, K_draft), 128, 0, s>>>(
        target.token_embd_raw, target.token_embd_type, target.token_embd_tscale, target.n_embd,
        dw.d_block_toks, target.signs_embd, target.d_v4_64_lut32, target.d_s4_8b_shape16, dw.d_h);

    // 3. 6-layer mixed causal/bidirectional DFlash draft transformer
    for (int il = 0; il < df.n_layer; ++il) {
        const RDNADFlashLayer & lw = df.layers[il];

        // 3a. Input RMSNorm + FWHT-512 rotation (using DFlash signs_embd!)
        batched_rmsnorm_scale_kernel<false><<<K_draft, 256, 0, s>>>(
            dw.d_h, lw.input_layernorm, nullptr, pw.d_rms_scales, df.hidden_size, df.rms_eps);
        prepare_rotated_x_prefill<true>(
            dw.d_h, lw.input_layernorm, df.signs_embd, pw.d_rms_scales, pw, K_draft, df.hidden_size, s);

        // 3b. Q, K_noise, V_noise projections
        dispatch_rdna_gemm(lw.q_proj, target, pw, dw.d_q, K_draft, false, s);
        dispatch_rdna_gemm(lw.k_proj, target, pw, dw.d_k, K_draft, false, s);
        dispatch_rdna_gemm(lw.v_proj, target, pw, dw.d_v, K_draft, false, s);

        // 3c. Q/K RMSNorm + Full NeoX RoPE-128 + temporary KV append at slots [start_pos .. start_pos + K_draft - 1]
        dflash_q_norm_rope128_kernel<<<dim3(df.n_head, K_draft), 32, 0, s>>>(
            dw.d_q, lw.q_norm, dw.d_q_rot, start_pos, df.n_head, df.rope_theta, df.rms_eps);
        dflash_kv_norm_rope128_store_kernel<<<dim3(df.n_kv, K_draft), 32, 0, s>>>(
            dw.d_k, dw.d_v, lw.k_norm, dw.d_k_cache[il], dw.d_v_cache[il],
            start_pos, start_pos, df.n_kv, df.rope_theta, df.rms_eps);

        // 3d. Mixed Causal+Window (L0..L4) / Full Bidirectional (L5) SDPA over Draft KV [0 .. start_pos + K_draft - 1]
        dflash_sdpa_f16kv_kernel<<<dim3(df.n_head, K_draft), 32, 0, s>>>(
            dw.d_q_rot, dw.d_k_cache[il], dw.d_v_cache[il], dw.d_attn_out,
            df.n_head, df.n_kv, start_pos, K_draft, lw.is_causal ? 1 : 0, lw.sliding_window);

        // 3e. Output projection + residual
        prepare_rotated_x_prefill<false>(dw.d_attn_out, nullptr, df.signs_embd, nullptr, pw, K_draft, df.hidden_size, s);
        dispatch_rdna_gemm(lw.o_proj, target, pw, dw.d_h, K_draft, true, s);

        // 3f. Post-attention RMSNorm + SwiGLU MLP + residual
        batched_rmsnorm_scale_kernel<false><<<K_draft, 256, 0, s>>>(
            dw.d_h, lw.post_attention_layernorm, nullptr, pw.d_rms_scales, df.hidden_size, df.rms_eps);
        prepare_rotated_x_prefill<true>(
            dw.d_h, lw.post_attention_layernorm, df.signs_embd, pw.d_rms_scales, pw, K_draft, df.hidden_size, s);

        bool fused_gu = dispatch_rdna_ffn_swiglu_fused(lw.gate_proj, lw.up_proj, target, pw, dw.d_ffn_gate, K_draft, s);
        if (!fused_gu) {
            dispatch_rdna_gemm(lw.gate_proj, target, pw, dw.d_ffn_gate, K_draft, false, s);
            dispatch_rdna_gemm(lw.up_proj,   target, pw, dw.d_ffn_up,   K_draft, false, s);
            prepare_swiglu_rotated_x_prefill(dw.d_ffn_gate, dw.d_ffn_up, df.signs_ff, pw, K_draft, df.intermediate_size, s);
        } else {
            prepare_rotated_x_prefill<false>(dw.d_ffn_gate, nullptr, df.signs_ff, nullptr, pw, K_draft, df.intermediate_size, s);
        }
        dispatch_rdna_gemm(lw.down_proj, target, pw, dw.d_h, K_draft, true, s);
    }

    // 4. Final RMSNorm on last (K_draft - 1) slots + Target LM Head projection (using TARGET signs_embd!)
    int n_pred = K_draft - 1;
    const float * h_pred = dw.d_h + (size_t)df.hidden_size; // skip slot 0
    batched_rmsnorm_scale_kernel<false><<<n_pred, 256, 0, s>>>(
        h_pred, df.norm, nullptr, pw.d_rms_scales, df.hidden_size, df.rms_eps);
    prepare_rotated_x_prefill<true>(
        h_pred, df.norm, target.signs_embd, pw.d_rms_scales, pw, n_pred, df.hidden_size, s);
    dispatch_rdna_gemm(target.output_head, target, pw, dw.d_draft_logits, n_pred, false, s);

    // 5. Single-pass Argmax + Exact Top-1 Softmax Probability
    dflash_logits_argmax_lse_stage1_kernel<<<dim3(256, n_pred), 256, 0, s>>>(
        dw.d_draft_logits, target.n_vocab, dw.d_part_m, dw.d_part_l, dw.d_part_idx);
    dflash_logits_argmax_lse_stage2_kernel<<<n_pred, 256, 0, s>>>(
        dw.d_part_m, dw.d_part_l, dw.d_part_idx, 256, dw.d_out_toks, dw.d_out_p1);

    HIP_CHECK(hipMemcpyAsync(dw.h_toks_pin, dw.d_out_toks, (size_t)n_pred * 4, hipMemcpyDeviceToHost, s));
    HIP_CHECK(hipMemcpyAsync(dw.h_p1_pin,   dw.d_out_p1,   (size_t)n_pred * 4, hipMemcpyDeviceToHost, s));
    HIP_CHECK(hipStreamSynchronize(s));

    for (int i = 0; i < n_pred; ++i) {
        out_draft_toks[i] = dw.h_toks_pin[i];
        if (out_draft_p1) out_draft_p1[i] = dw.h_p1_pin[i];
    }

    // 6. Confidence-Gated Adaptive Verify Length K_eff in [min_k .. K_draft]
    if (!cfg.adaptive) return K_draft;
    int min_k = std::max(2, std::min(cfg.min_k, K_draft));
    int k_eff = min_k;
    float cum_p = 1.0f;
    for (int i = 0; i < n_pred; ++i) {
        cum_p *= dw.h_p1_pin[i];
        if (i + 2 > k_eff) {
            if (cum_p >= cfg.conf_thresh) k_eff = i + 2;
            else break;
        }
    }
    return k_eff;
}

// Snapshot GDN state slabs on GPU (D2D, ~0.08 ms on RX 9070) before verify block
static inline void dispatch_dflash_snapshot_gdn(
        const InferenceState & st, DFlashWorkspace & dw, hipStream_t s) {
    for (size_t i = 0; i < st.gdn_state_slabs.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(
            dw.gdn_snap_slabs[i], st.gdn_state_slabs[i], st.gdn_state_slab_sizes[i],
            hipMemcpyDeviceToDevice, s));
    }
}

// Bit-exact GDN rollback + replay for `produced` tokens (`1 <= produced < K_verify`)
static inline void dispatch_dflash_rollback_gdn(
        const RDNAModel & m, InferenceState & st, PrefillWorkspace & pw, DFlashWorkspace & dw,
        int produced, int K_verify, hipStream_t s) {
    if (produced >= K_verify) return;
    // 1. Restore pre-block GDN conv + SSM states
    for (size_t i = 0; i < st.gdn_state_slabs.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(
            st.gdn_state_slabs[i], dw.gdn_snap_slabs[i], st.gdn_state_slab_sizes[i],
            hipMemcpyDeviceToDevice, s));
    }
    // 2. Replay exact `produced` tokens across all GDN layers (0 GEMMs!)
    int gdn_idx = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        const RDNALayerWeights & lw = m.layers[il];
        if (lw.is_fa) continue;
        batched_gdn_conv1d_silu_qk_l2_kernel<<<dim3(m.gdn_conv_channels / 128, produced), 128, 0, s>>>(
            dw.d_rec_qkv[gdn_idx], lw.ssm_conv1d, st.d_conv_states[gdn_idx], pw.d_gdn_qkv_conv,
            m.gdn_conv_channels, 2 * m.gdn_num_k_heads, produced, m.rms_eps);
        batched_gdn_update_conv_state_kernel<<<(m.gdn_conv_channels + 255) / 256, 256, 0, s>>>(
            dw.d_rec_qkv[gdn_idx], st.d_conv_states[gdn_idx], m.gdn_conv_channels, produced);
        batched_gdn_recurrence_kernel<<<dim3(m.gdn_num_v_heads, 8), dim3(32, 4), 0, s>>>(
            pw.d_gdn_qkv_conv, dw.d_rec_g[gdn_idx], dw.d_rec_beta[gdn_idx],
            st.d_ssm_states[gdn_idx], pw.d_gdn_s_out,
            m.gdn_conv_channels, m.gdn_num_k_heads, m.gdn_num_v_heads, m.gdn_grouped_heads, produced);
        gdn_idx++;
    }
}
