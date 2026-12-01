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

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// Unified RDNA-GGUF v3 GGML type IDs
enum : uint32_t {
    RDNA_TYPE_F32      = 0,
    RDNA_TYPE_F16      = 1,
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

__global__ void f32_to_f16_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

struct RDNAMatrix {
    const uint32_t * soa = nullptr; // Wave32 SoA [M/32, K/256, NW, 32]
    uint32_t type = 0;              // 150, 151, 152, or 153
    int M = 0;
    int K = 0;
    float t_scale = 1.0f;
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t  dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;

    size_t n_elements() const {
        size_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= (size_t)dims[i];
        return n;
    }
    size_t n_bytes() const {
        if (type == RDNA_TYPE_F32) return n_elements() * 4;
        if (type == RDNA_TYPE_F16) return n_elements() * 2;
        int nw = rdna_words_per_256(type);
        if (nw > 0) return (n_elements() / 256) * (size_t)nw * 4;
        return 0;
    }
};

struct RDNALayerWeights {
    bool is_fa = false;
    const float * attn_norm = nullptr;
    const float * post_attn_norm = nullptr;

    // GDN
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

    bool tied_output = true;
    bool gdn_grouped_heads = false;
    int hadamard_block = 512;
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

    ~RDNAModel() {
        if (host_embd_alloc) {
            (void)hipHostFree(host_embd_alloc);
            host_embd_alloc = nullptr;
        }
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
    int n_layer = 24, n_embd = 1024, n_ff = 3584, n_head = 8, n_head_kv = 2;
    int head_dim = 256, rope_dim = 64, full_attn_interval = 4;
    int gdn_d_inner = 2048, gdn_head_dim = 128, gdn_num_k_heads = 16, gdn_num_v_heads = 16, gdn_conv_kernel = 4;
    float rope_freq_base = 10000000.0f, rms_eps = 1e-6f;
    bool tied_output = true, gdn_grouped_heads = false;
    int hadamard_block = 512;
    int eos_token_id = -1, eot_token_id = -1;
    bool has_tokenizer_vocab = false;

    static inline size_t pad_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

    bool open_and_parse(const char * path, std::string & err) {
        FILE * fp = fopen(path, "rb");
        if (!fp) { err = "Failed to open GGUF file"; return false; }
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
                (void)read_str();
            } else if (vt == 9) {
                uint32_t at = read_u32();
                uint64_t al = read_u64();
                if (key == "rdnaq.sign_widths" && at == 5) {
                    sign_widths.resize(al); if (al) fread(sign_widths.data(), 4, al, fp);
                } else if (key == "rdnaq.sign_values" && at == 5) {
                    sign_values.resize(al); if (al) fread(sign_values.data(), 4, al, fp);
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
                    if (key == "tokenizer.ggml.tokens" && at == 8 && al > 0) has_tokenizer_vocab = true;
                    if (at == 8) {
                        for (uint64_t j = 0; j < al; ++j) {
                            uint64_t sl = read_u64(); _fseeki64(fp, (long long)sl, SEEK_CUR);
                        }
                    } else {
                        _fseeki64(fp, (long long)(scalar_size(at) * al), SEEK_CUR);
                    }
                }
            } else {
                if      (key == "general.alignment" && vt == 4) alignment = read_u32();
                else if (key == "qwen35.block_count" && vt == 4) n_layer = (int)read_u32();
                else if (key == "qwen35.embedding_length" && vt == 4) n_embd = (int)read_u32();
                else if (key == "qwen35.feed_forward_length" && vt == 4) n_ff = (int)read_u32();
                else if (key == "qwen35.attention.head_count" && vt == 4) n_head = (int)read_u32();
                else if (key == "qwen35.attention.head_count_kv" && vt == 4) n_head_kv = (int)read_u32();
                else if (key == "qwen35.attention.key_length" && vt == 4) head_dim = (int)read_u32();
                else if (key == "qwen35.rope.dimension_count" && vt == 4) rope_dim = (int)read_u32();
                else if (key == "qwen35.rope.freq_base" && vt == 6) rope_freq_base = read_f32();
                else if (key == "qwen35.attention.layer_norm_rms_epsilon" && vt == 6) rms_eps = read_f32();
                else if (key == "qwen35.full_attention_interval" && vt == 4) full_attn_interval = (int)read_u32();
                else if (key == "qwen35.ssm.inner_size" && vt == 4) gdn_d_inner = (int)read_u32();
                else if (key == "qwen35.ssm.state_size" && vt == 4) gdn_head_dim = (int)read_u32();
                else if (key == "qwen35.ssm.group_count" && vt == 4) gdn_num_k_heads = (int)read_u32();
                else if (key == "qwen35.ssm.time_step_rank" && vt == 4) gdn_num_v_heads = (int)read_u32();
                else if (key == "qwen35.ssm.conv_kernel" && vt == 4) gdn_conv_kernel = (int)read_u32();
                else if (key == "rdnaq.hadamard_block_size" && vt == 4) hadamard_block = (int)read_u32();
                else if (key == "rdnaq.tied_output" && vt == 7) tied_output = (read_u8() != 0);
                else if (key == "rdnaq.gdn_grouped_heads" && vt == 7) gdn_grouped_heads = (read_u8() != 0);
                else if (key == "tokenizer.ggml.eos_token_id" && vt == 4) eos_token_id = (int)read_u32();
                else if (key == "tokenizer.ggml.eot_token_id" && vt == 4) eot_token_id = (int)read_u32();
                else _fseeki64(fp, (long long)scalar_size(vt), SEEK_CUR);
            }
        }

        size_t off = 0;
        for (int32_t w : sign_widths) {
            std::vector<float> v(w);
            for (int j = 0; j < w; ++j) v[j] = (float)sign_values[off + j];
            signs_by_width[w] = std::move(v);
            off += (size_t)w;
        }
        for (size_t i = 0; i < std::min(ts_names.size(), ts_vals.size()); ++i) {
            tscales[ts_names[i]] = ts_vals[i];
        }

        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = (int64_t)read_u64();
            ti.type = read_u32();
            ti.offset = read_u64();
            tensors.emplace(ti.name, ti);
        }
        data_offset = (uint64_t)pad_up((size_t)_ftelli64(fp), alignment);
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

inline bool load_rdna_model(const char * gguf_path, RDNAModel & m, bool quiet = false, bool cpu_embd = false) {
    RDNAGGUFFile gg;
    std::string err;
    if (!gg.open_and_parse(gguf_path, err)) {
        fprintf(stderr, "GGUF parse failed: %s\n", err.c_str());
        return false;
    }
    m.n_layer = gg.n_layer; m.n_embd = gg.n_embd; m.n_ff = gg.n_ff;
    m.n_head = gg.n_head; m.n_head_kv = gg.n_head_kv; m.head_dim = gg.head_dim;
    m.rope_dim = gg.rope_dim; m.rope_freq_base = gg.rope_freq_base; m.rms_eps = gg.rms_eps;
    m.full_attn_interval = gg.full_attn_interval;
    m.gdn_d_inner = gg.gdn_d_inner; m.gdn_head_dim = gg.gdn_head_dim;
    m.gdn_num_k_heads = gg.gdn_num_k_heads; m.gdn_num_v_heads = gg.gdn_num_v_heads;
    m.gdn_conv_kernel = gg.gdn_conv_kernel;
    m.gdn_conv_channels = 2 * m.gdn_num_k_heads * m.gdn_head_dim + m.gdn_d_inner;
    m.tied_output = gg.tied_output; m.gdn_grouped_heads = gg.gdn_grouped_heads;
    m.hadamard_block = gg.hadamard_block;
    m.eos_token_id = gg.eos_token_id; m.eot_token_id = gg.eot_token_id;
    m.has_tokenizer_vocab = gg.has_tokenizer_vocab;

    const auto & emb_ti = gg.get("token_embd.weight");
    m.n_vocab = (int)emb_ti.dims[1];

    FILE * fp = fopen(gguf_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot reopen GGUF\n"); return false; }

    // Pre-plan exact zero-slack <=256 MiB slabs in the exact allocation order (0 bytes wasted tail!)
    {
        auto plan_mat = [&](const std::string & name) { m.plan_alloc(gg.get(name).n_bytes()); };
        m.plan_alloc(32 * sizeof(uint32_t));
        m.plan_alloc(16 * sizeof(uint32_t));
        m.plan_alloc(32 * sizeof(uint32_t));
        m.plan_alloc(16 * sizeof(uint32_t));
        m.plan_alloc((size_t)m.n_embd * sizeof(float));
        if (m.gdn_d_inner != m.n_embd) m.plan_alloc((size_t)m.gdn_d_inner * sizeof(float));
        m.plan_alloc((size_t)m.n_ff * sizeof(float));
        if (!cpu_embd) m.plan_alloc(emb_ti.n_bytes());
        m.plan_alloc((size_t)m.n_embd * sizeof(float));
        plan_mat(m.tied_output ? "token_embd.weight" : "output.weight");
        for (int il = 0; il < m.n_layer; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            bool is_fa = (((il + 1) % m.full_attn_interval) == 0);
            m.plan_alloc((size_t)m.n_embd * sizeof(float));
            m.plan_alloc((size_t)m.n_embd * sizeof(float));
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

    auto load_rdna_mat = [&](const std::string & name) -> RDNAMatrix {
        const auto & ti = gg.get(name);
        int K = (int)ti.dims[0], M = (int)ti.dims[1];
        int nw = rdna_words_per_256(ti.type);
        if (nw <= 0) { fprintf(stderr, "Unsupported RDNA type %u on %s\n", ti.type, name.c_str()); exit(1); }
        int n256 = K / 256;
        size_t row_bytes = (size_t)n256 * nw * 4;
        size_t nb = (size_t)M * row_bytes;
        if (ti.n_bytes() != nb) { fprintf(stderr, "Size mismatch on %s\n", name.c_str()); exit(1); }
        uint32_t * d_soa = m.alloc_gpu<uint32_t>((size_t)(M / 32) * n256 * nw * 32);

        // Stream row-tiles (multiple of 32 rows) through fixed 64 MiB d_raw_tmp -> zero 660 MiB load spike!
        int chunk_rows = (int)((STAGE_GPU_BYTES / row_bytes) & ~31ULL);
        if (chunk_rows < 32) chunk_rows = 32;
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
        return {d_soa, ti.type, M, K, gg.get_tscale(name)};
    };

    // Upload codebooks & explicit signs (plus pre-encoded OCP FP8 E4M3 LUTs for fused WMMA prefill)
    {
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

        uint32_t * dl32 = m.alloc_gpu<uint32_t>(32);
        HIP_CHECK(hipMemcpy(dl32, gg.v4_64_lut32.data(), 32 * 4, hipMemcpyHostToDevice));
        m.d_v4_64_lut32 = dl32;

        uint32_t * ds16 = m.alloc_gpu<uint32_t>(16);
        HIP_CHECK(hipMemcpy(ds16, gg.s4_8b_shape16.data(), 16 * 4, hipMemcpyHostToDevice));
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

    m.layers.resize(m.n_layer);
    for (int il = 0; il < m.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        RDNALayerWeights & lw = m.layers[il];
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

    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(d_raw_tmp));
    HIP_CHECK(hipHostFree(h_stage));
    fclose(fp);
    if (!quiet) {
        if (m.token_embd_on_host) {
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
