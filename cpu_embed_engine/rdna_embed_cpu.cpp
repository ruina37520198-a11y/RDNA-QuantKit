// rdna_embed_cpu.cpp — Native Pure-CPU Qwen3-Embedding Engine (Zen 5 AVX-512 VNNI + AVX2)
// Zero GPU VRAM, zero external DLLs, instant mmap load, persistent spin-wait threadpool,
// L1-blocked MR=12 x NR=32 x KC=256 VNNI GEMM, fused AVX-512 RMSNorm+Quant / SwiGLU+Quant / Attention,
// read-only instruction-prefix KV cache, and zero-padding varlen packed batching.

#define _CRT_SECURE_NO_WARNINGS
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static constexpr size_t REMB_ALIGN = 64;
static inline size_t align_up(size_t x, size_t a = REMB_ALIGN) {
    return (x + a - 1) & ~(a - 1);
}

// ============================================================================
// 1. Cross-platform Read-Only mmap
// ============================================================================
struct MmapFile {
    const uint8_t * data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;
#else
    int fd = -1;
#endif
    bool open(const char * path) {
#ifdef _WIN32
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) { close(); return false; }
        size = (size_t)li.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        data = (const uint8_t *)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!data) { close(); return false; }
        return true;
#else
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(); return false; }
        size = (size_t)st.st_size;
        void * p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(); return false; }
        data = (const uint8_t *)p;
        return true;
#endif
    }
    void close() {
#ifdef _WIN32
        if (data) { UnmapViewOfFile(data); data = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
        if (data) { munmap((void *)data, size); data = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }
    ~MmapFile() { close(); }
};

// ============================================================================
// 2. Persistent Low-Latency Spin-Wait Threadpool (0% CPU when idle!)
// ============================================================================
class FastPool {
public:
    int n_threads = 1;
    explicit FastPool(int nt) {
        n_threads = std::max(1, std::min(nt, 32));
        workers_.reserve((size_t)(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~FastPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & w : workers_) if (w.joinable()) w.join();
    }

    template <typename Fn>
    void parallel_for(int n_tasks, Fn && fn) {
        if (n_tasks <= 0) return;
        if (n_threads <= 1 || n_tasks == 1) {
            fn(0, n_tasks, 0);
            return;
        }
        int active = std::min(n_threads, n_tasks);
        task_fn_ = [&](int tid) {
            int s = (n_tasks * tid) / active;
            int e = (n_tasks * (tid + 1)) / active;
            if (s < e) fn(s, e, tid);
        };
        active_workers_.store(active, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_gen, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        task_fn_(0);
        // Wait for ALL worker threads 1..n_threads-1 to finish this generation (prevents next-gen race!)
        int need = n_threads - 1;
        while (done_count_.load(std::memory_order_acquire) < need) {
            _mm_pause();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            uint64_t g = gen_.load(std::memory_order_acquire);
            while (g == seen && spins < 8000) {
                _mm_pause();
                ++spins;
                g = gen_.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_.fetch_add(1, std::memory_order_relaxed);
                cv_.wait(lk, [&]() { return stop_ || gen_.load(std::memory_order_acquire) != seen; });
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
                if (stop_) return;
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            seen = g;
            if (tid < active_workers_.load(std::memory_order_acquire)) {
                task_fn_(tid);
            }
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> workers_;
    std::function<void(int)> task_fn_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> active_workers_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
};

// ============================================================================
// 3. REMB v1 Model Structures
// ============================================================================
struct PackedMat {
    const int8_t * w_pack = nullptr;    // [N/16, K/4, 16, 4]
    const int32_t * col_sum = nullptr;  // [N]
    const float * col_scale = nullptr;  // [N]
    int K = 0;
    int N = 0;
};

struct LayerWeights {
    const float * in_ln = nullptr;
    const float * post_ln = nullptr;
    const float * q_ln = nullptr;
    const float * k_ln = nullptr;
    PackedMat qkv;     // [D -> (n_heads + 2*n_kv_heads)*head_dim]
    PackedMat o;       // [n_heads*head_dim -> D]
    PackedMat gate_up; // [D -> 2*d_ff]
    PackedMat down;    // [d_ff -> D]
};

struct RembModel {
    MmapFile file;
    uint32_t n_layers = 0, d_model = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, d_ff = 0;
    uint32_t vocab_size = 0, max_pos = 0, eos_token_id = 151643;
    float rms_eps = 1e-6f;
    float embed_scale = 1.0f;
    int32_t embed_zp = 0;
    char source_sha256[65]{};

    const uint8_t * embed_u8 = nullptr;
    const float * cos_cache = nullptr;
    const float * sin_cache = nullptr;
    const float * final_norm = nullptr;
    std::vector<LayerWeights> layers;

    bool load(const char * path) {
        if (!file.open(path)) {
            fprintf(stderr, "[RDNA-EMBED-CPU] Failed to open %s\n", path);
            return false;
        }
        if (file.size < 256 || memcmp(file.data, "REMB0001", 8) != 0) {
            fprintf(stderr, "[RDNA-EMBED-CPU] Invalid REMB header in %s\n", path);
            return false;
        }
        const uint8_t * base = file.data;
        uint32_t u[10];
        memcpy(u, base + 8, 40);
        if (u[0] != 1) { fprintf(stderr, "[RDNA-EMBED-CPU] Unsupported version %u\n", u[0]); return false; }
        n_layers     = u[1];
        d_model      = u[2];
        n_heads      = u[3];
        n_kv_heads   = u[4];
        head_dim     = u[5];
        d_ff         = u[6];
        vocab_size   = u[7];
        max_pos      = u[8];
        eos_token_id = u[9];
        memcpy(&rms_eps,     base + 48, 4);
        memcpy(&embed_scale, base + 52, 4);
        memcpy(&embed_zp,    base + 56, 4);
        memcpy(source_sha256, base + 64, 64);
        source_sha256[64] = '\0';

        uint64_t offs[5];
        memcpy(offs, base + 128, 40);
        auto ptr_at = [&](size_t off, size_t bytes) -> const uint8_t * {
            if (off + bytes > file.size) return nullptr;
            return base + off;
        };
        embed_u8   = ptr_at(offs[0], (size_t)vocab_size * d_model);
        cos_cache  = (const float *)ptr_at(offs[1], (size_t)max_pos * (head_dim / 2) * 4);
        sin_cache  = (const float *)ptr_at(offs[2], (size_t)max_pos * (head_dim / 2) * 4);
        final_norm = (const float *)ptr_at(offs[3], (size_t)d_model * 4);
        if (!embed_u8 || !cos_cache || !sin_cache || !final_norm) return false;

        size_t cur = (size_t)offs[4];
        auto take = [&](size_t bytes) -> const uint8_t * {
            cur = align_up(cur);
            if (cur + bytes > file.size) return nullptr;
            const uint8_t * p = base + cur;
            cur += bytes;
            return p;
        };
        auto take_mat = [&](int K, int N, PackedMat & pm) -> bool {
            pm.K = K; pm.N = N;
            pm.w_pack    = (const int8_t  *)take((size_t)K * N);
            pm.col_sum   = (const int32_t *)take((size_t)N * 4);
            pm.col_scale = (const float   *)take((size_t)N * 4);
            return pm.w_pack && pm.col_sum && pm.col_scale;
        };

        int q_dim = (int)(n_heads * head_dim);
        int kv_dim = (int)(n_kv_heads * head_dim);
        layers.resize(n_layers);
        for (uint32_t il = 0; il < n_layers; ++il) {
            auto & lw = layers[il];
            lw.in_ln   = (const float *)take((size_t)d_model * 4);
            lw.post_ln = (const float *)take((size_t)d_model * 4);
            lw.q_ln    = (const float *)take((size_t)head_dim * 4);
            lw.k_ln    = (const float *)take((size_t)head_dim * 4);
            if (!lw.in_ln || !lw.post_ln || !lw.q_ln || !lw.k_ln) return false;
            if (!take_mat((int)d_model, q_dim + 2 * kv_dim, lw.qkv)) return false;
            if (!take_mat(q_dim, (int)d_model, lw.o)) return false;
            if (!take_mat((int)d_model, 2 * (int)d_ff, lw.gate_up)) return false;
            if (!take_mat((int)d_ff, (int)d_model, lw.down)) return false;
        }
        return true;
    }
};

struct SeqDesc {
    int tok_off = 0;
    int seq_len = 0;
    int prefix_slot = -1;
    int past_len = 0;
};

// ============================================================================
// 4. Runtime ISA Detection + Fused AVX-512 Ops & L1-Blocked VNNI GEMM
// ============================================================================
static bool g_has_avx512vnni = false;
static bool g_has_avx2 = false;

static void detect_cpu_isa() {
    g_has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    g_has_avx512vnni = __builtin_cpu_supports("avx512f") &&
                       __builtin_cpu_supports("avx512bw") &&
                       __builtin_cpu_supports("avx512vl") &&
                       __builtin_cpu_supports("avx512vnni");
}

// Fast AVX-512 expf (~1e-7 accuracy on [-88, 88], safe clamping)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline __m512 fast_exp512_ps(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i emm = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(emm));
}

// AVX-512 quantize one row [K] (K % 16 == 0) to uint8 [K]
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline void quantize_row_u8_avx512(const float * row, int K, uint8_t * dst, float & out_sc, int32_t & out_zp) {
    __m512 vmin = _mm512_setzero_ps();
    __m512 vmax = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        __m512 v = _mm512_loadu_ps(row + k);
        vmin = _mm512_min_ps(vmin, v);
        vmax = _mm512_max_ps(vmax, v);
    }
    float mn = _mm512_reduce_min_ps(vmin);
    float mx = _mm512_reduce_max_ps(vmax);
    float range = mx - mn;
    float sc = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    int zp = (range > 1e-12f) ? (int)lrintf(-mn * inv_sc) : 0;
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    out_sc = sc;
    out_zp = zp;
    const __m512 vinv = _mm512_set1_ps(inv_sc);
    const __m512i vzp = _mm512_set1_epi32(zp);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i v255 = _mm512_set1_epi32(255);
    for (int k = 0; k < K; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(row + k), vinv);
        __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(v), vzp);
        qi = _mm512_max_epi32(vzero, _mm512_min_epi32(v255, qi));
        _mm_storeu_si128((__m128i *)(dst + k), _mm512_cvtepi32_epi8(qi));
    }
}

// Fused (optional residual add) + RMSNorm + per-token u8 quantize for rows [ts..te)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void fused_add_rmsnorm_quant_avx512(
    float * x, const float * add_opt, const float * w,
    float * h_tmp, uint8_t * Q, float * scales, int32_t * zps,
    int ts, int te, int D, float eps)
{
    for (int t = ts; t < te; ++t) {
        float * xt = x + (size_t)t * D;
        __m512 vss0 = _mm512_setzero_ps(), vss1 = _mm512_setzero_ps();
        if (add_opt) {
            const float * at = add_opt + (size_t)t * D;
            for (int d = 0; d < D; d += 32) {
                __m512 x0 = _mm512_add_ps(_mm512_loadu_ps(xt + d),      _mm512_loadu_ps(at + d));
                __m512 x1 = _mm512_add_ps(_mm512_loadu_ps(xt + d + 16), _mm512_loadu_ps(at + d + 16));
                _mm512_storeu_ps(xt + d, x0);
                _mm512_storeu_ps(xt + d + 16, x1);
                vss0 = _mm512_fmadd_ps(x0, x0, vss0);
                vss1 = _mm512_fmadd_ps(x1, x1, vss1);
            }
        } else {
            for (int d = 0; d < D; d += 32) {
                __m512 x0 = _mm512_loadu_ps(xt + d);
                __m512 x1 = _mm512_loadu_ps(xt + d + 16);
                vss0 = _mm512_fmadd_ps(x0, x0, vss0);
                vss1 = _mm512_fmadd_ps(x1, x1, vss1);
            }
        }
        float ss = _mm512_reduce_add_ps(_mm512_add_ps(vss0, vss1));
        __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(ss / (float)D + eps));
        float * ht = h_tmp + (size_t)t * D;
        __m512 vmin = _mm512_setzero_ps(), vmax = _mm512_setzero_ps();
        for (int d = 0; d < D; d += 16) {
            __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xt + d), vinv), _mm512_loadu_ps(w + d));
            _mm512_storeu_ps(ht + d, v);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
        }
        float mn = _mm512_reduce_min_ps(vmin);
        float mx = _mm512_reduce_max_ps(vmax);
        float range = mx - mn;
        float sc = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        int zp = (range > 1e-12f) ? (int)lrintf(-mn * inv_sc) : 0;
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;
        scales[t] = sc;
        zps[t] = zp;
        uint8_t * dst = Q + (size_t)t * D;
        const __m512 vqinv = _mm512_set1_ps(inv_sc);
        const __m512i vzp = _mm512_set1_epi32(zp);
        const __m512i vzero = _mm512_setzero_si512();
        const __m512i v255 = _mm512_set1_epi32(255);
        for (int d = 0; d < D; d += 16) {
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(ht + d), vqinv)), vzp);
            qi = _mm512_max_epi32(vzero, _mm512_min_epi32(v255, qi));
            _mm_storeu_si128((__m128i *)(dst + d), _mm512_cvtepi32_epi8(qi));
        }
    }
}

// Fused SwiGLU(gate, up) + per-token u8 quantize for rows [ts..te)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void fused_swiglu_quant_avx512(
    const float * gu, float * tmp_row, uint8_t * Q, float * scales, int32_t * zps,
    int ts, int te, int d_ff)
{
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vzf = _mm512_setzero_ps();
    for (int t = ts; t < te; ++t) {
        const float * gt = gu + (size_t)t * (2 * d_ff);
        const float * ut = gt + d_ff;
        float * mt = tmp_row + (size_t)t * d_ff;
        __m512 vmin = _mm512_setzero_ps(), vmax = _mm512_setzero_ps();
        for (int d = 0; d < d_ff; d += 16) {
            __m512 g = _mm512_loadu_ps(gt + d);
            __m512 u = _mm512_loadu_ps(ut + d);
            __m512 ng = _mm512_sub_ps(vzf, g);
            __m512 sig = _mm512_div_ps(g, _mm512_add_ps(vone, fast_exp512_ps(ng)));
            __m512 v = _mm512_mul_ps(sig, u);
            _mm512_storeu_ps(mt + d, v);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
        }
        float mn = _mm512_reduce_min_ps(vmin);
        float mx = _mm512_reduce_max_ps(vmax);
        float range = mx - mn;
        float sc = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        int zp = (range > 1e-12f) ? (int)lrintf(-mn * inv_sc) : 0;
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;
        scales[t] = sc;
        zps[t] = zp;
        uint8_t * dst = Q + (size_t)t * d_ff;
        const __m512 vqinv = _mm512_set1_ps(inv_sc);
        const __m512i vzp = _mm512_set1_epi32(zp);
        const __m512i vzero = _mm512_setzero_si512();
        const __m512i v255 = _mm512_set1_epi32(255);
        for (int d = 0; d < d_ff; d += 16) {
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(mt + d), vqinv)), vzp);
            qi = _mm512_max_epi32(vzero, _mm512_min_epi32(v255, qi));
            _mm_storeu_si128((__m128i *)(dst + d), _mm512_cvtepi32_epi8(qi));
        }
    }
}

// Scalar/generic quantize (supports both per-token and per-seq-compat)
static void quantize_rows_u8_generic(
    FastPool & pool, const float * X, int M, int K,
    uint8_t * Q, float * scales, int32_t * zps,
    bool per_seq_compat, const std::vector<SeqDesc> * seqs)
{
    if (per_seq_compat && seqs != nullptr) {
        for (const auto & sd : *seqs) {
            float mn = 0.0f, mx = 0.0f;
            for (int t = 0; t < sd.seq_len; ++t) {
                const float * row = X + (size_t)(sd.tok_off + t) * K;
                for (int k = 0; k < K; ++k) {
                    float v = row[k];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            }
            float range = mx - mn;
            float sc = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            int zp = (range > 1e-12f) ? (int)lrintf(-mn * inv_sc) : 0;
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            for (int t = 0; t < sd.seq_len; ++t) {
                int m = sd.tok_off + t;
                scales[m] = sc;
                zps[m] = zp;
                const float * row = X + (size_t)m * K;
                uint8_t * dst = Q + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    int qv = (int)lrintf(row[k] * inv_sc) + zp;
                    if (qv < 0) qv = 0;
                    if (qv > 255) qv = 255;
                    dst[k] = (uint8_t)qv;
                }
            }
        }
        return;
    }
    pool.parallel_for(M, [&](int ms, int me, int) {
        for (int m = ms; m < me; ++m) {
            if (g_has_avx512vnni && (K & 15) == 0) {
                quantize_row_u8_avx512(X + (size_t)m * K, K, Q + (size_t)m * K, scales[m], zps[m]);
            } else {
                const float * row = X + (size_t)m * K;
                float mn = 0.0f, mx = 0.0f;
                for (int k = 0; k < K; ++k) { float v = row[k]; if (v < mn) mn = v; if (v > mx) mx = v; }
                float range = mx - mn;
                float sc = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
                float inv_sc = 1.0f / sc;
                int zp = (range > 1e-12f) ? (int)lrintf(-mn * inv_sc) : 0;
                if (zp < 0) zp = 0;
                if (zp > 255) zp = 255;
                scales[m] = sc; zps[m] = zp;
                uint8_t * dst = Q + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    int qv = (int)lrintf(row[k] * inv_sc) + zp;
                    if (qv < 0) qv = 0;
                    if (qv > 255) qv = 255;
                    dst[k] = (uint8_t)qv;
                }
            }
        }
    });
}

// Pack A[M, K] (uint8) into MR=8 contiguous int32_t micro-panels:
// A_pack[(t * K4 + k4) * 8 + r] = *(int32_t*)(A[(m0+r)*K + k4*4])
// Uses 16 zmm accumulators + 2 B + 2 A = 20/32 zmm registers -> ZERO register spills!
static void pack_A_mr8(FastPool & pool, const uint8_t * A, int M, int K, std::vector<int32_t> & A_pack) {
    const int K4 = K >> 2;
    const int n_tiles = (M + 7) / 8;
    A_pack.resize((size_t)n_tiles * K4 * 8);
    pool.parallel_for(n_tiles, [&](int ts, int te, int) {
        for (int ti = ts; ti < te; ++ti) {
            int m0 = ti * 8;
            int rem = std::min(8, M - m0);
            int32_t * dst = A_pack.data() + (size_t)ti * K4 * 8;
            const int32_t * rows[8];
            for (int r = 0; r < rem; ++r) rows[r] = (const int32_t *)(A + (size_t)(m0 + r) * K);
            for (int k4 = 0; k4 < K4; ++k4) {
                int32_t * dk = dst + (size_t)k4 * 8;
                for (int r = 0; r < rem; ++r) dk[r] = rows[r][k4];
                for (int r = rem; r < 8; ++r) dk[r] = 0;
            }
        }
    });
}

// ============================================================================
// Zero-Spill L1D-Blocked AVX-512 VNNI GEMM: MR=8, NR=32, KC=256 (20/32 zmm!)
// ============================================================================
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void gemm_u8i8_avx512vnni_packed_range(
    const int32_t * A_pack, const float * sA, const int32_t * zpA,
    const PackedMat & B, float * Y, int M, int nb_start, int nb_end)
{
    const int K = B.K;
    const int N = B.N;
    const int K4 = K >> 2;
    const size_t panel_stride = (size_t)K4 * 64;
    const int n_tiles = (M + 7) / 8;
    static constexpr int KC4 = 64;   // 256 K -> 8 KB B tile in L1D
    static constexpr int TC  = 24;   // 24 tiles = 192 rows -> 24 KB C_tile in L1D
    alignas(64) int32_t C_tile[TC * 8 * 32];

    int nb = nb_start;
    for (; nb + 1 < nb_end; nb += 2) {
        const int8_t * pB0 = B.w_pack + (size_t)nb * panel_stride;
        const int8_t * pB1 = pB0 + panel_stride;

        // Single-tile fast path (M <= 8): B streamed 1x, zero C_tile!
        if (n_tiles == 1) {
            __m512i c00=_mm512_setzero_si512(), c01=_mm512_setzero_si512();
            __m512i c10=_mm512_setzero_si512(), c11=_mm512_setzero_si512();
            __m512i c20=_mm512_setzero_si512(), c21=_mm512_setzero_si512();
            __m512i c30=_mm512_setzero_si512(), c31=_mm512_setzero_si512();
            __m512i c40=_mm512_setzero_si512(), c41=_mm512_setzero_si512();
            __m512i c50=_mm512_setzero_si512(), c51=_mm512_setzero_si512();
            __m512i c60=_mm512_setzero_si512(), c61=_mm512_setzero_si512();
            __m512i c70=_mm512_setzero_si512(), c71=_mm512_setzero_si512();
            const int32_t * pA = A_pack;
            for (int k4 = 0; k4 < K4; ++k4, pA += 8) {
                const __m512i b0 = _mm512_load_si512(pB0 + (size_t)k4 * 64);
                const __m512i b1 = _mm512_load_si512(pB1 + (size_t)k4 * 64);
                #define PSTEP8(IDX, X0, X1) do { __m512i va = _mm512_set1_epi32(pA[IDX]); (X0) = _mm512_dpbusd_epi32((X0), va, b0); (X1) = _mm512_dpbusd_epi32((X1), va, b1); } while(0)
                PSTEP8(0, c00, c01); PSTEP8(1, c10, c11); PSTEP8(2, c20, c21); PSTEP8(3, c30, c31);
                PSTEP8(4, c40, c41); PSTEP8(5, c50, c51); PSTEP8(6, c60, c61); PSTEP8(7, c70, c71);
                #undef PSTEP8
            }
            const __m512i cs0 = _mm512_loadu_si512(B.col_sum + nb * 16);
            const __m512i cs1 = _mm512_loadu_si512(B.col_sum + (nb + 1) * 16);
            const __m512 sc0 = _mm512_loadu_ps(B.col_scale + nb * 16);
            const __m512 sc1 = _mm512_loadu_ps(B.col_scale + (nb + 1) * 16);
            __m512i all0[8] = {c00,c10,c20,c30,c40,c50,c60,c70};
            __m512i all1[8] = {c01,c11,c21,c31,c41,c51,c61,c71};
            for (int r = 0; r < M; ++r) {
                __m512i vzp = _mm512_set1_epi32(zpA[r]);
                __m512 vsa = _mm512_set1_ps(sA[r]);
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(all0[r], _mm512_mullo_epi32(vzp, cs0)));
                __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(all1[r], _mm512_mullo_epi32(vzp, cs1)));
                _mm512_storeu_ps(Y + (size_t)r * N + nb * 16,       _mm512_mul_ps(f0, _mm512_mul_ps(vsa, sc0)));
                _mm512_storeu_ps(Y + (size_t)r * N + (nb + 1) * 16, _mm512_mul_ps(f1, _mm512_mul_ps(vsa, sc1)));
            }
            continue;
        }

        // General packed-A L1D-blocked path (MR=8, NR=32, KC=256, ZERO register spills!)
        for (int t0 = 0; t0 < n_tiles; t0 += TC) {
            int tlen = std::min(TC, n_tiles - t0);
            for (int k4_0 = 0; k4_0 < K4; k4_0 += KC4) {
                int k4_end = std::min(K4, k4_0 + KC4);
                bool first_k = (k4_0 == 0);
                for (int dt = 0; dt < tlen; ++dt) {
                    int ti = t0 + dt;
                    int32_t * ct = C_tile + dt * 8 * 32;
                    __m512i c00,c01, c10,c11, c20,c21, c30,c31;
                    __m512i c40,c41, c50,c51, c60,c61, c70,c71;
                    if (first_k) {
                        c00=c01=c10=c11=c20=c21=c30=c31=_mm512_setzero_si512();
                        c40=c41=c50=c51=c60=c61=c70=c71=_mm512_setzero_si512();
                    } else {
                        c00=_mm512_load_si512(ct+0*32); c01=_mm512_load_si512(ct+0*32+16);
                        c10=_mm512_load_si512(ct+1*32); c11=_mm512_load_si512(ct+1*32+16);
                        c20=_mm512_load_si512(ct+2*32); c21=_mm512_load_si512(ct+2*32+16);
                        c30=_mm512_load_si512(ct+3*32); c31=_mm512_load_si512(ct+3*32+16);
                        c40=_mm512_load_si512(ct+4*32); c41=_mm512_load_si512(ct+4*32+16);
                        c50=_mm512_load_si512(ct+5*32); c51=_mm512_load_si512(ct+5*32+16);
                        c60=_mm512_load_si512(ct+6*32); c61=_mm512_load_si512(ct+6*32+16);
                        c70=_mm512_load_si512(ct+7*32); c71=_mm512_load_si512(ct+7*32+16);
                    }
                    const int32_t * pA = A_pack + ((size_t)ti * K4 + k4_0) * 8;
                    for (int k4 = k4_0; k4 < k4_end; k4 += 2, pA += 16) {
                        const __m512i b00 = _mm512_load_si512(pB0 + (size_t)(k4 + 0) * 64);
                        const __m512i b10 = _mm512_load_si512(pB1 + (size_t)(k4 + 0) * 64);
                        #define PSTEP8A(IDX, X0, X1) do { __m512i va = _mm512_set1_epi32(pA[IDX]); (X0) = _mm512_dpbusd_epi32((X0), va, b00); (X1) = _mm512_dpbusd_epi32((X1), va, b10); } while(0)
                        PSTEP8A(0, c00, c01); PSTEP8A(1, c10, c11); PSTEP8A(2, c20, c21); PSTEP8A(3, c30, c31);
                        PSTEP8A(4, c40, c41); PSTEP8A(5, c50, c51); PSTEP8A(6, c60, c61); PSTEP8A(7, c70, c71);
                        #undef PSTEP8A
                        const __m512i b01 = _mm512_load_si512(pB0 + (size_t)(k4 + 1) * 64);
                        const __m512i b11 = _mm512_load_si512(pB1 + (size_t)(k4 + 1) * 64);
                        #define PSTEP8B(IDX, X0, X1) do { __m512i va = _mm512_set1_epi32(pA[8 + (IDX)]); (X0) = _mm512_dpbusd_epi32((X0), va, b01); (X1) = _mm512_dpbusd_epi32((X1), va, b11); } while(0)
                        PSTEP8B(0, c00, c01); PSTEP8B(1, c10, c11); PSTEP8B(2, c20, c21); PSTEP8B(3, c30, c31);
                        PSTEP8B(4, c40, c41); PSTEP8B(5, c50, c51); PSTEP8B(6, c60, c61); PSTEP8B(7, c70, c71);
                        #undef PSTEP8B
                    }
                    _mm512_store_si512(ct+0*32, c00); _mm512_store_si512(ct+0*32+16, c01);
                    _mm512_store_si512(ct+1*32, c10); _mm512_store_si512(ct+1*32+16, c11);
                    _mm512_store_si512(ct+2*32, c20); _mm512_store_si512(ct+2*32+16, c21);
                    _mm512_store_si512(ct+3*32, c30); _mm512_store_si512(ct+3*32+16, c31);
                    _mm512_store_si512(ct+4*32, c40); _mm512_store_si512(ct+4*32+16, c41);
                    _mm512_store_si512(ct+5*32, c50); _mm512_store_si512(ct+5*32+16, c51);
                    _mm512_store_si512(ct+6*32, c60); _mm512_store_si512(ct+6*32+16, c61);
                    _mm512_store_si512(ct+7*32, c70); _mm512_store_si512(ct+7*32+16, c71);
                }
            }
            const __m512i cs0 = _mm512_loadu_si512(B.col_sum + nb * 16);
            const __m512i cs1 = _mm512_loadu_si512(B.col_sum + (nb + 1) * 16);
            const __m512 sc0 = _mm512_loadu_ps(B.col_scale + nb * 16);
            const __m512 sc1 = _mm512_loadu_ps(B.col_scale + (nb + 1) * 16);
            int m0 = t0 * 8;
            int mlen = std::min(tlen * 8, M - m0);
            for (int r = 0; r < mlen; ++r) {
                int mr = m0 + r;
                __m512i a0 = _mm512_load_si512(C_tile + r * 32);
                __m512i a1 = _mm512_load_si512(C_tile + r * 32 + 16);
                __m512i vzp = _mm512_set1_epi32(zpA[mr]);
                __m512 vsa = _mm512_set1_ps(sA[mr]);
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, _mm512_mullo_epi32(vzp, cs0)));
                __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1, _mm512_mullo_epi32(vzp, cs1)));
                _mm512_storeu_ps(Y + (size_t)mr * N + nb * 16,       _mm512_mul_ps(f0, _mm512_mul_ps(vsa, sc0)));
                _mm512_storeu_ps(Y + (size_t)mr * N + (nb + 1) * 16, _mm512_mul_ps(f1, _mm512_mul_ps(vsa, sc1)));
            }
        }
    }
    if (nb < nb_end) {
        const int8_t * pB0 = B.w_pack + (size_t)nb * panel_stride;
        const __m512i cs0 = _mm512_loadu_si512(B.col_sum + nb * 16);
        const __m512 sc0 = _mm512_loadu_ps(B.col_scale + nb * 16);
        for (int ti = 0; ti < n_tiles; ++ti) {
            int m0 = ti * 8;
            int rem = std::min(8, M - m0);
            __m512i acc[8];
            for (int r = 0; r < 8; ++r) acc[r] = _mm512_setzero_si512();
            const int32_t * pA = A_pack + (size_t)ti * K4 * 8;
            for (int k4 = 0; k4 < K4; ++k4, pA += 8) {
                __m512i b0 = _mm512_load_si512(pB0 + (size_t)k4 * 64);
                for (int r = 0; r < rem; ++r) acc[r] = _mm512_dpbusd_epi32(acc[r], _mm512_set1_epi32(pA[r]), b0);
            }
            for (int r = 0; r < rem; ++r) {
                int mr = m0 + r;
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r], _mm512_mullo_epi32(_mm512_set1_epi32(zpA[mr]), cs0)));
                _mm512_storeu_ps(Y + (size_t)mr * N + nb * 16, _mm512_mul_ps(f0, _mm512_mul_ps(_mm512_set1_ps(sA[mr]), sc0)));
            }
        }
    }
}

// Exact zero-saturation L1-friendly AVX2 fallback (MR=4 reuse over B!)
__attribute__((target("avx2,fma")))
static void gemm_u8i8_avx2_range(
    const uint8_t * A, const float * sA, const int32_t * zpA,
    const PackedMat & B, float * Y, int M, int nb_start, int nb_end)
{
    const int K = B.K, N = B.N, K4 = K >> 2;
    const size_t panel_stride = (size_t)K4 * 64;
    const __m256i perm = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);

    for (int nb = nb_start; nb < nb_end; ++nb) {
        const int8_t * pB = B.w_pack + (size_t)nb * panel_stride;
        __m256i cs0 = _mm256_loadu_si256((const __m256i *)(B.col_sum + nb * 16));
        __m256i cs1 = _mm256_loadu_si256((const __m256i *)(B.col_sum + nb * 16 + 8));
        __m256 sc0 = _mm256_loadu_ps(B.col_scale + nb * 16);
        __m256 sc1 = _mm256_loadu_ps(B.col_scale + nb * 16 + 8);
        for (int m0 = 0; m0 < M; m0 += 4) {
            int rem = std::min(4, M - m0);
            __m256i alo[4], ahi[4];
            const uint8_t * ap[4];
            for (int r = 0; r < rem; ++r) {
                alo[r] = _mm256_setzero_si256();
                ahi[r] = _mm256_setzero_si256();
                ap[r] = A + (size_t)(m0 + r) * K;
            }
            for (int k4 = 0; k4 < K4; ++k4) {
                const int8_t * blk = pB + (size_t)k4 * 64;
                __m256i b0 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(blk + 0)));
                __m256i b1 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(blk + 16)));
                __m256i b2 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(blk + 32)));
                __m256i b3 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(blk + 48)));
                for (int r = 0; r < rem; ++r) {
                    int32_t a_pack; memcpy(&a_pack, ap[r] + k4 * 4, 4);
                    __m256i au16 = _mm256_cvtepu8_epi16(_mm_set1_epi32(a_pack));
                    alo[r] = _mm256_add_epi32(alo[r], _mm256_hadd_epi32(_mm256_madd_epi16(au16, b0), _mm256_madd_epi16(au16, b1)));
                    ahi[r] = _mm256_add_epi32(ahi[r], _mm256_hadd_epi32(_mm256_madd_epi16(au16, b2), _mm256_madd_epi16(au16, b3)));
                }
            }
            for (int r = 0; r < rem; ++r) {
                int mr = m0 + r;
                __m256i al = _mm256_permutevar8x32_epi32(alo[r], perm);
                __m256i ah = _mm256_permutevar8x32_epi32(ahi[r], perm);
                __m256i vzp = _mm256_set1_epi32(zpA[mr]);
                __m256 vsa = _mm256_set1_ps(sA[mr]);
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(al, _mm256_mullo_epi32(vzp, cs0)));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ah, _mm256_mullo_epi32(vzp, cs1)));
                _mm256_storeu_ps(Y + (size_t)mr * N + nb * 16,     _mm256_mul_ps(f0, _mm256_mul_ps(vsa, sc0)));
                _mm256_storeu_ps(Y + (size_t)mr * N + nb * 16 + 8, _mm256_mul_ps(f1, _mm256_mul_ps(vsa, sc1)));
            }
        }
    }
}

static void gemm_u8i8_scalar_range(
    const uint8_t * A, const float * sA, const int32_t * zpA,
    const PackedMat & B, float * Y, int M, int nb_start, int nb_end)
{
    const int K = B.K, N = B.N, K4 = K >> 2;
    const size_t panel_stride = (size_t)K4 * 64;
    for (int nb = nb_start; nb < nb_end; ++nb) {
        const int8_t * pB = B.w_pack + (size_t)nb * panel_stride;
        for (int m = 0; m < M; ++m) {
            const uint8_t * am = A + (size_t)m * K;
            int32_t acc[16]{};
            for (int k4 = 0; k4 < K4; ++k4) {
                const int8_t * blk = pB + (size_t)k4 * 64;
                for (int n = 0; n < 16; ++n) {
                    const int8_t * w = blk + n * 4;
                    acc[n] += (int32_t)am[k4*4+0]*w[0] + (int32_t)am[k4*4+1]*w[1] +
                              (int32_t)am[k4*4+2]*w[2] + (int32_t)am[k4*4+3]*w[3];
                }
            }
            for (int n = 0; n < 16; ++n) {
                int col = nb * 16 + n;
                Y[(size_t)m * N + col] = (float)(acc[n] - zpA[m] * B.col_sum[col]) * sA[m] * B.col_scale[col];
            }
        }
    }
}

static void parallel_gemm_fp32_ref(FastPool & pool, const float * X, const PackedMat & B, float * Y, int M) {
    const int K = B.K, N = B.N, K4 = K >> 2;
    const size_t panel_stride = (size_t)K4 * 64;
    int n_blocks = N / 16;
    pool.parallel_for(n_blocks, [&](int nb_s, int nb_e, int) {
        for (int nb = nb_s; nb < nb_e; ++nb) {
            const int8_t * pB = B.w_pack + (size_t)nb * panel_stride;
            for (int m = 0; m < M; ++m) {
                const float * xm = X + (size_t)m * K;
                double acc[16]{};
                for (int k4 = 0; k4 < K4; ++k4) {
                    const int8_t * blk = pB + (size_t)k4 * 64;
                    double x0 = xm[k4*4+0], x1 = xm[k4*4+1], x2 = xm[k4*4+2], x3 = xm[k4*4+3];
                    for (int n = 0; n < 16; ++n) {
                        const int8_t * w = blk + n * 4;
                        acc[n] += x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
                    }
                }
                for (int n = 0; n < 16; ++n) {
                    int col = nb * 16 + n;
                    Y[(size_t)m * N + col] = (float)(acc[n] * (double)B.col_scale[col]);
                }
            }
        }
    });
}

static void parallel_gemm(FastPool & pool, const uint8_t * A, const float * sA, const int32_t * zpA,
                          const PackedMat & B, float * Y, int M, std::vector<int32_t> & a_pack_scratch) {
    int n_blocks = B.N / 16;
    if (g_has_avx512vnni) {
        pack_A_mr8(pool, A, M, B.K, a_pack_scratch);
        int n_pairs = n_blocks / 2;
        if ((n_blocks & 1) == 0 && n_pairs >= 1) {
            pool.parallel_for(n_pairs, [&](int ps, int pe, int) {
                gemm_u8i8_avx512vnni_packed_range(a_pack_scratch.data(), sA, zpA, B, Y, M, ps * 2, pe * 2);
            });
        } else {
            pool.parallel_for(n_blocks, [&](int s, int e, int) {
                gemm_u8i8_avx512vnni_packed_range(a_pack_scratch.data(), sA, zpA, B, Y, M, s, e);
            });
        }
    } else {
        pool.parallel_for(n_blocks, [&](int s, int e, int) {
            if (g_has_avx2) gemm_u8i8_avx2_range(A, sA, zpA, B, Y, M, s, e);
            else            gemm_u8i8_scalar_range(A, sA, zpA, B, Y, M, s, e);
        });
    }
}

// ============================================================================
// 5. Vectorized RMSNorm, RoPE, AVX-512 Attention & Prefix KV Cache
// ============================================================================
static inline void rmsnorm_vec(const float * x, const float * w, float * out, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)D + eps);
    for (int i = 0; i < D; ++i) out[i] = x[i] * inv * w[i];
}

static inline void apply_rope_neox(float * v, const float * cos_row, const float * sin_row, int hd) {
    int half = hd >> 1;
    for (int j = 0; j < half; ++j) {
        float c = cos_row[j], s = sin_row[j];
        float x0 = v[j], x1 = v[j + half];
        v[j]        = x0 * c - x1 * s;
        v[j + half] = x1 * c + x0 * s;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline float dot128_avx512(const float * a, const float * b) {
    __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(a + 0),  _mm512_loadu_ps(b + 0));
    __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
    __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32));
    __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 64),  _mm512_loadu_ps(b + 64),  s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 80),  _mm512_loadu_ps(b + 80),  s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 96),  _mm512_loadu_ps(b + 96),  s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 112), _mm512_loadu_ps(b + 112), s3);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline void fmadd128_avx512(float * out, const float * v, float w) {
    __m512 vw = _mm512_set1_ps(w);
    for (int d = 0; d < 128; d += 16) {
        _mm512_storeu_ps(out + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + d), _mm512_loadu_ps(out + d)));
    }
}

struct PrefixKVSlot {
    std::vector<int32_t> tokens;
    int len = 0;
    uint64_t last_used = 0;
    std::vector<float> k_cache;
    std::vector<float> v_cache;
};

struct EmbedEngine {
    RembModel m;
    std::unique_ptr<FastPool> pool;
    std::vector<PrefixKVSlot> prefixes;
    uint64_t prefix_use_tick = 0;
    bool per_seq_compat = false;
    bool fp32_act_ref = false;
    static constexpr size_t MAX_PREFIX_SLOTS = 32;

    std::vector<float> x, h, qkv, attn_out, o_out, gu, mlp_in, mlp_out;
    std::vector<uint8_t> q_buf;
    std::vector<float> s_buf;
    std::vector<int32_t> zp_buf;
    std::vector<int32_t> a_pack_buf;

    bool init(const char * remb_path, int n_threads) {
        if (!m.load(remb_path)) return false;
        pool = std::make_unique<FastPool>(n_threads);
        return true;
    }

    void ensure_scratch(int M) {
        int D = (int)m.d_model;
        int q_dim = (int)(m.n_heads * m.head_dim);
        int kv_dim = (int)(m.n_kv_heads * m.head_dim);
        int qkv_dim = q_dim + 2 * kv_dim;
        int d_ff = (int)m.d_ff;
        auto grow = [](auto & v, size_t n) { if (v.size() < n) v.resize(n); };
        grow(x,        (size_t)M * D);
        grow(h,        (size_t)M * D);
        grow(qkv,      (size_t)M * qkv_dim);
        grow(attn_out, (size_t)M * q_dim);
        grow(o_out,    (size_t)M * D);
        grow(gu,       (size_t)M * (2 * d_ff));
        grow(mlp_in,   (size_t)M * d_ff);
        grow(mlp_out,  (size_t)M * D);
        grow(q_buf,    (size_t)M * std::max({D, q_dim, d_ff}));
        grow(s_buf,    (size_t)M);
        grow(zp_buf,   (size_t)M);
    }

    bool forward_packed(const std::vector<int32_t> & packed_toks,
                        const std::vector<SeqDesc> & seqs,
                        PrefixKVSlot * save_kv_out,
                        std::vector<float> * out_vecs) {
        const int M = (int)packed_toks.size();
        const int D = (int)m.d_model;
        const int nH = (int)m.n_heads;
        const int nKV = (int)m.n_kv_heads;
        const int hd = (int)m.head_dim;
        const int q_dim = nH * hd;
        const int kv_dim = nKV * hd;
        const int qkv_dim = q_dim + 2 * kv_dim;
        const int d_ff = (int)m.d_ff;
        const int gqa = nH / nKV;
        const float attn_scale = 1.0f / std::sqrt((float)hd);
        const bool fast_512 = g_has_avx512vnni && !per_seq_compat && !fp32_act_ref;

        for (const auto & sd : seqs) {
            if (sd.seq_len <= 0 || sd.past_len + sd.seq_len > (int)m.max_pos) return false;
            for (int t = 0; t < sd.seq_len; ++t) {
                int32_t tid = packed_toks[sd.tok_off + t];
                if (tid < 0 || (uint32_t)tid >= m.vocab_size) return false;
            }
        }

        ensure_scratch(M);

        std::vector<int> pos_of(M);
        for (const auto & sd : seqs) {
            for (int t = 0; t < sd.seq_len; ++t) pos_of[sd.tok_off + t] = sd.past_len + t;
        }

        const float es = m.embed_scale;
        const float ezp = (float)m.embed_zp;
        pool->parallel_for(M, [&](int ts, int te, int) {
            for (int t = ts; t < te; ++t) {
                const uint8_t * src = m.embed_u8 + (size_t)packed_toks[t] * D;
                float * dst = x.data() + (size_t)t * D;
                for (int d = 0; d < D; ++d) dst[d] = ((float)src[d] - ezp) * es;
            }
        });

        if (save_kv_out) {
            save_kv_out->len = M;
            save_kv_out->k_cache.resize((size_t)m.n_layers * M * kv_dim);
            save_kv_out->v_cache.resize((size_t)m.n_layers * M * kv_dim);
        }

        for (uint32_t il = 0; il < m.n_layers; ++il) {
            const auto & lw = m.layers[il];

            // 2a. Input RMSNorm (+ prev layer mlp_out residual add fused for il > 0!) + Quant + Fused QKV
            if (fast_512) {
                const float * prev_mlp = (il > 0) ? mlp_out.data() : nullptr;
                pool->parallel_for(M, [&](int ts, int te, int) {
                    fused_add_rmsnorm_quant_avx512(
                        x.data(), prev_mlp, lw.in_ln, h.data(),
                        q_buf.data(), s_buf.data(), zp_buf.data(), ts, te, D, m.rms_eps);
                });
                parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.qkv, qkv.data(), M, a_pack_buf);
            } else {
                if (il > 0) {
                    for (int t = 0; t < M; ++t) {
                        float * xt = x.data() + (size_t)t * D;
                        const float * mt = mlp_out.data() + (size_t)t * D;
                        for (int d = 0; d < D; ++d) xt[d] += mt[d];
                    }
                }
                for (int t = 0; t < M; ++t) rmsnorm_vec(x.data() + (size_t)t * D, lw.in_ln, h.data() + (size_t)t * D, D, m.rms_eps);
                if (fp32_act_ref) parallel_gemm_fp32_ref(*pool, h.data(), lw.qkv, qkv.data(), M);
                else {
                    quantize_rows_u8_generic(*pool, h.data(), M, D, q_buf.data(), s_buf.data(), zp_buf.data(), per_seq_compat, &seqs);
                    parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.qkv, qkv.data(), M, a_pack_buf);
                }
            }

            // 2c. Per-head QK-Norm + NeoX RoPE
            pool->parallel_for(M, [&](int ts, int te, int) {
                for (int t = ts; t < te; ++t) {
                    float * row = qkv.data() + (size_t)t * qkv_dim;
                    const float * cos_r = m.cos_cache + (size_t)pos_of[t] * (hd >> 1);
                    const float * sin_r = m.sin_cache + (size_t)pos_of[t] * (hd >> 1);
                    for (int hh = 0; hh < nH; ++hh) {
                        float * qh = row + hh * hd;
                        rmsnorm_vec(qh, lw.q_ln, qh, hd, m.rms_eps);
                        apply_rope_neox(qh, cos_r, sin_r, hd);
                    }
                    float * k_base = row + q_dim;
                    for (int kh = 0; kh < nKV; ++kh) {
                        float * khp = k_base + kh * hd;
                        rmsnorm_vec(khp, lw.k_ln, khp, hd, m.rms_eps);
                        apply_rope_neox(khp, cos_r, sin_r, hd);
                    }
                }
            });

            if (save_kv_out) {
                float * dst_k = save_kv_out->k_cache.data() + (size_t)il * M * kv_dim;
                float * dst_v = save_kv_out->v_cache.data() + (size_t)il * M * kv_dim;
                for (int t = 0; t < M; ++t) {
                    const float * row = qkv.data() + (size_t)t * qkv_dim;
                    memcpy(dst_k + (size_t)t * kv_dim, row + q_dim,          (size_t)kv_dim * 4);
                    memcpy(dst_v + (size_t)t * kv_dim, row + q_dim + kv_dim, (size_t)kv_dim * 4);
                }
            }

            // 2d. Vectorized Causal GQA Attention
            int n_seq = (int)seqs.size();
            int total_work = n_seq * nH;
            pool->parallel_for(total_work, [&](int ws, int we, int) {
                float scores_stack[4096];
                for (int wi = ws; wi < we; ++wi) {
                    int bi = wi / nH;
                    int hh = wi % nH;
                    int kh = hh / gqa;
                    const auto & sd = seqs[bi];
                    const float * pref_k = nullptr;
                    const float * pref_v = nullptr;
                    if (sd.prefix_slot >= 0) {
                        const auto & sl = prefixes[sd.prefix_slot];
                        pref_k = sl.k_cache.data() + (size_t)il * sl.len * kv_dim;
                        pref_v = sl.v_cache.data() + (size_t)il * sl.len * kv_dim;
                    }
                    for (int t = 0; t < sd.seq_len; ++t) {
                        const float * qv = qkv.data() + (size_t)(sd.tok_off + t) * qkv_dim + hh * hd;
                        int att_len = sd.past_len + t + 1;
                        float mx = -1e30f;

                        if (g_has_avx512vnni && hd == 128) {
                            for (int p = 0; p < sd.past_len; ++p) {
                                float dot = dot128_avx512(qv, pref_k + (size_t)p * kv_dim + kh * 128) * attn_scale;
                                scores_stack[p] = dot;
                                if (dot > mx) mx = dot;
                            }
                            for (int j = 0; j <= t; ++j) {
                                float dot = dot128_avx512(qv, qkv.data() + (size_t)(sd.tok_off + j) * qkv_dim + q_dim + kh * 128) * attn_scale;
                                scores_stack[sd.past_len + j] = dot;
                                if (dot > mx) mx = dot;
                            }
                        } else {
                            for (int p = 0; p < sd.past_len; ++p) {
                                const float * kv = pref_k + (size_t)p * kv_dim + kh * hd;
                                float dot = 0.0f;
                                for (int d = 0; d < hd; ++d) dot += qv[d] * kv[d];
                                dot *= attn_scale; scores_stack[p] = dot; if (dot > mx) mx = dot;
                            }
                            for (int j = 0; j <= t; ++j) {
                                const float * kv = qkv.data() + (size_t)(sd.tok_off + j) * qkv_dim + q_dim + kh * hd;
                                float dot = 0.0f;
                                for (int d = 0; d < hd; ++d) dot += qv[d] * kv[d];
                                dot *= attn_scale; scores_stack[sd.past_len + j] = dot; if (dot > mx) mx = dot;
                            }
                        }

                        float sum = 0.0f;
                        for (int p = 0; p < att_len; ++p) {
                            float e = std::exp(scores_stack[p] - mx);
                            scores_stack[p] = e;
                            sum += e;
                        }
                        float inv_sum = 1.0f / sum;
                        float * out_h = attn_out.data() + (size_t)(sd.tok_off + t) * q_dim + hh * hd;
                        memset(out_h, 0, (size_t)hd * 4);
                        if (g_has_avx512vnni && hd == 128) {
                            for (int p = 0; p < sd.past_len; ++p) {
                                fmadd128_avx512(out_h, pref_v + (size_t)p * kv_dim + kh * 128, scores_stack[p] * inv_sum);
                            }
                            for (int j = 0; j <= t; ++j) {
                                fmadd128_avx512(out_h, qkv.data() + (size_t)(sd.tok_off + j) * qkv_dim + q_dim + kv_dim + kh * 128, scores_stack[sd.past_len + j] * inv_sum);
                            }
                        } else {
                            for (int p = 0; p < sd.past_len; ++p) {
                                float w = scores_stack[p] * inv_sum;
                                const float * vv = pref_v + (size_t)p * kv_dim + kh * hd;
                                for (int d = 0; d < hd; ++d) out_h[d] += w * vv[d];
                            }
                            for (int j = 0; j <= t; ++j) {
                                float w = scores_stack[sd.past_len + j] * inv_sum;
                                const float * vv = qkv.data() + (size_t)(sd.tok_off + j) * qkv_dim + q_dim + kv_dim + kh * hd;
                                for (int d = 0; d < hd; ++d) out_h[d] += w * vv[d];
                            }
                        }
                    }
                }
            });

            // 2e. O projection
            if (fp32_act_ref) {
                parallel_gemm_fp32_ref(*pool, attn_out.data(), lw.o, o_out.data(), M);
            } else {
                quantize_rows_u8_generic(*pool, attn_out.data(), M, q_dim, q_buf.data(), s_buf.data(), zp_buf.data(), per_seq_compat, &seqs);
                parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.o, o_out.data(), M, a_pack_buf);
            }

            // 2f + 2g. Fused Residual Add + Post-Attn RMSNorm + Quant + GateUp GEMM
            if (fast_512) {
                pool->parallel_for(M, [&](int ts, int te, int) {
                    fused_add_rmsnorm_quant_avx512(
                        x.data(), o_out.data(), lw.post_ln, h.data(),
                        q_buf.data(), s_buf.data(), zp_buf.data(), ts, te, D, m.rms_eps);
                });
                parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.gate_up, gu.data(), M, a_pack_buf);
            } else {
                for (int t = 0; t < M; ++t) {
                    float * xt = x.data() + (size_t)t * D;
                    const float * ot = o_out.data() + (size_t)t * D;
                    for (int d = 0; d < D; ++d) xt[d] += ot[d];
                    rmsnorm_vec(xt, lw.post_ln, h.data() + (size_t)t * D, D, m.rms_eps);
                }
                if (fp32_act_ref) parallel_gemm_fp32_ref(*pool, h.data(), lw.gate_up, gu.data(), M);
                else {
                    quantize_rows_u8_generic(*pool, h.data(), M, D, q_buf.data(), s_buf.data(), zp_buf.data(), per_seq_compat, &seqs);
                    parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.gate_up, gu.data(), M, a_pack_buf);
                }
            }

            // 2h + 2i. Fused SwiGLU + Quant + Down GEMM
            if (fast_512) {
                pool->parallel_for(M, [&](int ts, int te, int) {
                    fused_swiglu_quant_avx512(
                        gu.data(), mlp_in.data(), q_buf.data(), s_buf.data(), zp_buf.data(), ts, te, d_ff);
                });
                parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.down, mlp_out.data(), M, a_pack_buf);
            } else {
                pool->parallel_for(M, [&](int ts, int te, int) {
                    for (int t = ts; t < te; ++t) {
                        const float * gt = gu.data() + (size_t)t * (2 * d_ff);
                        const float * ut = gt + d_ff;
                        float * dst = mlp_in.data() + (size_t)t * d_ff;
                        for (int d = 0; d < d_ff; ++d) {
                            float g = gt[d];
                            dst[d] = (g / (1.0f + std::exp(-g))) * ut[d];
                        }
                    }
                });
                if (fp32_act_ref) parallel_gemm_fp32_ref(*pool, mlp_in.data(), lw.down, mlp_out.data(), M);
                else {
                    quantize_rows_u8_generic(*pool, mlp_in.data(), M, d_ff, q_buf.data(), s_buf.data(), zp_buf.data(), per_seq_compat, &seqs);
                    parallel_gemm(*pool, q_buf.data(), s_buf.data(), zp_buf.data(), lw.down, mlp_out.data(), M, a_pack_buf);
                }
            }
        }

        // 3. Final Residual Add + RMSNorm + Last-Valid-Token L2 Normalization (ONLY on last token of each seq!)
        if (out_vecs) {
            out_vecs->resize((size_t)seqs.size() * D);
            for (size_t bi = 0; bi < seqs.size(); ++bi) {
                int last_t = seqs[bi].tok_off + seqs[bi].seq_len - 1;
                float * xt = x.data() + (size_t)last_t * D;
                const float * mt = mlp_out.data() + (size_t)last_t * D;
                for (int d = 0; d < D; ++d) xt[d] += mt[d];
                float * dst = out_vecs->data() + bi * D;
                rmsnorm_vec(xt, m.final_norm, dst, D, m.rms_eps);
                double n2 = 0.0;
                for (int d = 0; d < D; ++d) n2 += (double)dst[d] * (double)dst[d];
                float inv = (n2 > 0.0) ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
                for (int d = 0; d < D; ++d) dst[d] *= inv;
            }
        }
        return true;
    }

    int register_prefix(const std::vector<int32_t> & toks) {
        if (toks.empty() || toks.size() >= m.max_pos) return -1;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            if (prefixes[i].tokens == toks) {
                prefixes[i].last_used = ++prefix_use_tick;
                return (int)i;
            }
        }
        PrefixKVSlot slot;
        slot.tokens = toks;
        slot.last_used = ++prefix_use_tick;
        SeqDesc sd{0, (int)toks.size(), -1, 0};
        if (!forward_packed(toks, {sd}, &slot, nullptr)) return -1;
        if (prefixes.size() < MAX_PREFIX_SLOTS) {
            prefixes.push_back(std::move(slot));
            return (int)prefixes.size() - 1;
        }
        // In-place LRU eviction: replace least-recently-used slot and return its real stable slot index.
        size_t victim = 0;
        for (size_t i = 1; i < prefixes.size(); ++i) {
            if (prefixes[i].last_used < prefixes[victim].last_used) {
                victim = i;
            }
        }
        prefixes[victim] = std::move(slot);
        return (int)victim;
    }

    bool embed_batch_auto(const std::vector<std::vector<int32_t>> & batch_toks,
                          std::vector<float> & out_vecs) {
        if (batch_toks.empty()) { out_vecs.clear(); return true; }
        std::vector<int32_t> packed;
        std::vector<SeqDesc> seqs;
        seqs.reserve(batch_toks.size());
        for (const auto & full : batch_toks) {
            if (full.empty()) return false;
            int best_slot = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < prefixes.size(); ++i) {
                const auto & pt = prefixes[i].tokens;
                if (pt.size() < full.size() && pt.size() > best_len &&
                    memcmp(pt.data(), full.data(), pt.size() * sizeof(int32_t)) == 0) {
                    best_slot = (int)i;
                    best_len = pt.size();
                }
            }
            if (best_slot >= 0) {
                prefixes[(size_t)best_slot].last_used = ++prefix_use_tick;
            }
            SeqDesc sd;
            sd.tok_off = (int)packed.size();
            sd.seq_len = (int)(full.size() - best_len);
            sd.prefix_slot = best_slot;
            sd.past_len = (int)best_len;
            packed.insert(packed.end(), full.begin() + (ptrdiff_t)best_len, full.end());
            seqs.push_back(sd);
        }
        return forward_packed(packed, seqs, nullptr, &out_vecs);
    }
};

// ============================================================================
// 6. Framed Binary-RPC Resident Daemon (stdio)
// ============================================================================
enum RpcOp : uint32_t {
    OP_INFO             = 1,
    OP_REGISTER_PREFIX  = 2,
    OP_EMBED_BATCH_AUTO = 4,
    OP_CLEAR_PREFIXES   = 5,
    OP_QUIT             = 99,
};

static bool read_exact(FILE * f, void * dst, size_t n) {
    return n == 0 || fread(dst, 1, n, f) == n;
}
static bool write_frame(FILE * f, uint32_t op, const void * payload, uint32_t len) {
    uint32_t hdr[2] = {op, len};
    if (fwrite(hdr, 1, 8, f) != 8) return false;
    if (len > 0 && fwrite(payload, 1, len, f) != len) return false;
    return fflush(f) == 0;
}

static int run_daemon(EmbedEngine & eng, FILE * rpc_in, FILE * rpc_out) {
    static constexpr uint32_t MAX_FRAME = 64u * 1024u * 1024u;
    std::vector<uint8_t> req;
    for (;;) {
        uint32_t hdr[2];
        if (!read_exact(rpc_in, hdr, 8)) break;
        uint32_t op = hdr[0], len = hdr[1];
        if (len > MAX_FRAME) break;
        req.resize(len);
        if (len > 0 && !read_exact(rpc_in, req.data(), len)) break;

        if (op == OP_INFO) {
            uint8_t resp[96]{};
            uint32_t isa = (g_has_avx2 ? 1u : 0u) | (g_has_avx512vnni ? 2u : 0u);
            uint32_t meta[8] = {
                eng.m.d_model, eng.m.n_layers, eng.m.max_pos, eng.m.eos_token_id,
                isa, (uint32_t)eng.pool->n_threads, (uint32_t)eng.prefixes.size(), 1u
            };
            memcpy(resp, meta, 32);
            memcpy(resp + 32, eng.m.source_sha256, 64);
            if (!write_frame(rpc_out, OP_INFO, resp, 96)) break;
        } else if (op == OP_REGISTER_PREFIX) {
            if (len < 4) { int32_t err = -1; write_frame(rpc_out, OP_REGISTER_PREFIX, &err, 4); continue; }
            uint32_t nt = 0; memcpy(&nt, req.data(), 4);
            if (4 + (size_t)nt * 4 != len) { int32_t err = -1; write_frame(rpc_out, OP_REGISTER_PREFIX, &err, 4); continue; }
            std::vector<int32_t> toks(nt);
            if (nt > 0) memcpy(toks.data(), req.data() + 4, (size_t)nt * 4);
            int32_t slot = eng.register_prefix(toks);
            if (!write_frame(rpc_out, OP_REGISTER_PREFIX, &slot, 4)) break;
        } else if (op == OP_EMBED_BATCH_AUTO) {
            if (len < 4) { write_frame(rpc_out, OP_EMBED_BATCH_AUTO, nullptr, 0); continue; }
            uint32_t B = 0; memcpy(&B, req.data(), 4);
            size_t off = 4;
            bool ok = (B > 0 && B <= 1024);
            std::vector<std::vector<int32_t>> batch;
            if (ok) {
                batch.reserve(B);
                for (uint32_t i = 0; i < B; ++i) {
                    if (off + 4 > len) { ok = false; break; }
                    uint32_t nt = 0; memcpy(&nt, req.data() + off, 4); off += 4;
                    if (nt == 0 || off + (size_t)nt * 4 > len) { ok = false; break; }
                    std::vector<int32_t> toks(nt);
                    memcpy(toks.data(), req.data() + off, (size_t)nt * 4);
                    off += (size_t)nt * 4;
                    batch.push_back(std::move(toks));
                }
            }
            std::vector<float> out_vecs;
            if (ok) ok = eng.embed_batch_auto(batch, out_vecs);
            if (!ok) {
                if (!write_frame(rpc_out, OP_EMBED_BATCH_AUTO, nullptr, 0)) break;
            } else {
                if (!write_frame(rpc_out, OP_EMBED_BATCH_AUTO, out_vecs.data(), (uint32_t)(out_vecs.size() * 4))) break;
            }
        } else if (op == OP_CLEAR_PREFIXES) {
            eng.prefixes.clear();
            int32_t ok = 0;
            if (!write_frame(rpc_out, OP_CLEAR_PREFIXES, &ok, 4)) break;
        } else if (op == OP_QUIT) {
            int32_t ok = 0;
            (void)write_frame(rpc_out, OP_QUIT, &ok, 4);
            break;
        } else {
            break;
        }
    }
    return 0;
}

static std::vector<int32_t> parse_csv_ints(const std::string & s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(std::atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return out;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    detect_cpu_isa();

    std::string model_path, tokens_csv, prefix_csv, dump_vec_path;
    int threads = 8;
    int bench_iters = 0;
    int bench_batch = 1;
    bool daemon_mode = false;
    bool force_avx2 = false;
    bool per_seq_compat = false;
    bool fp32_act_ref = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--prefix-tokens" && i + 1 < argc) prefix_csv = argv[++i];
        else if (a == "--dump-vec" && i + 1 < argc) dump_vec_path = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench_iters = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) bench_batch = std::atoi(argv[++i]);
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--force-avx2") force_avx2 = true;
        else if (a == "--per-seq-compat") per_seq_compat = true;
        else if (a == "--fp32-act-ref") fp32_act_ref = true;
    }
    if (force_avx2) g_has_avx512vnni = false;

    FILE * rpc_in = stdin;
    FILE * rpc_out = nullptr;
    if (daemon_mode) {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
        int saved = _dup(1);
        _setmode(saved, _O_BINARY);
        _dup2(2, 1);
        rpc_out = _fdopen(saved, "wb");
#else
        int saved = dup(1);
        dup2(2, 1);
        rpc_out = fdopen(saved, "wb");
#endif
    }

    if (model_path.empty()) {
        fprintf(stderr, "Usage: rdna_embed_cpu.exe --model <model.remb> [--threads 8] [--daemon] [--tokens \"...\"] [--prefix-tokens \"...\"] [--bench N --batch B]\n");
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    EmbedEngine eng;
    if (!eng.init(model_path.c_str(), threads)) return 1;
    eng.per_seq_compat = per_seq_compat;
    eng.fp32_act_ref = fp32_act_ref;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[RDNA-EMBED-CPU] Loaded %s (%uL d=%u threads=%d isa=%s) in %.2f ms\n",
            model_path.c_str(), eng.m.n_layers, eng.m.d_model, eng.pool->n_threads,
            g_has_avx512vnni ? "AVX-512-VNNI" : (g_has_avx2 ? "AVX2" : "SCALAR"), load_ms);

    if (daemon_mode) return run_daemon(eng, rpc_in, rpc_out);

    std::vector<int32_t> toks = tokens_csv.empty() ? std::vector<int32_t>{9707, 151643} : parse_csv_ints(tokens_csv);
    if (!prefix_csv.empty()) {
        auto ptoks = parse_csv_ints(prefix_csv);
        eng.register_prefix(ptoks);
    }
    std::vector<std::vector<int32_t>> batch((size_t)std::max(1, bench_batch), toks);
    std::vector<float> vecs;
    auto t1 = std::chrono::high_resolution_clock::now();
    if (!eng.embed_batch_auto(batch, vecs)) return 1;
    double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count();
    printf("FIRST_MS=%.2f  D=%u  B=%d  vec[:5]=%.6f,%.6f,%.6f,%.6f,%.6f\n",
           warm_ms, eng.m.d_model, bench_batch, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4]);

    if (!dump_vec_path.empty()) {
        FILE * f = fopen(dump_vec_path.c_str(), "wb");
        if (!f) return 1;
        fwrite(vecs.data(), sizeof(float), eng.m.d_model, f);
        fclose(f);
    }
    if (bench_iters > 0) {
        std::vector<double> dts;
        for (int it = 0; it < bench_iters; ++it) {
            auto s0 = std::chrono::high_resolution_clock::now();
            eng.embed_batch_auto(batch, vecs);
            dts.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - s0).count());
        }
        std::sort(dts.begin(), dts.end());
        double med = dts[dts.size() / 2];
        printf("BENCH(B=%d, ntok=%zu, prefix=%s, iters=%d): min=%.2fms  med=%.2fms  per_item=%.2fms\n",
               bench_batch, toks.size(), prefix_csv.empty() ? "OFF" : "ON", bench_iters, dts.front(), med, med / bench_batch);
    }
    return 0;
}
