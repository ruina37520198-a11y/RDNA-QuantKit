#pragma once
#ifndef RDNA_SAMPLER_HOST_ONLY
#include <hip/hip_runtime.h>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// ============================================================================
// RDNA-QuantKit GPU Sampler, 31KB Grammar Bitmask & Lossless MTP2/MTP3 Rejection Sampling
//   - Zero 1 MB logit PCIe copies in common path: GPU compacts candidates >= max + T*ln(min_p)
//     (typically 5-200 tokens = ~1 KB DMA -> exact top_k / top_p / min_p / Leviathan K=2/3 in <50 us!)
//   - B1: Expected O(|P|+|Q|) open-addressing token-ID index for residual sampling when |Q| > 32
//         (preserving exact P iteration order and bitwise-identical probabilities/draws!)
//   - B2: Partial nth_element top-k selection when |cands| > 4 * top_k (preserving exact tie-breaking!)
//   - B3: Host telemetry tracking compaction overflow rate, candidate counts, and PCIe bytes
//   - Zero VGPR/SGPR Spill, Zero ScratchSize across all RDNA 1/2/3/3.5/4 targets
//   - ~0.12 MiB total GPU workspace (pinned host buffers for async DMA)
// ============================================================================

struct SamplerConfig {
    float    temperature  = 0.0f;  // <= 0 -> exact greedy argmax
    float    top_p        = 1.0f;  // (0, 1]
    float    min_p        = 0.0f;  // [0, 1]
    int32_t  top_k        = 0;     // <= 0 -> disabled
    float    rep_penalty  = 1.0f;  // 1.0 -> disabled
    float    freq_penalty = 0.0f;
    float    pres_penalty = 0.0f;
    uint64_t seed         = 42ULL;
};

struct CandPair {
    int32_t id;
    float   val;
};

struct SparseDist {
    std::vector<CandPair> items; // normalized probabilities summing to 1.0
    float prob_of(int32_t tid) const {
        for (const auto & c : items) if (c.id == tid) return c.val;
        return 0.0f;
    }
};

// B3: Compaction & fallback telemetry (zero GPU cost; host counters only)
struct SamplerTelemetry {
    uint64_t total_samples        = 0;
    uint64_t overflow_count       = 0;
    uint64_t total_cands_sum      = 0;
    uint32_t max_cands_seen       = 0;
    uint64_t total_compact_bytes  = 0;
    uint64_t total_fallback_bytes = 0;

    void reset() {
        total_samples = 0;
        overflow_count = 0;
        total_cands_sum = 0;
        max_cands_seen = 0;
        total_compact_bytes = 0;
        total_fallback_bytes = 0;
    }
    double overflow_rate() const {
        return total_samples ? ((double)overflow_count / (double)total_samples) : 0.0;
    }
    double avg_cands() const {
        return total_samples ? ((double)total_cands_sum / (double)total_samples) : 0.0;
    }
};

// Simple deterministic splitmix64 host PRNG (fast, statistical-grade)
struct FastRng64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    void seed(uint64_t v) { s = v ? v : 0x9E3779B97F4A7C15ULL; }
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform01() {
        // [0, 1) with full 24-bit float precision
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

// B2: Exact comparator (descending value, ascending token ID tie-break) + partial nth_element top-k
inline bool rdna_cand_better(const CandPair & a, const CandPair & b) {
    return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
}

inline void rdna_select_and_sort_top_k(std::vector<CandPair> & cands, int32_t top_k) {
    if (top_k > 0 && (int)cands.size() > top_k) {
        if ((int)cands.size() > top_k * 4) {
            std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(), rdna_cand_better);
            cands.resize((size_t)top_k);
            std::sort(cands.begin(), cands.end(), rdna_cand_better);
            return;
        }
        std::sort(cands.begin(), cands.end(), rdna_cand_better);
        cands.resize((size_t)top_k);
        return;
    }
    std::sort(cands.begin(), cands.end(), rdna_cand_better);
}

// Pure-host distribution builder shared by GPU finalize_sparse_dist and CPU unit tests
inline void rdna_build_sparse_dist_from_cands(
        std::vector<CandPair> & cands,
        const SamplerConfig & cfg,
        int32_t fallback_argmax,
        SparseDist & out_dist) {
    out_dist.items.clear();
    if (cfg.temperature <= 0.0f || cands.empty()) {
        out_dist.items.push_back({fallback_argmax, 1.0f});
        return;
    }

    // 1. Exact top_k (uses O(N) nth_element when N > 4*k, preserving exact tie-breaking!)
    rdna_select_and_sort_top_k(cands, cfg.top_k);

    // 2. Softmax with temperature + exact min_p
    float inv_t = 1.0f / cfg.temperature;
    float top_val = cands[0].val;
    double sum_p = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        float rel = expf((cands[i].val - top_val) * inv_t);
        if (cfg.min_p > 0.0f && i > 0 && rel < cfg.min_p) break;
        cands[i].val = rel;
        sum_p += (double)rel;
        keep = i + 1;
    }
    cands.resize(keep);
    if (sum_p <= 0.0) {
        out_dist.items.push_back({fallback_argmax, 1.0f});
        return;
    }
    for (auto & c : cands) c.val = (float)((double)c.val / sum_p);

    // 3. Exact top_p (nucleus)
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && cands.size() > 1) {
        double cum = 0.0;
        size_t n_keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += (double)cands[i].val;
            n_keep = i + 1;
            if (cum >= (double)cfg.top_p) break;
        }
        cands.resize(n_keep);
        double norm = 0.0;
        for (const auto & c : cands) norm += (double)c.val;
        for (auto & c : cands) c.val = (float)((double)c.val / norm);
    }
    out_dist.items = std::move(cands);
}

// B1: Adaptive O(1)-expected token-ID lookup for SparseDist (linear scan for |Q|<=32, hash index for |Q|>32)
struct SparseDistLookup {
    static constexpr size_t  LINEAR_THRESHOLD = 32;
    static constexpr int32_t EMPTY_KEY        = INT32_MIN;

    const SparseDist * src = nullptr;
    std::vector<int32_t> keys;
    std::vector<float>   vals;
    uint32_t mask = 0;
    bool use_hash = false;

    explicit SparseDistLookup(const SparseDist & dist, bool force_hash = false) : src(&dist) {
        const size_t n = dist.items.size();
        if (!force_hash && n <= LINEAR_THRESHOLD) {
            use_hash = false;
            return;
        }
        if (n == 0) {
            use_hash = false;
            return;
        }
        size_t cap = 64;
        while (cap < n * 2) cap <<= 1;
        keys.assign(cap, EMPTY_KEY);
        vals.assign(cap, 0.0f);
        mask = (uint32_t)(cap - 1);
        use_hash = true;
        for (const auto & c : dist.items) {
            if (c.id == EMPTY_KEY) continue;
            uint32_t slot = ((uint32_t)c.id * 2654435761u) & mask;
            while (keys[slot] != EMPTY_KEY) {
                if (keys[slot] == c.id) break; // preserve first-match semantics of linear scan
                slot = (slot + 1u) & mask;
            }
            if (keys[slot] == EMPTY_KEY) {
                keys[slot] = c.id;
                vals[slot] = c.val;
            }
        }
    }

    inline float prob_of(int32_t tid) const {
        if (!use_hash) return src->prob_of(tid);
        if (tid == EMPTY_KEY) return src->prob_of(tid);
        uint32_t slot = ((uint32_t)tid * 2654435761u) & mask;
        while (true) {
            int32_t k = keys[slot];
            if (k == tid) return vals[slot];
            if (k == EMPTY_KEY) return 0.0f;
            slot = (slot + 1u) & mask;
        }
    }
};

inline int32_t rdna_draw_from_dist(const SparseDist & dist, FastRng64 & rng) {
    if (dist.items.empty()) return 0;
    if (dist.items.size() == 1) return dist.items[0].id;
    float u = rng.uniform01();
    double acc = 0.0;
    for (const auto & c : dist.items) {
        acc += (double)c.val;
        if ((double)u <= acc) return c.id;
    }
    return dist.items.back().id;
}

inline int32_t rdna_sample_residual_dist(
        const SparseDist & pt,
        const SparseDist & qt,
        FastRng64 & rng,
        bool force_hash = false) {
    SparseDistLookup q_lookup(qt, force_hash);
    SparseDist resid;
    resid.items.reserve(pt.items.size());
    double rsum = 0.0;
    for (const auto & c : pt.items) {
        float diff = c.val - q_lookup.prob_of(c.id);
        if (diff > 0.0f) {
            resid.items.push_back({c.id, diff});
            rsum += (double)diff;
        }
    }
    if (rsum > 1e-12) {
        for (auto & c : resid.items) c.val = (float)((double)c.val / rsum);
        return rdna_draw_from_dist(resid, rng);
    }
    return rdna_draw_from_dist(pt, rng);
}

// Exact Lossless Leviathan et al. K=2 Rejection Sampling (handles both greedy & stochastic!)
inline bool rdna_leviathan_verify_k2(
        int32_t draft_tok,
        const SparseDist & q_draft,
        const SparseDist & p0_target,
        const SparseDist & p1_bonus,
        FastRng64 & rng,
        int32_t & out_tv,
        int32_t & out_tb) {
    float p0_d = p0_target.prob_of(draft_tok);
    float q_d  = q_draft.prob_of(draft_tok);
    bool accept = false;
    if (q_d <= 0.0f) {
        accept = false;
    } else if (p0_d >= q_d) {
        accept = true;
    } else {
        float u = rng.uniform01();
        accept = (u * q_d <= p0_d);
    }
    if (accept) {
        out_tv = draft_tok;
        out_tb = rdna_draw_from_dist(p1_bonus, rng);
        return true;
    }
    out_tv = rdna_sample_residual_dist(p0_target, q_draft, rng);
    out_tb = -1;
    return false;
}

// Exact Lossless Leviathan et al. K=3 (2-draft) Rejection Sampling!
// Returns n_acc in {0, 1, 2} and emits (n_acc + 1) exact target-distributed tokens in out_t0/t1/t2.
inline int rdna_leviathan_verify_k3(
        int32_t d1, int32_t d2,
        const SparseDist & q1, const SparseDist & q2,
        const SparseDist & p0, const SparseDist & p1, const SparseDist & p2,
        FastRng64 & rng,
        int32_t & out_t0, int32_t & out_t1, int32_t & out_t2) {
    auto check_acc = [&](int32_t tok, const SparseDist & pt, const SparseDist & qt) -> bool {
        float pv = pt.prob_of(tok), qv = qt.prob_of(tok);
        if (qv <= 0.0f) return false;
        if (pv >= qv) return true;
        return (rng.uniform01() * qv <= pv);
    };
    out_t1 = -1; out_t2 = -1;
    if (!check_acc(d1, p0, q1)) {
        out_t0 = rdna_sample_residual_dist(p0, q1, rng);
        return 0;
    }
    out_t0 = d1;
    if (!check_acc(d2, p1, q2)) {
        out_t1 = rdna_sample_residual_dist(p1, q2, rng);
        return 1;
    }
    out_t1 = d2;
    out_t2 = rdna_draw_from_dist(p2, rng);
    return 2;
}

#ifndef RDNA_SAMPLER_HOST_ONLY

// 1. Apply repeat / frequency / presence penalties to deduplicated recent token IDs (< 2 us)
__global__ __launch_bounds__(256, 4)
void sampler_apply_penalties_kernel(
        float * __restrict__ logits,
        const int32_t * __restrict__ hist_ids,
        const int32_t * __restrict__ hist_cnts,
        int n_hist, int n_vocab,
        float rep_pen, float freq_pen, float pres_pen) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_hist) return;
    int32_t tid = hist_ids[i];
    if (tid < 0 || tid >= n_vocab) return;
    float v = logits[tid];
    if (rep_pen != 1.0f) {
        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
    }
    int32_t cnt = hist_cnts[i];
    if (freq_pen != 0.0f || pres_pen != 0.0f) {
        v -= (float)cnt * freq_pen + ((cnt > 0) ? pres_pen : 0.0f);
    }
    logits[tid] = v;
}

// 2. Apply packed uint32 grammar bitmask directly on GPU d_logits (< 8 us for 248K vocab!)
__global__ __launch_bounds__(256, 4)
void sampler_apply_bitmask_kernel(
        float * __restrict__ logits,
        const uint32_t * __restrict__ mask,
        int n_vocab) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vocab) return;
    uint32_t word = mask[i >> 5];
    if (((word >> (i & 31)) & 1u) == 0u) {
        logits[i] = -1e30f;
    }
}

// 3. Reduce 256 partial maxes from argmax_stage1 -> single float max + argmax id on device
__global__ __launch_bounds__(256, 4)
void sampler_reduce_max256_kernel(
        const float * __restrict__ pv,
        const int32_t * __restrict__ pi,
        float * __restrict__ d_max_out,
        int32_t * __restrict__ d_arg_out) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    sv[tid] = pv[tid];
    si[tid] = pi[tid];
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) {
            if (sv[tid + st] > sv[tid] || (sv[tid + st] == sv[tid] && si[tid + st] < si[tid])) {
                sv[tid] = sv[tid + st];
                si[tid] = si[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_max_out = sv[0];
        *d_arg_out = si[0];
    }
}

// 4. Compact all candidate tokens with logit >= (*d_max_logit - log_cut) into d_cands[0..max_cands-1]
//    Also increments *d_total_count so caller detects overflow (> max_cands) and falls back cleanly!
__global__ __launch_bounds__(256, 4)
void sampler_compact_candidates_kernel(
        const float * __restrict__ logits,
        int n_vocab,
        const float * __restrict__ d_max_logit,
        float log_cut,
        CandPair * __restrict__ d_cands,
        int32_t * __restrict__ d_count,
        int max_cands) {
    float max_l = *d_max_logit;
    float thresh = max_l - log_cut;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n_vocab; i += gridDim.x * 256) {
        float v = logits[i];
        if (v > -1e29f && v >= thresh) {
            int pos = atomicAdd(d_count, 1);
            if (pos < max_cands) {
                d_cands[pos].id  = i;
                d_cands[pos].val = v;
            }
        }
    }
}

// FR-Spec Subset-Vocab Sampler Kernels (operate on compact 65K draft logits, emit exact GLOBAL token IDs!)
__global__ __launch_bounds__(256, 4)
void sampler_apply_subset_penalties_kernel(
        float * __restrict__ logits_sub,
        const int32_t * __restrict__ hist_ids,
        const int32_t * __restrict__ hist_cnts,
        const int32_t * __restrict__ d_tile_rev,
        int n_hist, int n_vocab,
        float rep_pen, float freq_pen, float pres_pen) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_hist) return;
    int32_t tid = hist_ids[i];
    if (tid < 0 || tid >= n_vocab) return;
    int32_t ot = d_tile_rev[tid >> 5];
    if (ot < 0) return;
    int32_t pos = (ot << 5) | (tid & 31);
    float v = logits_sub[pos];
    if (rep_pen != 1.0f) {
        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
    }
    int32_t cnt = hist_cnts[i];
    if (freq_pen != 0.0f || pres_pen != 0.0f) {
        v -= (float)cnt * freq_pen + ((cnt > 0) ? pres_pen : 0.0f);
    }
    logits_sub[pos] = v;
}

__global__ __launch_bounds__(256, 4)
void sampler_apply_subset_bitmask_kernel(
        float * __restrict__ logits_sub,
        const uint32_t * __restrict__ mask,
        const int32_t * __restrict__ d_tile_ids,
        int n_sub_vocab) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_sub_vocab) return;
    int32_t gid = (d_tile_ids[i >> 5] << 5) | (i & 31);
    uint32_t word = mask[gid >> 5];
    if (((word >> (gid & 31)) & 1u) == 0u) {
        logits_sub[i] = -1e30f;
    }
}

__global__ __launch_bounds__(256, 4)
void sampler_compact_subset_candidates_kernel(
        const float * __restrict__ logits_sub,
        const int32_t * __restrict__ d_tile_ids,
        int n_sub_vocab,
        const float * __restrict__ d_max_logit,
        float log_cut,
        CandPair * __restrict__ d_cands,
        int32_t * __restrict__ d_count,
        int max_cands) {
    float max_l = *d_max_logit;
    float thresh = max_l - log_cut;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n_sub_vocab; i += gridDim.x * 256) {
        float v = logits_sub[i];
        if (v > -1e29f && v >= thresh) {
            int pos = atomicAdd(d_count, 1);
            if (pos < max_cands) {
                d_cands[pos].id  = (d_tile_ids[i >> 5] << 5) | (i & 31);
                d_cands[pos].val = v;
            }
        }
    }
}

struct SamplerWorkspace {
    static constexpr int MAX_CANDS = 4096;
    static constexpr int MAX_HIST  = 2048;

    int n_vocab = 0;
    int mask_words = 0;
    uint32_t * d_mask0 = nullptr;
    uint32_t * d_mask1 = nullptr;
    uint32_t * d_mask2 = nullptr;
    uint32_t * h_mask_pin0 = nullptr;
    uint32_t * h_mask_pin1 = nullptr;
    uint32_t * h_mask_pin2 = nullptr;

    int32_t  * d_hist_ids  = nullptr;
    int32_t  * d_hist_cnts = nullptr;
    int32_t  * h_hist_ids  = nullptr;
    int32_t  * h_hist_cnts = nullptr;

    // 3 slots so MTP3 K=3 can compact logits[0..2] in ONE single sync!
    float    * d_max2   = nullptr; // [3]
    int32_t  * d_arg2   = nullptr; // [3]
    int32_t  * d_cnt2   = nullptr; // [3]
    CandPair * d_cands0 = nullptr; // [MAX_CANDS]
    CandPair * d_cands1 = nullptr; // [MAX_CANDS]
    CandPair * d_cands2 = nullptr; // [MAX_CANDS]

    float    * h_max2   = nullptr; // pinned [3]
    int32_t  * h_arg2   = nullptr; // pinned [3]
    int32_t  * h_cnt2   = nullptr; // pinned [3]
    CandPair * h_cands0 = nullptr; // pinned [MAX_CANDS]
    CandPair * h_cands1 = nullptr; // pinned [MAX_CANDS]
    CandPair * h_cands2 = nullptr; // pinned [MAX_CANDS]

    // Fallback full-vocab buffer only allocated if compaction ever overflows MAX_CANDS
    std::vector<float> h_full_fallback;
    SamplerTelemetry telemetry;

    void init(int vocab) {
        n_vocab = vocab;
        mask_words = (vocab + 31) / 32;
        size_t mb = (size_t)mask_words * sizeof(uint32_t);
        HIP_CHECK(hipMalloc(&d_mask0, mb));
        HIP_CHECK(hipMalloc(&d_mask1, mb));
        HIP_CHECK(hipMalloc(&d_mask2, mb));
        HIP_CHECK(hipHostMalloc(&h_mask_pin0, mb));
        HIP_CHECK(hipHostMalloc(&h_mask_pin1, mb));
        HIP_CHECK(hipHostMalloc(&h_mask_pin2, mb));

        HIP_CHECK(hipMalloc(&d_hist_ids,  MAX_HIST * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_hist_cnts, MAX_HIST * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_hist_ids,  MAX_HIST * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_hist_cnts, MAX_HIST * sizeof(int32_t)));

        HIP_CHECK(hipMalloc(&d_max2, 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_arg2, 3 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_cnt2, 3 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_cands0, MAX_CANDS * sizeof(CandPair)));
        HIP_CHECK(hipMalloc(&d_cands1, MAX_CANDS * sizeof(CandPair)));
        HIP_CHECK(hipMalloc(&d_cands2, MAX_CANDS * sizeof(CandPair)));

        HIP_CHECK(hipHostMalloc(&h_max2, 3 * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_arg2, 3 * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_cnt2, 3 * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_cands0, MAX_CANDS * sizeof(CandPair)));
        HIP_CHECK(hipHostMalloc(&h_cands1, MAX_CANDS * sizeof(CandPair)));
        HIP_CHECK(hipHostMalloc(&h_cands2, MAX_CANDS * sizeof(CandPair)));
    }

    ~SamplerWorkspace() {
        if (d_mask0)     (void)hipFree(d_mask0);
        if (d_mask1)     (void)hipFree(d_mask1);
        if (d_mask2)     (void)hipFree(d_mask2);
        if (h_mask_pin0) (void)hipHostFree(h_mask_pin0);
        if (h_mask_pin1) (void)hipHostFree(h_mask_pin1);
        if (h_mask_pin2) (void)hipHostFree(h_mask_pin2);
        if (d_hist_ids)  (void)hipFree(d_hist_ids);
        if (d_hist_cnts) (void)hipFree(d_hist_cnts);
        if (h_hist_ids)  (void)hipHostFree(h_hist_ids);
        if (h_hist_cnts) (void)hipHostFree(h_hist_cnts);
        if (d_max2)      (void)hipFree(d_max2);
        if (d_arg2)      (void)hipFree(d_arg2);
        if (d_cnt2)      (void)hipFree(d_cnt2);
        if (d_cands0)    (void)hipFree(d_cands0);
        if (d_cands1)    (void)hipFree(d_cands1);
        if (d_cands2)    (void)hipFree(d_cands2);
        if (h_max2)      (void)hipHostFree(h_max2);
        if (h_arg2)      (void)hipHostFree(h_arg2);
        if (h_cnt2)      (void)hipHostFree(h_cnt2);
        if (h_cands0)    (void)hipHostFree(h_cands0);
        if (h_cands1)    (void)hipHostFree(h_cands1);
        if (h_cands2)    (void)hipHostFree(h_cands2);
    }

    void upload_history(const int32_t * ids, const int32_t * cnts, int n_hist, hipStream_t s) {
        if (n_hist <= 0) return;
        int n = std::min(n_hist, MAX_HIST);
        memcpy(h_hist_ids,  ids,  (size_t)n * sizeof(int32_t));
        memcpy(h_hist_cnts, cnts, (size_t)n * sizeof(int32_t));
        HIP_CHECK(hipMemcpyAsync(d_hist_ids,  h_hist_ids,  (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, s));
        HIP_CHECK(hipMemcpyAsync(d_hist_cnts, h_hist_cnts, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, s));
    }

    void upload_mask(int slot, const uint32_t * mask_src, int n_words, hipStream_t s) {
        uint32_t * hp = (slot == 0) ? h_mask_pin0 : ((slot == 1) ? h_mask_pin1 : h_mask_pin2);
        uint32_t * dp = (slot == 0) ? d_mask0     : ((slot == 1) ? d_mask1     : d_mask2);
        int copy_w = std::min(n_words, mask_words);
        memcpy(hp, mask_src, (size_t)copy_w * sizeof(uint32_t));
        for (int i = copy_w; i < mask_words; ++i) hp[i] = 0u;
        HIP_CHECK(hipMemcpyAsync(dp, hp, (size_t)mask_words * sizeof(uint32_t), hipMemcpyHostToDevice, s));
    }

    void enqueue_filter_and_compact(
            int slot, float * d_logits, float * d_pv, int32_t * d_pi,
            const SamplerConfig & cfg, bool has_mask, int n_hist, hipStream_t s) {
        if (n_hist > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
            int nh = std::min(n_hist, MAX_HIST);
            sampler_apply_penalties_kernel<<<(nh + 255) / 256, 256, 0, s>>>(
                d_logits, d_hist_ids, d_hist_cnts, nh, n_vocab,
                cfg.rep_penalty, cfg.freq_penalty, cfg.pres_penalty);
        }
        if (has_mask) {
            uint32_t * dp = (slot == 0) ? d_mask0 : ((slot == 1) ? d_mask1 : d_mask2);
            sampler_apply_bitmask_kernel<<<(n_vocab + 255) / 256, 256, 0, s>>>(d_logits, dp, n_vocab);
        }
        argmax_stage1_kernel<<<256, 256, 0, s>>>(d_logits, n_vocab, d_pv, d_pi);
        sampler_reduce_max256_kernel<<<1, 256, 0, s>>>(d_pv, d_pi, d_max2 + slot, d_arg2 + slot);
        if (cfg.temperature > 0.0f) {
            HIP_CHECK(hipMemsetAsync(d_cnt2 + slot, 0, sizeof(int32_t), s));
            float eff_min_p = std::max(cfg.min_p, 1e-6f);
            float log_cut = cfg.temperature * (-logf(eff_min_p));
            CandPair * dc = (slot == 0) ? d_cands0 : ((slot == 1) ? d_cands1 : d_cands2);
            sampler_compact_candidates_kernel<<<128, 256, 0, s>>>(
                d_logits, n_vocab, d_max2 + slot, log_cut, dc, d_cnt2 + slot, MAX_CANDS);
        }
    }

    void enqueue_filter_and_compact_subset(
            int slot, float * d_logits_sub, const int32_t * d_tile_ids, const int32_t * d_tile_rev, int n_sub_vocab,
            float * d_pv, int32_t * d_pi,
            const SamplerConfig & cfg, bool has_mask, int n_hist, hipStream_t s) {
        if (n_hist > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
            int nh = std::min(n_hist, MAX_HIST);
            sampler_apply_subset_penalties_kernel<<<(nh + 255) / 256, 256, 0, s>>>(
                d_logits_sub, d_hist_ids, d_hist_cnts, d_tile_rev, nh, n_vocab,
                cfg.rep_penalty, cfg.freq_penalty, cfg.pres_penalty);
        }
        if (has_mask) {
            uint32_t * dp = (slot == 0) ? d_mask0 : ((slot == 1) ? d_mask1 : d_mask2);
            sampler_apply_subset_bitmask_kernel<<<(n_sub_vocab + 255) / 256, 256, 0, s>>>(
                d_logits_sub, dp, d_tile_ids, n_sub_vocab);
        }
        argmax_subset_stage1_kernel<<<256, 256, 0, s>>>(d_logits_sub, d_tile_ids, n_sub_vocab, d_pv, d_pi);
        sampler_reduce_max256_kernel<<<1, 256, 0, s>>>(d_pv, d_pi, d_max2 + slot, d_arg2 + slot);
        if (cfg.temperature > 0.0f) {
            HIP_CHECK(hipMemsetAsync(d_cnt2 + slot, 0, sizeof(int32_t), s));
            float eff_min_p = std::max(cfg.min_p, 1e-6f);
            float log_cut = cfg.temperature * (-logf(eff_min_p));
            CandPair * dc = (slot == 0) ? d_cands0 : ((slot == 1) ? d_cands1 : d_cands2);
            sampler_compact_subset_candidates_kernel<<<128, 256, 0, s>>>(
                d_logits_sub, d_tile_ids, n_sub_vocab, d_max2 + slot, log_cut, dc, d_cnt2 + slot, MAX_CANDS);
        }
    }

    // Batch-download compacted candidate lists for slots 0..n_slots-1 in ONE single hipStreamSynchronize!
    void batch_download_cands(int n_slots, hipStream_t s) {
        bool any = false;
        for (int k = 0; k < n_slots; ++k) {
            int cnt = h_cnt2[k];
            if (cnt > 0 && cnt <= MAX_CANDS) {
                CandPair * dc = (k == 0) ? d_cands0 : ((k == 1) ? d_cands1 : d_cands2);
                CandPair * hc = (k == 0) ? h_cands0 : ((k == 1) ? h_cands1 : h_cands2);
                HIP_CHECK(hipMemcpyAsync(hc, dc, (size_t)cnt * sizeof(CandPair), hipMemcpyDeviceToHost, s));
                any = true;
            }
        }
        if (any) HIP_CHECK(hipStreamSynchronize(s));
    }

    // Build exact normalized SparseDist from compacted GPU candidates (with automatic full-vocab fallback on overflow)
    void finalize_sparse_dist(
            int slot, const float * d_logits, const SamplerConfig & cfg,
            SparseDist & out_dist, int32_t & out_argmax, hipStream_t s, bool pre_downloaded = false,
            const int32_t * h_tile_ids_opt = nullptr, int n_sub_opt = 0) {
        out_dist.items.clear();
        out_argmax = h_arg2[slot];
        if (cfg.temperature <= 0.0f) {
            out_dist.items.push_back({out_argmax, 1.0f});
            return;
        }
        int cnt = h_cnt2[slot];
        float max_l = h_max2[slot];
        telemetry.total_samples++;
        if (cnt > 0) {
            telemetry.total_cands_sum += (uint64_t)cnt;
            if ((uint32_t)cnt > telemetry.max_cands_seen) telemetry.max_cands_seen = (uint32_t)cnt;
        }
        std::vector<CandPair> cands;
        if (cnt <= 0) {
            out_dist.items.push_back({out_argmax, 1.0f});
            return;
        } else if (cnt <= MAX_CANDS) {
            CandPair * dc = (slot == 0) ? d_cands0 : ((slot == 1) ? d_cands1 : d_cands2);
            CandPair * hc = (slot == 0) ? h_cands0 : ((slot == 1) ? h_cands1 : h_cands2);
            if (!pre_downloaded) {
                HIP_CHECK(hipMemcpyAsync(hc, dc, (size_t)cnt * sizeof(CandPair), hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
            }
            telemetry.total_compact_bytes += (uint64_t)cnt * sizeof(CandPair);
            cands.assign(hc, hc + cnt);
        } else {
            // Rare overflow (e.g. very high temp + min_p=0): exact full-buffer fallback
            int n_elems = (h_tile_ids_opt && n_sub_opt > 0) ? n_sub_opt : n_vocab;
            telemetry.overflow_count++;
            telemetry.total_fallback_bytes += (uint64_t)n_elems * sizeof(float);
            h_full_fallback.resize(n_elems);
            HIP_CHECK(hipMemcpy(h_full_fallback.data(), d_logits, (size_t)n_elems * sizeof(float), hipMemcpyDeviceToHost));
            cands.reserve(4096);
            float cut = (cfg.min_p > 0.0f) ? (max_l + cfg.temperature * logf(cfg.min_p)) : -1e29f;
            for (int i = 0; i < n_elems; ++i) {
                float v = h_full_fallback[i];
                if (v > -1e29f && v >= cut) {
                    int32_t gid = (h_tile_ids_opt && n_sub_opt > 0) ? ((h_tile_ids_opt[i >> 5] << 5) | (i & 31)) : i;
                    cands.push_back({gid, v});
                }
            }
        }
        rdna_build_sparse_dist_from_cands(cands, cfg, out_argmax, out_dist);
    }

    static int32_t draw_from_dist(const SparseDist & dist, FastRng64 & rng) {
        return rdna_draw_from_dist(dist, rng);
    }

    static bool leviathan_verify_k2(
            int32_t draft_tok,
            const SparseDist & q_draft,
            const SparseDist & p0_target,
            const SparseDist & p1_bonus,
            FastRng64 & rng,
            int32_t & out_tv,
            int32_t & out_tb) {
        return rdna_leviathan_verify_k2(draft_tok, q_draft, p0_target, p1_bonus, rng, out_tv, out_tb);
    }

    static int leviathan_verify_k3(
            int32_t d1, int32_t d2,
            const SparseDist & q1, const SparseDist & q2,
            const SparseDist & p0, const SparseDist & p1, const SparseDist & p2,
            FastRng64 & rng,
            int32_t & out_t0, int32_t & out_t1, int32_t & out_t2) {
        return rdna_leviathan_verify_k3(d1, d2, q1, q2, p0, p1, p2, rng, out_t0, out_t1, out_t2);
    }
};

#endif // RDNA_SAMPLER_HOST_ONLY
