#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

// ============================================================================
// B12: Per-Page Copy-on-Write (CoW) Immutable KV Cache Snapshot Manager
//   - Zero HIP dependency: directly unit-testable on CPU with randomized oracle!
//   - Invariant: for every page p < live_pages.size(), if live_pages[p] != nullptr,
//     GPU VRAM page p is GUARANTEED bitwise identical to *live_pages[p].
//   - Any write to token range [pos0, pos0 + len) invalidates all overlapped pages
//     [pos0/P .. (pos0+len-1)/P], including speculative writes from rejected drafts
//     and partial tail pages, so stale or mutated data can NEVER be shared.
// ============================================================================

using CowKvPage     = std::shared_ptr<const std::vector<uint8_t>>;
using CowKvSnapshot = std::vector<CowKvPage>;

struct CowKvStats {
    uint64_t pages_shared_on_save     = 0;
    uint64_t pages_copied_on_save     = 0;
    uint64_t pages_skipped_on_restore = 0;
    uint64_t pages_copied_on_restore  = 0;
    uint64_t bytes_saved_on_save      = 0;
    uint64_t bytes_skipped_on_restore = 0;
    uint64_t bytes_copied_on_save     = 0;
    uint64_t bytes_copied_on_restore  = 0;

    void reset() { *this = CowKvStats{}; }
};

struct CowKvTracker {
    std::vector<CowKvPage> live_pages;
    CowKvStats stats;

    void reset() {
        live_pages.clear();
    }

    // Mark every logical KV page touched by token writes in [pos0, pos0 + len).
    void mark_written_range(int32_t pos0, int32_t len, int32_t page_size) {
        if (len <= 0 || page_size <= 0) return;
        int32_t start_tok = std::max<int32_t>(0, pos0);
        int32_t end_tok   = std::max<int32_t>(start_tok, pos0 + len - 1);
        int32_t p_start   = start_tok / page_size;
        int32_t p_end     = end_tok   / page_size;
        int32_t limit     = (int32_t)live_pages.size();
        for (int32_t p = p_start; p <= p_end && p < limit; ++p) {
            live_pages[(size_t)p].reset();
        }
    }

    // Snapshot pages [0 .. n_pages - 1]. Returns number of pages actually copied from device.
    // `read_page_fn(int page_idx, std::vector<uint8_t> & dst)` populates `dst` for dirty pages.
    template <typename ReadPageFn>
    int save_snapshot(int n_pages, CowKvSnapshot & out_snap, ReadPageFn && read_page_fn) {
        int np = std::max(0, n_pages);
        if ((int)live_pages.size() < np) {
            live_pages.resize((size_t)np);
        }
        CowKvSnapshot next_snap((size_t)np);
        int copied = 0;
        for (int p = 0; p < np; ++p) {
            if (live_pages[(size_t)p] != nullptr) {
                next_snap[(size_t)p] = live_pages[(size_t)p];
                stats.pages_shared_on_save++;
                stats.bytes_saved_on_save += next_snap[(size_t)p]->size();
            } else {
                auto buf = std::make_shared<std::vector<uint8_t>>();
                read_page_fn(p, *buf);
                CowKvPage imm = buf;
                live_pages[(size_t)p] = imm;
                next_snap[(size_t)p]  = imm;
                stats.pages_copied_on_save++;
                stats.bytes_copied_on_save += imm->size();
                copied++;
            }
        }
        out_snap = std::move(next_snap);
        return copied;
    }

    // Restore pages [0 .. snap.size() - 1]. Skips device H2D whenever live_pages[p] == snap[p].
    // Returns number of pages actually copied to device.
    template <typename WritePageFn>
    int restore_snapshot(const CowKvSnapshot & snap, WritePageFn && write_page_fn) {
        int np = (int)snap.size();
        int copied = 0;
        for (int p = 0; p < np; ++p) {
            if (p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr && live_pages[(size_t)p] == snap[(size_t)p]) {
                stats.pages_skipped_on_restore++;
                stats.bytes_skipped_on_restore += snap[(size_t)p]->size();
            } else {
                write_page_fn(p, *snap[(size_t)p]);
                stats.pages_copied_on_restore++;
                stats.bytes_copied_on_restore += snap[(size_t)p]->size();
                copied++;
            }
        }
        live_pages = snap;
        return copied;
    }

    // Coalesced dirty-run CoW snapshot: groups adjacent dirty pages [p0 .. p0 + run) into one
    // read_run_fn(int p0, int run, const std::vector<std::vector<uint8_t> *> & dsts) callback
    // so GPU->Host transfers execute as 1 pinned slab-coalesced DMA per layer instead of N_pages * N_layers tiny calls!
    template <typename ReadRunFn>
    int save_snapshot_runs(int n_pages, CowKvSnapshot & out_snap, ReadRunFn && read_run_fn) {
        int np = std::max(0, n_pages);
        if ((int)live_pages.size() < np) {
            live_pages.resize((size_t)np);
        }
        CowKvSnapshot next_snap((size_t)np);
        int copied = 0;
        int p = 0;
        while (p < np) {
            if (live_pages[(size_t)p] != nullptr) {
                next_snap[(size_t)p] = live_pages[(size_t)p];
                stats.pages_shared_on_save++;
                stats.bytes_saved_on_save += next_snap[(size_t)p]->size();
                ++p;
            } else {
                int p0 = p;
                while (p < np && live_pages[(size_t)p] == nullptr) ++p;
                int run = p - p0;
                std::vector<std::shared_ptr<std::vector<uint8_t>>> bufs((size_t)run);
                std::vector<std::vector<uint8_t> *> ptrs((size_t)run);
                for (int k = 0; k < run; ++k) {
                    bufs[(size_t)k] = std::make_shared<std::vector<uint8_t>>();
                    ptrs[(size_t)k] = bufs[(size_t)k].get();
                }
                read_run_fn(p0, run, ptrs);
                for (int k = 0; k < run; ++k) {
                    CowKvPage imm = bufs[(size_t)k];
                    live_pages[(size_t)(p0 + k)] = imm;
                    next_snap[(size_t)(p0 + k)]  = imm;
                    stats.pages_copied_on_save++;
                    stats.bytes_copied_on_save += imm->size();
                }
                copied += run;
            }
        }
        out_snap = std::move(next_snap);
        return copied;
    }

    // Coalesced dirty-run CoW restore: groups adjacent mismatched pages [p0 .. p0 + run) into one
    // write_run_fn(int p0, int run, const std::vector<const std::vector<uint8_t> *> & srcs) callback.
    template <typename WriteRunFn>
    int restore_snapshot_runs(const CowKvSnapshot & snap, WriteRunFn && write_run_fn) {
        int np = (int)snap.size();
        int copied = 0;
        int p = 0;
        while (p < np) {
            if (p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr && live_pages[(size_t)p] == snap[(size_t)p]) {
                stats.pages_skipped_on_restore++;
                stats.bytes_skipped_on_restore += snap[(size_t)p]->size();
                ++p;
            } else {
                int p0 = p;
                while (p < np && !(p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr && live_pages[(size_t)p] == snap[(size_t)p])) {
                    ++p;
                }
                int run = p - p0;
                std::vector<const std::vector<uint8_t> *> ptrs((size_t)run);
                for (int k = 0; k < run; ++k) {
                    ptrs[(size_t)k] = snap[(size_t)(p0 + k)].get();
                    stats.pages_copied_on_restore++;
                    stats.bytes_copied_on_restore += ptrs[(size_t)k]->size();
                }
                write_run_fn(p0, run, ptrs);
                copied += run;
            }
        }
        live_pages = snap;
        return copied;
    }
};

// ============================================================================
// Opt #5: Reusable Fixed-Size Host Page Pool (Optional Pinned DMA Backing)
//   - Eliminates per-page `new std::vector<uint8_t>` heap churn and double CPU
//     `memcpy` during `D_CMD_CKPT_SAVE` / `D_CMD_CKPT_RESTORE`.
//   - Lifetime-safe: custom shared_ptr deleter captures `std::shared_ptr<PoolState>`
//     so pages can outlive the pool handle without dangling pointers.
//   - WDDM-safe: allocates pinned slabs in <= 64 MiB chunks up to `max_pinned_bytes`,
//     transparently falling back to pooled pageable slabs beyond that cap.
// ============================================================================
struct CowPageBlock {
    uint8_t * ptr    = nullptr;
    size_t    size   = 0;
    size_t    cap    = 0;
    bool      pinned = false;

    uint8_t *       data()       { return ptr; }
    const uint8_t * data() const { return ptr; }
};

using CowPooledPage     = std::shared_ptr<const CowPageBlock>;
using CowPooledSnapshot = std::vector<CowPooledPage>;

class CowHostPagePool {
public:
    using AllocFn = std::function<void *(size_t)>;
    using FreeFn  = std::function<void(void *)>;

    struct Stats {
        uint64_t acquires_reused = 0;
        uint64_t acquires_new    = 0;
        uint64_t slab_allocs     = 0;
        uint64_t pinned_bytes    = 0;
        uint64_t pageable_bytes  = 0;
    };

    CowHostPagePool() = default;

    void configure(size_t page_bytes,
                   size_t max_pinned_bytes = 512ULL * 1024 * 1024,
                   AllocFn pin_alloc = nullptr,
                   FreeFn  pin_free  = nullptr,
                   AllocFn pageable_alloc = nullptr,
                   FreeFn  pageable_free  = nullptr) {
        if (page_bytes == 0) {
            state_.reset();
            return;
        }
        if (state_ && state_->page_bytes == page_bytes) return;
        auto st = std::make_shared<PoolState>();
        st->page_bytes       = page_bytes;
        st->max_pinned_bytes = max_pinned_bytes;
        st->pin_alloc        = std::move(pin_alloc);
        st->pin_free         = std::move(pin_free);
        st->pageable_alloc   = std::move(pageable_alloc);
        st->pageable_free    = std::move(pageable_free);
        // WDDM-safe <= 32 MiB slab chunks (>= 1 page per slab; single page > 32 MiB routed to pageable)
        constexpr size_t TARGET_SLAB = 32ULL * 1024 * 1024;
        size_t pps = std::max<size_t>(1, TARGET_SLAB / page_bytes);
        st->pages_per_slab = std::min<size_t>(pps, 64);
        state_ = std::move(st);
    }

    size_t page_bytes() const { return state_ ? state_->page_bytes : 0; }

    std::shared_ptr<CowPageBlock> acquire() {
        if (!state_ || state_->page_bytes == 0) return nullptr;
        auto st = state_;
        CowPageBlock raw{};
        {
            std::lock_guard<std::mutex> lk(st->mtx);
            if (!st->free_list.empty()) {
                raw = st->free_list.back();
                st->free_list.pop_back();
                st->stats.acquires_reused++;
            } else {
                grow_locked(*st);
                if (st->free_list.empty()) return nullptr;
                raw = st->free_list.back();
                st->free_list.pop_back();
                st->stats.acquires_new++;
            }
        }
        CowPageBlock * blk = new CowPageBlock(raw);
        return std::shared_ptr<CowPageBlock>(blk, [st](CowPageBlock * p) {
            if (!p) return;
            {
                std::lock_guard<std::mutex> lk(st->mtx);
                st->free_list.push_back(*p);
            }
            delete p;
        });
    }

    Stats stats() const {
        if (!state_) return Stats{};
        std::lock_guard<std::mutex> lk(state_->mtx);
        return state_->stats;
    }

    size_t free_count() const {
        if (!state_) return 0;
        std::lock_guard<std::mutex> lk(state_->mtx);
        return state_->free_list.size();
    }

    void reset() { state_.reset(); }

private:
    struct Slab {
        void * ptr    = nullptr;
        size_t bytes  = 0;
        bool   pinned = false;
    };

    struct PoolState {
        std::mutex mtx;
        size_t page_bytes       = 0;
        size_t pages_per_slab   = 16;
        size_t max_pinned_bytes = 512ULL * 1024 * 1024;
        AllocFn pin_alloc;
        FreeFn  pin_free;
        AllocFn pageable_alloc;
        FreeFn  pageable_free;
        std::vector<Slab> slabs;
        std::vector<CowPageBlock> free_list;
        Stats stats;

        ~PoolState() {
            for (const auto & s : slabs) {
                if (!s.ptr) continue;
                if (s.pinned && pin_free) pin_free(s.ptr);
                else if (!s.pinned && pageable_free) pageable_free(s.ptr);
                else std::free(s.ptr);
            }
            slabs.clear();
            free_list.clear();
        }
    };

    static void grow_locked(PoolState & st) {
        constexpr size_t MAX_PINNED_SLAB = 32ULL * 1024 * 1024;
        size_t n_pages = st.pages_per_slab;
        void * mem = nullptr;
        bool is_pinned = false;
        // WDDM safety: if a single page exceeds 32 MiB, route straight to pageable storage!
        if (st.pin_alloc && st.pin_free &&
            st.page_bytes <= MAX_PINNED_SLAB &&
            st.stats.pinned_bytes < st.max_pinned_bytes) {
            size_t rem_pages = (st.max_pinned_bytes - st.stats.pinned_bytes) / st.page_bytes;
            size_t max_slab_pages = MAX_PINNED_SLAB / st.page_bytes;
            size_t pin_pages = std::min({n_pages, rem_pages, max_slab_pages});
            if (pin_pages > 0) {
                size_t pin_bytes = pin_pages * st.page_bytes;
                mem = st.pin_alloc(pin_bytes);
                if (mem != nullptr) {
                    n_pages = pin_pages;
                    is_pinned = true;
                }
            }
        }
        size_t bytes = n_pages * st.page_bytes;
        if (mem == nullptr) {
            mem = st.pageable_alloc ? st.pageable_alloc(bytes) : std::malloc(bytes);
            if (!mem) return;
            is_pinned = false;
            st.stats.pageable_bytes += bytes;
        } else {
            st.stats.pinned_bytes += bytes;
        }
        st.slabs.push_back(Slab{mem, bytes, is_pinned});
        st.stats.slab_allocs++;
        uint8_t * base = static_cast<uint8_t *>(mem);
        for (size_t i = n_pages; i > 0; --i) {
            st.free_list.push_back(CowPageBlock{
                base + (i - 1) * st.page_bytes,
                st.page_bytes,
                st.page_bytes,
                is_pinned
            });
        }
    }

    std::shared_ptr<PoolState> state_;
};

struct CowPooledTracker {
    std::vector<CowPooledPage> live_pages;
    CowKvStats stats;

    void reset() {
        live_pages.clear();
    }

    void mark_written_range(int32_t pos0, int32_t len, int32_t page_size) {
        if (len <= 0 || page_size <= 0) return;
        int32_t start_tok = std::max<int32_t>(0, pos0);
        int32_t end_tok   = std::max<int32_t>(start_tok, pos0 + len - 1);
        int32_t p_start   = start_tok / page_size;
        int32_t p_end     = end_tok   / page_size;
        int32_t limit     = (int32_t)live_pages.size();
        for (int32_t p = p_start; p <= p_end && p < limit; ++p) {
            live_pages[(size_t)p].reset();
        }
    }

    // Coalesced dirty-run CoW snapshot directly into fixed pooled (pinned) host pages!
    // Atomic on allocation failure: acquires ALL dirty pages BEFORE invoking `read_run_fn` or mutating
    // `live_pages`/`out_snap`/`stats`. Returns number of copied pages (>= 0), or -1 if pool OOM!
    template <typename ReadRunFn>
    int save_snapshot_runs(int n_pages, CowHostPagePool & pool, CowPooledSnapshot & out_snap, ReadRunFn && read_run_fn) {
        int np = std::max(0, n_pages);
        CowPooledSnapshot next_snap((size_t)np);
        struct DirtyRun {
            int p0;
            int run;
            std::vector<std::shared_ptr<CowPageBlock>> bufs;
            std::vector<uint8_t *> ptrs;
        };
        std::vector<DirtyRun> runs;
        uint64_t shared_pages = 0, shared_bytes = 0;
        int copied = 0;

        // Phase 1: Acquire ALL needed pages atomically (zero DMA enqueued and zero state mutated on OOM!)
        int p = 0;
        while (p < np) {
            if (p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr) {
                next_snap[(size_t)p] = live_pages[(size_t)p];
                shared_pages++;
                shared_bytes += next_snap[(size_t)p]->size;
                ++p;
            } else {
                int p0 = p;
                while (p < np && !(p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr)) ++p;
                int run = p - p0;
                DirtyRun dr;
                dr.p0 = p0;
                dr.run = run;
                dr.bufs.resize((size_t)run);
                dr.ptrs.resize((size_t)run, nullptr);
                for (int k = 0; k < run; ++k) {
                    auto blk = pool.acquire();
                    if (!blk || !blk->data()) {
                        // Allocation failed: drop temporary blocks cleanly, preserve out_snap & live_pages untouched!
                        return -1;
                    }
                    dr.ptrs[(size_t)k] = blk->data();
                    dr.bufs[(size_t)k] = std::move(blk);
                }
                copied += run;
                runs.push_back(std::move(dr));
            }
        }

        // Phase 2: All pages acquired -> enqueue DMAs and commit state atomically!
        if ((int)live_pages.size() < np) {
            live_pages.resize((size_t)np);
        }
        stats.pages_shared_on_save += shared_pages;
        stats.bytes_saved_on_save  += shared_bytes;
        for (auto & dr : runs) {
            read_run_fn(dr.p0, dr.run, dr.ptrs.data());
            for (int k = 0; k < dr.run; ++k) {
                CowPooledPage imm = dr.bufs[(size_t)k];
                live_pages[(size_t)(dr.p0 + k)] = imm;
                next_snap[(size_t)(dr.p0 + k)]  = imm;
                stats.pages_copied_on_save++;
                stats.bytes_copied_on_save += imm->size;
            }
        }
        out_snap = std::move(next_snap);
        return copied;
    }

    // Coalesced dirty-run CoW restore directly from pooled (pinned) host pages!
    template <typename WriteRunFn>
    int restore_snapshot_runs(const CowPooledSnapshot & snap, WriteRunFn && write_run_fn) {
        int np = (int)snap.size();
        int copied = 0;
        int p = 0;
        while (p < np) {
            if (p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr && live_pages[(size_t)p] == snap[(size_t)p]) {
                stats.pages_skipped_on_restore++;
                stats.bytes_skipped_on_restore += snap[(size_t)p]->size;
                ++p;
            } else {
                int p0 = p;
                while (p < np && !(p < (int)live_pages.size() && live_pages[(size_t)p] != nullptr && live_pages[(size_t)p] == snap[(size_t)p])) {
                    ++p;
                }
                int run = p - p0;
                std::vector<const uint8_t *> ptrs((size_t)run, nullptr);
                for (int k = 0; k < run; ++k) {
                    ptrs[(size_t)k] = snap[(size_t)(p0 + k)] ? snap[(size_t)(p0 + k)]->data() : nullptr;
                    stats.pages_copied_on_restore++;
                    stats.bytes_copied_on_restore += snap[(size_t)(p0 + k)] ? snap[(size_t)(p0 + k)]->size : 0;
                }
                write_run_fn(p0, run, ptrs.data());
                copied += run;
            }
        }
        live_pages = snap;
        return copied;
    }
};
