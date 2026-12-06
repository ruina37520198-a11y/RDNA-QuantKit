#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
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
