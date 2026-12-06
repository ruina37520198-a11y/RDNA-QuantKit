#include "rdna_cow_kv.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

struct SplitMix {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    int32_t range(int32_t lo, int32_t hi) {
        return lo + (int32_t)(next() % (uint64_t)(hi - lo + 1));
    }
};

// Simulates paged GPU KV VRAM (KV_PAGE_SIZE=16 tokens/page, 8 bytes/token -> 128 bytes/page)
struct FakeGpuKv {
    static constexpr int PAGE_SIZE = 16;
    static constexpr int BYTES_PER_TOK = 8;
    static constexpr int PAGE_BYTES = PAGE_SIZE * BYTES_PER_TOK;

    std::vector<std::vector<uint8_t>> pages;

    void ensure(int n_pages) {
        if ((int)pages.size() < n_pages) {
            pages.resize((size_t)n_pages, std::vector<uint8_t>(PAGE_BYTES, 0));
        }
    }

    void write_tokens(int32_t pos0, int32_t len, uint64_t stamp) {
        if (len <= 0) return;
        int need = (pos0 + len + PAGE_SIZE - 1) / PAGE_SIZE;
        ensure(need);
        for (int i = 0; i < len; ++i) {
            int32_t pos = pos0 + i;
            int pg = pos / PAGE_SIZE;
            int off = (pos % PAGE_SIZE) * BYTES_PER_TOK;
            uint64_t val = stamp ^ ((uint64_t)pos * 0x9E3779B97F4A7C15ULL);
            std::memcpy(pages[(size_t)pg].data() + off, &val, BYTES_PER_TOK);
        }
    }

    std::vector<uint8_t> full_snapshot(int n_pages) const {
        std::vector<uint8_t> out((size_t)n_pages * PAGE_BYTES, 0);
        for (int p = 0; p < n_pages; ++p) {
            std::memcpy(out.data() + (size_t)p * PAGE_BYTES, pages[(size_t)p].data(), PAGE_BYTES);
        }
        return out;
    }

    void full_restore(int n_pages, const std::vector<uint8_t> & buf) {
        ensure(n_pages);
        for (int p = 0; p < n_pages; ++p) {
            std::memcpy(pages[(size_t)p].data(), buf.data() + (size_t)p * PAGE_BYTES, PAGE_BYTES);
        }
    }
};

int main() {
    std::printf("[B12] Running 2,500-op randomized CoW KV snapshot vs full-copy oracle test...\n");
    FakeGpuKv gpu_cow, gpu_ref;
    CowKvTracker tracker;

    std::unordered_map<int, std::pair<int, CowKvSnapshot>> cow_ckpts;
    std::unordered_map<int, std::pair<int, std::vector<uint8_t>>> ref_ckpts;

    SplitMix rng;
    int32_t cur_pos = 0;
    uint64_t stamp = 1;

    for (int step = 0; step < 2500; ++step) {
        int op = rng.range(0, 9);
        if (op == 0) {
            // Reset
            tracker.reset();
            cur_pos = 0;
        } else if (op <= 3) {
            // Prefill chunk (1..64 tokens)
            int32_t len = rng.range(1, 64);
            if (cur_pos + len > 1024) cur_pos = 0;
            uint64_t st = ++stamp;
            gpu_cow.write_tokens(cur_pos, len, st);
            gpu_ref.write_tokens(cur_pos, len, st);
            tracker.mark_written_range(cur_pos, len, FakeGpuKv::PAGE_SIZE);
            cur_pos += len;
        } else if (op <= 5) {
            // Speculative K=3 verify (writes 3 tokens even when only 1..3 accepted!)
            if (cur_pos + 3 > 1024) cur_pos = 0;
            uint64_t st = ++stamp;
            gpu_cow.write_tokens(cur_pos, 3, st);
            gpu_ref.write_tokens(cur_pos, 3, st);
            tracker.mark_written_range(cur_pos, 3, FakeGpuKv::PAGE_SIZE);
            cur_pos += rng.range(1, 3); // simulate n_acc in {0, 1, 2}
        } else if (op <= 7) {
            // Save checkpoint into slot 0..7
            int slot = rng.range(0, 7);
            int np = (cur_pos > 0) ? ((cur_pos + FakeGpuKv::PAGE_SIZE - 1) / FakeGpuKv::PAGE_SIZE) : 0;
            CowKvSnapshot snap;
            tracker.save_snapshot(np, snap, [&](int p, std::vector<uint8_t> & dst) {
                dst = gpu_cow.pages[(size_t)p];
            });
            cow_ckpts[slot] = {cur_pos, std::move(snap)};
            ref_ckpts[slot] = {cur_pos, gpu_ref.full_snapshot(np)};
        } else if (op == 8) {
            // Restore checkpoint from slot 0..7 and verify BITWISE equality on ALL active token slots [0..pos)
            int slot = rng.range(0, 7);
            auto it_c = cow_ckpts.find(slot);
            auto it_r = ref_ckpts.find(slot);
            require((it_c == cow_ckpts.end()) == (it_r == ref_ckpts.end()), "Slot presence mismatch");
            if (it_c != cow_ckpts.end()) {
                int pos = it_c->second.first;
                require(pos == it_r->second.first, "Checkpoint pos mismatch");
                int np = (int)it_c->second.second.size();
                gpu_cow.ensure(np);
                tracker.restore_snapshot(it_c->second.second, [&](int p, const std::vector<uint8_t> & src) {
                    gpu_cow.pages[(size_t)p] = src;
                });
                gpu_ref.full_restore(np, it_r->second.second);
                cur_pos = pos;

                // Assert EVERY single byte of pages [0..np-1] matches brute-force full-copy oracle!
                for (int p = 0; p < np; ++p) {
                    require(gpu_cow.pages[(size_t)p] == gpu_ref.pages[(size_t)p],
                            "CoW restored KV page diverged from full-copy oracle!");
                }
            }
        } else {
            // Drop checkpoint slot
            int slot = rng.range(0, 7);
            cow_ckpts.erase(slot);
            ref_ckpts.erase(slot);
        }
    }

    // Multi-turn benchmark simulation: 8-turn conversation growing from 4096 -> 4608 tokens (256 -> 288 pages)
    // Compare unique Host RAM bytes and total D2H/H2D bytes: Full-Copy vs Per-Page CoW!
    FakeGpuKv conv_gpu;
    CowKvTracker conv_tr;
    std::vector<CowKvSnapshot> turn_snaps;
    uint64_t full_copy_ram_bytes = 0;
    uint64_t full_copy_d2h_bytes = 0;
    uint64_t full_copy_h2d_bytes = 0;

    // Initial 4096-token system + prompt prefill (256 pages)
    conv_gpu.write_tokens(0, 4096, 100);
    conv_tr.mark_written_range(0, 4096, FakeGpuKv::PAGE_SIZE);
    int pos = 4096;
    for (int turn = 0; turn < 8; ++turn) {
        int np = (pos + FakeGpuKv::PAGE_SIZE - 1) / FakeGpuKv::PAGE_SIZE;
        CowKvSnapshot snap;
        conv_tr.save_snapshot(np, snap, [&](int p, std::vector<uint8_t> & dst) {
            dst = conv_gpu.pages[(size_t)p];
        });
        turn_snaps.push_back(snap);
        full_copy_ram_bytes += (uint64_t)np * FakeGpuKv::PAGE_BYTES;
        full_copy_d2h_bytes += (uint64_t)np * FakeGpuKv::PAGE_BYTES;

        // Simulate restoring turn 0 system prefix vs rolling back 1 turn
        if (turn > 0) {
            const auto & prev = turn_snaps[(size_t)(turn - 1)];
            conv_tr.restore_snapshot(prev, [&](int p, const std::vector<uint8_t> & src) {
                conv_gpu.pages[(size_t)p] = src;
            });
            full_copy_h2d_bytes += (uint64_t)prev.size() * FakeGpuKv::PAGE_BYTES;
            // Re-restore current turn and append 64 tokens
            conv_tr.restore_snapshot(turn_snaps.back(), [&](int p, const std::vector<uint8_t> & src) {
                conv_gpu.pages[(size_t)p] = src;
            });
            full_copy_h2d_bytes += (uint64_t)turn_snaps.back().size() * FakeGpuKv::PAGE_BYTES;
        }
        conv_gpu.write_tokens(pos, 64, (uint64_t)(200 + turn));
        conv_tr.mark_written_range(pos, 64, FakeGpuKv::PAGE_SIZE);
        pos += 64;
    }

    // Count UNIQUE allocated pages across all 8 checkpoints
    std::unordered_set<const void *> uniq_ptrs;
    for (const auto & sn : turn_snaps) {
        for (const auto & pg : sn) uniq_ptrs.insert(pg.get());
    }
    uint64_t cow_ram_bytes = (uint64_t)uniq_ptrs.size() * FakeGpuKv::PAGE_BYTES;

    require(cow_ram_bytes < full_copy_ram_bytes / 4, "Expected >4x Host RAM reduction across 8 multi-turn checkpoints");
    require(conv_tr.stats.bytes_copied_on_save < full_copy_d2h_bytes / 4, "Expected >4x D2H copy reduction");
    require(conv_tr.stats.bytes_copied_on_restore < full_copy_h2d_bytes / 10, "Expected >10x H2D restore reduction");

    std::printf("  2,500 random ops vs brute-force oracle: 0 mismatches  PASS\n");
    std::printf("  8-turn 4K-prefix savings: RAM %.1fx smaller (%llu vs %llu B), D2H %.1fx less, H2D %.1fx less  PASS\n",
                (double)full_copy_ram_bytes / (double)cow_ram_bytes,
                (unsigned long long)cow_ram_bytes, (unsigned long long)full_copy_ram_bytes,
                (double)full_copy_d2h_bytes / (double)conv_tr.stats.bytes_copied_on_save,
                (double)full_copy_h2d_bytes / (double)conv_tr.stats.bytes_copied_on_restore);

    // ---- Test 2: Coalesced run-batch save_snapshot_runs / restore_snapshot_runs ----
    std::printf("[B12-RUNS] Running 2,500-op randomized coalesced-run CoW vs full-copy oracle test...\n");
    {
        FakeGpuKv gpu_run, gpu_ref2;
        CowKvTracker tr_run;
        std::unordered_map<int, std::pair<int, CowKvSnapshot>> run_ckpts;
        std::unordered_map<int, std::pair<int, std::vector<uint8_t>>> ref_ckpts2;
        SplitMix rng2;
        rng2.s = 0xCAFEBABE1337BEEFULL;
        int32_t cur_pos2 = 0;
        uint64_t stamp2 = 1000;
        uint64_t save_run_calls = 0, restore_run_calls = 0;

        for (int step = 0; step < 2500; ++step) {
            int op = rng2.range(0, 9);
            if (op == 0) {
                tr_run.reset();
                cur_pos2 = 0;
            } else if (op <= 3) {
                int32_t len = rng2.range(1, 128);
                if (cur_pos2 + len > 2048) cur_pos2 = 0;
                uint64_t st = ++stamp2;
                gpu_run.write_tokens(cur_pos2, len, st);
                gpu_ref2.write_tokens(cur_pos2, len, st);
                tr_run.mark_written_range(cur_pos2, len, FakeGpuKv::PAGE_SIZE);
                cur_pos2 += len;
            } else if (op <= 5) {
                if (cur_pos2 + 3 > 2048) cur_pos2 = 0;
                uint64_t st = ++stamp2;
                gpu_run.write_tokens(cur_pos2, 3, st);
                gpu_ref2.write_tokens(cur_pos2, 3, st);
                tr_run.mark_written_range(cur_pos2, 3, FakeGpuKv::PAGE_SIZE);
                cur_pos2 += rng2.range(1, 3);
            } else if (op <= 7) {
                int slot = rng2.range(0, 7);
                int np = (cur_pos2 > 0) ? ((cur_pos2 + FakeGpuKv::PAGE_SIZE - 1) / FakeGpuKv::PAGE_SIZE) : 0;
                CowKvSnapshot snap;
                tr_run.save_snapshot_runs(np, snap, [&](int p0, int run, const std::vector<std::vector<uint8_t> *> & dsts) {
                    require(run > 0 && (int)dsts.size() == run, "save_snapshot_runs bad run/dsts size");
                    save_run_calls++;
                    for (int k = 0; k < run; ++k) {
                        *dsts[(size_t)k] = gpu_run.pages[(size_t)(p0 + k)];
                    }
                });
                run_ckpts[slot] = {cur_pos2, std::move(snap)};
                ref_ckpts2[slot] = {cur_pos2, gpu_ref2.full_snapshot(np)};
            } else if (op == 8) {
                int slot = rng2.range(0, 7);
                auto it_c = run_ckpts.find(slot);
                auto it_r = ref_ckpts2.find(slot);
                require((it_c == run_ckpts.end()) == (it_r == ref_ckpts2.end()), "Run slot presence mismatch");
                if (it_c != run_ckpts.end()) {
                    int pos2 = it_c->second.first;
                    require(pos2 == it_r->second.first, "Run checkpoint pos mismatch");
                    int np = (int)it_c->second.second.size();
                    gpu_run.ensure(np);
                    tr_run.restore_snapshot_runs(it_c->second.second, [&](int p0, int run, const std::vector<const std::vector<uint8_t> *> & srcs) {
                        require(run > 0 && (int)srcs.size() == run, "restore_snapshot_runs bad run/srcs size");
                        restore_run_calls++;
                        for (int k = 0; k < run; ++k) {
                            gpu_run.pages[(size_t)(p0 + k)] = *srcs[(size_t)k];
                        }
                    });
                    gpu_ref2.full_restore(np, it_r->second.second);
                    cur_pos2 = pos2;
                    for (int p = 0; p < np; ++p) {
                        require(gpu_run.pages[(size_t)p] == gpu_ref2.pages[(size_t)p],
                                "CoW coalesced-run restored KV page diverged from full-copy oracle!");
                    }
                }
            } else {
                int slot = rng2.range(0, 7);
                run_ckpts.erase(slot);
                ref_ckpts2.erase(slot);
            }
        }
        // Verify coalescing actually reduces callback count dramatically vs per-page copies!
        require(save_run_calls > 0 && save_run_calls * 4 < tr_run.stats.pages_copied_on_save,
                "Expected save_snapshot_runs to coalesce >4x fewer callbacks than pages");
        require(restore_run_calls > 0 && restore_run_calls * 4 < tr_run.stats.pages_copied_on_restore,
                "Expected restore_snapshot_runs to coalesce >4x fewer callbacks than pages");
        std::printf("  2,500 random coalesced-run ops: 0 mismatches | save runs=%llu for %llu pages (%.1fx coalesce) | restore runs=%llu for %llu pages (%.1fx coalesce)  PASS\n",
                    (unsigned long long)save_run_calls, (unsigned long long)tr_run.stats.pages_copied_on_save,
                    (double)tr_run.stats.pages_copied_on_save / (double)save_run_calls,
                    (unsigned long long)restore_run_calls, (unsigned long long)tr_run.stats.pages_copied_on_restore,
                    (double)tr_run.stats.pages_copied_on_restore / (double)restore_run_calls);
    }

    std::printf("[B12 COW KV TESTS] ALL PASS!\n");
    return 0;
}
