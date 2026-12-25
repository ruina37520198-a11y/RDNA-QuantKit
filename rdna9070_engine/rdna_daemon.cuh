#pragma once
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "rdna_cow_kv.cuh"

// ============================================================================
// Binary Stdio Resident Daemon Mode for rdna9070.exe (--daemon)
//   - Keeps model weights, KV pages, MTP workspace, PrefillWorkspace & hipGraphs
//     resident across requests (0 reload, 0 hipMalloc per request!)
//   - Host-RAM GDN + last_hidden Prefix Checkpoints (0.00 MiB extra GPU VRAM!)
//   - Full GPU sampler + 31 KB Grammar Bitmask + Lossless MTP2 Leviathan Sampling
//   - Zero stray stdout pollution: fd 1 redirected to stderr; RPC uses dup'd fd!
// ============================================================================

enum DaemonOp : uint32_t {
    D_CMD_INFO             = 1,
    D_CMD_RESET            = 2,
    D_CMD_CKPT_SAVE        = 3,
    D_CMD_CKPT_RESTORE     = 4,
    D_CMD_PREFILL          = 5,
    D_CMD_SAMPLE_LAST      = 6,
    D_CMD_STEP_K1          = 7,
    D_CMD_MTP_INIT_DRAFT   = 8,
    D_CMD_MTP_VERIFY_STEP  = 9,
    D_CMD_MTP_COMMIT_DRAFT = 10,
    D_CMD_SHUTDOWN         = 11,
    D_CMD_MTP3_INIT_DRAFT   = 12,
    D_CMD_MTP3_VERIFY_STEP  = 13,
    D_CMD_MTP3_COMMIT_DRAFT = 14,
    D_CMD_SET_DRAFT_TILES   = 15,
    D_CMD_TRUNK_VERIFY_K3   = 16,
    D_CMD_CKPT_DROP         = 17,
    D_CMD_GET_LOGITS        = 18,
    D_CMD_DFLASH_DRAFT      = 19,
    D_CMD_DFLASH_VERIFY     = 20,
    D_CMD_SET_ATTN_FOCUS    = 21,
    D_CMD_BURST_DECODE      = 22,
    D_CMD_BURST_MTP3        = 23,
};

struct DaemonHdr {
    uint32_t op;
    uint32_t len;
};

struct DaemonCheckpoint {
    int32_t pos = 0;
    int32_t fa_kv_pages = 0;
    int32_t mtp_kv_pages = 0;
    int32_t df_kv_pages = 0;
    CowPooledPage     gdn_snap_blk;
    CowPooledSnapshot fa_kv_snap_pages;
    CowPooledSnapshot mtp_kv_snap_pages;
    CowPooledSnapshot df_kv_snap_pages;
    CowPooledPage     last_h_blk;
};

static inline bool daemon_read_exact(FILE * f, void * dst, size_t n) {
    return (n == 0) || (fread(dst, 1, n, f) == n);
}

static inline bool daemon_write_frame(FILE * f, uint32_t op, const void * payload, uint32_t len) {
    DaemonHdr h{op, len};
    if (fwrite(&h, sizeof(h), 1, f) != 1) return false;
    if (len > 0 && fwrite(payload, 1, len, f) != len) return false;
    fflush(f);
    return true;
}

static inline SamplerConfig unpack_sampler_wire(const uint8_t * p) {
    SamplerConfig c;
    memcpy(&c.temperature,  p + 0,  4);
    memcpy(&c.top_p,        p + 4,  4);
    memcpy(&c.min_p,        p + 8,  4);
    memcpy(&c.top_k,        p + 12, 4);
    memcpy(&c.rep_penalty,  p + 16, 4);
    memcpy(&c.freq_penalty, p + 20, 4);
    memcpy(&c.pres_penalty, p + 24, 4);
    memcpy(&c.seed,         p + 28, 8);
    return c;
}

static constexpr uint32_t DAEMON_MAX_FRAME_BYTES = 64u * 1024u * 1024u;

static inline bool daemon_valid_var_tail(
        uint32_t frame_len, size_t fixed_hdr, uint32_t nm0, uint32_t nm1, uint32_t nh,
        uint32_t max_mask_words, uint32_t max_hist) {
    if ((size_t)frame_len < fixed_hdr) return false;
    if (nm0 > max_mask_words || nm1 > max_mask_words || nh > max_hist) return false;
    size_t need = fixed_hdr + ((size_t)nm0 + (size_t)nm1) * 4ULL + (size_t)nh * 8ULL;
    return need <= (size_t)frame_len;
}

static inline bool daemon_valid_var_tail3(
        uint32_t frame_len, size_t fixed_hdr, uint32_t nm0, uint32_t nm1, uint32_t nm2, uint32_t nh,
        uint32_t max_mask_words, uint32_t max_hist) {
    if ((size_t)frame_len < fixed_hdr) return false;
    if (nm0 > max_mask_words || nm1 > max_mask_words || nm2 > max_mask_words || nh > max_hist) return false;
    size_t need = fixed_hdr + ((size_t)nm0 + (size_t)nm1 + (size_t)nm2) * 4ULL + (size_t)nh * 8ULL;
    return need <= (size_t)frame_len;
}

static inline void dispatch_gdn_commit(
        const RDNAModel & model, InferenceState & st, MTPWorkspace & mw, int n_steps, hipStream_t s) {
    dispatch_gdn_commit_steps(model, st, mw, n_steps, s);
}

static inline bool is_fast_greedy(const SamplerConfig & c, bool has_mask) {
    return (!has_mask && c.temperature <= 0.0f &&
            c.rep_penalty == 1.0f && c.freq_penalty == 0.0f && c.pres_penalty == 0.0f);
}

static inline int32_t dflash_sample_residual_excl(
        const SparseDist & p, int32_t excl_tok, FastRng64 & rng) {
    double rem_sum = 0.0;
    int32_t last_alt = -1;
    for (const auto & kv : p.items) {
        if (kv.id != excl_tok && kv.val > 0.0f) {
            rem_sum += (double)kv.val;
            last_alt = kv.id;
        }
    }
    if (last_alt < 0 || rem_sum <= 0.0) {
        return p.items.empty() ? excl_tok : p.items[0].id;
    }
    double r = (double)rng.uniform01() * rem_sum;
    double acc = 0.0;
    for (const auto & kv : p.items) {
        if (kv.id != excl_tok && kv.val > 0.0f) {
            acc += (double)kv.val;
            if (r < acc) return kv.id;
        }
    }
    return last_alt;
}

static int run_daemon_loop(
        FILE * rpc_in, FILE * rpc_out,
        const RDNAModel & model, const RDNAMTPModel & mtp, const RDNADFlashModel & df,
        InferenceState & st, const RDNAArchInfo & arch,
        const std::string & pp_mode_str, bool use_graph, int max_pages, int effective_max_ctx,
        bool use_fr_spec = true) {
    hipStream_t s = st.stream;

    // Persistent workspaces allocated ONCE for entire daemon lifetime (0 per-request hipMalloc!)
    PrefillWorkspace pw;
    if (df.loaded) {
        pw.init(model, s, arch, 512, pp_mode_str, df.fc_in_dim, (size_t)df.fc.M * df.fc.K);
    } else {
        pw.init(model, s, arch, 512, pp_mode_str);
    }
    fprintf(stderr, "[RDNA-DAEMON] PrefillWorkspace ready: backend=%s, scratch=%.2f MiB\n",
            prefill_backend_name(pw.backend), pw.total_bytes / (1024.0 * 1024.0));

    MTPWorkspace mw;
    DFlashWorkspace dw;
    if (df.loaded) {
        dw.init(model, df, st, effective_max_ctx);
        if (use_graph) {
            DFlashK1Capture k1c;
            k1c.layer_to_slot = dw.h_layer_to_slot.data();
            k1c.n_capture_layers = (int)df.target_layer_ids.size();
            k1c.max_slots = dw.fc_chunk;
            k1c.d_ctx_hidden = dw.d_ctx_hidden;
            HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
            dispatch_forward_pass(model, st, arch, false, false, nullptr, &k1c);
            HIP_CHECK(hipStreamEndCapture(s, &dw.k1_graph));
            HIP_CHECK(hipGraphInstantiate(&dw.k1_graph_exec, dw.k1_graph, nullptr, nullptr, 0));
        }
        fprintf(stderr, "[RDNA-DAEMON] DFlash ready: layers=%d block=%d ctx=%d ws=%.2f MiB (graph=%d)\n",
                df.n_layer, df.block_size, effective_max_ctx, dw.total_bytes / (1024.0 * 1024.0), (int)use_graph);
    } else if (mtp.loaded) {
        mw.init(model, st.n_gdn_layers, std::max(64, st.allocated_pages), max_pages, st.kv_page_bytes(), use_fr_spec);
        if (use_graph) {
            capture_trunk_k2_graph(model, st, arch, mw);
            capture_mtp_graphs(model, mtp, st, arch, mw);
            capture_trunk_k3_graph(model, st, arch, mw);
            capture_trunk_k3_nologit_graph(model, st, arch, mw);
            capture_mtp3_graphs(model, mtp, st, arch, mw);
        }
        fprintf(stderr, "[RDNA-DAEMON] MTP2+MTP3 ready (graph=%d, fr_spec=%d[%d/%d], max_pages=%d)\n",
                (int)use_graph, (int)mw.use_fr_spec,
                mw.use_fr_spec ? MTPWorkspace::DRAFT_SUB_VOCAB : model.n_vocab, model.n_vocab, max_pages);
    } else {
        mw.init_trunk_verify_only(model, st.n_gdn_layers);
        if (use_graph) {
            capture_trunk_k3_graph(model, st, arch, mw);
            capture_trunk_k3_nologit_graph(model, st, arch, mw);
        }
        fprintf(stderr, "[RDNA-DAEMON] Trunk-K3 N-gram Spec ready (graph=%d, scratch=%.2f MiB)\n",
                (int)use_graph, mw.slab_bytes / (1024.0 * 1024.0));
    }

    // Capture K=1 decode graph (do_argmax=false) + Opt #2 logit-free K=1 graph for short delta prefills!
    if (use_graph) {
        capture_decode_graph(model, st, arch, false, false);
        capture_decode_nologit_graph(model, st, arch);
    }

    SamplerWorkspace sw;
    sw.init(model.n_vocab);
    FastRng64 rng;
    SparseDist saved_q_draft;
    SparseDist saved_q_draft2;

    float * d_last_h = nullptr;
    HIP_CHECK(hipMalloc(&d_last_h, (size_t)model.n_embd * sizeof(float)));
    HIP_CHECK(hipMemsetAsync(d_last_h, 0, (size_t)model.n_embd * sizeof(float), s));

    int32_t * d_ptoks = nullptr;
    int d_ptoks_cap = 0;
    auto ensure_ptoks = [&](int n) {
        if (n <= d_ptoks_cap) return;
        if (d_ptoks) HIP_CHECK(hipFree(d_ptoks));
        d_ptoks_cap = std::max(n, 2048);
        HIP_CHECK(hipMalloc(&d_ptoks, (size_t)d_ptoks_cap * sizeof(int32_t)));
    };

    // Opt #5: Fixed Host Page Pools with pinned DMA backing (WDDM-safe <=32 MiB slabs, transparent pageable fallback)
    auto pin_alloc = [](size_t nb) -> void * {
        void * ptr = nullptr;
        if (hipHostMalloc(&ptr, nb, hipHostMallocDefault) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
        return ptr;
    };
    auto pin_free = [](void * ptr) {
        if (ptr) (void)hipHostFree(ptr);
    };
    CowHostPagePool fa_pool, mtp_pool, df_pool, gdn_pool, lasth_pool;
    if (st.fa_kv_page_all_bytes() > 0)   fa_pool.configure(st.fa_kv_page_all_bytes(), 384ULL * 1024 * 1024, pin_alloc, pin_free);
    if (mtp.loaded && mw.kv_pg_bytes > 0) mtp_pool.configure(mw.kv_pg_bytes, 64ULL * 1024 * 1024, pin_alloc, pin_free);
    if (df.loaded && dw.kv_page_all_bytes() > 0) df_pool.configure(dw.kv_page_all_bytes(), 64ULL * 1024 * 1024, pin_alloc, pin_free);
    if (st.gdn_state_slab_bytes > 0)     gdn_pool.configure(st.gdn_state_slab_bytes, 128ULL * 1024 * 1024, pin_alloc, pin_free);
    lasth_pool.configure((size_t)model.n_embd * sizeof(float), 16ULL * 1024 * 1024, pin_alloc, pin_free);

    std::unordered_map<uint32_t, DaemonCheckpoint> ckpts;
    CowPooledTracker fa_cow;
    CowPooledTracker mtp_cow;
    CowPooledTracker df_cow;
    int df_k1_pending = 0;
    int df_k1_buf_start = -1;
    auto flush_dflash_k1_pending = [&]() {
        if (!df.loaded || df_k1_pending <= 0) return;
        df_cow.mark_written_range(df_k1_buf_start, df_k1_pending, KV_PAGE_SIZE);
        dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, df_k1_pending, df_k1_buf_start, s);
        df_k1_pending = 0;
        df_k1_buf_start = -1;
    };
    std::vector<uint8_t> req_buf;
    fprintf(stderr, "[RDNA-DAEMON] Ready for binary RPC commands.\n");

    auto run_sample_single = [&](float * d_logits, float * d_pv, int32_t * d_pi,
                                 const SamplerConfig & cfg,
                                 const uint32_t * mask_ptr, int n_mask_w,
                                 const int32_t * hist_ids, const int32_t * hist_cnts, int n_hist,
                                 SparseDist * out_dist_opt) -> int32_t {
        bool has_mask = (n_mask_w > 0 && mask_ptr != nullptr);
        if (n_hist > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
            sw.upload_history(hist_ids, hist_cnts, n_hist, s);
        }
        if (has_mask) sw.upload_mask(0, mask_ptr, n_mask_w, s);
        sw.enqueue_filter_and_compact(0, d_logits, d_pv, d_pi, cfg, has_mask, n_hist, s);
        HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        if (cfg.temperature > 0.0f) {
            HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, sizeof(float),   hipMemcpyDeviceToHost, s));
            HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        HIP_CHECK(hipStreamSynchronize(s));
        SparseDist dist;
        int32_t argm = 0;
        sw.finalize_sparse_dist(0, d_logits, cfg, dist, argm, s);
        int32_t chosen = (cfg.temperature <= 0.0f) ? argm : SamplerWorkspace::draw_from_dist(dist, rng);
        if (out_dist_opt) *out_dist_opt = std::move(dist);
        return chosen;
    };

    auto run_sample_draft = [&](const SamplerConfig & cfg,
                                const uint32_t * mask_ptr, int n_mask_w,
                                const int32_t * hist_ids, const int32_t * hist_cnts, int n_hist,
                                SparseDist * out_dist_opt) -> int32_t {
        if (!mw.use_fr_spec) {
            return run_sample_single(st.d_logits, st.d_part_val, st.d_part_idx, cfg, mask_ptr, n_mask_w, hist_ids, hist_cnts, n_hist, out_dist_opt);
        }
        bool has_mask = (n_mask_w > 0 && mask_ptr != nullptr);
        if (n_hist > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
            sw.upload_history(hist_ids, hist_cnts, n_hist, s);
        }
        if (has_mask) sw.upload_mask(0, mask_ptr, n_mask_w, s);
        sw.enqueue_filter_and_compact_subset(
            0, mw.d_draft_logits, mw.d_draft_tiles, mw.d_draft_tile_rev, MTPWorkspace::DRAFT_SUB_VOCAB,
            st.d_part_val, st.d_part_idx, cfg, has_mask, n_hist, s);
        HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        if (has_mask || cfg.temperature > 0.0f) {
            HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, sizeof(float), hipMemcpyDeviceToHost, s));
        }
        if (cfg.temperature > 0.0f) {
            HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        HIP_CHECK(hipStreamSynchronize(s));
        if (has_mask && sw.h_max2[0] <= -1e29f) {
            // Rare grammar bitmask allows only token(s) outside FR-Spec subset -> exact full-vocab fallback!
            dispatch_rdna_gemv<GEMV_STORE>(model.output_head, st.d_q8_embd, model, st.d_logits, nullptr, arch.cu_count, s);
            return run_sample_single(st.d_logits, st.d_part_val, st.d_part_idx, cfg, mask_ptr, n_mask_w, hist_ids, hist_cnts, n_hist, out_dist_opt);
        }
        SparseDist dist;
        int32_t argm = 0;
        sw.finalize_sparse_dist(0, mw.d_draft_logits, cfg, dist, argm, s, false,
                                mw.h_draft_tiles.data(), MTPWorkspace::DRAFT_SUB_VOCAB);
        int32_t chosen = (cfg.temperature <= 0.0f) ? argm : SamplerWorkspace::draw_from_dist(dist, rng);
        if (out_dist_opt) *out_dist_opt = std::move(dist);
        return chosen;
    };

    auto valid_tok = [&](int32_t tok) -> bool {
        return (tok >= 0 && tok < model.n_vocab);
    };
    auto is_eos_tok = [&](int32_t tok) -> bool {
        return (model.eos_token_id >= 0 && tok == model.eos_token_id) ||
               (model.eot_token_id >= 0 && tok == model.eot_token_id);
    };
    const uint32_t max_mask_w = (uint32_t)sw.mask_words + 64u;
    const uint32_t max_hist_n = (uint32_t)SamplerWorkspace::MAX_HIST;

    DaemonHdr hdr{};
    while (daemon_read_exact(rpc_in, &hdr, sizeof(hdr))) {
        if (hdr.len > DAEMON_MAX_FRAME_BYTES) {
            fprintf(stderr, "[RDNA-DAEMON] Frame too large (%u bytes > %u) for op %u; closing.\n",
                    hdr.len, DAEMON_MAX_FRAME_BYTES, hdr.op);
            break;
        }
        req_buf.resize(hdr.len);
        if (hdr.len > 0 && !daemon_read_exact(rpc_in, req_buf.data(), hdr.len)) break;
        const uint8_t * p = req_buf.data();

        if (hdr.op == D_CMD_INFO) {
            uint8_t resp[64];
            int32_t vals[8] = {
                model.n_vocab, model.n_embd, model.n_layer,
                model.eos_token_id, model.eot_token_id,
                mtp.loaded ? 1 : 0, (int32_t)st.kv_mode, effective_max_ctx
            };
            uint64_t gdn_b = (uint64_t)st.gdn_state_slab_bytes;
            // Capability bits (v2.20.0):
            //   bit0=full_kv_ckpt, bit1=trunk_k3, bit2=ckpt_drop, bit3=cpu_embd, bit4=dflash,
            //   bit5=cpu_moe, bit6=moe_dyn_cache, bit7=attn_focus,
            //   bit8=attn_focus_v2(min_q_pos), bit9=burst_decode(!dflash), bit10=burst_mtp3
            uint32_t caps = 1u | (mw.trunk_k3_ready ? 2u : 0u) | 4u |
                            (model.token_embd_on_host ? 8u : 0u) | (df.loaded ? 16u : 0u) |
                            (model.has_cpu_moe_experts() ? 32u : 0u) |
                            (st.has_dynamic_moe_cache() ? 64u : 0u) |
                            128u | 256u | (!df.loaded ? 512u : 0u) | (mtp.loaded ? 1024u : 0u);
            int32_t moe_vals[4] = {
                model.moe_gpu_experts,
                model.moe_cpu_experts,
                st.cpu_moe ? st.cpu_moe->n_threads : 0,
                st.cpu_moe ? (int32_t)st.cpu_moe->isa : 0
            };
            int32_t n_fa = st.n_fa_layers;
            memcpy(resp, vals, 32);
            memcpy(resp + 32, &gdn_b, 8);
            memcpy(resp + 40, &caps, 4);
            memcpy(resp + 44, moe_vals, 16);
            memcpy(resp + 60, &n_fa, 4);
            if (!daemon_write_frame(rpc_out, D_CMD_INFO, resp, 64)) break;

        } else if (hdr.op == D_CMD_RESET) {
            st.sync_ckpt_save();
            st.reset(model);
            fa_cow.reset();
            mtp_cow.reset();
            if (df.loaded) {
                dw.reset();
                df_cow.reset();
                df_k1_pending = 0;
                df_k1_buf_start = -1;
            }
            HIP_CHECK(hipMemsetAsync(d_last_h, 0, (size_t)model.n_embd * sizeof(float), s));
            HIP_CHECK(hipStreamSynchronize(s));
            int32_t ok = 0;
            if (!daemon_write_frame(rpc_out, D_CMD_RESET, &ok, 4)) break;

        } else if (hdr.op == D_CMD_CKPT_SAVE) {
            int32_t ok = -2;
            if (hdr.len >= 8) {
                uint32_t slot = 0; int32_t pos = 0;
                memcpy(&slot, p + 0, 4); memcpy(&pos, p + 4, 4);
                if (pos >= 0 && pos <= effective_max_ctx) {
                    // Ensure any prior in-flight async save finished before recycling overwritten slot pages!
                    st.sync_ckpt_save();
                    flush_dflash_k1_pending();
                    // [Slice A P1]: Stage into a local checkpoint atomically; preserve prior slot & tracker state on OOM!
                    hipStream_t ds = st.dma_stream ? st.dma_stream : s;
                    int n_pages = (pos > 0) ? ((pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;

                    DaemonCheckpoint staged;
                    staged.pos = pos;
                    bool alloc_ok = true;
                    bool dma_enqueued = false;

                    // Acquire non-KV single blocks FIRST before enqueueing any DMA!
                    std::shared_ptr<CowPageBlock> gblk_mut, hblk_mut;
                    if (st.gdn_state_slab_bytes > 0) {
                        gblk_mut = gdn_pool.acquire();
                        if (!gblk_mut || !gblk_mut->data()) alloc_ok = false;
                    }
                    if (alloc_ok) {
                        hblk_mut = lasth_pool.acquire();
                        if (!hblk_mut || !hblk_mut->data()) alloc_ok = false;
                    }

                    auto prev_fa_live  = fa_cow.live_pages;
                    auto prev_mtp_live = mtp_cow.live_pages;
                    auto prev_df_live  = df_cow.live_pages;

                    if (alloc_ok) {
                        if (st.dma_stream && st.ev_compute_ready) {
                            HIP_CHECK(hipEventRecord(st.ev_compute_ready, s));
                            HIP_CHECK(hipStreamWaitEvent(ds, st.ev_compute_ready, 0));
                        }
                        if (gblk_mut) {
                            st.snapshot_gdn_to_host_async(gblk_mut->data(), ds);
                            staged.gdn_snap_blk = std::move(gblk_mut);
                            dma_enqueued = true;
                        }
                        staged.fa_kv_pages = std::min(n_pages, st.allocated_pages);
                        if (staged.fa_kv_pages > 0 && st.fa_kv_page_all_bytes() > 0) {
                            int fa_rc = fa_cow.save_snapshot_runs(staged.fa_kv_pages, fa_pool, staged.fa_kv_snap_pages,
                                [&](int p0, int run, uint8_t * const * dst_ptrs) {
                                    st.snapshot_fa_kv_pooled_async(p0, run, dst_ptrs, ds);
                                    dma_enqueued = true;
                                });
                            if (fa_rc < 0) alloc_ok = false;
                        }
                        staged.mtp_kv_pages = mtp.loaded ? std::min(n_pages, mw.allocated_pages) : 0;
                        if (alloc_ok && mtp.loaded && staged.mtp_kv_pages > 0) {
                            int mtp_rc = mtp_cow.save_snapshot_runs(staged.mtp_kv_pages, mtp_pool, staged.mtp_kv_snap_pages,
                                [&](int p0, int run, uint8_t * const * dst_ptrs) {
                                    mw.snapshot_kv_pooled_async(p0, run, dst_ptrs, ds);
                                    dma_enqueued = true;
                                });
                            if (mtp_rc < 0) alloc_ok = false;
                        }
                        staged.df_kv_pages = df.loaded ? std::min(n_pages, (dw.kv_cap + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
                        if (alloc_ok && df.loaded && staged.df_kv_pages > 0) {
                            int df_rc = df_cow.save_snapshot_runs(staged.df_kv_pages, df_pool, staged.df_kv_snap_pages,
                                [&](int p0, int run, uint8_t * const * dst_ptrs) {
                                    dw.snapshot_kv_pooled_async(p0, run, dst_ptrs, ds);
                                    dma_enqueued = true;
                                });
                            if (df_rc < 0) alloc_ok = false;
                        }
                        if (alloc_ok) {
                            HIP_CHECK(hipMemcpyAsync(hblk_mut->data(), d_last_h, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToHost, ds));
                            staged.last_h_blk = std::move(hblk_mut);
                            dma_enqueued = true;
                        }
                    }

                    if (!alloc_ok) {
                        // Drain any partially-enqueued DMAs BEFORE staged blocks are returned to the pool!
                        if (dma_enqueued) HIP_CHECK(hipStreamSynchronize(ds));
                        fa_cow.live_pages  = std::move(prev_fa_live);
                        mtp_cow.live_pages = std::move(prev_mtp_live);
                        df_cow.live_pages  = std::move(prev_df_live);
                        fprintf(stderr, "[RDNA-DAEMON] ERROR: D_CMD_CKPT_SAVE OOM (slot=%u, pos=%d); prior slot preserved.\n", slot, pos);
                        ok = -3;
                    } else {
                        ckpts[slot] = std::move(staged);
                        if (st.dma_stream && st.ev_ckpt_save_done) {
                            HIP_CHECK(hipEventRecord(st.ev_ckpt_save_done, ds));
                            // [Slice A P1]: Immediately gate compute stream `s` on `ev_ckpt_save_done`
                            // (100% host-non-blocking, guarantees EVERY subsequent opcode — MTP2/MTP3/DFlash/Prefill/Decode — waits!)
                            HIP_CHECK(hipStreamWaitEvent(s, st.ev_ckpt_save_done, 0));
                            st.ckpt_save_inflight = true;
                        } else {
                            HIP_CHECK(hipStreamSynchronize(ds));
                        }
                        ok = 0;
                    }
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_CKPT_SAVE, &ok, 4)) break;

        } else if (hdr.op == D_CMD_CKPT_RESTORE) {
            int32_t ok = -1;
            if (hdr.len >= 8) {
                uint32_t slot = 0; int32_t pos = 0;
                memcpy(&slot, p + 0, 4); memcpy(&pos, p + 4, 4);
                st.sync_ckpt_save();
                auto it = ckpts.find(slot);
                if (it != ckpts.end() && it->second.pos == pos) {
                    if (st.gdn_state_slab_bytes > 0 && it->second.gdn_snap_blk) {
                        st.restore_gdn_from_host_async(it->second.gdn_snap_blk->data(), s);
                    }
                    if (it->second.fa_kv_pages > 0) {
                        st.ensure_pages(it->second.fa_kv_pages);
                        fa_cow.restore_snapshot_runs(it->second.fa_kv_snap_pages,
                            [&](int p0, int run, const uint8_t * const * src_ptrs) {
                                st.restore_fa_kv_pooled_async(p0, run, src_ptrs, s);
                            });
                    } else {
                        fa_cow.reset();
                    }
                    if (mtp.loaded) {
                        if (it->second.mtp_kv_pages > 0) {
                            mw.ensure_pages(it->second.mtp_kv_pages);
                            mtp_cow.restore_snapshot_runs(it->second.mtp_kv_snap_pages,
                                [&](int p0, int run, const uint8_t * const * src_ptrs) {
                                    mw.restore_kv_pooled_async(p0, run, src_ptrs, s);
                                });
                        } else {
                            mtp_cow.reset();
                        }
                    }
                    if (df.loaded) {
                        df_k1_pending = 0;
                        df_k1_buf_start = -1;
                        if (it->second.df_kv_pages > 0) {
                            df_cow.restore_snapshot_runs(it->second.df_kv_snap_pages,
                                [&](int p0, int run, const uint8_t * const * src_ptrs) {
                                    dw.restore_kv_pooled_async(p0, run, src_ptrs, s);
                                });
                        } else {
                            df_cow.reset();
                        }
                        dw.draft_kv_len = pos;
                    }
                    if (it->second.last_h_blk) {
                        HIP_CHECK(hipMemcpyAsync(d_last_h, it->second.last_h_blk->data(),
                                                 (size_t)model.n_embd * sizeof(float), hipMemcpyHostToDevice, s));
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                    ok = 0;
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_CKPT_RESTORE, &ok, 4)) break;

        } else if (hdr.op == D_CMD_CKPT_DROP) {
            int32_t ok = -2;
            if (hdr.len >= 4) {
                uint32_t slot = 0;
                memcpy(&slot, p + 0, 4);
                st.sync_ckpt_save();
                ckpts.erase(slot);
                ok = 0;
            }
            if (!daemon_write_frame(rpc_out, D_CMD_CKPT_DROP, &ok, 4)) break;

        } else if (hdr.op == D_CMD_PREFILL) {
            if (hdr.len < 12) {
                fprintf(stderr, "[RDNA-DAEMON] Truncated D_CMD_PREFILL (%u bytes)\n", hdr.len);
                break;
            }
            int32_t pos0 = 0, n_toks = 0;
            memcpy(&pos0, p + 0, 4); memcpy(&n_toks, p + 4, 4);
            bool comp_logits = (p[8] != 0);
            bool warm_mtp    = (p[9] != 0) && mtp.loaded;
            bool has_prev_h  = (p[10] != 0);
            const int32_t * toks = (const int32_t *)(p + 12);

            bool valid_req = (pos0 >= 0 && n_toks >= 0 &&
                              12ULL + (size_t)n_toks * 4ULL <= (size_t)hdr.len &&
                              (int64_t)pos0 + (int64_t)n_toks <= (int64_t)effective_max_ctx &&
                              (!df.loaded || (int64_t)pos0 + (int64_t)n_toks <= (int64_t)dw.kv_cap));
            int need_pages = valid_req ? ((pos0 + n_toks + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE + 1) : 0;
            if (valid_req && need_pages > max_pages) valid_req = false;
            if (valid_req) {
                for (int i = 0; i < n_toks; ++i) {
                    if (!valid_tok(toks[i])) { valid_req = false; break; }
                }
            }
            if (!valid_req) {
                uint8_t resp[8]; int32_t err = -2; float zms = 0.0f;
                memcpy(resp, &err, 4); memcpy(resp + 4, &zms, 4);
                if (!daemon_write_frame(rpc_out, D_CMD_PREFILL, resp, 8)) break;
                continue;
            }

            auto t0 = std::chrono::high_resolution_clock::now();
            st.wait_ckpt_save_on_compute();
            st.ensure_pages(std::min(max_pages, need_pages));
            if (mtp.loaded) mw.ensure_pages(std::min(max_pages, need_pages));

            if (n_toks > 0) {
                fa_cow.mark_written_range(pos0, n_toks, KV_PAGE_SIZE);
                if (warm_mtp) mtp_cow.mark_written_range(std::max<int32_t>(0, pos0 - 1), n_toks + 1, KV_PAGE_SIZE);
                if (df.loaded) {
                    flush_dflash_k1_pending();
                    if (pos0 < dw.draft_kv_len) dw.draft_kv_len = pos0;
                    ensure_ptoks(n_toks);
                    HIP_CHECK(hipMemcpyAsync(d_ptoks, toks, (size_t)n_toks * sizeof(int32_t), hipMemcpyHostToDevice, s));
                    int pp_chunk = std::min(dw.fc_chunk, n_toks);
                    for (int off = 0; off < n_toks; off += pp_chunk) {
                        int take = std::min(pp_chunk, n_toks - off);
                        bool is_last_chunk = (off + take >= n_toks);
                        DFlashVerifyHook phook;
                        phook.layer_to_slot = dw.h_layer_to_slot.data();
                        phook.n_capture_layers = (int)df.target_layer_ids.size();
                        phook.d_ctx_hidden = dw.d_ctx_hidden;
                        phook.capture_hidden = true;
                        dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + off, take, pos0 + off, is_last_chunk && comp_logits, nullptr, &phook);
                        df_cow.mark_written_range(pos0 + off, take, KV_PAGE_SIZE);
                        dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, take, pos0 + off, s);
                        if (is_last_chunk) {
                            HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(take - 1) * model.n_embd,
                                                     (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                        }
                    }
                } else {
                    // Bridge MTP KV across prefix/chunk boundary using saved d_last_h = h_{pos0 - 1}
                    if (warm_mtp && has_prev_h && pos0 > 0) {
                        int32_t m_tok = toks[0], m_pos = pos0 - 1;
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &m_tok, 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &m_pos, 4, hipMemcpyHostToDevice, s));
                        dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, false);
                    }

                    if (n_toks >= 4) {
                        ensure_ptoks(n_toks);
                        HIP_CHECK(hipMemcpyAsync(d_ptoks, toks, (size_t)n_toks * sizeof(int32_t), hipMemcpyHostToDevice, s));
                        int pp_chunk = std::min(512, n_toks);
                        for (int off = 0; off < n_toks; off += pp_chunk) {
                            int take = std::min(pp_chunk, n_toks - off);
                            bool is_last_chunk = (off + take >= n_toks);
                            if (warm_mtp && off > 0) {
                                int32_t m_tok = toks[off], m_pos = pos0 + off - 1;
                                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &m_tok, 4, hipMemcpyHostToDevice, s));
                                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &m_pos, 4, hipMemcpyHostToDevice, s));
                                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, false);
                            }
                            dispatch_prefill_chunk(model, st, arch, pw, d_ptoks + off, take, pos0 + off, is_last_chunk && comp_logits);
                            if (warm_mtp) {
                                int n_warm = take - 1;
                                if (n_warm > 0) {
                                    dispatch_mtp_kv_prefill_chunk(model, mtp, st, arch, pw, mw,
                                                                  d_ptoks + off + 1, toks + off + 1,
                                                                  pw.d_x, n_warm, pos0 + off);
                                }
                                HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(take - 1) * model.n_embd,
                                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                            } else if (mtp.loaded && is_last_chunk) {
                                // [P2-5]: Unconditionally update d_last_h whenever mtp.loaded (prevents stale cross-request h!)
                                HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(take - 1) * model.n_embd,
                                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                            }
                        }
                    } else if (n_toks == 3 && mw.trunk_k3_ready && !warm_mtp) {
                        // Opt #2: Logit-Free Graphed K=3 Trunk Fast Path (1x weight read, 0 output_head on toks 0..1!)
                        st.wake_cpu_moe();
                        int32_t in_pos[3] = { pos0, pos0 + 1, pos0 + 2 };
                        HIP_CHECK(hipMemcpyAsync(mw.d_toks2, toks,   12, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos, 12, hipMemcpyHostToDevice, s));
                        if (use_graph && mw.graph_k3_nologit_exec) {
                            HIP_CHECK(hipGraphLaunch(mw.graph_k3_nologit_exec, s));
                        } else {
                            dispatch_trunk_k3_verify(model, st, arch, mw, false);
                        }
                        dispatch_gdn_commit(model, st, mw, 2, s);
                        const float * x_last = mw.d_x2 + (size_t)2 * model.n_embd;
                        if (mtp.loaded) {
                            HIP_CHECK(hipMemcpyAsync(d_last_h, x_last, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                        }
                        if (comp_logits) {
                            if (model.is_minicpm5_moe) {
                                int norm_blk = (model.n_embd >= 2048) ? 512 : 256;
                                mcpm_rmsnorm_q8_fused_kernel<false><<<dim3(1, 1), norm_blk, 0, s>>>(
                                    x_last, model.output_norm, nullptr, st.d_q8_embd, model.n_embd, model.rms_eps);
                            } else {
                                dispatch_rmsnorm_fwht_q8<false>(model, x_last, model.output_norm, model.signs_embd, nullptr, st.d_rms_scale, st.d_q8_embd, 1, s);
                            }
                            dispatch_rdna_gemv<GEMV_STORE>(model.output_head, st.d_q8_embd, model, st.d_logits, nullptr, arch.cu_count, s);
                        }
                    } else {
                        // Opt #2: Logit-Free Graphed K=1 Trunk for 1..3 short delta tokens (skips 248K output_head on non-final/no-logit toks!)
                        st.wake_cpu_moe();
                        for (int idx = 0; idx < n_toks; ++idx) {
                            int32_t cur_pos = pos0 + idx;
                            int32_t cur_tok = toks[idx];
                            bool need_log = comp_logits && (idx + 1 == n_toks);
                            HIP_CHECK(hipMemcpyAsync(st.d_tok, &cur_tok, 4, hipMemcpyHostToDevice, s));
                            HIP_CHECK(hipMemcpyAsync(st.d_pos, &cur_pos, 4, hipMemcpyHostToDevice, s));
                            if (need_log) {
                                if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
                                else dispatch_forward_pass(model, st, arch, false, false, nullptr, nullptr, true);
                            } else {
                                if (use_graph && st.graph_nologit_exec) HIP_CHECK(hipGraphLaunch(st.graph_nologit_exec, s));
                                else dispatch_forward_pass(model, st, arch, false, false, nullptr, nullptr, false);
                            }
                            if (warm_mtp) {
                                if (idx + 1 < n_toks) {
                                    int32_t nt = toks[idx + 1], mp = cur_pos;
                                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &nt, 4, hipMemcpyHostToDevice, s));
                                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                                    dispatch_mtp_step(model, mtp, st, arch, mw, st.d_x, 1, false);
                                } else {
                                    HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                                }
                            } else if (mtp.loaded && idx + 1 == n_toks) {
                                // [P2-5]: Unconditionally update d_last_h whenever mtp.loaded!
                                HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                            }
                        }
                    }
                }
            }
            HIP_CHECK(hipStreamSynchronize(s));
            if (st.check_and_reset_cpu_moe_error()) {
                uint8_t resp[8]; int32_t err = -4; float zms = 0.0f;
                memcpy(resp, &err, 4); memcpy(resp + 4, &zms, 4);
                if (!daemon_write_frame(rpc_out, D_CMD_PREFILL, resp, 8)) break;
                continue;
            }
            st.flush_prefill_moe_promotions(model);
            st.flush_decode_moe_promotions(model, 16);
            float ms = (float)(std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() * 1000.0);
            uint8_t resp[8]; int32_t ok = 0;
            memcpy(resp, &ok, 4); memcpy(resp + 4, &ms, 4);
            if (!daemon_write_frame(rpc_out, D_CMD_PREFILL, resp, 8)) break;

        } else if (hdr.op == D_CMD_SAMPLE_LAST) {
            if (hdr.len < 44) break;
            SamplerConfig cfg = unpack_sampler_wire(p);
            rng.seed(cfg.seed);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 36, 4); memcpy(&nh, p + 40, 4);
            if (!daemon_valid_var_tail(hdr.len, 44, nm, 0, nh, max_mask_w, max_hist_n)) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_SAMPLE_LAST, &err, 4)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 44) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 44 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;
            int32_t tok = run_sample_single(st.d_logits, st.d_part_val, st.d_part_idx, cfg, mask, (int)nm, hids, hcnt, (int)nh, nullptr);
            if (!daemon_write_frame(rpc_out, D_CMD_SAMPLE_LAST, &tok, 4)) break;

        } else if (hdr.op == D_CMD_STEP_K1) {
            if (hdr.len < 56) break;
            int32_t in_tok = 0, pos = 0;
            memcpy(&in_tok, p + 0, 4); memcpy(&pos, p + 4, 4);
            bool save_h = (p[8] != 0);
            SamplerConfig cfg = unpack_sampler_wire(p + 12);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 48, 4); memcpy(&nh, p + 52, 4);
            if (!valid_tok(in_tok) || pos < 0 || pos >= effective_max_ctx ||
                !daemon_valid_var_tail(hdr.len, 56, nm, 0, nh, max_mask_w, max_hist_n)) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_STEP_K1, &err, 4)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 56) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 56 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            st.wait_ckpt_save_on_compute();
            st.ensure_pages(std::min(max_pages, (pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            fa_cow.mark_written_range(pos, 1, KV_PAGE_SIZE);
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &in_tok, 4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(st.d_pos, &pos,    4, hipMemcpyHostToDevice, s));
            if (df.loaded) {
                if (df_k1_pending > 0 && (pos != df_k1_buf_start + df_k1_pending || df_k1_pending >= dw.fc_chunk)) {
                    flush_dflash_k1_pending();
                }
                if (pos < dw.draft_kv_len) dw.draft_kv_len = pos;
                if (df_k1_pending == 0) df_k1_buf_start = pos;
                if (pos == dw.draft_kv_len + df_k1_pending) {
                    int32_t cap_slot = df_k1_pending;
                    HIP_CHECK(hipMemcpyAsync(st.d_step, &cap_slot, 4, hipMemcpyHostToDevice, s));
                    if (use_graph && dw.k1_graph_exec) {
                        HIP_CHECK(hipGraphLaunch(dw.k1_graph_exec, s));
                    } else {
                        DFlashK1Capture k1c;
                        k1c.layer_to_slot = dw.h_layer_to_slot.data();
                        k1c.n_capture_layers = (int)df.target_layer_ids.size();
                        k1c.max_slots = dw.fc_chunk;
                        k1c.d_ctx_hidden = dw.d_ctx_hidden;
                        dispatch_forward_pass(model, st, arch, false, false, nullptr, &k1c);
                    }
                    df_k1_pending++;
                } else {
                    if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
                    else dispatch_forward_pass(model, st, arch, false, false, nullptr);
                }
            } else {
                st.wake_cpu_moe();
                if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
                else dispatch_forward_pass(model, st, arch, false, false, nullptr);
            }
            if (save_h) HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
            int32_t tok = run_sample_single(st.d_logits, st.d_part_val, st.d_part_idx, cfg, mask, (int)nm, hids, hcnt, (int)nh, nullptr);
            if (st.check_and_reset_cpu_moe_error()) tok = -4;
            if (!daemon_write_frame(rpc_out, D_CMD_STEP_K1, &tok, 4)) break;
            // Overlap rate-limited hot-expert promotion with Python SSE streaming turnaround (completes before next RPC!)
            if (tok >= 0) st.flush_decode_moe_promotions(model);

        } else if (hdr.op == D_CMD_MTP_INIT_DRAFT) {
            if (hdr.len < 52) break;
            int32_t first_tok = 0, mtp_pos = 0;
            memcpy(&first_tok, p + 0, 4); memcpy(&mtp_pos, p + 4, 4);
            SamplerConfig cfg = unpack_sampler_wire(p + 8);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 44, 4); memcpy(&nh, p + 48, 4);
            if (!mtp.loaded || !valid_tok(first_tok) || mtp_pos < 0 || mtp_pos + 1 >= effective_max_ctx ||
                !daemon_valid_var_tail(hdr.len, 52, nm, 0, nh, max_mask_w, max_hist_n)) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_MTP_INIT_DRAFT, &err, 4)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 52) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 52 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            mw.ensure_pages(std::min(max_pages, (mtp_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            mtp_cow.mark_written_range(mtp_pos, 1, KV_PAGE_SIZE);
            HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &first_tok, 4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mtp_pos,   4, hipMemcpyHostToDevice, s));
            dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true);
            int32_t draft_tok = 0;
            if (is_fast_greedy(cfg, nm > 0)) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                draft_tok = mw.h_pair_pin[2];
                saved_q_draft.items = {{draft_tok, 1.0f}};
            } else {
                draft_tok = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft);
            }
            if (!daemon_write_frame(rpc_out, D_CMD_MTP_INIT_DRAFT, &draft_tok, 4)) break;

        } else if (hdr.op == D_CMD_MTP_VERIFY_STEP) {
            if (hdr.len < 64) break;
            int32_t cur_tok = 0, draft_tok = 0, trunk_pos = 0;
            memcpy(&cur_tok, p + 0, 4); memcpy(&draft_tok, p + 4, 4); memcpy(&trunk_pos, p + 8, 4);
            bool auto_cd = (p[12] != 0);
            SamplerConfig cfg = unpack_sampler_wire(p + 16);
            uint32_t nm0 = 0, nm1 = 0, nh = 0;
            memcpy(&nm0, p + 52, 4); memcpy(&nm1, p + 56, 4); memcpy(&nh, p + 60, 4);
            if (!mtp.loaded || !valid_tok(cur_tok) || !valid_tok(draft_tok) ||
                trunk_pos < 0 || trunk_pos + 2 >= effective_max_ctx ||
                !daemon_valid_var_tail(hdr.len, 64, nm0, nm1, nh, max_mask_w, max_hist_n)) {
                int32_t resp[4] = { -2, -1, -1, -1 };
                if (!daemon_write_frame(rpc_out, D_CMD_MTP_VERIFY_STEP, resp, 16)) break;
                continue;
            }
            const uint32_t * mask0 = (nm0 > 0) ? (const uint32_t *)(p + 64) : nullptr;
            const uint32_t * mask1 = (nm1 > 0) ? (const uint32_t *)(p + 64 + (size_t)nm0 * 4) : nullptr;
            const int32_t  * hids  = (nh  > 0) ? (const int32_t  *)(p + 64 + (size_t)(nm0 + nm1) * 4) : nullptr;
            const int32_t  * hcnt  = (nh  > 0) ? (hids + nh) : nullptr;

            int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);
            mw.ensure_pages(need_p);
            fa_cow.mark_written_range(trunk_pos, 2, KV_PAGE_SIZE);
            if (auto_cd) mtp_cow.mark_written_range(trunk_pos, 2, KV_PAGE_SIZE);

            int32_t in_toks[2] = { cur_tok, draft_tok };
            int32_t in_pos[2]  = { trunk_pos, trunk_pos + 1 };
            HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 8, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  8, hipMemcpyHostToDevice, s));
            if (use_graph && mw.graph_k2_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k2_exec, s));
            else dispatch_trunk_k2_verify(model, st, arch, mw);

            bool fast_g = is_fast_greedy(cfg, (nm0 > 0 || nm1 > 0));
            int32_t accepted = 0, tv = 0, tb = -1, next_draft = -1;
            if (fast_g) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 8, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                tv = mw.h_pair_pin[0];
                tb = mw.h_pair_pin[1];
                accepted = (tv == draft_tok) ? 1 : 0;
                if (!accepted) tb = -1;
            } else {
                if (nh > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
                    sw.upload_history(hids, hcnt, (int)nh, s);
                }
                if (nm0 > 0) sw.upload_mask(0, mask0, (int)nm0, s);
                if (nm1 > 0) sw.upload_mask(1, mask1, (int)nm1, s);
                sw.enqueue_filter_and_compact(0, mw.d_logits2,                 mw.d_pv0, mw.d_pi0, cfg, nm0 > 0, (int)nh, s);
                sw.enqueue_filter_and_compact(1, mw.d_logits2 + model.n_vocab, mw.d_pv1, mw.d_pi1, cfg, nm1 > 0, (int)nh, s);
                HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, 8, hipMemcpyDeviceToHost, s));
                if (cfg.temperature > 0.0f) {
                    HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, 8, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, 8, hipMemcpyDeviceToHost, s));
                }
                HIP_CHECK(hipStreamSynchronize(s));
                bool pre_dl = (cfg.temperature > 0.0f);
                if (pre_dl) sw.batch_download_cands(2, s);
                SparseDist p0, p1;
                int32_t arg0 = 0, arg1 = 0;
                sw.finalize_sparse_dist(0, mw.d_logits2,                 cfg, p0, arg0, s, pre_dl);
                sw.finalize_sparse_dist(1, mw.d_logits2 + model.n_vocab, cfg, p1, arg1, s, pre_dl);
                if (cfg.temperature <= 0.0f) {
                    tv = arg0;
                    if (tv == draft_tok) { accepted = 1; tb = arg1; }
                    else                 { accepted = 0; tb = -1;   }
                } else {
                    accepted = SamplerWorkspace::leviathan_verify_k2(draft_tok, saved_q_draft, p0, p1, rng, tv, tb) ? 1 : 0;
                }
            }

            bool hit_eos = is_eos_tok(tv) || (accepted && is_eos_tok(tb));
            if (auto_cd) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)accepted * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                if (hit_eos) {
                    if (accepted) {
                        dispatch_gdn_commit(model, st, mw, 1, s);
                        int32_t mt = tv, mp = trunk_pos;
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, false);
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                } else if (accepted) {
                    int32_t mt[2] = { tv, tb }, mp[2] = { trunk_pos, trunk_pos + 1 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, 8, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, 8, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp_acc_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_acc_exec, s));
                    else {
                        dispatch_gdn_commit(model, st, mw, 1, s);
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 2, true);
                    }
                    if (fast_g) {
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        next_draft = mw.h_pair_pin[2];
                        saved_q_draft.items = {{next_draft, 1.0f}};
                    } else {
                        next_draft = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft);
                    }
                } else {
                    int32_t mt = tv, mp = trunk_pos;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp_rej_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_rej_exec, s));
                    else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, true);
                    if (fast_g) {
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        next_draft = mw.h_pair_pin[2];
                        saved_q_draft.items = {{next_draft, 1.0f}};
                    } else {
                        next_draft = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft);
                    }
                }
            }

            int32_t resp[4] = { accepted, tv, tb, next_draft };
            if (!daemon_write_frame(rpc_out, D_CMD_MTP_VERIFY_STEP, resp, 16)) break;

        } else if (hdr.op == D_CMD_MTP_COMMIT_DRAFT) {
            if (hdr.len < 64) break;
            int32_t accepted = 0, tv = 0, tb = 0, trunk_pos = 0;
            memcpy(&accepted,  p + 0, 4); memcpy(&tv,        p + 4, 4);
            memcpy(&tb,        p + 8, 4); memcpy(&trunk_pos, p + 12, 4);
            bool do_draft = (p[16] != 0);
            SamplerConfig cfg = unpack_sampler_wire(p + 20);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 56, 4); memcpy(&nh, p + 60, 4);
            if (!mtp.loaded || trunk_pos < 0 || trunk_pos + 2 >= effective_max_ctx ||
                ((accepted || do_draft) && !valid_tok(tv)) ||
                (accepted && do_draft && !valid_tok(tb)) ||
                !daemon_valid_var_tail(hdr.len, 64, nm, 0, nh, max_mask_w, max_hist_n)) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_MTP_COMMIT_DRAFT, &err, 4)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 64) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 64 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            int32_t next_draft = -1;
            if (accepted || do_draft) mtp_cow.mark_written_range(trunk_pos, 2, KV_PAGE_SIZE);
            if (accepted) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + model.n_embd, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                if (do_draft) {
                    int32_t mt[2] = { tv, tb }, mp[2] = { trunk_pos, trunk_pos + 1 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, 8, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, 8, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp_acc_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_acc_exec, s));
                    else {
                        dispatch_gdn_commit(model, st, mw, 1, s);
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 2, true);
                    }
                    if (is_fast_greedy(cfg, nm > 0)) {
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        next_draft = mw.h_pair_pin[2];
                        saved_q_draft.items = {{next_draft, 1.0f}};
                    } else {
                        next_draft = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft);
                    }
                } else {
                    // Commit step-1 GDN + warm MTP slot trunk_pos only (maintains exact turn/ff_tokens invariant!)
                    dispatch_gdn_commit(model, st, mw, 1, s);
                    int32_t mt = tv, mp = trunk_pos;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                    dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, false);
                    HIP_CHECK(hipStreamSynchronize(s));
                }
            } else {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                if (do_draft) {
                    int32_t mt = tv, mp = trunk_pos;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &mt, 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp_rej_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp_rej_exec, s));
                    else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, 1, true);
                    if (is_fast_greedy(cfg, nm > 0)) {
                        HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 2, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        next_draft = mw.h_pair_pin[2];
                        saved_q_draft.items = {{next_draft, 1.0f}};
                    } else {
                        next_draft = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft);
                    }
                } else {
                    HIP_CHECK(hipStreamSynchronize(s));
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_MTP_COMMIT_DRAFT, &next_draft, 4)) break;

        } else if (hdr.op == D_CMD_MTP3_INIT_DRAFT) {
            if (hdr.len < 60) break;
            int32_t first_tok = 0, mtp_pos = 0, forced_d1 = 0;
            memcpy(&first_tok, p + 0, 4); memcpy(&mtp_pos, p + 4, 4); memcpy(&forced_d1, p + 8, 4);
            uint8_t mode = p[12];
            SamplerConfig cfg = unpack_sampler_wire(p + 16);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 52, 4); memcpy(&nh, p + 56, 4);
            bool valid_mode = (mode == 0 || mode == 1 || mode == 3 || mode == 4);
            if (!mtp.loaded || !valid_mode || !valid_tok(first_tok) ||
                (mode == 3 && !valid_tok(forced_d1)) ||
                mtp_pos < 0 || mtp_pos + 2 >= effective_max_ctx ||
                !daemon_valid_var_tail(hdr.len, 60, nm, 0, nh, max_mask_w, max_hist_n)) {
                int32_t resp[2] = { -2, -2 };
                if (!daemon_write_frame(rpc_out, D_CMD_MTP3_INIT_DRAFT, resp, 8)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 60) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 60 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            mw.ensure_pages(std::min(max_pages, (mtp_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            mtp_cow.mark_written_range(mtp_pos, 2, KV_PAGE_SIZE);
            HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &first_tok, 4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mtp_pos,   4, hipMemcpyHostToDevice, s));
            int32_t d1 = -1, d2 = -1;
            if (mode == 4) {
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, false);
                HIP_CHECK(hipStreamSynchronize(s));
            } else if (mode == 1) {
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, mw.d_mtp_draft + 0, true);
                if (is_fast_greedy(cfg, nm > 0)) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    d1 = mw.h_pair_pin[3];
                    saved_q_draft.items = {{d1, 1.0f}};
                } else {
                    d1 = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft);
                }
            } else if (mode == 3) {
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, nullptr, false);
                d1 = forced_d1;
                saved_q_draft.items = {{d1, 1.0f}};
                int32_t p2 = mtp_pos + 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &d1, 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2, 4, hipMemcpyHostToDevice, s));
                if (use_graph && mw.graph_mtp3_s2_acc0_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp3_s2_acc0_exec, s));
                else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2, 1, true, mw.d_mtp_draft + 1, true);
                if (is_fast_greedy(cfg, nm > 0)) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 4, mw.d_mtp_draft + 1, 4, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    d2 = mw.h_pair_pin[4];
                    saved_q_draft2.items = {{d2, 1.0f}};
                } else {
                    d2 = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft2);
                }
            } else if (is_fast_greedy(cfg, false)) {
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, mw.d_mtp_draft + 0, true);
                mtp_chain_draft2_setup_kernel<<<1, 1, 0, s>>>(mw.d_mtp_draft + 0, mw.d_mtp_pos2 + 0, mw.d_mtp_toks2, mw.d_mtp_pos2);
                if (use_graph && mw.graph_mtp3_s2_acc0_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp3_s2_acc0_exec, s));
                else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2, 1, true, mw.d_mtp_draft + 1, true);
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                d1 = mw.h_pair_pin[3]; d2 = mw.h_pair_pin[4];
                saved_q_draft.items  = {{d1, 1.0f}};
                saved_q_draft2.items = {{d2, 1.0f}};
            } else {
                dispatch_mtp_step(model, mtp, st, arch, mw, d_last_h, 1, true, mw.d_mtp_draft + 0, true);
                d1 = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft);
                int32_t p2 = mtp_pos + 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &d1, 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2, 4, hipMemcpyHostToDevice, s));
                if (use_graph && mw.graph_mtp3_s2_acc0_exec) HIP_CHECK(hipGraphLaunch(mw.graph_mtp3_s2_acc0_exec, s));
                else dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2, 1, true, mw.d_mtp_draft + 1, true);
                d2 = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft2);
            }
            int32_t resp[2] = { d1, d2 };
            if (!daemon_write_frame(rpc_out, D_CMD_MTP3_INIT_DRAFT, resp, 8)) break;

        } else if (hdr.op == D_CMD_MTP3_VERIFY_STEP) {
            if (hdr.len < 72) break;
            int32_t cur_tok = 0, d1 = 0, d2 = 0, trunk_pos = 0;
            memcpy(&cur_tok,   p + 0,  4); memcpy(&d1,        p + 4,  4);
            memcpy(&d2,        p + 8,  4); memcpy(&trunk_pos, p + 12, 4);
            uint8_t flags = p[16];
            bool auto_cd   = (flags & 1u) != 0;
            bool d1_forced = (flags & 2u) != 0;
            bool d2_forced = (flags & 4u) != 0;
            SamplerConfig cfg = unpack_sampler_wire(p + 20);
            uint32_t nm0 = 0, nm1 = 0, nm2 = 0, nh = 0;
            memcpy(&nm0, p + 56, 4); memcpy(&nm1, p + 60, 4);
            memcpy(&nm2, p + 64, 4); memcpy(&nh,  p + 68, 4);
            if (!mtp.loaded || !valid_tok(cur_tok) || !valid_tok(d1) || !valid_tok(d2) ||
                trunk_pos < 0 || trunk_pos + 3 >= effective_max_ctx ||
                !daemon_valid_var_tail3(hdr.len, 72, nm0, nm1, nm2, nh, max_mask_w, max_hist_n)) {
                int32_t resp[6] = { -2, -1, -1, -1, -1, -1 };
                if (!daemon_write_frame(rpc_out, D_CMD_MTP3_VERIFY_STEP, resp, 24)) break;
                continue;
            }
            const uint32_t * mask0 = (nm0 > 0) ? (const uint32_t *)(p + 72) : nullptr;
            const uint32_t * mask1 = (nm1 > 0) ? (const uint32_t *)(p + 72 + (size_t)nm0 * 4) : nullptr;
            const uint32_t * mask2 = (nm2 > 0) ? (const uint32_t *)(p + 72 + (size_t)(nm0 + nm1) * 4) : nullptr;
            const int32_t  * hids  = (nh  > 0) ? (const int32_t  *)(p + 72 + (size_t)(nm0 + nm1 + nm2) * 4) : nullptr;
            const int32_t  * hcnt  = (nh  > 0) ? (hids + nh) : nullptr;

            if (d1_forced) saved_q_draft.items  = {{d1, 1.0f}};
            if (d2_forced) saved_q_draft2.items = {{d2, 1.0f}};

            st.wait_ckpt_save_on_compute();
            int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);
            mw.ensure_pages(need_p);
            fa_cow.mark_written_range(trunk_pos, 3, KV_PAGE_SIZE);
            if (auto_cd) mtp_cow.mark_written_range(trunk_pos, 5, KV_PAGE_SIZE);

            int32_t in_toks[3] = { cur_tok, d1, d2 };
            int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
            HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, s));
            st.wake_cpu_moe();
            if (use_graph && mw.graph_k3_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, s));
            else dispatch_trunk_k3_verify(model, st, arch, mw);

            bool has_any_mask = (nm0 > 0 || nm1 > 0 || nm2 > 0);
            bool fast_g = is_fast_greedy(cfg, has_any_mask);
            int32_t n_acc = 0, t0 = 0, t1 = -1, t2 = -1, next_d1 = -1, next_d2 = -1;
            if (fast_g) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                if (st.check_and_reset_cpu_moe_error()) {
                    int32_t resp[6] = { -4, -1, -1, -1, -1, -1 };
                    if (!daemon_write_frame(rpc_out, D_CMD_MTP3_VERIFY_STEP, resp, 24)) break;
                    continue;
                }
                t0 = mw.h_pair_pin[0]; t1 = mw.h_pair_pin[1]; t2 = mw.h_pair_pin[2];
                if (t0 != d1)      { n_acc = 0; t1 = -1; t2 = -1; }
                else if (t1 != d2) { n_acc = 1; t2 = -1; }
                else               { n_acc = 2; }
            } else {
                if (nh > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
                    sw.upload_history(hids, hcnt, (int)nh, s);
                }
                if (nm0 > 0) sw.upload_mask(0, mask0, (int)nm0, s);
                if (nm1 > 0) sw.upload_mask(1, mask1, (int)nm1, s);
                if (nm2 > 0) sw.upload_mask(2, mask2, (int)nm2, s);
                sw.enqueue_filter_and_compact(0, mw.d_logits2,                     mw.d_pv0, mw.d_pi0, cfg, nm0 > 0, (int)nh, s);
                sw.enqueue_filter_and_compact(1, mw.d_logits2 + model.n_vocab,     mw.d_pv1, mw.d_pi1, cfg, nm1 > 0, (int)nh, s);
                sw.enqueue_filter_and_compact(2, mw.d_logits2 + 2 * model.n_vocab, mw.d_pv2, mw.d_pi2, cfg, nm2 > 0, (int)nh, s);
                HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, 12, hipMemcpyDeviceToHost, s));
                if (cfg.temperature > 0.0f) {
                    HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, 12, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, 12, hipMemcpyDeviceToHost, s));
                }
                HIP_CHECK(hipStreamSynchronize(s));
                if (st.check_and_reset_cpu_moe_error()) {
                    int32_t resp[6] = { -4, -1, -1, -1, -1, -1 };
                    if (!daemon_write_frame(rpc_out, D_CMD_MTP3_VERIFY_STEP, resp, 24)) break;
                    continue;
                }
                bool pre_dl = (cfg.temperature > 0.0f);
                if (pre_dl) sw.batch_download_cands(3, s);
                SparseDist p0, p1, p2;
                int32_t arg0 = 0, arg1 = 0, arg2 = 0;
                sw.finalize_sparse_dist(0, mw.d_logits2,                     cfg, p0, arg0, s, pre_dl);
                sw.finalize_sparse_dist(1, mw.d_logits2 + model.n_vocab,     cfg, p1, arg1, s, pre_dl);
                sw.finalize_sparse_dist(2, mw.d_logits2 + 2 * model.n_vocab, cfg, p2, arg2, s, pre_dl);
                if (cfg.temperature <= 0.0f) {
                    t0 = arg0;
                    if (t0 != d1) { n_acc = 0; t1 = -1; t2 = -1; }
                    else {
                        t1 = arg1;
                        if (t1 != d2) { n_acc = 1; t2 = -1; }
                        else          { n_acc = 2; t2 = arg2; }
                    }
                } else {
                    n_acc = SamplerWorkspace::leviathan_verify_k3(
                        d1, d2, saved_q_draft, saved_q_draft2, p0, p1, p2, rng, t0, t1, t2);
                }
            }

            if (auto_cd) {
                if (is_eos_tok(t0))                  { n_acc = 0; t1 = -1; t2 = -1; }
                else if (n_acc == 2 && is_eos_tok(t1)) { n_acc = 1; t2 = -1; }
                bool hit_eos = is_eos_tok(t0) || (n_acc >= 1 && is_eos_tok(t1)) || (n_acc == 2 && is_eos_tok(t2));
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                if (hit_eos) {
                    dispatch_gdn_commit(model, st, mw, n_acc, s);
                    if (n_acc > 0) {
                        int32_t mt[2] = { t0, t1 }, mp[2] = { trunk_pos, trunk_pos + 1 };
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, n_acc * 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, n_acc * 4, hipMemcpyHostToDevice, s));
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc, false);
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                } else if (fast_g) {
                    int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_acc0_exec) {
                        hipGraphExec_t ge = (n_acc == 2) ? mw.graph_mtp3_acc2_exec
                                          : ((n_acc == 1) ? mw.graph_mtp3_acc1_exec : mw.graph_mtp3_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge, s));
                    } else {
                        dispatch_mtp3_commit_and_draft_greedy(model, mtp, st, arch, mw, n_acc);
                    }
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    next_d1 = mw.h_pair_pin[3]; next_d2 = mw.h_pair_pin[4];
                    saved_q_draft.items  = {{next_d1, 1.0f}};
                    saved_q_draft2.items = {{next_d2, 1.0f}};
                } else {
                    int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_s1_acc0_exec) {
                        hipGraphExec_t ge1 = (n_acc == 2) ? mw.graph_mtp3_s1_acc2_exec
                                           : ((n_acc == 1) ? mw.graph_mtp3_s1_acc1_exec : mw.graph_mtp3_s1_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge1, s));
                    } else {
                        dispatch_gdn_commit(model, st, mw, n_acc, s);
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc + 1, true, mw.d_mtp_draft + 0, true);
                    }
                    next_d1 = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft);
                    int32_t p2 = trunk_pos + n_acc + 1;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &next_d1, 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2,      4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_s2_acc0_exec) {
                        hipGraphExec_t ge2 = (n_acc == 2) ? mw.graph_mtp3_s2_acc2_exec
                                           : ((n_acc == 1) ? mw.graph_mtp3_s2_acc1_exec : mw.graph_mtp3_s2_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge2, s));
                    } else {
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * model.n_embd, 1, true, mw.d_mtp_draft + 1, true);
                    }
                    next_d2 = run_sample_draft(cfg, nullptr, 0, hids, hcnt, (int)nh, &saved_q_draft2);
                }
            }

            int32_t resp[6] = { n_acc, t0, t1, t2, next_d1, next_d2 };
            if (!daemon_write_frame(rpc_out, D_CMD_MTP3_VERIFY_STEP, resp, 24)) break;

        } else if (hdr.op == D_CMD_MTP3_COMMIT_DRAFT) {
            if (hdr.len < 72) break;
            int32_t n_acc = 0, t0 = 0, t1 = 0, t2 = 0, trunk_pos = 0, forced_d1 = 0;
            memcpy(&n_acc,     p + 0,  4); memcpy(&t0,        p + 4,  4);
            memcpy(&t1,        p + 8,  4); memcpy(&t2,        p + 12, 4);
            memcpy(&trunk_pos, p + 16, 4); memcpy(&forced_d1, p + 20, 4);
            uint8_t mode = p[24];
            SamplerConfig cfg = unpack_sampler_wire(p + 28);
            uint32_t nm = 0, nh = 0;
            memcpy(&nm, p + 64, 4); memcpy(&nh, p + 68, 4);

            bool ok_req = mtp.loaded && (n_acc >= 0 && n_acc <= 2) && (mode <= 4) &&
                          (trunk_pos >= 0 && trunk_pos + n_acc + 2 < effective_max_ctx) &&
                          daemon_valid_var_tail(hdr.len, 72, nm, 0, nh, max_mask_w, max_hist_n);
            if (ok_req) {
                if (mode == 0) {
                    if ((n_acc >= 1 && !valid_tok(t0)) || (n_acc >= 2 && !valid_tok(t1))) ok_req = false;
                } else if (mode == 1 || mode == 3 || mode == 4) {
                    if (!valid_tok(t0) || (n_acc >= 1 && !valid_tok(t1)) || (n_acc >= 2 && !valid_tok(t2))) ok_req = false;
                }
                if ((mode == 2 || mode == 3) && !valid_tok(forced_d1)) ok_req = false;
            }
            if (!ok_req) {
                int32_t resp[2] = { -2, -2 };
                if (!daemon_write_frame(rpc_out, D_CMD_MTP3_COMMIT_DRAFT, resp, 8)) break;
                continue;
            }
            const uint32_t * mask = (nm > 0) ? (const uint32_t *)(p + 72) : nullptr;
            const int32_t  * hids = (nh > 0) ? (const int32_t  *)(p + 72 + (size_t)nm * 4) : nullptr;
            const int32_t  * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            mw.ensure_pages(std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            mtp_cow.mark_written_range(trunk_pos, 5, KV_PAGE_SIZE);
            int32_t out_d1 = -1, out_d2 = -1;
            if (mode == 0) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                dispatch_gdn_commit(model, st, mw, n_acc, s);
                if (n_acc > 0) {
                    int32_t mt[2] = { t0, t1 }, mp[2] = { trunk_pos, trunk_pos + 1 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, n_acc * 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, n_acc * 4, hipMemcpyHostToDevice, s));
                    dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc, false);
                }
                HIP_CHECK(hipStreamSynchronize(s));
            } else if (mode == 1) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                if (use_graph && mw.graph_mtp3_s1_acc0_exec) {
                    hipGraphExec_t ge1 = (n_acc == 2) ? mw.graph_mtp3_s1_acc2_exec
                                       : ((n_acc == 1) ? mw.graph_mtp3_s1_acc1_exec : mw.graph_mtp3_s1_acc0_exec);
                    HIP_CHECK(hipGraphLaunch(ge1, s));
                } else {
                    dispatch_gdn_commit(model, st, mw, n_acc, s);
                    dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc + 1, true, mw.d_mtp_draft + 0, true);
                }
                if (is_fast_greedy(cfg, nm > 0)) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 4, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    out_d1 = mw.h_pair_pin[3];
                    saved_q_draft.items = {{out_d1, 1.0f}};
                } else {
                    out_d1 = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft);
                }
            } else if (mode == 2) {
                int32_t p2 = trunk_pos + n_acc + 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &forced_d1, 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2,        4, hipMemcpyHostToDevice, s));
                if (use_graph && mw.graph_mtp3_s2_acc0_exec) {
                    hipGraphExec_t ge2 = (n_acc == 2) ? mw.graph_mtp3_s2_acc2_exec
                                       : ((n_acc == 1) ? mw.graph_mtp3_s2_acc1_exec : mw.graph_mtp3_s2_acc0_exec);
                    HIP_CHECK(hipGraphLaunch(ge2, s));
                } else {
                    dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * model.n_embd, 1, true, mw.d_mtp_draft + 1, true);
                }
                out_d1 = forced_d1;
                if (is_fast_greedy(cfg, nm > 0)) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 4, mw.d_mtp_draft + 1, 4, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    out_d2 = mw.h_pair_pin[4];
                    saved_q_draft2.items = {{out_d2, 1.0f}};
                } else {
                    out_d2 = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft2);
                }
            } else if (mode == 3) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                dispatch_gdn_commit(model, st, mw, n_acc, s);
                int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc + 1, true, nullptr, false);
                out_d1 = forced_d1;
                saved_q_draft.items = {{out_d1, 1.0f}};
                int32_t p2 = trunk_pos + n_acc + 1;
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &forced_d1, 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2,        4, hipMemcpyHostToDevice, s));
                if (use_graph && mw.graph_mtp3_s2_acc0_exec) {
                    hipGraphExec_t ge2 = (n_acc == 2) ? mw.graph_mtp3_s2_acc2_exec
                                       : ((n_acc == 1) ? mw.graph_mtp3_s2_acc1_exec : mw.graph_mtp3_s2_acc0_exec);
                    HIP_CHECK(hipGraphLaunch(ge2, s));
                } else {
                    dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * model.n_embd, 1, true, mw.d_mtp_draft + 1, true);
                }
                if (is_fast_greedy(cfg, nm > 0)) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 4, mw.d_mtp_draft + 1, 4, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    out_d2 = mw.h_pair_pin[4];
                    saved_q_draft2.items = {{out_d2, 1.0f}};
                } else {
                    out_d2 = run_sample_draft(cfg, mask, (int)nm, hids, hcnt, (int)nh, &saved_q_draft2);
                }
            } else {
                // mode == 4: commit GDN + warm all (n_acc + 1) MTP KV slots (Direct 2-token FF Injection!)
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                dispatch_gdn_commit(model, st, mw, n_acc, s);
                int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc + 1, false);
                HIP_CHECK(hipStreamSynchronize(s));
            }
            int32_t resp[2] = { out_d1, out_d2 };
            if (!daemon_write_frame(rpc_out, D_CMD_MTP3_COMMIT_DRAFT, resp, 8)) break;

        } else if (hdr.op == D_CMD_SET_DRAFT_TILES) {
            int32_t ok = -2;
            if (hdr.len >= 4) {
                uint32_t n_tiles = 0;
                memcpy(&n_tiles, p + 0, 4);
                if (!mtp.loaded || !mw.use_fr_spec) {
                    ok = 1; // FR-Spec disabled or no MTP -> benign no-op
                } else if (n_tiles > 0 && n_tiles <= (uint32_t)MTPWorkspace::DRAFT_SUB_TILES &&
                           4ULL + (size_t)n_tiles * 4ULL <= (size_t)hdr.len) {
                    const int32_t * tiles = (const int32_t *)(p + 4);
                    if (mw.set_draft_tiles(tiles, (int)n_tiles, s)) {
                        HIP_CHECK(hipStreamSynchronize(s));
                        ok = 0;
                    }
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_SET_DRAFT_TILES, &ok, 4)) break;

        } else if (hdr.op == D_CMD_TRUNK_VERIFY_K3) {
            if (hdr.len < 72) break;
            int32_t cur_tok = 0, d1 = 0, d2 = 0, trunk_pos = 0;
            memcpy(&cur_tok,   p + 0,  4); memcpy(&d1,        p + 4,  4);
            memcpy(&d2,        p + 8,  4); memcpy(&trunk_pos, p + 12, 4);
            uint8_t max_accept = p[16];
            uint8_t flags      = p[17];
            bool save_h = (flags & 1u) != 0;
            SamplerConfig cfg = unpack_sampler_wire(p + 20);
            uint32_t nm0 = 0, nm1 = 0, nm2 = 0, nh = 0;
            memcpy(&nm0, p + 56, 4); memcpy(&nm1, p + 60, 4);
            memcpy(&nm2, p + 64, 4); memcpy(&nh,  p + 68, 4);
            if (!mw.trunk_k3_ready || max_accept > 2u ||
                !valid_tok(cur_tok) || !valid_tok(d1) || !valid_tok(d2) ||
                trunk_pos < 0 || trunk_pos + 3 >= effective_max_ctx ||
                !daemon_valid_var_tail3(hdr.len, 72, nm0, nm1, nm2, nh, max_mask_w, max_hist_n)) {
                int32_t resp[4] = { -2, -1, -1, -1 };
                if (!daemon_write_frame(rpc_out, D_CMD_TRUNK_VERIFY_K3, resp, 16)) break;
                continue;
            }
            const uint32_t * mask0 = (nm0 > 0) ? (const uint32_t *)(p + 72) : nullptr;
            const uint32_t * mask1 = (nm1 > 0) ? (const uint32_t *)(p + 72 + (size_t)nm0 * 4) : nullptr;
            const uint32_t * mask2 = (nm2 > 0) ? (const uint32_t *)(p + 72 + (size_t)(nm0 + nm1) * 4) : nullptr;
            const int32_t  * hids  = (nh  > 0) ? (const int32_t  *)(p + 72 + (size_t)(nm0 + nm1 + nm2) * 4) : nullptr;
            const int32_t  * hcnt  = (nh  > 0) ? (hids + nh) : nullptr;

            st.wait_ckpt_save_on_compute();
            int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);
            fa_cow.mark_written_range(trunk_pos, 3, KV_PAGE_SIZE);

            int32_t in_toks[3] = { cur_tok, d1, d2 };
            int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
            HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, s));
            st.wake_cpu_moe();
            if (use_graph && mw.graph_k3_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, s));
            else dispatch_trunk_k3_verify(model, st, arch, mw);

            bool fast_g = is_fast_greedy(cfg, (nm0 > 0 || nm1 > 0 || nm2 > 0));
            int32_t n_acc = 0, t0 = -1, t1 = -1, t2 = -1;
            if (fast_g) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                if (st.check_and_reset_cpu_moe_error()) {
                    int32_t resp[4] = { -4, -1, -1, -1 };
                    if (!daemon_write_frame(rpc_out, D_CMD_TRUNK_VERIFY_K3, resp, 16)) break;
                    continue;
                }
                t0 = mw.h_pair_pin[0];
                if (max_accept == 0 || t0 != d1) {
                    n_acc = 0; t1 = -1; t2 = -1;
                } else {
                    t1 = mw.h_pair_pin[1];
                    if (max_accept == 1 || t1 != d2) {
                        n_acc = 1; t2 = -1;
                    } else {
                        n_acc = 2; t2 = mw.h_pair_pin[2];
                    }
                }
            } else {
                if (nh > 0 && (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f)) {
                    sw.upload_history(hids, hcnt, (int)nh, s);
                }
                if (nm0 > 0) sw.upload_mask(0, mask0, (int)nm0, s);
                if (nm1 > 0) sw.upload_mask(1, mask1, (int)nm1, s);
                if (nm2 > 0) sw.upload_mask(2, mask2, (int)nm2, s);
                sw.enqueue_filter_and_compact(0, mw.d_logits2,                     mw.d_pv0, mw.d_pi0, cfg, nm0 > 0, (int)nh, s);
                sw.enqueue_filter_and_compact(1, mw.d_logits2 + model.n_vocab,     mw.d_pv1, mw.d_pi1, cfg, nm1 > 0, (int)nh, s);
                sw.enqueue_filter_and_compact(2, mw.d_logits2 + 2 * model.n_vocab, mw.d_pv2, mw.d_pi2, cfg, nm2 > 0, (int)nh, s);
                HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, 12, hipMemcpyDeviceToHost, s));
                if (cfg.temperature > 0.0f) {
                    HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, 12, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, 12, hipMemcpyDeviceToHost, s));
                }
                HIP_CHECK(hipStreamSynchronize(s));
                if (st.check_and_reset_cpu_moe_error()) {
                    int32_t resp[4] = { -4, -1, -1, -1 };
                    if (!daemon_write_frame(rpc_out, D_CMD_TRUNK_VERIFY_K3, resp, 16)) break;
                    continue;
                }
                bool pre_dl = (cfg.temperature > 0.0f);
                if (pre_dl) sw.batch_download_cands(3, s);
                SparseDist p0, p1, p2;
                int32_t arg0 = 0, arg1 = 0, arg2 = 0;
                sw.finalize_sparse_dist(0, mw.d_logits2,                     cfg, p0, arg0, s, pre_dl);
                sw.finalize_sparse_dist(1, mw.d_logits2 + model.n_vocab,     cfg, p1, arg1, s, pre_dl);
                sw.finalize_sparse_dist(2, mw.d_logits2 + 2 * model.n_vocab, cfg, p2, arg2, s, pre_dl);
                if (cfg.temperature <= 0.0f) {
                    t0 = arg0;
                    if (max_accept == 0 || t0 != d1) { n_acc = 0; t1 = -1; t2 = -1; }
                    else {
                        t1 = arg1;
                        if (max_accept == 1 || t1 != d2) { n_acc = 1; t2 = -1; }
                        else                             { n_acc = 2; t2 = arg2; }
                    }
                } else {
                    SparseDist q1_pt{{{d1, 1.0f}}}, q2_pt{{{d2, 1.0f}}};
                    if (max_accept == 0) {
                        t0 = SamplerWorkspace::draw_from_dist(p0, rng);
                        n_acc = 0; t1 = -1; t2 = -1;
                    } else if (max_accept == 1) {
                        bool ok1 = SamplerWorkspace::leviathan_verify_k2(d1, q1_pt, p0, p1, rng, t0, t1);
                        n_acc = ok1 ? 1 : 0;
                        t2 = -1;
                    } else {
                        n_acc = SamplerWorkspace::leviathan_verify_k3(
                            d1, d2, q1_pt, q2_pt, p0, p1, p2, rng, t0, t1, t2);
                    }
                }
            }

            if (is_eos_tok(t0))                    { n_acc = 0; t1 = -1; t2 = -1; }
            else if (n_acc == 2 && is_eos_tok(t1)) { n_acc = 1; t2 = -1; }

            dispatch_gdn_commit(model, st, mw, n_acc, s);
            if (save_h) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
            }
            HIP_CHECK(hipStreamSynchronize(s));
            int32_t resp[4] = { n_acc, t0, t1, t2 };
            if (!daemon_write_frame(rpc_out, D_CMD_TRUNK_VERIFY_K3, resp, 16)) break;
            st.flush_decode_moe_promotions(model);

        } else if (hdr.op == D_CMD_DFLASH_DRAFT) {
            if (hdr.len < 16) break;
            int32_t cur_tok = 0, pos = 0;
            memcpy(&cur_tok, p + 0, 4); memcpy(&pos, p + 4, 4);
            uint8_t max_k_req = p[8];
            uint8_t adaptive  = p[9];
            uint8_t min_k_req = p[10];
            float conf_thresh = 0.08f;
            memcpy(&conf_thresh, p + 12, 4);
            if (!df.loaded || !valid_tok(cur_tok) || pos < 0 || pos + 1 >= effective_max_ctx || pos + 1 >= dw.kv_cap) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_DRAFT, &err, 4)) break;
                continue;
            }
            flush_dflash_k1_pending();
            if (dw.draft_kv_len != pos) {
                int32_t err = -3;
                if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_DRAFT, &err, 4)) break;
                continue;
            }
            DFlashConfig dcfg;
            dcfg.adaptive = (adaptive != 0);
            dcfg.conf_thresh = conf_thresh;
            dcfg.min_k = std::max(2, (int)min_k_req);
            dcfg.max_k = std::min(df.block_size, std::max(2, (int)max_k_req));
            st.wait_ckpt_save_on_compute();
            int K_draft = std::min({dcfg.max_k, df.block_size, effective_max_ctx - pos, dw.kv_cap - pos});
            std::vector<int32_t> resp(1 + std::max(0, K_draft - 1), 0);
            int K_verify = 1;
            if (K_draft > 1) {
                // [P1-3]: Mark temporary draft KV write range dirty in df_cow BEFORE mutating Draft KV!
                df_cow.mark_written_range(pos, K_draft, KV_PAGE_SIZE);
                K_verify = dispatch_dflash_draft_block(
                    model, df, pw, dw, cur_tok, pos, K_draft, dcfg, resp.data() + 1, nullptr, s);
                if (K_verify < 1) {
                    int32_t err = -2;
                    if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_DRAFT, &err, 4)) break;
                    continue;
                }
            }
            resp[0] = K_verify;
            if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_DRAFT, resp.data(), (uint32_t)(K_verify * sizeof(int32_t)))) break;

        } else if (hdr.op == D_CMD_DFLASH_VERIFY) {
            if (hdr.len < 60) break;
            int32_t cur_tok = 0, pos = 0;
            memcpy(&cur_tok, p + 0, 4); memcpy(&pos, p + 4, 4);
            uint8_t K_verify = p[8];
            uint8_t n_masks  = p[9];
            uint8_t flags    = p[10];
            bool save_h = (flags & 1u) != 0;
            SamplerConfig cfg = unpack_sampler_wire(p + 12);
            uint32_t mask_w = 0, nh = 0;
            memcpy(&mask_w, p + 48, 4); memcpy(&nh, p + 52, 4);
            bool ok_hdr = df.loaded && valid_tok(cur_tok) &&
                          K_verify >= 1 && (int)K_verify <= df.block_size &&
                          (n_masks == 0 || n_masks == K_verify) &&
                          (n_masks == 0 || mask_w <= max_mask_w) &&
                          nh <= max_hist_n &&
                          pos >= 0 && (int64_t)pos + (int64_t)K_verify <= (int64_t)effective_max_ctx &&
                          (int64_t)pos + (int64_t)K_verify <= (int64_t)dw.kv_cap;
            size_t tail_need = 60ULL + (size_t)(K_verify > 0 ? K_verify - 1 : 0) * 4ULL +
                               (size_t)n_masks * (size_t)mask_w * 4ULL + (size_t)nh * 8ULL;
            if (!ok_hdr || tail_need > (size_t)hdr.len) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_VERIFY, &err, 4)) break;
                continue;
            }
            const int32_t * draft_in = (const int32_t *)(p + 60);
            for (int i = 0; i < (int)K_verify - 1; ++i) {
                if (!valid_tok(draft_in[i])) { ok_hdr = false; break; }
            }
            if (!ok_hdr) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_VERIFY, &err, 4)) break;
                continue;
            }
            flush_dflash_k1_pending();
            if (dw.draft_kv_len != pos) {
                int32_t err = -3;
                if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_VERIFY, &err, 4)) break;
                continue;
            }
            const uint32_t * masks_base = (n_masks > 0 && mask_w > 0)
                ? (const uint32_t *)(p + 60 + (size_t)(K_verify - 1) * 4ULL) : nullptr;
            const int32_t * hids = (nh > 0)
                ? (const int32_t *)(p + 60 + (size_t)(K_verify - 1) * 4ULL + (size_t)n_masks * (size_t)mask_w * 4ULL) : nullptr;
            const int32_t * hcnt = (nh > 0) ? (hids + nh) : nullptr;

            st.wait_ckpt_save_on_compute();
            int need_p = std::min(max_pages, (pos + (int)K_verify + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);
            fa_cow.mark_written_range(pos, (int)K_verify, KV_PAGE_SIZE);
            if (K_verify > 1) dispatch_dflash_snapshot_gdn(st, dw, s);

            std::vector<int32_t> block_ids((size_t)K_verify, 0);
            block_ids[0] = cur_tok;
            for (int i = 1; i < (int)K_verify; ++i) block_ids[i] = draft_in[i - 1];
            HIP_CHECK(hipMemcpyAsync(dw.d_block_toks, block_ids.data(), (size_t)K_verify * 4, hipMemcpyHostToDevice, s));

            DFlashVerifyHook vhook;
            vhook.layer_to_slot = dw.h_layer_to_slot.data();
            vhook.n_capture_layers = (int)df.target_layer_ids.size();
            vhook.d_ctx_hidden = dw.d_ctx_hidden;
            vhook.capture_hidden = true;
            vhook.record_gdn = (K_verify > 1);
            vhook.d_rec_qkv  = dw.d_rec_qkv.data();
            vhook.d_rec_g    = dw.d_rec_g.data();
            vhook.d_rec_beta = dw.d_rec_beta.data();
            vhook.all_logits = true;
            vhook.d_verify_logits = dw.d_verify_logits;
            dispatch_prefill_chunk(model, st, arch, pw, dw.d_block_toks, (int)K_verify, pos, false, nullptr, &vhook);

            std::vector<int32_t> emitted;
            emitted.reserve((size_t)K_verify);
            bool fast_g = is_fast_greedy(cfg, n_masks > 0);
            if (fast_g) {
                dflash_logits_argmax_lse_stage1_kernel<<<dim3(256, K_verify), 256, 0, s>>>(
                    dw.d_verify_logits, model.n_vocab, dw.d_part_m, dw.d_part_l, dw.d_part_idx);
                dflash_logits_argmax_lse_stage2_kernel<<<K_verify, 256, 0, s>>>(
                    dw.d_part_m, dw.d_part_l, dw.d_part_idx, 256, dw.d_out_toks, nullptr);
                HIP_CHECK(hipMemcpyAsync(dw.h_toks_pin, dw.d_out_toks, (size_t)K_verify * 4, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                for (int i = 0; i < (int)K_verify; ++i) {
                    int32_t t_i = dw.h_toks_pin[i];
                    emitted.push_back(t_i);
                    if (i + 1 >= (int)K_verify || is_eos_tok(t_i) || t_i != draft_in[i]) break;
                }
            } else {
                bool use_pen = (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f);
                std::unordered_map<int32_t, int32_t> hmap;
                if (use_pen && nh > 0) {
                    hmap.reserve((size_t)nh + (size_t)K_verify);
                    for (uint32_t k = 0; k < nh; ++k) hmap[hids[k]] = hcnt[k];
                }
                std::vector<int32_t> cur_hids, cur_hcnts;
                for (int i = 0; i < (int)K_verify; ++i) {
                    float * row_logits = dw.d_verify_logits + (size_t)i * model.n_vocab;
                    const uint32_t * m_i = masks_base ? (masks_base + (size_t)i * (size_t)mask_w) : nullptr;
                    int cur_nh = 0;
                    if (use_pen && !hmap.empty()) {
                        cur_hids.clear(); cur_hcnts.clear();
                        cur_hids.reserve(std::min<size_t>(hmap.size(), (size_t)SamplerWorkspace::MAX_HIST));
                        cur_hcnts.reserve(std::min<size_t>(hmap.size(), (size_t)SamplerWorkspace::MAX_HIST));
                        for (const auto & kv : hmap) {
                            if ((int)cur_hids.size() >= SamplerWorkspace::MAX_HIST) break;
                            cur_hids.push_back(kv.first);
                            cur_hcnts.push_back(kv.second);
                        }
                        cur_nh = (int)cur_hids.size();
                        sw.upload_history(cur_hids.data(), cur_hcnts.data(), cur_nh, s);
                    }
                    bool has_m = (m_i != nullptr && mask_w > 0);
                    if (has_m) sw.upload_mask(0, m_i, (int)mask_w, s);
                    sw.enqueue_filter_and_compact(0, row_logits, st.d_part_val, st.d_part_idx, cfg, has_m, cur_nh, s);
                    HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    if (cfg.temperature > 0.0f) {
                        HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, sizeof(float),   hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                    SparseDist p_i;
                    int32_t arg_i = 0;
                    sw.finalize_sparse_dist(0, row_logits, cfg, p_i, arg_i, s);

                    if (cfg.temperature <= 0.0f) {
                        int32_t t_i = arg_i;
                        emitted.push_back(t_i);
                        if (i + 1 >= (int)K_verify || is_eos_tok(t_i) || t_i != draft_in[i]) break;
                    } else if (i + 1 >= (int)K_verify) {
                        int32_t t_i = SamplerWorkspace::draw_from_dist(p_i, rng);
                        emitted.push_back(t_i);
                        break;
                    } else {
                        int32_t d_cand = draft_in[i];
                        float pd = 0.0f;
                        for (const auto & kv : p_i.items) {
                            if (kv.id == d_cand) { pd = kv.val; break; }
                        }
                        float u = rng.uniform01();
                        if (pd > 0.0f && u < pd) {
                            emitted.push_back(d_cand);
                            if (is_eos_tok(d_cand)) break;
                        } else {
                            int32_t t_i = dflash_sample_residual_excl(p_i, d_cand, rng);
                            emitted.push_back(t_i);
                            break;
                        }
                    }
                    if (use_pen) hmap[emitted.back()] += 1;
                }
            }

            int produced = (int)emitted.size();
            if ((int)K_verify > 1 && produced < (int)K_verify) {
                dispatch_dflash_rollback_gdn(model, st, pw, dw, produced, (int)K_verify, s);
            }
            df_cow.mark_written_range(pos, std::max(produced, (int)K_verify), KV_PAGE_SIZE);
            dispatch_dflash_ingest_context(model, df, pw, dw, dw.d_ctx_hidden, produced, pos, s);
            if (save_h && produced > 0) {
                HIP_CHECK(hipMemcpyAsync(d_last_h, pw.d_x + (size_t)(produced - 1) * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
            }
            HIP_CHECK(hipStreamSynchronize(s));
            std::vector<int32_t> resp(1 + produced);
            resp[0] = produced;
            for (int i = 0; i < produced; ++i) resp[1 + i] = emitted[i];
            if (!daemon_write_frame(rpc_out, D_CMD_DFLASH_VERIFY, resp.data(), (uint32_t)(resp.size() * sizeof(int32_t)))) break;

        } else if (hdr.op == D_CMD_SET_ATTN_FOCUS) {
            // Wire format (v2.20.0 [P1-1]):
            //   empty (len==0) -> clear all focus spans
            //   OR header 24B: <3I3f (n_spans, layer_mask_lo, layer_mask_hi, gamma_ln, ref_len, max_boost_ln)
            //      + EITHER legacy  n_spans * 12B: <2if (start, end, boost_ln) -> min_q_pos = end
            //      + OR     v2 ext  n_spans * 16B: <3if (start, end, min_q_pos, boost_ln) with min_q_pos >= end!
            constexpr float LOG2E = 1.4426950408889634f;
            int32_t ok = -2;
            AttnFocusTable tbl{};
            if (hdr.len == 0) {
                st.set_attn_focus(tbl);
                HIP_CHECK(hipStreamSynchronize(s));
                ok = 0;
            } else if (hdr.len >= 24) {
                uint32_t n_sp = 0, m_lo = 0, m_hi = 0;
                float gamma_ln = 0.0f, ref_len = 1024.0f, max_b_ln = 0.0f;
                memcpy(&n_sp,     p + 0,  4);
                memcpy(&m_lo,     p + 4,  4);
                memcpy(&m_hi,     p + 8,  4);
                memcpy(&gamma_ln, p + 12, 4);
                memcpy(&ref_len,  p + 16, 4);
                memcpy(&max_b_ln, p + 20, 4);
                uint64_t full_mask = (uint64_t)m_lo | ((uint64_t)m_hi << 32);
                uint64_t valid_layer_mask = (st.n_fa_layers >= 64) ? ~0ULL
                    : ((st.n_fa_layers > 0) ? ((1ULL << st.n_fa_layers) - 1ULL) : 0ULL);
                bool mask_ok = ((full_mask & ~valid_layer_mask) == 0ULL) &&
                               (n_sp == 0u || full_mask != 0ULL);
                bool is_v2_span = (n_sp > 0u) && (hdr.len == 24u + n_sp * 16u);
                bool len_ok     = (hdr.len == 24u + n_sp * 12u) || is_v2_span;
                bool hdr_ok = (n_sp <= (uint32_t)RDNA_MAX_FOCUS_SPANS) &&
                              len_ok &&
                              mask_ok &&
                              std::isfinite(gamma_ln) && gamma_ln >= 0.0f && gamma_ln <= 2.0f &&
                              std::isfinite(ref_len)  && ref_len  >= 1.0f && ref_len  <= 1e7f &&
                              std::isfinite(max_b_ln) && max_b_ln >= 0.0f && max_b_ln <= 4.0f;
                if (hdr_ok) {
                    tbl.n_spans           = (int32_t)n_sp;
                    tbl.layer_mask_lo     = m_lo;
                    tbl.layer_mask_hi     = m_hi;
                    tbl.len_comp_gamma_ln = gamma_ln;
                    tbl.ref_len           = ref_len;
                    tbl.max_boost_log2    = max_b_ln * LOG2E;
                    bool spans_ok = true;
                    const uint32_t stride = is_v2_span ? 16u : 12u;
                    for (uint32_t i = 0; i < n_sp; ++i) {
                        int32_t st_pos = 0, en_pos = 0, min_q = 0;
                        float b_ln = 0.0f;
                        const uint8_t * sp_p = p + 24u + i * stride;
                        memcpy(&st_pos, sp_p + 0, 4);
                        memcpy(&en_pos, sp_p + 4, 4);
                        if (is_v2_span) {
                            memcpy(&min_q, sp_p + 8,  4);
                            memcpy(&b_ln,  sp_p + 12, 4);
                        } else {
                            min_q = en_pos;
                            memcpy(&b_ln,  sp_p + 8,  4);
                        }
                        float b_log2 = b_ln * LOG2E;
                        if (st_pos < 0 || en_pos <= st_pos || en_pos > effective_max_ctx ||
                            min_q < en_pos || min_q > effective_max_ctx ||
                            !std::isfinite(b_ln) || b_ln <= 0.0f || b_ln > 4.0f || b_ln > max_b_ln ||
                            !std::isfinite(b_log2) || b_log2 <= 0.0f) {
                            spans_ok = false;
                            break;
                        }
                        tbl.spans[i].start      = st_pos;
                        tbl.spans[i].end        = en_pos;
                        tbl.spans[i].boost_log2 = b_log2;
                        tbl.spans[i].min_q_pos  = min_q;
                    }
                    if (spans_ok) {
                        st.set_attn_focus(tbl);
                        HIP_CHECK(hipStreamSynchronize(s));
                        ok = 0;
                    }
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_SET_ATTN_FOCUS, &ok, 4)) break;

        } else if (hdr.op == D_CMD_BURST_DECODE) {
            // Opt #2: Multi-Step Unconstrained Graphed K=1 Burst Decode RPC (4..8 steps in 1 RPC!)
            // Header 56B: <2i4B (in_tok, pos0, max_steps, save_h, n_stops, flags) + 36B SamplerConfig + <2I (nh, rsv)
            // Tail: n_stops*i32 stop_ids + nh*i32 hids + nh*i32 hcnts
            if (hdr.len < 56) break;
            int32_t in_tok = 0, pos0 = 0;
            memcpy(&in_tok, p + 0, 4); memcpy(&pos0, p + 4, 4);
            uint8_t max_steps_u = p[8];
            bool save_h = (p[9] != 0);
            uint8_t n_stops = p[10];
            SamplerConfig cfg = unpack_sampler_wire(p + 12);
            uint32_t nh = 0;
            memcpy(&nh, p + 48, 4);
            size_t tail_need = 56ULL + (size_t)n_stops * 4ULL + (size_t)nh * 8ULL;
            bool ok_burst = valid_tok(in_tok) && pos0 >= 0 && pos0 < effective_max_ctx &&
                            max_steps_u >= 1 && max_steps_u <= 16 && n_stops <= 32 && nh <= max_hist_n &&
                            tail_need == (size_t)hdr.len && !df.loaded;
            const int32_t * stop_ptr = (ok_burst && n_stops > 0) ? (const int32_t *)(p + 56) : nullptr;
            const int32_t * hids_in  = (ok_burst && nh > 0) ? (const int32_t *)(p + 56 + (size_t)n_stops * 4ULL) : nullptr;
            const int32_t * hcnt_in  = (ok_burst && nh > 0) ? (hids_in + nh) : nullptr;
            if (ok_burst) {
                for (uint8_t i = 0; i < n_stops; ++i) if (!valid_tok(stop_ptr[i])) { ok_burst = false; break; }
                for (uint32_t i = 0; ok_burst && i < nh; ++i) {
                    if (!valid_tok(hids_in[i]) || hcnt_in[i] <= 0) { ok_burst = false; break; }
                }
            }
            if (!ok_burst) {
                int32_t err = -2;
                if (!daemon_write_frame(rpc_out, D_CMD_BURST_DECODE, &err, 4)) break;
                continue;
            }
            auto is_burst_stop = [&](int32_t tk) -> bool {
                if (is_eos_tok(tk)) return true;
                for (uint8_t i = 0; i < n_stops; ++i) if (stop_ptr[i] == tk) return true;
                return false;
            };

            st.wait_ckpt_save_on_compute();
            int max_steps = std::min<int>((int)max_steps_u, effective_max_ctx - pos0);
            st.ensure_pages(std::min(max_pages, (pos0 + max_steps + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            st.wake_cpu_moe();

            bool use_pen = (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f);
            std::unordered_map<int32_t, int32_t> hmap;
            if (use_pen && nh > 0) {
                hmap.reserve((size_t)nh + (size_t)max_steps);
                for (uint32_t i = 0; i < nh; ++i) hmap[hids_in[i]] = hcnt_in[i];
            }
            std::vector<int32_t> cur_hids, cur_hcnts;
            std::vector<int32_t> emitted;
            emitted.reserve((size_t)max_steps);
            int32_t cur_t = in_tok;
            int32_t cur_p = pos0;
            bool moe_err = false;
            for (int step = 0; step < max_steps; ++step) {
                fa_cow.mark_written_range(cur_p, 1, KV_PAGE_SIZE);
                HIP_CHECK(hipMemcpyAsync(st.d_tok, &cur_t, 4, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(st.d_pos, &cur_p, 4, hipMemcpyHostToDevice, s));
                if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
                else dispatch_forward_pass(model, st, arch, false, false, nullptr);
                if (save_h || mtp.loaded) {
                    HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                }
                int cur_nh = 0;
                if (use_pen && !hmap.empty()) {
                    cur_hids.clear(); cur_hcnts.clear();
                    for (const auto & kv : hmap) {
                        if ((int)cur_hids.size() >= SamplerWorkspace::MAX_HIST) break;
                        cur_hids.push_back(kv.first);
                        cur_hcnts.push_back(kv.second);
                    }
                    cur_nh = (int)cur_hids.size();
                }
                int32_t nxt = run_sample_single(
                    st.d_logits, st.d_part_val, st.d_part_idx, cfg, nullptr, 0,
                    cur_nh > 0 ? cur_hids.data() : nullptr,
                    cur_nh > 0 ? cur_hcnts.data() : nullptr, cur_nh, nullptr);
                if (st.check_and_reset_cpu_moe_error()) { moe_err = true; break; }
                emitted.push_back(nxt);
                cur_p++;
                if (is_burst_stop(nxt) || cur_p >= effective_max_ctx) break;
                if (use_pen) hmap[nxt] += 1;
                cur_t = nxt;
            }
            if (moe_err) {
                int32_t err = -4;
                if (!daemon_write_frame(rpc_out, D_CMD_BURST_DECODE, &err, 4)) break;
                continue;
            }
            std::vector<int32_t> resp(1 + emitted.size());
            resp[0] = (int32_t)emitted.size();
            for (size_t i = 0; i < emitted.size(); ++i) resp[1 + i] = emitted[i];
            if (!daemon_write_frame(rpc_out, D_CMD_BURST_DECODE, resp.data(), (uint32_t)(resp.size() * sizeof(int32_t)))) break;
            st.flush_decode_moe_promotions(model);

        } else if (hdr.op == D_CMD_BURST_MTP3) {
            // Opt #2: Multi-Step Unconstrained Graphed MTP3 Burst RPC (up to 8 verify+draft steps in 1 RPC!)
            // Header 64B: <4i4B (cur_tok, d1, d2, trunk_pos, max_steps, max_toks_out, n_stops, flags) + 36B SamplerConfig + <2I (nh, rsv)
            // Tail: n_stops*i32 stop_ids + nh*i32 hids + nh*i32 hcnts
            // Response: <6i (steps_done, acc1_cnt, acc2_cnt, next_d1, next_d2, n_emitted) + n_emitted*i32 emitted
            if (hdr.len < 64) break;
            int32_t cur_tok = 0, d1 = 0, d2 = 0, trunk_pos = 0;
            memcpy(&cur_tok,   p + 0,  4); memcpy(&d1,        p + 4,  4);
            memcpy(&d2,        p + 8,  4); memcpy(&trunk_pos, p + 12, 4);
            uint8_t max_steps_u = p[16];
            uint8_t max_toks_u  = p[17];
            uint8_t n_stops     = p[18];
            SamplerConfig cfg = unpack_sampler_wire(p + 20);
            uint32_t nh = 0;
            memcpy(&nh, p + 56, 4);
            size_t tail_need = 64ULL + (size_t)n_stops * 4ULL + (size_t)nh * 8ULL;
            bool ok_bm3 = mtp.loaded && valid_tok(cur_tok) && valid_tok(d1) && valid_tok(d2) &&
                          trunk_pos >= 0 && (int64_t)trunk_pos + 3 < (int64_t)effective_max_ctx &&
                          max_steps_u >= 1 && max_steps_u <= 8 && max_toks_u >= 1 && max_toks_u <= 24 &&
                          n_stops <= 32 && nh <= max_hist_n && tail_need == (size_t)hdr.len;
            const int32_t * stop_ptr = (ok_bm3 && n_stops > 0) ? (const int32_t *)(p + 64) : nullptr;
            const int32_t * hids_in  = (ok_bm3 && nh > 0) ? (const int32_t *)(p + 64 + (size_t)n_stops * 4ULL) : nullptr;
            const int32_t * hcnt_in  = (ok_bm3 && nh > 0) ? (hids_in + nh) : nullptr;
            if (ok_bm3) {
                for (uint8_t i = 0; i < n_stops; ++i) if (!valid_tok(stop_ptr[i])) { ok_bm3 = false; break; }
                for (uint32_t i = 0; ok_bm3 && i < nh; ++i) {
                    if (!valid_tok(hids_in[i]) || hcnt_in[i] <= 0) { ok_bm3 = false; break; }
                }
            }
            if (!ok_bm3) {
                int32_t resp[6] = { -2, 0, 0, -1, -1, 0 };
                if (!daemon_write_frame(rpc_out, D_CMD_BURST_MTP3, resp, 24)) break;
                continue;
            }
            auto is_burst_stop = [&](int32_t tk) -> bool {
                if (is_eos_tok(tk)) return true;
                for (uint8_t i = 0; i < n_stops; ++i) if (stop_ptr[i] == tk) return true;
                return false;
            };

            st.wait_ckpt_save_on_compute();
            bool use_pen = (cfg.rep_penalty != 1.0f || cfg.freq_penalty != 0.0f || cfg.pres_penalty != 0.0f);
            std::unordered_map<int32_t, int32_t> hmap;
            if (use_pen && nh > 0) {
                hmap.reserve((size_t)nh + (size_t)max_toks_u);
                for (uint32_t i = 0; i < nh; ++i) hmap[hids_in[i]] = hcnt_in[i];
            }
            std::vector<int32_t> cur_hids, cur_hcnts;
            std::vector<int32_t> emitted;
            emitted.reserve((size_t)max_toks_u);
            int32_t steps_done = 0, acc1_cnt = 0, acc2_cnt = 0;
            int32_t next_d1 = -1, next_d2 = -1;
            bool moe_err = false;
            bool fast_g = is_fast_greedy(cfg, false);

            for (int step = 0; step < (int)max_steps_u; ++step) {
                int rem_out = (int)max_toks_u - (int)emitted.size();
                if (rem_out <= 0 || trunk_pos + 3 >= effective_max_ctx) break;
                int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
                st.ensure_pages(need_p);
                mw.ensure_pages(need_p);
                fa_cow.mark_written_range(trunk_pos, 3, KV_PAGE_SIZE);
                mtp_cow.mark_written_range(trunk_pos, 5, KV_PAGE_SIZE);

                int32_t in_toks[3] = { cur_tok, d1, d2 };
                int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, s));
                HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, s));
                st.wake_cpu_moe();
                if (use_graph && mw.graph_k3_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, s));
                else dispatch_trunk_k3_verify(model, st, arch, mw);

                int32_t n_acc = 0, t0 = 0, t1 = -1, t2 = -1;
                int cur_nh = 0;
                if (fast_g) {
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    if (st.check_and_reset_cpu_moe_error()) { moe_err = true; break; }
                    t0 = mw.h_pair_pin[0]; t1 = mw.h_pair_pin[1]; t2 = mw.h_pair_pin[2];
                    if (t0 != d1)      { n_acc = 0; t1 = -1; t2 = -1; }
                    else if (t1 != d2) { n_acc = 1; t2 = -1; }
                    else               { n_acc = 2; }
                } else {
                    if (use_pen && !hmap.empty()) {
                        cur_hids.clear(); cur_hcnts.clear();
                        for (const auto & kv : hmap) {
                            if ((int)cur_hids.size() >= SamplerWorkspace::MAX_HIST) break;
                            cur_hids.push_back(kv.first);
                            cur_hcnts.push_back(kv.second);
                        }
                        cur_nh = (int)cur_hids.size();
                        sw.upload_history(cur_hids.data(), cur_hcnts.data(), cur_nh, s);
                    }
                    sw.enqueue_filter_and_compact(0, mw.d_logits2,                     mw.d_pv0, mw.d_pi0, cfg, false, cur_nh, s);
                    sw.enqueue_filter_and_compact(1, mw.d_logits2 + model.n_vocab,     mw.d_pv1, mw.d_pi1, cfg, false, cur_nh, s);
                    sw.enqueue_filter_and_compact(2, mw.d_logits2 + 2 * model.n_vocab, mw.d_pv2, mw.d_pi2, cfg, false, cur_nh, s);
                    HIP_CHECK(hipMemcpyAsync(sw.h_arg2, sw.d_arg2, 12, hipMemcpyDeviceToHost, s));
                    if (cfg.temperature > 0.0f) {
                        HIP_CHECK(hipMemcpyAsync(sw.h_max2, sw.d_max2, 12, hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipMemcpyAsync(sw.h_cnt2, sw.d_cnt2, 12, hipMemcpyDeviceToHost, s));
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                    if (st.check_and_reset_cpu_moe_error()) { moe_err = true; break; }
                    bool pre_dl = (cfg.temperature > 0.0f);
                    if (pre_dl) sw.batch_download_cands(3, s);
                    SparseDist p0, p1, p2;
                    int32_t arg0 = 0, arg1 = 0, arg2 = 0;
                    sw.finalize_sparse_dist(0, mw.d_logits2,                     cfg, p0, arg0, s, pre_dl);
                    sw.finalize_sparse_dist(1, mw.d_logits2 + model.n_vocab,     cfg, p1, arg1, s, pre_dl);
                    sw.finalize_sparse_dist(2, mw.d_logits2 + 2 * model.n_vocab, cfg, p2, arg2, s, pre_dl);
                    if (cfg.temperature <= 0.0f) {
                        t0 = arg0;
                        if (t0 != d1) { n_acc = 0; t1 = -1; t2 = -1; }
                        else {
                            t1 = arg1;
                            if (t1 != d2) { n_acc = 1; t2 = -1; }
                            else          { n_acc = 2; t2 = arg2; }
                        }
                    } else {
                        n_acc = SamplerWorkspace::leviathan_verify_k3(
                            d1, d2, saved_q_draft, saved_q_draft2, p0, p1, p2, rng, t0, t1, t2);
                    }
                }

                // Truncate bundle at rem_out or stop token BEFORE committing GDN/MTP so GPU state stays exact!
                if (rem_out == 1)                { n_acc = 0; t1 = -1; t2 = -1; }
                else if (rem_out == 2 && n_acc == 2) { n_acc = 1; t2 = -1; }
                if (is_burst_stop(t0))                   { n_acc = 0; t1 = -1; t2 = -1; }
                else if (n_acc == 2 && is_burst_stop(t1)) { n_acc = 1; t2 = -1; }

                steps_done++;
                if (n_acc >= 1) acc1_cnt++;
                if (n_acc == 2) acc2_cnt++;
                int32_t bundle[3] = { t0, t1, t2 };
                int b_len = n_acc + 1;
                bool hit_stop = false;
                for (int k = 0; k < b_len; ++k) {
                    emitted.push_back(bundle[k]);
                    if (use_pen) hmap[bundle[k]] += 1;
                    if (is_burst_stop(bundle[k])) hit_stop = true;
                }
                bool hit_lim = ((int)emitted.size() >= (int)max_toks_u) || (trunk_pos + b_len + 3 >= effective_max_ctx);
                HIP_CHECK(hipMemcpyAsync(d_last_h, mw.d_x2 + (size_t)n_acc * model.n_embd,
                                         (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                if (hit_stop || hit_lim) {
                    dispatch_gdn_commit(model, st, mw, n_acc, s);
                    if (n_acc > 0) {
                        int32_t mt[2] = { t0, t1 }, mp[2] = { trunk_pos, trunk_pos + 1 };
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, n_acc * 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, n_acc * 4, hipMemcpyHostToDevice, s));
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc, false);
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                    next_d1 = -1; next_d2 = -1;
                    break;
                } else if (fast_g) {
                    int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_acc0_exec) {
                        hipGraphExec_t ge = (n_acc == 2) ? mw.graph_mtp3_acc2_exec
                                          : ((n_acc == 1) ? mw.graph_mtp3_acc1_exec : mw.graph_mtp3_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge, s));
                    } else {
                        dispatch_mtp3_commit_and_draft_greedy(model, mtp, st, arch, mw, n_acc);
                    }
                    HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin + 3, mw.d_mtp_draft, 8, hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    next_d1 = mw.h_pair_pin[3]; next_d2 = mw.h_pair_pin[4];
                    saved_q_draft.items  = {{next_d1, 1.0f}};
                    saved_q_draft2.items = {{next_d2, 1.0f}};
                } else {
                    int32_t mt[3] = { t0, t1, t2 }, mp[3] = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, mt, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  mp, (n_acc + 1) * 4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_s1_acc0_exec) {
                        hipGraphExec_t ge1 = (n_acc == 2) ? mw.graph_mtp3_s1_acc2_exec
                                           : ((n_acc == 1) ? mw.graph_mtp3_s1_acc1_exec : mw.graph_mtp3_s1_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge1, s));
                    } else {
                        dispatch_gdn_commit(model, st, mw, n_acc, s);
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_x2, n_acc + 1, true, mw.d_mtp_draft + 0, true);
                    }
                    next_d1 = run_sample_draft(cfg, nullptr, 0, cur_nh > 0 ? cur_hids.data() : nullptr,
                                               cur_nh > 0 ? cur_hcnts.data() : nullptr, cur_nh, &saved_q_draft);
                    int32_t p2 = trunk_pos + n_acc + 1;
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &next_d1, 4, hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &p2,      4, hipMemcpyHostToDevice, s));
                    if (use_graph && mw.graph_mtp3_s2_acc0_exec) {
                        hipGraphExec_t ge2 = (n_acc == 2) ? mw.graph_mtp3_s2_acc2_exec
                                           : ((n_acc == 1) ? mw.graph_mtp3_s2_acc1_exec : mw.graph_mtp3_s2_acc0_exec);
                        HIP_CHECK(hipGraphLaunch(ge2, s));
                    } else {
                        dispatch_mtp_step(model, mtp, st, arch, mw, mw.d_mtp_x2 + (size_t)n_acc * model.n_embd, 1, true, mw.d_mtp_draft + 1, true);
                    }
                    next_d2 = run_sample_draft(cfg, nullptr, 0, cur_nh > 0 ? cur_hids.data() : nullptr,
                                               cur_nh > 0 ? cur_hcnts.data() : nullptr, cur_nh, &saved_q_draft2);
                }
                trunk_pos += b_len;
                cur_tok = bundle[b_len - 1];
                d1 = next_d1; d2 = next_d2;
            }
            if (moe_err) {
                int32_t resp[6] = { -4, 0, 0, -1, -1, 0 };
                if (!daemon_write_frame(rpc_out, D_CMD_BURST_MTP3, resp, 24)) break;
                continue;
            }
            std::vector<int32_t> resp(6 + emitted.size());
            resp[0] = steps_done; resp[1] = acc1_cnt; resp[2] = acc2_cnt;
            resp[3] = next_d1; resp[4] = next_d2; resp[5] = (int32_t)emitted.size();
            for (size_t i = 0; i < emitted.size(); ++i) resp[6 + i] = emitted[i];
            if (!daemon_write_frame(rpc_out, D_CMD_BURST_MTP3, resp.data(), (uint32_t)(resp.size() * sizeof(int32_t)))) break;
            st.flush_decode_moe_promotions(model);

        } else if (hdr.op == D_CMD_GET_LOGITS) {
            std::vector<float> h_logits((size_t)model.n_vocab);
            HIP_CHECK(hipMemcpyAsync(h_logits.data(), st.d_logits, (size_t)model.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_CHECK(hipStreamSynchronize(s));
            if (!daemon_write_frame(rpc_out, D_CMD_GET_LOGITS, h_logits.data(), (uint32_t)(h_logits.size() * sizeof(float)))) break;

        } else if (hdr.op == D_CMD_SHUTDOWN) {
            st.sync_ckpt_save();
            int32_t ok = 0;
            daemon_write_frame(rpc_out, D_CMD_SHUTDOWN, &ok, 4);
            break;
        } else {
            fprintf(stderr, "[RDNA-DAEMON] Unknown opcode %u\n", hdr.op);
            break;
        }
    }

    st.sync_ckpt_save();
    ckpts.clear();
    fa_cow.reset();
    mtp_cow.reset();
    df_cow.reset();
    if (d_ptoks)  HIP_CHECK(hipFree(d_ptoks));
    if (d_last_h) HIP_CHECK(hipFree(d_last_h));
    fprintf(stderr,
            "[RDNA-DAEMON] Telemetry: sampler(samples=%llu, overflows=%llu [%.3f%%], avg_cands=%.1f, max_cands=%u) | "
            "cow_kv(save_shared=%llu/%llu pages, restore_skipped=%llu/%llu pages)\n",
            (unsigned long long)sw.telemetry.total_samples,
            (unsigned long long)sw.telemetry.overflow_count,
            sw.telemetry.overflow_rate() * 100.0,
            sw.telemetry.avg_cands(),
            (unsigned)sw.telemetry.max_cands_seen,
            (unsigned long long)fa_cow.stats.pages_shared_on_save,
            (unsigned long long)(fa_cow.stats.pages_shared_on_save + fa_cow.stats.pages_copied_on_save),
            (unsigned long long)fa_cow.stats.pages_skipped_on_restore,
            (unsigned long long)(fa_cow.stats.pages_skipped_on_restore + fa_cow.stats.pages_copied_on_restore));
    fprintf(stderr, "[RDNA-DAEMON] Exiting cleanly.\n");
    return 0;
}
