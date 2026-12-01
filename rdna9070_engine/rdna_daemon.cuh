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
};

struct DaemonHdr {
    uint32_t op;
    uint32_t len;
};

struct DaemonCheckpoint {
    int32_t pos = 0;
    int32_t fa_kv_pages = 0;
    int32_t mtp_kv_pages = 0;
    std::vector<uint8_t> gdn_snap;
    std::vector<uint8_t> fa_kv_snap;
    std::vector<uint8_t> mtp_kv_snap;
    std::vector<float>   last_h;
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

static int run_daemon_loop(
        FILE * rpc_in, FILE * rpc_out,
        const RDNAModel & model, const RDNAMTPModel & mtp,
        InferenceState & st, const RDNAArchInfo & arch,
        const std::string & pp_mode_str, bool use_graph, int max_pages, int effective_max_ctx,
        bool use_fr_spec = true) {
    hipStream_t s = st.stream;

    // Persistent workspaces allocated ONCE for entire daemon lifetime (0 per-request hipMalloc!)
    PrefillWorkspace pw;
    pw.init(model, s, arch, 512, pp_mode_str);
    fprintf(stderr, "[RDNA-DAEMON] PrefillWorkspace ready: backend=%s, scratch=%.2f MiB\n",
            prefill_backend_name(pw.backend), pw.total_bytes / (1024.0 * 1024.0));

    MTPWorkspace mw;
    if (mtp.loaded) {
        mw.init(model, st.n_gdn_layers, std::max(64, st.allocated_pages), max_pages, st.kv_page_bytes(), use_fr_spec);
        if (use_graph) {
            capture_trunk_k2_graph(model, st, arch, mw);
            capture_mtp_graphs(model, mtp, st, arch, mw);
            capture_trunk_k3_graph(model, st, arch, mw);
            capture_mtp3_graphs(model, mtp, st, arch, mw);
        }
        fprintf(stderr, "[RDNA-DAEMON] MTP2+MTP3 ready (graph=%d, fr_spec=%d[%d/%d], max_pages=%d)\n",
                (int)use_graph, (int)mw.use_fr_spec,
                mw.use_fr_spec ? MTPWorkspace::DRAFT_SUB_VOCAB : model.n_vocab, model.n_vocab, max_pages);
    } else {
        mw.init_trunk_verify_only(model, st.n_gdn_layers);
        if (use_graph) {
            capture_trunk_k3_graph(model, st, arch, mw);
        }
        fprintf(stderr, "[RDNA-DAEMON] Trunk-K3 N-gram Spec ready (graph=%d, scratch=%.2f MiB)\n",
                (int)use_graph, mw.slab_bytes / (1024.0 * 1024.0));
    }

    // Capture K=1 decode graph with do_argmax=false so sampler/grammar can pick ANY token!
    if (use_graph) {
        capture_decode_graph(model, st, arch, false, false);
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

    std::unordered_map<uint32_t, DaemonCheckpoint> ckpts;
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
            uint8_t resp[44];
            int32_t vals[8] = {
                model.n_vocab, model.n_embd, model.n_layer,
                model.eos_token_id, model.eot_token_id,
                mtp.loaded ? 1 : 0, (int32_t)st.kv_mode, effective_max_ctx
            };
            uint64_t gdn_b = (uint64_t)st.gdn_state_slab_bytes;
            // Capability bits (v2.15.0): bit0=full_kv_ckpt, bit1=trunk_k3, bit2=ckpt_drop, bit3=cpu_embd
            uint32_t caps = 1u | (mw.trunk_k3_ready ? 2u : 0u) | 4u | (model.token_embd_on_host ? 8u : 0u);
            memcpy(resp, vals, 32);
            memcpy(resp + 32, &gdn_b, 8);
            memcpy(resp + 40, &caps, 4);
            if (!daemon_write_frame(rpc_out, D_CMD_INFO, resp, 44)) break;

        } else if (hdr.op == D_CMD_RESET) {
            st.reset(model);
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
                    HIP_CHECK(hipStreamSynchronize(s));
                    DaemonCheckpoint & ck = ckpts[slot];
                    ck.pos = pos;
                    int n_pages = (pos > 0) ? ((pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
                    st.snapshot_gdn_to_host(ck.gdn_snap);
                    ck.fa_kv_pages = std::min(n_pages, st.allocated_pages);
                    st.snapshot_fa_kv_to_host(ck.fa_kv_pages, ck.fa_kv_snap);
                    ck.mtp_kv_pages = mtp.loaded ? std::min(n_pages, mw.allocated_pages) : 0;
                    if (mtp.loaded) mw.snapshot_kv_to_host(ck.mtp_kv_pages, ck.mtp_kv_snap);
                    else ck.mtp_kv_snap.clear();
                    ck.last_h.resize(model.n_embd);
                    HIP_CHECK(hipMemcpy(ck.last_h.data(), d_last_h, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToHost));
                    ok = 0;
                }
            }
            if (!daemon_write_frame(rpc_out, D_CMD_CKPT_SAVE, &ok, 4)) break;

        } else if (hdr.op == D_CMD_CKPT_RESTORE) {
            int32_t ok = -1;
            if (hdr.len >= 8) {
                uint32_t slot = 0; int32_t pos = 0;
                memcpy(&slot, p + 0, 4); memcpy(&pos, p + 4, 4);
                auto it = ckpts.find(slot);
                if (it != ckpts.end() && it->second.pos == pos) {
                    st.restore_gdn_from_host(it->second.gdn_snap);
                    if (it->second.fa_kv_pages > 0) {
                        st.restore_fa_kv_from_host(it->second.fa_kv_pages, it->second.fa_kv_snap);
                    }
                    if (mtp.loaded && it->second.mtp_kv_pages > 0) {
                        mw.restore_kv_from_host(it->second.mtp_kv_pages, it->second.mtp_kv_snap, s);
                    }
                    HIP_CHECK(hipMemcpyAsync(d_last_h, it->second.last_h.data(), (size_t)model.n_embd * sizeof(float), hipMemcpyHostToDevice, s));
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
                              (int64_t)pos0 + (int64_t)n_toks <= (int64_t)effective_max_ctx);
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
            st.ensure_pages(std::min(max_pages, need_pages));
            if (mtp.loaded) mw.ensure_pages(std::min(max_pages, need_pages));

            if (n_toks > 0) {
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
                        }
                    }
                } else {
                    // Fast graphed token-by-token prefill for short deltas (1..31 toks) & ff_tokens!
                    for (int idx = 0; idx < n_toks; ++idx) {
                        int32_t cur_pos = pos0 + idx;
                        int32_t cur_tok = toks[idx];
                        HIP_CHECK(hipMemcpyAsync(st.d_tok, &cur_tok, 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(st.d_pos, &cur_pos, 4, hipMemcpyHostToDevice, s));
                        if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
                        else dispatch_forward_pass(model, st, arch, false, false, nullptr);
                        if (warm_mtp) {
                            if (idx + 1 < n_toks) {
                                int32_t nt = toks[idx + 1], mp = cur_pos;
                                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_toks2, &nt, 4, hipMemcpyHostToDevice, s));
                                HIP_CHECK(hipMemcpyAsync(mw.d_mtp_pos2,  &mp, 4, hipMemcpyHostToDevice, s));
                                dispatch_mtp_step(model, mtp, st, arch, mw, st.d_x, 1, false);
                            } else {
                                HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
                            }
                        }
                    }
                }
            }
            HIP_CHECK(hipStreamSynchronize(s));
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

            st.ensure_pages(std::min(max_pages, (pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE));
            HIP_CHECK(hipMemcpyAsync(st.d_tok, &in_tok, 4, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(st.d_pos, &pos,    4, hipMemcpyHostToDevice, s));
            if (use_graph && st.graph_exec) HIP_CHECK(hipGraphLaunch(st.graph_exec, s));
            else dispatch_forward_pass(model, st, arch, false, false, nullptr);
            if (save_h) HIP_CHECK(hipMemcpyAsync(d_last_h, st.d_x, (size_t)model.n_embd * sizeof(float), hipMemcpyDeviceToDevice, s));
            int32_t tok = run_sample_single(st.d_logits, st.d_part_val, st.d_part_idx, cfg, mask, (int)nm, hids, hcnt, (int)nh, nullptr);
            if (!daemon_write_frame(rpc_out, D_CMD_STEP_K1, &tok, 4)) break;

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

            int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);
            mw.ensure_pages(need_p);

            int32_t in_toks[3] = { cur_tok, d1, d2 };
            int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
            HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, s));
            if (use_graph && mw.graph_k3_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, s));
            else dispatch_trunk_k3_verify(model, st, arch, mw);

            bool has_any_mask = (nm0 > 0 || nm1 > 0 || nm2 > 0);
            bool fast_g = is_fast_greedy(cfg, has_any_mask);
            int32_t n_acc = 0, t0 = 0, t1 = -1, t2 = -1, next_d1 = -1, next_d2 = -1;
            if (fast_g) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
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

            int need_p = std::min(max_pages, (trunk_pos + 16 + KV_PAGE_SIZE) / KV_PAGE_SIZE);
            st.ensure_pages(need_p);

            int32_t in_toks[3] = { cur_tok, d1, d2 };
            int32_t in_pos[3]  = { trunk_pos, trunk_pos + 1, trunk_pos + 2 };
            HIP_CHECK(hipMemcpyAsync(mw.d_toks2, in_toks, 12, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipMemcpyAsync(mw.d_pos2,  in_pos,  12, hipMemcpyHostToDevice, s));
            if (use_graph && mw.graph_k3_exec) HIP_CHECK(hipGraphLaunch(mw.graph_k3_exec, s));
            else dispatch_trunk_k3_verify(model, st, arch, mw);

            bool fast_g = is_fast_greedy(cfg, (nm0 > 0 || nm1 > 0 || nm2 > 0));
            int32_t n_acc = 0, t0 = -1, t1 = -1, t2 = -1;
            if (fast_g) {
                HIP_CHECK(hipMemcpyAsync(mw.h_pair_pin, mw.d_verify_out, 12, hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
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

        } else if (hdr.op == D_CMD_GET_LOGITS) {
            std::vector<float> h_logits((size_t)model.n_vocab);
            HIP_CHECK(hipMemcpyAsync(h_logits.data(), st.d_logits, (size_t)model.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_CHECK(hipStreamSynchronize(s));
            if (!daemon_write_frame(rpc_out, D_CMD_GET_LOGITS, h_logits.data(), (uint32_t)(h_logits.size() * sizeof(float)))) break;

        } else if (hdr.op == D_CMD_SHUTDOWN) {
            int32_t ok = 0;
            daemon_write_frame(rpc_out, D_CMD_SHUTDOWN, &ok, 4);
            break;
        } else {
            fprintf(stderr, "[RDNA-DAEMON] Unknown opcode %u\n", hdr.op);
            break;
        }
    }

    if (d_ptoks)  HIP_CHECK(hipFree(d_ptoks));
    if (d_last_h) HIP_CHECK(hipFree(d_last_h));
    fprintf(stderr, "[RDNA-DAEMON] Exiting cleanly.\n");
    return 0;
}
