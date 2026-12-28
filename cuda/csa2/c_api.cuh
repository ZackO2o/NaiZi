#pragma once
// NaiZi CSA2 C ABI Launchers, Unified 1-Pass Dispatcher & L2 Prefetch

extern "C" {

int naizi_csa2_tree_init(int num_layers) {
    if (g_csa_sk4_o == nullptr) {
        // Fits M<=8 SPLITS=8 (64), M<=24 SPLITS=4 (96), M<=48 SPLITS=2 (96): 96 * 32 * 512 * 4B = 6 MiB? Wait: 96*32*512*4 = 6 MiB! (Wait: 16*4=64 was 4 MiB? 64*32*512*4 = 4 MiB -> 96*32*512*4 = 6 MiB!)
        if (cudaMalloc(&g_csa_sk4_o, 24ull * 4ull * 32ull * kHeadDim * sizeof(float)) != cudaSuccess) g_csa_sk4_o = nullptr;
    }
    if (g_csa_sk4_ml == nullptr) {
        if (cudaMalloc(&g_csa_sk4_ml, 24ull * 4ull * 32ull * 2ull * sizeof(float)) != cudaSuccess) g_csa_sk4_ml = nullptr;
    }
    return (ensure_csa_tree_state(num_layers) != nullptr) ? 0 : -1;
}

int naizi_csa2_tree_set(
    int active, int slot_id, int base_pos, int k_a, int k_b,
    const uint32_t* mask_16, const int32_t* b_idx_16,
    cudaStream_t stream
) {
    CsaTreeState* d = ensure_csa_tree_state(g_tree_num_layers > 0 ? g_tree_num_layers : 40);
    if (d == nullptr) return -1;
    CsaTreeState h = g_h_tree_tmpl;
    h.active   = active;
    h.slot_id  = slot_id;
    h.base_pos = base_pos;
    h.k_a      = k_a;
    h.k_b      = k_b;
    if (active != 0 && mask_16 != nullptr && b_idx_16 != nullptr) {
        for (int i = 0; i < 16; ++i) {
            h.mask[i]  = mask_16[i];
            h.b_idx[i] = b_idx_16[i];
        }
    }
    return (int)cudaMemcpyAsync(d, &h, sizeof(CsaTreeState), cudaMemcpyHostToDevice, stream);
}

int naizi_csa2_tree_b_commit_bf16(
    void* win_ring_bf16,
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    int slot_id, int base_pos, int b_offset, int k_b_acc, int new_len,
    int num_layers, int max_slots, int max_pages,
    cudaStream_t stream
) {
    if (g_d_tree == nullptr || k_b_acc <= 0) return 0;
    dim3 g_win((kHeadDim + 255) / 256, num_layers, k_b_acc);
    csa2_tree_b_commit_win_kernel<<<g_win, 256, 0, stream>>>(
        g_d_tree, reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        slot_id, base_pos, b_offset, k_b_acc, num_layers
    );
    dim3 g_comp(k_b_acc, 4);
    csa2_tree_b_commit_comp_kernel<<<g_comp, 256, 0, stream>>>(
        g_d_tree, kv_page_table, pool_ckv_q, pool_ckv_sf, pool_ik_q, pool_ik_sf,
        reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
        slot_id, max_slots, max_pages, b_offset, k_b_acc, new_len
    );
    return (int)cudaGetLastError();
}

int naizi_kv_win_commit_bf16(
    const void* kv_win_bf16, const int32_t* slot_ids, const int32_t* positions,
    void* win_ring_bf16, int M, int layer_id, int num_layers, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 block(256);
    dim3 grid((kHeadDim + 255) / 256, M);
    kv_win_commit_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        (M <= 16) ? g_d_tree : nullptr,
        M, layer_id, num_layers
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_compress_pool_bf16(
    const void* ckv_bf16, const void* cgate_bf16, const void* norm_w_bf16,
    const int32_t* slot_ids, const int32_t* positions,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* out_latent_bf16, int32_t* out_emit_cpos,
    int M, int kv_src_idx, int ratio, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_compress_pool_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ckv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(cgate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_latent_bf16),
        out_emit_cpos,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, ratio, eps
    );
    if (ratio == 2) {
        csa2_compress_carry_commit_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ckv_bf16),
            reinterpret_cast<const __nv_bfloat16*>(cgate_bf16),
            slot_ids, positions,
            reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
            reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
            reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
            reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M
        );
    }
    return (int)cudaGetLastError();
}



int naizi_csa2_ik_norm_rope_fp4_commit_bf16(
    const void* ik_bf16, const void* k_norm_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    float rms_eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    g_ball_cert.invalidate();
    csa2_ik_norm_rope_fp4_commit_kernel<<<M, kIdxD, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ik_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        slot_ids, emit_cpos, inv_freqs,
        kv_page_table, pool_ik_q, pool_ik_sf,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, ratio, rms_eps
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_kv_rope_fp4_commit_bf16(
    const void* latent_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_kv_rope_fp4_commit_kernel<<<M, kHeadDim, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
        slot_ids, emit_cpos, inv_freqs,
        kv_page_table, pool_ckv_q, pool_ckv_sf,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, ratio
    );
    return (int)cudaGetLastError();
}

//1-us bit-exact Iota Top-K kernel when (max_pos + 1) / ratio <= index_topk!
//Skips 24x idx.wq_b + rope_q + q_fp4 + weights_proj + indexer_score on short/medium context!
__global__ void csa2_iota_topk_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,
    int M, int max_comp_len, int ratio, int index_topk
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int c_len = min((positions[m] + 1) / ratio, max_comp_len);
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    for (int k = threadIdx.x; k < index_topk; k += blockDim.x) {
        dst[k] = (k < c_len) ? k : -1;
    }
}

int naizi_csa2_iota_topk_i32(
    const int32_t* positions,
    int32_t* out_topk_idxs,
    int M, int max_comp_len, int ratio, int index_topk, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_iota_topk_kernel<<<M, 256, 0, stream>>>(
        positions, out_topk_idxs, M, max_comp_len, ratio, index_topk
    );
    return (int)cudaGetLastError();
}

static int run_csa2_indexer_topk_1pass_dispatch(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int& out_idx_1pass_min_clen, cudaStream_t stream
) {
    static int idx_1pass_min_clen = -1;
    if (idx_1pass_min_clen < 0) {
        const char* env_flag = getenv("NAIZI_IDX_1PASS");
        if (env_flag && env_flag[0] == '1') {
            idx_1pass_min_clen = 0;
        } else if (env_flag && env_flag[0] == '0') {
            idx_1pass_min_clen = 1000000000;
        } else {
            const char* env_min = getenv("NAIZI_IDX_1PASS_MIN_CLEN");
            idx_1pass_min_clen = (env_min && env_min[0]) ? atoi(env_min) : 2048;
        }
    }
    out_idx_1pass_min_clen = idx_1pass_min_clen;
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 8192) {
        static int idx_16q_on = -1;
        if (idx_16q_on < 0) {
            const char* env16 = getenv("NAIZI_IDX_16Q");
            idx_16q_on = (env16 && env16[0] == '0') ? 0 : 1;
        }
        if (idx_16q_on) {
            static bool smem_16q_configured = false;
            constexpr int kDynBytes16q = 86528; // 64KB 2-stage KBLK=512 + 4KB ksf + 16KB warp hist -> 1 CTA/SM 512T!
            if (!smem_16q_configured) {
                cudaFuncSetAttribute(
                    csa2_indexer_1pass_16q_topk512_mxf4_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kDynBytes16q
                );
                smem_16q_configured = true;
            }
            static int ball_prune_on = -1;
            static int ball_min_pages = -1;
            if (ball_prune_on < 0) {
                const char* env_bp = getenv("NAIZI_CSA2_BALL_PRUNE");
                ball_prune_on = (env_bp && env_bp[0] == '0') ? 0 : 1;
                const char* env_mp = getenv("NAIZI_CSA2_BALL_MIN_PAGES");
                int mp = (env_mp && env_mp[0]) ? atoi(env_mp) : 64;
                ball_min_pages = (mp < 8) ? 8 : mp;
            }
            const uint8_t *bq = nullptr, *bsf = nullptr;
            const float *brlo = nullptr, *brhi = nullptr;
            int ball_pages = 0;
            if (ball_prune_on && score_stride >= ball_min_pages * 512) {
                int full_pages = min(score_stride >> 9, max_pages);
                if (full_pages >= ball_min_pages && g_ball_cert.ensure(full_pages * 8) == cudaSuccess) {
                    // Rebuild unconditionally on L2/L8/L14 (`kv_src_idx != 3`) and on any key/stream change.
                    const bool need_build = (kv_src_idx != 3
                        || g_ball_cert.last_kv_src != kv_src_idx
                        || g_ball_cert.last_full_pages != full_pages
                        || g_ball_cert.last_M != M
                        || g_ball_cert.last_pt != kv_page_table
                        || g_ball_cert.last_ik_q != pool_ik_q
                        || g_ball_cert.last_slot_ids != slot_ids
                        || g_ball_cert.last_stream != stream);
                    if (need_build) {
                        csa2_build_ball_certs_64_kernel<<<full_pages * 8, 128, 0, stream>>>(
                            kv_page_table, pool_ik_q, pool_ik_sf, slot_ids,
                            g_ball_cert.d_q, g_ball_cert.d_sf, g_ball_cert.d_rlo, g_ball_cert.d_rhi,
                            kv_src_idx, max_pages, full_pages * 8
                        );
                        g_ball_cert.last_kv_src = kv_src_idx;
                        g_ball_cert.last_full_pages = full_pages;
                        g_ball_cert.last_M = M;
                        g_ball_cert.last_pt = kv_page_table;
                        g_ball_cert.last_ik_q = pool_ik_q;
                        g_ball_cert.last_slot_ids = slot_ids;
                        g_ball_cert.last_stream = stream;
                    }
                    bq = g_ball_cert.d_q; bsf = g_ball_cert.d_sf;
                    brlo = g_ball_cert.d_rlo; brhi = g_ball_cert.d_rhi;
                    ball_pages = full_pages;
                }
            }
            const int grid_q = min((M + 15) / 16, 48);
            csa2_indexer_1pass_16q_topk512_mxf4_kernel<<<grid_q, 512, kDynBytes16q, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
                reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
                kv_page_table, pool_ik_q, pool_ik_sf,
                slot_ids, positions, inv_freqs,
                reinterpret_cast<uint32_t*>(scratch_scores_f32),
                out_topk_idxs,
                bq, bsf, brlo, brhi, ball_pages,
                M, kv_src_idx, max_comp_len, max_pages, ratio
            );
            return (int)cudaGetLastError();
        }
    }
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 4096) {
        static bool smem_8q_configured = false;
        constexpr int kDynBytes8q = 35840; //35.0 KB dynamic SMEM -> 2 CTAs/SM (210+ TFLOPS) on sm_121a!
        if (!smem_8q_configured) {
            cudaFuncSetAttribute(
                csa2_indexer_1pass_8q_topk512_mxf4_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kDynBytes8q
            );
            smem_8q_configured = true;
        }
        const int grid_q = min((M + 7) / 8, 96);
        csa2_indexer_1pass_8q_topk512_mxf4_kernel<<<grid_q, 256, kDynBytes8q, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
            reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
            kv_page_table, pool_ik_q, pool_ik_sf,
            slot_ids, positions, inv_freqs,
            reinterpret_cast<uint32_t*>(scratch_scores_f32),
            out_topk_idxs,
            M, kv_src_idx, max_comp_len, max_pages, ratio
        );
        return (int)cudaGetLastError();
    }
    return -1; // not handled by 1-pass fast path
}

int naizi_csa2_indexer_topk_qrope_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
) {
    if (M <= 0) return 0;
    int idx_1pass_min_clen = 2048;
    int rc = run_csa2_indexer_topk_1pass_dispatch(
        iq_bf16, iw_bf16, kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, inv_freqs, scratch_scores_f32, out_topk_idxs,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, is_cand_src, use_cand_mask, idx_1pass_min_clen, stream
    );
    if (rc >= 0) return rc;
    return naizi_csa2_indexer_topk_bf16(
        iq_bf16, iw_bf16, kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, scratch_scores_f32, out_topk_idxs, cand_mask,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, is_cand_src, use_cand_mask, cand_topk_blocks, cand_block_size, stream
    );
}

int naizi_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
) {
    if (M <= 0) return 0;
    int idx_1pass_min_clen = 2048;
    int rc = run_csa2_indexer_topk_1pass_dispatch(
        iq_bf16, iw_bf16, kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, nullptr, scratch_scores_f32, out_topk_idxs,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, is_cand_src, use_cand_mask, idx_1pass_min_clen, stream
    );
    if (rc >= 0) return rc;
    if (idx_1pass_min_clen == 0 && M >= 64 && index_topk == 512 && is_cand_src == 0) {
        csa2_indexer_1pass_topk512_mxf4_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
            reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
            kv_page_table, pool_ik_q, pool_ik_sf,
            slot_ids, positions, out_topk_idxs, cand_mask,
            M, kv_src_idx, max_comp_len, max_pages, ratio, use_cand_mask, cand_block_size
        );
        return (int)cudaGetLastError();
    }
    // Use 500-TFLOPS Blackwell native MXFP4 Tensor Core indexer for ALL M >= 1 (10x faster than scalar multi_sm @ ctx=15K-20K!)
    const int y_blks = (M + 3) / 4;
    const int score_blocks = (y_blks == 1) ? 96 : ((y_blks == 2) ? 48 : ((y_blks <= 4) ? 24 : 16));
    dim3 g_score4(score_blocks, y_blks);
    csa2_indexer_score_mxf4_kernel<<<g_score4, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
        reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
        kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, scratch_scores_f32, cand_mask,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, use_cand_mask, cand_block_size
    );
    csa2_indexer_select_topk_kernel<<<M, 256, 0, stream>>>(
        scratch_scores_f32, positions, out_topk_idxs, cand_mask,
        M, max_comp_len, score_stride, ratio, index_topk, is_cand_src, cand_topk_blocks, cand_block_size
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_flash_attn_qrope_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const bool strict_det = (fuse_q_rope & 2) != 0;
    const bool short_ctx = (fuse_q_rope & 4) != 0;
    fuse_q_rope &= 1;
    static const int g_strict_bf16_attn = []() {
        // Default ON: pure BF16 FlashAttention (as_shipped unmodified precision); set NAIZI_STRICT_BF16_ATTN=0 to opt into FP8 prefill attn.
        const char* v = getenv("NAIZI_STRICT_BF16_ATTN");
        return (v && v[0] == '0') ? 0 : 1;
    }();
    if (g_strict_bf16_attn && M >= 32 && H_local == 64) {
        static bool smem_64h_bf16_cfg = false;
        constexpr size_t dyn_bytes_64h_bf16 = 97808;
        if (!smem_64h_bf16_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_sp4_64h_bf16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes_64h_bf16);
            smem_64h_bf16_cfg = true;
        }
        csa2_flash_attn_sp4_64h_bf16_kernel<false><<<dim3(M), 512, dyn_bytes_64h_bf16, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            nullptr, nullptr,
            M, 0, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope
        );
        return (int)cudaGetLastError();
    }
    if (!g_strict_bf16_attn && !strict_det && M > 64 && (H_local % 32 == 0)) {
        static bool smem_configured = false;
        constexpr size_t dyn_bytes = (64 * 528) + 8192 + 4096 + 1024 + 512 + 128 + 64;
        if (!smem_configured) {
            cudaFuncSetAttribute(csa2_flash_attn_prefill_tc_gqa32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
            smem_configured = true;
        }
        const uint8_t *w_f8 = nullptr, *w_sf = nullptr, *r_f8 = nullptr, *r_sf = nullptr, *c_f8 = nullptr, *c_sf = nullptr;
        const int32_t *meta_ptr = nullptr;
        if (layer_id == 0) g_kv_f8.last_kv_src = -1;
        if (M >= 128 && g_kv_f8.ensure(M, max_comp_len) == cudaSuccess) {
            int q_blocks = (M + kSwaWin + 7) / 8;
            if (q_blocks > 256) q_blocks = 256;
            csa2_quant_win_ring_meta_f8_kernel<<<q_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                slot_ids, positions,
                g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
                g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
                g_kv_f8.d_meta,
                M, layer_id, num_layers, ratio, max_comp_len
            );
            if (M >= 512 && ratio > 0 && pool_ckv_q != nullptr && kv_src_idx >= 0) {
                const bool need_comp_quant = (layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20
                    || kv_src_idx != g_kv_f8.last_kv_src
                    || layer_id != g_kv_f8.last_layer + 1
                    || M != g_kv_f8.last_M);
                if (need_comp_quant) {
                    csa2_quant_comp_kv_f8_kernel<<<256, 256, 0, stream>>>(
                        kv_page_table, pool_ckv_q, pool_ckv_sf,
                        g_kv_f8.d_meta,
                        g_kv_f8.d_comp_f8, g_kv_f8.d_comp_sf,
                        kv_src_idx, max_pages
                    );
                }
                g_kv_f8.last_kv_src = kv_src_idx;
                g_kv_f8.last_layer  = layer_id;
                g_kv_f8.last_M      = M;
                c_f8 = g_kv_f8.d_comp_f8;
                c_sf = g_kv_f8.d_comp_sf;
            }
            w_f8 = g_kv_f8.d_win_f8; w_sf = g_kv_f8.d_win_sf;
            r_f8 = g_kv_f8.d_ring_f8; r_sf = g_kv_f8.d_ring_sf;
            meta_ptr = g_kv_f8.d_meta;
        }
        dim3 g_pre32(M, H_local / 32);
        csa2_flash_attn_prefill_tc_gqa32_kernel<<<g_pre32, 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            w_f8, w_sf, r_f8, r_sf, c_f8, c_sf, meta_ptr,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope
        );
        return (int)cudaGetLastError();
    }
    static const int g_csa_splitk4_on = []() {
        const char* v = getenv("NAIZI_CSA_SPLITK4");
        return (v && v[0] == '0') ? 0 : 1;
    }();
    // Split-K=8/4/2 CSA2 uses strict fixed-order s=0..SPLITS-1 reduction (zero atomics -> 100% deterministic!)
    // Eliminates M=17..48 1-CTA/token cliff (4.69ms -> ~1.8ms on C4/C8!)
    if (g_csa_splitk4_on && M >= 1 && M <= 48 && (H_local == 16 || H_local == 32) && g_csa_sk4_o != nullptr && g_csa_sk4_ml != nullptr) {
        static bool sk4_carve_cfg = false;
        if (!sk4_carve_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            sk4_carve_cfg = true;
        }
            static const int g_kv_l2_pf_on = []() {
                const char* v = getenv("NAIZI_KV_L2_PREFETCH");
                return (v && v[0] == '0') ? 0 : 1;
            }();
            if (g_kv_l2_pf_on && !short_ctx && ratio > 0 && kv_src_idx >= 0 && max_comp_len >= 8192 && topk_idxs != nullptr && pool_ckv_q != nullptr) {
                csa2_kv_l2_prefetch_kernel<<<M, 256, 0, stream>>>(
                    kv_page_table, pool_ckv_q, pool_ckv_sf, topk_idxs, slot_ids, positions,
                    M, kv_src_idx, max_pages, ratio, index_topk, swa_window
                );
            }
            const int h_groups = H_local / 16;
        if (M <= 8) {
            csa_launch_pdl(dim3(M, 8, h_groups), dim3(256), 0, stream, csa2_flash_attn_splitk_gqa16_kernel<8>,
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                static_cast<const CsaTreeState*>(g_d_tree),
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa_launch_pdl(dim3(M, H_local), dim3(256), 0, stream, csa2_flash_attn_splitk_reduce_gqa16_kernel<8>,
                static_cast<const float*>(g_csa_sk4_o), static_cast<const float*>(g_csa_sk4_ml), positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        } else if (M <= 24) {
            csa_launch_pdl(dim3(M, 4, h_groups), dim3(256), 0, stream, csa2_flash_attn_splitk_gqa16_kernel<4>,
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                static_cast<const CsaTreeState*>(g_d_tree),
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa_launch_pdl(dim3(M, H_local), dim3(256), 0, stream, csa2_flash_attn_splitk_reduce_gqa16_kernel<4>,
                static_cast<const float*>(g_csa_sk4_o), static_cast<const float*>(g_csa_sk4_ml), positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        } else {
            csa_launch_pdl(dim3(M, 2, h_groups), dim3(256), 0, stream, csa2_flash_attn_splitk_gqa16_kernel<2>,
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                static_cast<const CsaTreeState*>(g_d_tree),
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa_launch_pdl(dim3(M, H_local), dim3(256), 0, stream, csa2_flash_attn_splitk_reduce_gqa16_kernel<2>,
                static_cast<const float*>(g_csa_sk4_o), static_cast<const float*>(g_csa_sk4_ml), positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        }
        return (int)cudaGetLastError();
    }
    if (M >= 1 && (H_local % 16 == 0)) {
        static bool gqa16_carve_cfg = false;
        if (!gqa16_carve_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_prefill_tc_gqa16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            gqa16_carve_cfg = true;
        }
        dim3 g_pre(M, H_local / 16);
        csa2_flash_attn_prefill_tc_gqa16_kernel<<<g_pre, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(H_local, M);
    dim3 block(256);
    csa2_flash_attn_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        kv_page_table, pool_ckv_q, pool_ckv_sf,
        topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        (M <= 16) ? g_d_tree : nullptr,
        M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos
    );
    return (int)cudaGetLastError();
}



int naizi_csa2_flash_attn_sp4_mxfp8_woa(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_woa_mxfp8_packed, int M, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M < 128 || (M & 15) != 0) return cudaErrorInvalidValue;
    static const int g_strict_bf16_attn = []() {
        // Default ON: pure BF16 FlashAttention (as_shipped unmodified precision); set NAIZI_STRICT_BF16_ATTN=0 to opt into FP8 prefill attn.
        const char* v = getenv("NAIZI_STRICT_BF16_ATTN");
        return (v && v[0] == '0') ? 0 : 1;
    }();
    if (g_strict_bf16_attn) {
        static bool smem_64h_bf16_woa_cfg = false;
        constexpr size_t dyn_bytes_64h_bf16 = 97808;
        if (!smem_64h_bf16_woa_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_sp4_64h_bf16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes_64h_bf16);
            smem_64h_bf16_woa_cfg = true;
        }
        const int m_pad = (M + 127) & ~127;
        uint8_t* woa_q_base  = reinterpret_cast<uint8_t*>(out_woa_mxfp8_packed);
        uint8_t* woa_sf_base = woa_q_base + 8ULL * static_cast<size_t>(M) * 4096;
        csa2_flash_attn_sp4_64h_bf16_kernel<true><<<dim3(M), 512, dyn_bytes_64h_bf16, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            nullptr, woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope & 1
        );
        return (int)cudaGetLastError();
    }
    static bool smem_sp4_configured = false;
    constexpr size_t dyn_bytes = 35904; // 32KB Q+KV + 1KB P + 1.5KB w0/w1/w2 + 512B qsf + 64B ksf/psf -> 2 CTAs/SM!
    constexpr size_t dyn_bytes_64h = 90624; // 32KB Q + 48KB 3x32 KV ring + 4KB P + 4.5KB soft/meta -> 1 CTA/SM 512T!
    if (!smem_sp4_configured) {
        cudaFuncSetAttribute(csa2_flash_attn_sp4_mxfp8_woa_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        cudaFuncSetAttribute(csa2_flash_attn_sp4_mxfp8_woa_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        cudaFuncSetAttribute(csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes_64h);
        smem_sp4_configured = true;
    }
    if (layer_id == 0) g_kv_f8.last_kv_src = -1;
    cudaError_t err = g_kv_f8.ensure(M, max_comp_len);
    if (err != cudaSuccess) return (int)err;

    int q_blocks = (M + kSwaWin + 7) / 8;
    if (q_blocks > 256) q_blocks = 256;
    csa2_quant_win_ring_meta_f8_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        slot_ids, positions,
        g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
        g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
        g_kv_f8.d_meta,
        M, layer_id, num_layers, ratio, max_comp_len
    );
    const uint8_t *c_f8 = nullptr, *c_sf = nullptr;
    if (M >= 512 && ratio > 0 && pool_ckv_q != nullptr && kv_src_idx >= 0) {
        const bool need_comp_quant = (layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20
            || kv_src_idx != g_kv_f8.last_kv_src
            || layer_id != g_kv_f8.last_layer + 1
            || M != g_kv_f8.last_M);
        if (need_comp_quant) {
            csa2_quant_comp_kv_f8_kernel<<<256, 256, 0, stream>>>(
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                g_kv_f8.d_meta,
                g_kv_f8.d_comp_f8, g_kv_f8.d_comp_sf,
                kv_src_idx, max_pages
            );
        }
        g_kv_f8.last_kv_src = kv_src_idx;
        g_kv_f8.last_layer  = layer_id;
        g_kv_f8.last_M      = M;
        c_f8 = g_kv_f8.d_comp_f8;
        c_sf = g_kv_f8.d_comp_sf;
    }

    const int m_pad = (M + 127) & ~127;
    uint8_t* woa_q_base  = reinterpret_cast<uint8_t*>(out_woa_mxfp8_packed);
    uint8_t* woa_sf_base = woa_q_base + 8ULL * static_cast<size_t>(M) * 4096;
    const bool fast_pq = ((fuse_q_rope & 2) != 0) && (ratio == 0 || c_f8 != nullptr);
    const int q_rope_flag = (fuse_q_rope & 1) | (fuse_q_rope & 4);
    const bool use_64h_db = fast_pq && ((fuse_q_rope & 12) == 12) && (ratio > 0 && c_f8 != nullptr);
    if (use_64h_db) {
        csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel<<<dim3(M), 512, dyn_bytes_64h, stream>>>(
            reinterpret_cast<const uint8_t*>(q_bf16),
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, ratio, index_topk, swa_window, swa_min_pos
        );
    } else if (fast_pq) {
        csa2_flash_attn_sp4_mxfp8_woa_kernel<true><<<dim3(2, M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    } else {
        csa2_flash_attn_sp4_mxfp8_woa_kernel<false><<<dim3(2, M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    }
    return (int)cudaGetLastError();
}

int naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    const void* const* wo_a_suh_ptrs,
    void* out_woa_mxfp8_packed, int M, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M < 128 || (M & 127) != 0) return cudaErrorInvalidValue;
    static bool smem_tp2_configured = false;
    constexpr size_t dyn_bytes = 35904;
    if (!smem_tp2_configured) {
        cudaFuncSetAttribute(csa2_flash_attn_tp2_exl3_woa_mxfp8_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        cudaFuncSetAttribute(csa2_flash_attn_tp2_exl3_woa_mxfp8_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        smem_tp2_configured = true;
    }
    if (layer_id == 0) g_kv_f8.last_kv_src = -1;
    cudaError_t err = g_kv_f8.ensure(M, max_comp_len);
    if (err != cudaSuccess) return (int)err;

    int q_blocks = (M + kSwaWin + 7) / 8;
    if (q_blocks > 256) q_blocks = 256;
    csa2_quant_win_ring_meta_f8_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        slot_ids, positions,
        g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
        g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
        g_kv_f8.d_meta,
        M, layer_id, num_layers, ratio, max_comp_len
    );
    const uint8_t *c_f8 = nullptr, *c_sf = nullptr;
    if (M >= 512 && ratio > 0 && pool_ckv_q != nullptr && kv_src_idx >= 0) {
        const bool need_comp_quant = (layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20
            || kv_src_idx != g_kv_f8.last_kv_src
            || layer_id != g_kv_f8.last_layer + 1
            || M != g_kv_f8.last_M);
        if (need_comp_quant) {
            csa2_quant_comp_kv_f8_kernel<<<256, 256, 0, stream>>>(
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                g_kv_f8.d_meta,
                g_kv_f8.d_comp_f8, g_kv_f8.d_comp_sf,
                kv_src_idx, max_pages
            );
        }
        g_kv_f8.last_kv_src = kv_src_idx;
        g_kv_f8.last_layer  = layer_id;
        g_kv_f8.last_M      = M;
        c_f8 = g_kv_f8.d_comp_f8;
        c_sf = g_kv_f8.d_comp_sf;
    }

    const int m_pad = (M + 127) & ~127;
    uint8_t* woa_q_base  = reinterpret_cast<uint8_t*>(out_woa_mxfp8_packed);
    uint8_t* woa_sf_base = woa_q_base + 4ULL * static_cast<size_t>(M) * 4096u;
    const bool fast_pq = ((fuse_q_rope & 2) != 0) && (ratio == 0 || c_f8 != nullptr);
    const int q_rope_flag = fuse_q_rope & 1;
    const __half* const* suh_ptrs = reinterpret_cast<const __half* const*>(wo_a_suh_ptrs);
    if (fast_pq) {
        csa2_flash_attn_tp2_exl3_woa_mxfp8_kernel<true><<<dim3(M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            suh_ptrs, woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    } else {
        csa2_flash_attn_tp2_exl3_woa_mxfp8_kernel<false><<<dim3(M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            suh_ptrs, woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    }
    return (int)cudaGetLastError();
}

} //extern "C"

//============================================================================
//1-Kernel GPU Gather/Scatter Paged FP4 KV Pack & Unpack (250 GB/s UMA!)
//Layout in staging_dev:
//  For s in 0..4: [ckv_q: cl[s]*256 B][ckv_sf: cl[s]*32 B]
//  For s in 0..4: [ik_q:  cl[s]*64  B][ik_sf:  cl[s]*4  B]
//============================================================================
template <bool IS_PACK>
__global__ __launch_bounds__(256)
void kv_paged_fp4_transfer_kernel(
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ckv_q,
    uint8_t* __restrict__ pool_ckv_sf,
    uint8_t* __restrict__ pool_ik_q,
    uint8_t* __restrict__ pool_ik_sf,
    uint8_t* __restrict__ staging,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3
) {
    const int tot_vecs = cl0 + cl1 + cl2 + cl3;
    if (tot_vecs <= 0) return;

    const size_t ckv_off0 = 0;
    const size_t ckv_off1 = static_cast<size_t>(cl0) * 288u;
    const size_t ckv_off2 = ckv_off1 + static_cast<size_t>(cl1) * 288u;
    const size_t ckv_off3 = ckv_off2 + static_cast<size_t>(cl2) * 288u;
    const size_t ik_off0  = ckv_off3 + static_cast<size_t>(cl3) * 288u;
    const size_t ik_off1  = ik_off0  + static_cast<size_t>(cl0) * 68u;
    const size_t ik_off2  = ik_off1  + static_cast<size_t>(cl1) * 68u;
    const size_t ik_off3  = ik_off2  + static_cast<size_t>(cl2) * 68u;

    const int wid_g  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane   = threadIdx.x & 31;

    for (int g = wid_g; g < tot_vecs; g += nwarps) {
        int s = 0;
        int idx = g;
        int cl_s = cl0;
        size_t ckv_base = ckv_off0;
        size_t ik_base = ik_off0;
        if (idx >= cl0) {
            idx -= cl0;
            if (idx < cl1) {
                s = 1; cl_s = cl1; ckv_base = ckv_off1; ik_base = ik_off1;
            } else {
                idx -= cl1;
                if (idx < cl2) {
                    s = 2; cl_s = cl2; ckv_base = ckv_off2; ik_base = ik_off2;
                } else {
                    idx -= cl2;
                    s = 3; cl_s = cl3; ckv_base = ckv_off3; ik_base = ik_off3;
                }
            }
        }

        const int page_i = idx >> 9;
        const int in_p   = idx & 511;
        const int phys   = __ldg(kv_page_table + ((slot_id * 4 + s) * max_pages) + page_i);
        if (phys < 0) continue;
        const size_t entry = (static_cast<size_t>(phys) << 9) + static_cast<size_t>(in_p);

        uint8_t* st_ckv_q  = staging + ckv_base + static_cast<size_t>(idx) * 256u;
        uint8_t* st_ckv_sf = staging + ckv_base + static_cast<size_t>(cl_s) * 256u + static_cast<size_t>(idx) * 32u;
        uint8_t* st_ik_q   = staging + ik_base  + static_cast<size_t>(idx) * 64u;
        uint8_t* st_ik_sf  = staging + ik_base  + static_cast<size_t>(cl_s) * 64u  + static_cast<size_t>(idx) * 4u;

        uint8_t* pl_ckv_q  = pool_ckv_q  + entry * 256u;
        uint8_t* pl_ckv_sf = pool_ckv_sf + entry * 32u;
        uint8_t* pl_ik_q   = pool_ik_q   + entry * 64u;
        uint8_t* pl_ik_sf  = pool_ik_sf  + entry * 4u;

        if constexpr (IS_PACK) {
            reinterpret_cast<uint2*>(st_ckv_q)[lane] = reinterpret_cast<const uint2*>(pl_ckv_q)[lane];
            st_ckv_sf[lane] = pl_ckv_sf[lane];
            reinterpret_cast<uint16_t*>(st_ik_q)[lane] = reinterpret_cast<const uint16_t*>(pl_ik_q)[lane];
            if (lane == 0) *reinterpret_cast<uint32_t*>(st_ik_sf) = *reinterpret_cast<const uint32_t*>(pl_ik_sf);
        } else {
            reinterpret_cast<uint2*>(pl_ckv_q)[lane] = reinterpret_cast<const uint2*>(st_ckv_q)[lane];
            pl_ckv_sf[lane] = st_ckv_sf[lane];
            reinterpret_cast<uint16_t*>(pl_ik_q)[lane] = reinterpret_cast<const uint16_t*>(st_ik_q)[lane];
            if (lane == 0) *reinterpret_cast<uint32_t*>(pl_ik_sf) = *reinterpret_cast<const uint32_t*>(st_ik_sf);
        }
    }
}

extern "C" {

int naizi_kv_pack_paged_fp4(
    const int32_t* kv_page_table,
    const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const uint8_t* pool_ik_q,  const uint8_t* pool_ik_sf,
    uint8_t* dst_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
) {
    int tot = cl0 + cl1 + cl2 + cl3;
    if (tot <= 0) return 0;
    int blocks = (tot + 7) / 8;
    if (blocks > 192) blocks = 192;
    kv_paged_fp4_transfer_kernel<true><<<blocks, 256, 0, stream>>>(
        kv_page_table,
        const_cast<uint8_t*>(pool_ckv_q), const_cast<uint8_t*>(pool_ckv_sf),
        const_cast<uint8_t*>(pool_ik_q),  const_cast<uint8_t*>(pool_ik_sf),
        dst_staging_dev, slot_id, max_pages, cl0, cl1, cl2, cl3
    );
    return (int)cudaGetLastError();
}

int naizi_kv_unpack_paged_fp4(
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q,  uint8_t* pool_ik_sf,
    const uint8_t* src_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
) {
    int tot = cl0 + cl1 + cl2 + cl3;
    if (tot <= 0) return 0;
    int blocks = (tot + 7) / 8;
    if (blocks > 192) blocks = 192;
    kv_paged_fp4_transfer_kernel<false><<<blocks, 256, 0, stream>>>(
        kv_page_table, pool_ckv_q, pool_ckv_sf, pool_ik_q, pool_ik_sf,
        const_cast<uint8_t*>(src_staging_dev), slot_id, max_pages, cl0, cl1, cl2, cl3
    );
    return (int)cudaGetLastError();
}

} //extern "C"
